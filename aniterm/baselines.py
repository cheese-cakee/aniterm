"""Non-learned renderers: half-block, exact per-cell solvers, temporal baselines, and chafa/timg/notcurses."""

import contextlib
import os
import select
import struct
import subprocess
import tempfile
from pathlib import Path

try:
    import fcntl
    import termios
except ImportError:  # pragma: no cover (non-POSIX)
    fcntl = None
    termios = None

import numpy as np
import torch

from aniterm.ansi import DEFAULT_BG, DEFAULT_FG, SGR, parse_ansi
from aniterm.cells import Cells, split_cells, to_uint8
from aniterm.glyphs import CELL_H, CELL_W, HALF_BLOCK, INDEX, MASKS
from aniterm.oklab import oklab_to_srgb, srgb_to_oklab
from aniterm.soft_render import glyph_masks, glyph_solve, glyph_solve_oklab, to_blocks

CHAFA_SYMBOLS = "space+solid+quad+half+sextant"
# Our 414-glyph vocabulary includes diagonal wedges and the hourglass triangles U+1FB9A and U+1FB9B.
CHAFA_WEDGE_SYMBOLS = CHAFA_SYMBOLS + "+wedge"
# notcurses queries terminal capabilities over the pty before choosing a blitter; answer as foot does.
FOOT_REPLY = b"\x1bP>|foot(1.16.2)\x1b\\\x1b[?62;22c"
DA1_QUERY = b"\x1b[c"
TERMINAL_QUERIES = (
    (b"\x1b[6n", b"\x1b[1;1R"),                   # CPR
    (b"\x1b[>0q", b"\x1bP>|foot(1.16.2)\x1b\\"),  # XTVERSION
    (b"\x1b[>c", b"\x1b[>1;1620;0c"),             # DA2
    (b"\x1b[c", b"\x1b[?62;22c"),                 # DA1
)
TERMINAL_TIMEOUT = 30
_VITERBI_CHUNK = 16


def halfblock_cells(image):
    """Each cell shows '▀': mean of its top half as fg, bottom half as bg."""
    blocks = split_cells(image).astype(np.float32)
    top = blocks[:, :, :CELL_H // 2].mean(axis=(2, 3))
    bottom = blocks[:, :, CELL_H // 2:].mean(axis=(2, 3))
    glyph = np.full(blocks.shape[:2], HALF_BLOCK)
    return Cells(glyph, to_uint8(top), to_uint8(bottom))


def exact_cells_srgb(image, device="cuda"):
    """Legacy sRGB binary-mask oracle: per cell, the glyph and two colours with least squared error in sRGB."""
    blocks = torch.from_numpy(split_cells(image)).to(device, torch.float32)
    rows, cols = blocks.shape[:2]
    pixels = blocks.reshape(rows * cols, -1, 3)
    masks = torch.from_numpy(MASKS.reshape(len(MASKS), -1)).to(device, torch.float32)

    n_in = masks.sum(1)[None, :, None]
    n_out = masks.shape[1] - n_in
    sum_in = torch.einsum("gp,npc->ngc", masks, pixels)
    sum_out = pixels.sum(1)[:, None, :] - sum_in
    # Squared error with optimal colours is the total energy minus what each region's mean explains.
    explained = (sum_in ** 2 / n_in.clamp(min=1)).sum(2) + (sum_out ** 2 / n_out.clamp(min=1)).sum(2)
    best = explained.argmax(1)

    pick = torch.arange(len(best), device=device)
    fg = sum_in[pick, best] / n_in[0, best].clamp(min=1)
    bg = sum_out[pick, best] / n_out[0, best].clamp(min=1)
    empty_fg = n_in[0, best, 0] == 0
    fg[empty_fg] = bg[empty_fg]
    empty_bg = n_out[0, best, 0] == 0
    bg[empty_bg] = fg[empty_bg]

    def grid(t):
        return t.reshape(rows, cols, *t.shape[1:]).cpu().numpy()

    return Cells(grid(best), to_uint8(grid(fg)), to_uint8(grid(bg)))


def _solve_batch(images, masks, device, oklab=True):
    """Solve per-cell (fg_255, bg_255, rmse) for (B, H, W, 3) images in Oklab [0, 1] or sRGB [0, 255]."""
    img = torch.from_numpy(np.ascontiguousarray(images)).to(device, torch.float32)
    if oklab:
        blocks = to_blocks((img / 255.0).clamp(0.0, 1.0))
        fg, bg, errors, _, _ = glyph_solve_oklab(blocks, masks)
        return fg * 255.0, bg * 255.0, errors.sqrt()
    blocks = to_blocks(img)
    fg, bg, errors = glyph_solve(blocks, masks)
    return fg.clamp(0.0, 255.0), bg.clamp(0.0, 255.0), (errors / 3.0).sqrt()


def _solve_selected(images, masks, glyph_idx, device, oklab=True):
    """Solve exact 2x2 least-squares (fg_255, bg_255) only for each cell's selected glyph index."""
    img = torch.from_numpy(np.ascontiguousarray(images)).to(device, torch.float32)
    blocks = to_blocks((img / 255.0).clamp(0.0, 1.0)) if oklab else to_blocks(img)
    b_in = srgb_to_oklab(blocks) if oklab else blocks
    m = masks[glyph_idx]
    a = (m * m).sum(-1)
    b = (m * (1.0 - m)).sum(-1)
    c = ((1.0 - m) ** 2).sum(-1)
    det = a * c - b * b
    valid = det > 1e-6
    safe_det = torch.where(valid, det, torch.ones_like(det))
    mu = b_in.mean(-2, keepdim=True)
    centered = b_in - mu
    s1 = (m[..., None] * centered).sum(-2)
    w_fg = torch.where(valid, (c + b) / safe_det, torch.zeros_like(det))[..., None]
    w_bg = torch.where(valid, -(a + b) / safe_det, torch.zeros_like(det))[..., None]
    fg = mu.squeeze(-2) + w_fg * s1
    bg = mu.squeeze(-2) + w_bg * s1
    if oklab:
        return oklab_to_srgb(fg).clamp(0.0, 1.0) * 255.0, oklab_to_srgb(bg).clamp(0.0, 1.0) * 255.0
    return fg.clamp(0.0, 255.0), bg.clamp(0.0, 255.0)


def _gather_cells(glyph, fg, bg):
    """Gather chosen glyph colours for a (rows, cols) grid and return Cells."""
    index = glyph[..., None, None].expand(*glyph.shape, 1, 3)
    fg_pick = fg.gather(2, index)[:, :, 0]
    bg_pick = bg.gather(2, index)[:, :, 0]
    return Cells(glyph.cpu().numpy(), to_uint8(fg_pick.cpu().numpy()), to_uint8(bg_pick.cpu().numpy()))


def exact_cells(image, device="cuda", oklab=True, alpha=True):
    """Per cell, the glyph and two colours with least squared error in Oklab (default) or sRGB."""
    if not oklab and not alpha:
        return exact_cells_srgb(image, device=device)
    masks = glyph_masks(device, alpha=alpha)
    fg, bg, rmse = _solve_batch(image[None], masks, device, oklab=oklab)
    return _gather_cells(rmse[0].argmin(-1), fg[0], bg[0])


def chafa_cells(image, workdir=None, symbols=CHAFA_SYMBOLS):
    """Run chafa at its highest effort on the image, with the same glyph set and grid."""
    rows, cols = grid_shape(image)
    out = run_on_png(image, ["chafa", "-f", "symbols", "-c", "full", "--symbols", symbols,
                             "-s", f"{cols}x{rows}", "--stretch", "-w", "9", "--font-ratio", "1/2",
                             "--polite", "on", "--bg", "000000"], workdir)
    return parse_ansi(out, rows, cols)


def chafa_wedge_cells(image, workdir=None):
    """chafa_cells, also allowed the diagonal wedge and hourglass glyphs."""
    return chafa_cells(image, workdir, CHAFA_WEDGE_SYMBOLS)


def timg_cells(image, workdir=None):
    """Run timg's quarter-block mode in 24-bit colour at the grid size."""
    rows, cols = grid_shape(image)
    # timg has no stretch option; a 12x6 cell image already has the aspect of its grid, so fitting fills it.
    out = run_on_png(image, ["timg", "-pq", f"-g{cols}x{rows}", "-bblack", "-E"], workdir)
    check_grid(out, rows, cols)
    return parse_ansi(out, rows, cols)


def notcurses_cells(image, workdir=None):
    """Run ncplayer's sextant blitter stretched over a pty of the grid size, and read back the screen it draws.

    Note: ``ncplayer -b sex`` is capped at the 64-glyph sextant vocabulary (no quads, octants, wedges, or
    diagonals) and pre-downscales input frames interpolatively to cell-subgrid resolution before symbol selection.
    """
    rows, cols = grid_shape(image)
    with png_file(image, workdir) as path:
        out = run_in_terminal(["ncplayer", "-q", "-b", "sex", "-s", "stretch", "-t", "0", path], rows, cols)
    return screen_cells(out, rows, cols)


def grid_shape(image):
    return image.shape[0] // CELL_H, image.shape[1] // CELL_W


@contextlib.contextmanager
def png_file(image, workdir=None):
    """The image saved as a temporary PNG; yields its path."""
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        path = Path(tmp) / "frame.png"
        try:
            from PIL import Image

            Image.fromarray(image).save(path)
        except ImportError:
            from aniterm.export import write_rgb_png

            write_rgb_png(path, image)
        yield str(path)


def run_on_png(image, command, workdir=None):
    """Run command with the image's PNG path appended, and return stdout."""
    with png_file(image, workdir) as path:
        return subprocess.run(command + [path], capture_output=True, check=True, text=True).stdout


def check_grid(text, rows, cols):
    """Raise unless text, without its colour codes, is exactly rows lines of cols characters."""
    lines = SGR.sub("", text).removesuffix("\n").split("\n")
    if len(lines) != rows or any(len(line) != cols for line in lines):
        raise ValueError(f"expected {rows} lines of {cols} cells, got {[len(line) for line in lines]}")


def run_in_terminal(command, rows, cols):
    """Run command on a pty of rows x cols cells, answering its terminal queries as foot; returns its output."""
    master, slave = os.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, cols * CELL_W, rows * CELL_H))
    env = dict(os.environ, TERM="xterm-256color", COLORTERM="truecolor")
    try:
        with subprocess.Popen(command, stdin=slave, stdout=slave, stderr=subprocess.PIPE, env=env,
                              start_new_session=True) as proc:
            os.close(slave)
            try:
                out = read_answering_queries(master)
            except TimeoutError:
                proc.kill()
                raise
            stderr = proc.stderr.read()
    finally:
        os.close(master)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command, out, stderr)
    return out


def read_answering_queries(master):
    """Read the pty until the program closes it, answering DA1, DA2, XTVERSION, and CPR queries as foot."""
    out = bytearray()
    cursors = {pat: 0 for pat, _ in TERMINAL_QUERIES}
    while True:
        if not select.select([master], [], [], TERMINAL_TIMEOUT)[0]:
            raise TimeoutError("terminal program stopped writing")
        try:
            chunk = os.read(master, 1 << 16)
        except OSError:  # EIO: every slave end is closed
            break
        if not chunk:
            break
        out += chunk
        for pat, reply in TERMINAL_QUERIES:
            idx = out.find(pat, cursors[pat])
            while idx != -1:
                os.write(master, reply)
                cursors[pat] = idx + len(pat)
                idx = out.find(pat, cursors[pat])
            cursors[pat] = max(cursors[pat], len(out) - len(pat) + 1)
    return bytes(out)


def screen_cells(output, rows, cols):
    """Feed terminal output to a virtual screen and return what it shows as cells."""
    import pyte

    screen = pyte.Screen(cols, rows)
    pyte.ByteStream(screen).feed(output)
    glyph = np.zeros((rows, cols), np.int64)
    fg = np.zeros((rows, cols, 3), np.uint8)
    bg = np.zeros((rows, cols, 3), np.uint8)
    for r in range(rows):
        for c in range(cols):
            cell = screen.buffer[r][c]
            glyph[r, c] = INDEX[cell.data]
            fg[r, c], bg[r, c] = screen_colour(cell.fg, DEFAULT_FG), screen_colour(cell.bg, DEFAULT_BG)
            if cell.reverse:
                fg[r, c], bg[r, c] = bg[r, c].copy(), fg[r, c].copy()
    return Cells(glyph, fg, bg)


def screen_colour(name, default):
    """A pyte colour, "default" or a 24-bit hex string, as RGB."""
    if name == "default":
        return default
    if len(name) != 6:
        raise ValueError(f"unsupported screen colour {name}")
    return tuple(bytes.fromhex(name))


class HysteresisRenderer:
    """Exact solver that keeps a cell's previous glyph while it stays within tol RMSE of the best glyph."""

    stateful = True

    def __init__(self, tol=None, device="cuda", oklab=True, alpha=True):
        if tol is None:
            tol = 0.008 if oklab else 1.5
        self.tol = tol
        self.device = device
        self.oklab = oklab
        self.alpha = alpha
        self.prev_glyph = None

    def reset(self):
        """Forget the previous frame's glyphs so the next frame starts fresh."""
        self.prev_glyph = None

    def __call__(self, image):
        masks = glyph_masks(self.device, alpha=self.alpha)
        fg, bg, rmse = _solve_batch(image[None], masks, self.device, oklab=self.oklab)
        rmse = rmse[0]
        glyph = rmse.argmin(-1)
        if self.prev_glyph is not None:
            # Colours always follow the frame: holding them builds up drift that later lands as one visible jump.
            keep = rmse.gather(-1, self.prev_glyph[..., None])[..., 0] <= rmse.amin(-1) + self.tol
            glyph = torch.where(keep, self.prev_glyph, glyph)
        self.prev_glyph = glyph
        return _gather_cells(glyph, fg[0], bg[0])


class EmaExactRenderer:
    """Motion-gated EMA temporal pre-filter followed by the exact per-cell solver."""

    stateful = True

    def __init__(self, alpha_ema=0.75, thresh=12.0, device="cuda", oklab=True, alpha=True):
        self.alpha_ema = alpha_ema
        self.thresh = thresh
        self.device = device
        self.oklab = oklab
        self.alpha = alpha
        self.prev_filtered = None

    def reset(self):
        """Forget the previous filtered frame so the next frame starts fresh."""
        self.prev_filtered = None

    def __call__(self, image):
        cur = np.asarray(image, dtype=np.float32)
        if self.prev_filtered is None or self.prev_filtered.shape != cur.shape:
            filtered = cur.copy()
        else:
            prev = self.prev_filtered
            filtered = np.where(
                np.abs(cur - prev) < self.thresh,
                self.alpha_ema * cur + (1.0 - self.alpha_ema) * prev,
                cur,
            ).astype(np.float32)
        self.prev_filtered = filtered
        return exact_cells(filtered, device=self.device, oklab=self.oklab, alpha=self.alpha)


class ViterbiExactRenderer:
    """Offline per-cell temporal Viterbi DP oracle minimizing sum_t (rmse_t[g_t] + switch_cost * [g_t != g_{t-1}])."""

    def __init__(self, switch_cost=0.004, top_k=8, device="cuda", oklab=True, alpha=True):
        self.switch_cost = switch_cost
        self.top_k = top_k
        self.device = device
        self.oklab = oklab
        self.alpha = alpha

    def render_sequence(self, frames):
        """Solve exact per-cell temporal Viterbi DP over an iterable of frames; returns list[Cells]."""
        frame_list = [np.asarray(f) for f in frames]
        t_len = len(frame_list)
        if t_len == 0:
            return []

        rows, cols = grid_shape(frame_list[0])
        n_cells = rows * cols
        masks = glyph_masks(self.device, alpha=self.alpha)
        n_glyphs = masks.shape[0]
        use_topk = self.top_k is not None and self.top_k < n_glyphs
        allowed = torch.zeros((n_cells, n_glyphs), dtype=torch.bool, device=self.device) if use_topk else None

        # Pass 1: compute per-cell RMSEs on CPU (so long clips never OOM VRAM) and build union-of-top-K mask.
        rmse_chunks = []
        for start in range(0, t_len, _VITERBI_CHUNK):
            batch = np.stack(frame_list[start:start + _VITERBI_CHUNK], axis=0)
            _, _, rmse = _solve_batch(batch, masks, self.device, oklab=self.oklab)
            flat = rmse.reshape(len(batch), n_cells, n_glyphs)
            if use_topk:
                topk_idx = flat.topk(self.top_k, dim=-1, largest=False).indices
                for b_idx in range(len(batch)):
                    allowed.scatter_(1, topk_idx[b_idx], True)
            rmse_chunks.append(flat.cpu())
        rmse_cpu = torch.cat(rmse_chunks, dim=0)

        # Forward Viterbi DP using the exact O(G) Potts transition min_{g'} (dp[g'] + switch_cost * [g != g']).
        def masked_rmse(t):
            r = rmse_cpu[t].to(self.device)
            return torch.where(allowed, r, float("inf")) if use_topk else r

        dp = masked_rmse(0)
        switched = torch.empty((t_len, n_cells, n_glyphs), dtype=torch.bool)
        best_prev = torch.empty((t_len, n_cells), dtype=torch.int64)
        for t in range(1, t_len):
            min_val, best_g = dp.min(dim=-1)
            best_prev[t] = best_g.cpu()
            switch_val = min_val[:, None] + self.switch_cost
            did_switch = dp > switch_val
            switched[t] = did_switch.cpu()
            trans = torch.where(did_switch, switch_val, dp)
            dp = trans + masked_rmse(t)

        # Backward trace.
        path = torch.empty((t_len, n_cells), dtype=torch.int64)
        cur = dp.argmin(dim=-1).cpu()
        path[t_len - 1] = cur
        cell_idx = torch.arange(n_cells)
        for t in range(t_len - 1, 0, -1):
            cur = torch.where(switched[t][cell_idx, cur], best_prev[t], cur)
            path[t - 1] = cur
        glyphs = path.reshape(t_len, rows, cols)

        # Pass 2: solve exact least-squares fg/bg only for each frame's chosen glyph.
        out = []
        for start in range(0, t_len, _VITERBI_CHUNK):
            end = min(start + _VITERBI_CHUNK, t_len)
            batch = np.stack(frame_list[start:end], axis=0)
            g_batch = glyphs[start:end].to(self.device)
            fg, bg = _solve_selected(batch, masks, g_batch, self.device, oklab=self.oklab)
            fg_np = to_uint8(fg.cpu().numpy())
            bg_np = to_uint8(bg.cpu().numpy())
            g_np = glyphs[start:end].numpy()
            for i in range(end - start):
                out.append(Cells(g_np[i], fg_np[i], bg_np[i]))
        return out
