import ctypes
import locale
import unicodedata

import numpy as np
import pytest

from aniterm import glyphs
from aniterm.base_glyphs import BASE_CHARS, BASE_MASKS
from aniterm.glyphs import ALPHA_MASKS, CHARS, INDEX, MASKS, sextant_char

EXPECTED_GLYPH_COUNT = 739


def octant_bits(mask):
    """Pattern number of an octant mask: bit k set when sub-cell k (row k // 2, column k % 2) is filled."""
    return sum(1 << k for k in range(8) if mask[(k // 2) * 3, (k % 2) * 3])


def is_octant_mask(mask):
    sub_cells = mask.reshape(4, 3, 2, 3)
    return bool((sub_cells == sub_cells[:, :1, :, :1]).all())


def test_glyph_table_has_expected_size_base_preservation_and_unique_alpha_masks():
    assert len(set(CHARS)) == len(CHARS) == EXPECTED_GLYPH_COUNT
    assert len(CHARS) <= 1024
    assert CHARS[: len(BASE_CHARS)] == BASE_CHARS
    assert np.array_equal(MASKS[: len(BASE_CHARS)], BASE_MASKS)
    assert np.array_equal(ALPHA_MASKS[: len(BASE_CHARS)], BASE_MASKS.astype(np.float32))
    assert MASKS.dtype == bool and ALPHA_MASKS.dtype == np.float32
    assert float(ALPHA_MASKS.min()) == 0.0 and float(ALPHA_MASKS.max()) == 1.0
    quantized = {np.rint(m * 255.0).astype(np.uint8).tobytes() for m in ALPHA_MASKS}
    assert len(quantized) == len(ALPHA_MASKS)
    # v3 curved discs & Unicode-16 1/16th blocks are present.
    for cp in (0x1FBE8, 0x1FBEF, 0x1CE90):
        assert chr(cp) in INDEX


def test_octants_are_unions_of_the_2x4_sub_cells():
    for char, mask in zip(CHARS, MASKS):
        if 0x1CD00 <= ord(char) <= 0x1CDE5:
            assert is_octant_mask(mask)


def test_all_256_octants_and_their_complements_are_covered():
    octant_map = {octant_bits(m): c for c, m in zip(CHARS, MASKS) if is_octant_mask(m)}
    assert set(octant_map) == set(range(256))
    for bits in range(256):
        assert (255 - bits) in octant_map


def test_sextant_codepoints_match_unicode_names():
    assert sextant_char(1) == "\U0001FB00"  # BLOCK SEXTANT-1
    assert sextant_char(20) == "\U0001FB13"  # BLOCK SEXTANT-35
    assert sextant_char(22) == "\U0001FB14"  # BLOCK SEXTANT-235, first after the skipped left half
    assert sextant_char(62) == "\U0001FB3B"  # BLOCK SEXTANT-23456, the last one


def test_half_block_mask_is_top_half():
    mask = MASKS[INDEX["▀"]]
    assert mask[:6].all() and not mask[6:].any()


def test_sextant_left_column_equals_left_half_block():
    assert np.array_equal(MASKS[INDEX["▌"]][:, :3], np.ones((12, 3), bool))


def test_octant_codepoints_follow_unicode_order_skipping_older_characters():
    octants = [octant_bits(m) for c, m in zip(CHARS, MASKS) if 0x1CD00 <= ord(c) <= 0x1CDE5]
    assert octants == sorted(octants) and len(set(octants)) == 230
    # The 26 patterns Unicode encodes elsewhere: now all 26 are filled by BASE_CHARS + the 10 extra octants.
    missing_from_1cd00 = set(range(256)) - set(octants)
    assert missing_from_1cd00 == {
        0, 1, 2, 3, 5, 10, 15, 20, 40, 63, 64, 80, 85, 90, 95, 128, 160,
        165, 170, 175, 192, 240, 245, 250, 252, 255,
    }
    extra_ten = {0x2582, 0x2586, 0x1CEA0, 0x1CEA3, 0x1CEA8, 0x1CEAB, 0x1FB82, 0x1FB85, 0x1FBE6, 0x1FBE7}
    assert {octant_bits(MASKS[INDEX[chr(cp)]]) for cp in extra_ten} == {
        1, 2, 3, 20, 40, 63, 64, 128, 192, 252
    }


def test_first_wedge_is_the_lower_left_triangle_from_its_geometry():
    # U+1FB3C: from (x 0, y 8) down to (x 3, y 12); a pixel is filled when its centre lies left of that edge.
    expected = np.zeros((12, 6), bool)
    for y in range(12):
        for x in range(6):
            expected[y, x] = y + 0.5 > 8 and x + 0.5 < (y + 0.5 - 8) * 3 / 4
    assert np.array_equal(MASKS[INDEX["\U0001FB3C"]], expected)


def test_hourglass_shade_eighths_and_diagonal_glyphs_present_and_non_degenerate():
    for cp in (0x1FB9A, 0x1FB9B, 0x2581, 0x258A, 0x1FB71, 0x2591, 0x2593, 0x1FB95, 0x1FB96, 0x2571, 0x2572, 0x2573):
        idx = INDEX[chr(cp)]
        alpha = ALPHA_MASKS[idx]
        assert alpha.std() >= 0.02
    assert chr(0x2592) not in INDEX  # flat ~0.25 shade is degenerate at 12x6


def test_missing_mosaic_table_is_an_error_not_a_smaller_glyph_set(tmp_path, monkeypatch):
    monkeypatch.setattr(glyphs, "MOSAIC_MASKS_FILE", tmp_path / "absent.npz")
    with pytest.raises(FileNotFoundError):
        glyphs.mosaic_glyphs()


def test_no_double_width_or_combining_glyphs():
    """Every glyph in CHARS must advance the terminal cursor by 1 column (never East Asian Wide/Fullwidth)."""
    locale.setlocale(locale.LC_ALL, "")
    libc = ctypes.CDLL("libc.so.6")
    libc.wcwidth.argtypes = [ctypes.c_int]
    libc.wcwidth.restype = ctypes.c_int
    for i, ch in enumerate(CHARS):
        assert unicodedata.east_asian_width(ch) not in ("W", "F"), f"wide glyph [{i}] U+{ord(ch):04X}"
        assert unicodedata.category(ch) not in ("Mn", "Mc", "Me", "Cc", "Cf"), f"non-spacing glyph [{i}] U+{ord(ch):04X}"
        assert libc.wcwidth(ord(ch)) != 2, f"wcwidth=2 glyph [{i}] U+{ord(ch):04X}"
