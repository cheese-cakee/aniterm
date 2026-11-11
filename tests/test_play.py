import threading
import time

from aniterm.play import LatestFrameWriter, fit_grid


def test_fit_grid_fills_the_width_of_a_wide_terminal_at_16_9():
    assert fit_grid(160, 50, 16 / 9) == (45, 160, 2, 0)


def test_fit_grid_fills_the_height_of_a_narrow_terminal_and_centres_it():
    rows, cols, top, left = fit_grid(300, 40, 16 / 9)
    assert (rows, top) == (40, 0)
    assert cols == 142 and left == (300 - 142) // 2


def test_latest_frame_writer_writes_the_newest_frame_and_counts_the_skipped_ones():
    gate, written = threading.Event(), []

    class SlowWriter:
        def write(self, cells):
            gate.wait()
            written.append(cells)
            return 1

    output = LatestFrameWriter(SlowWriter())
    output.start()
    output.submit("first")
    deadline = time.monotonic() + 5
    while output.pending is not None:  # wait until the writer has taken "first" and is blocked on it
        assert time.monotonic() < deadline, "writer never took the first frame"

    for frame in ("second", "third", "fourth"):
        output.submit(frame)
    gate.set()
    output.close()
    assert written == ["first", "fourth"] and output.superseded == 2


def test_latest_frame_writer_keeps_a_write_error_and_stops():
    class BrokenWriter:
        def write(self, cells):
            raise BrokenPipeError("terminal went away")

    output = LatestFrameWriter(BrokenWriter())
    output.start()
    output.submit("frame")
    output.join(5)
    assert isinstance(output.error, BrokenPipeError) and output.closed and not output.is_alive()
