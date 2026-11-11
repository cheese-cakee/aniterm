import numpy as np
import pytest

from aniterm import glyphs
from aniterm.glyphs import CHARS, INDEX, MASKS, sextant_char


def test_glyph_table_has_no_duplicate_chars_or_masks():
    # 76 blocks, quadrants and sextants, then 230 octants and 52 wedges from mosaic_masks.npz.
    assert len(set(CHARS)) == len(CHARS) == 358
    assert len({m.tobytes() for m in MASKS}) == len(MASKS)


def test_octants_are_unions_of_the_2x4_sub_cells():
    for char, mask in zip(CHARS, MASKS):
        if 0x1CD00 <= ord(char) <= 0x1CDE5:
            sub_cells = mask.reshape(4, 3, 2, 3)
            assert (sub_cells == sub_cells[:, :1, :, :1]).all()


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


def octant_bits(mask):
    """Pattern number of an octant mask: bit k set when sub-cell k (row k // 2, column k % 2) is filled."""
    return sum(1 << k for k in range(8) if mask[(k // 2) * 3, (k % 2) * 3])


def test_octant_codepoints_follow_unicode_order_skipping_older_characters():
    octants = [octant_bits(m) for c, m in zip(CHARS, MASKS) if 0x1CD00 <= ord(c) <= 0x1CDE5]
    assert octants == sorted(octants) and len(set(octants)) == 230
    # The 26 patterns Unicode encodes elsewhere: space, full, halves, quadrants, quarters and the like.
    assert set(range(256)) - set(octants) == {0, 1, 2, 3, 5, 10, 15, 20, 40, 63, 64, 80, 85, 90, 95, 128, 160,
                                              165, 170, 175, 192, 240, 245, 250, 252, 255}


def test_first_wedge_is_the_lower_left_triangle_from_its_geometry():
    # U+1FB3C: from (x 0, y 8) down to (x 3, y 12); a pixel is filled when its centre lies left of that edge.
    expected = np.zeros((12, 6), bool)
    for y in range(12):
        for x in range(6):
            expected[y, x] = y + 0.5 > 8 and x + 0.5 < (y + 0.5 - 8) * 3 / 4
    assert np.array_equal(MASKS[INDEX["\U0001FB3C"]], expected)


def test_missing_mosaic_table_is_an_error_not_a_smaller_glyph_set(tmp_path, monkeypatch):
    monkeypatch.setattr(glyphs, "MOSAIC_MASKS_FILE", tmp_path / "absent.npz")
    with pytest.raises(FileNotFoundError):
        glyphs.mosaic_glyphs()
