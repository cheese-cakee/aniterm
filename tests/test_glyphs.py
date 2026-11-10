import numpy as np

from aniterm.glyphs import CHARS, INDEX, MASKS, sextant_char


def test_glyph_table_has_no_duplicate_chars_or_masks():
    assert len(set(CHARS)) == len(CHARS) == 76
    assert len({m.tobytes() for m in MASKS}) == len(MASKS)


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
