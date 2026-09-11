import numpy as np
import pytest
from PIL import Image

from okra import layout

from .mocks import blank_image, glyph_image


def test_text_mask_is_empty_on_a_flat_image():
    mask = layout.text_mask(np.full((20, 20), 200, np.uint8))
    assert mask.max() == 0


def test_text_mask_marks_stroke_edges():
    gray = np.asarray(glyph_image().convert("L"))
    assert layout.text_mask(gray).max() == 255


def test_is_frame_edge_accepts_full_width_hairline():
    assert layout.is_frame_edge(100, 2, (50, 100))


def test_is_frame_edge_accepts_full_height_hairline():
    assert layout.is_frame_edge(2, 50, (50, 100))


def test_is_frame_edge_rejects_a_glyph():
    assert not layout.is_frame_edge(12, 12, (50, 100))


def test_is_hollow_rectangle_accepts_a_mostly_empty_outline():
    assert layout.is_hollow_rectangle(90, 45, 200, (50, 100))


def test_is_hollow_rectangle_rejects_a_solid_block():
    assert not layout.is_hollow_rectangle(90, 45, 90 * 45, (50, 100))


def test_glyph_boxes_finds_one_box_per_glyph():
    gray = np.asarray(glyph_image(glyphs=3).convert("L"))
    boxes = layout.glyph_boxes(layout.text_mask(gray), gray.shape)
    assert len(boxes) == 3


def test_glyph_boxes_drops_speckle_smaller_than_the_minimum_area():
    mask = np.zeros((40, 40), np.uint8)
    mask[5, 5] = 255  # a single pixel: below MIN_GLYPH_AREA
    assert layout.glyph_boxes(mask, mask.shape) == []


def test_glyph_boxes_drops_a_frame_edge():
    mask = np.zeros((40, 40), np.uint8)
    mask[20, :] = 255
    assert layout.glyph_boxes(mask, mask.shape) == []


@pytest.mark.parametrize("profile, expected", [
    (np.array([0, 0, 0]), []),
    (np.array([1, 1, 0, 1]), [(0, 2), (3, 4)]),
    (np.array([1, 1, 1]), [(0, 3)]),
])
def test_spans_finds_contiguous_runs(profile, expected):
    assert layout.spans(profile, min_gap=1) == expected


def test_spans_merges_gaps_below_the_minimum():
    assert layout.spans(np.array([1, 0, 1]), min_gap=2) == [(0, 3)]


def test_ink_mask_fills_each_box():
    ink = layout.ink_mask([(1, 1, 3, 3)], (5, 5))
    assert ink.sum() == 4
    assert ink[0, 0] == 0


def test_line_rows_drops_rows_far_thinner_than_the_tallest():
    ink = np.zeros((100, 10), np.uint8)
    ink[0:40] = 1   # a real line
    ink[60:62] = 1  # noise, under MIN_ROW_HEIGHT_RATIO of 40
    assert layout.line_rows(ink) == [(0, 40)]


def test_line_rows_is_empty_without_ink():
    assert layout.line_rows(np.zeros((20, 20), np.uint8)) == []


def test_line_boxes_tightens_rows_to_the_inked_columns():
    ink = np.zeros((10, 10), np.uint8)
    ink[2:5, 3:7] = 1
    assert layout.line_boxes(ink, [(2, 5)]) == [(3, 2, 7, 5)]


def test_bounding_box_covers_every_line():
    assert layout.bounding_box([(5, 0, 10, 4), (2, 6, 8, 9)]) == (2, 0, 10, 9)


@pytest.mark.parametrize("box, vertical", [
    ((0, 0, 10, 100), True),
    ((0, 0, 100, 10), False),
    ((0, 0, 10, 14), False),  # just under VERTICAL_ASPECT
])
def test_is_vertical_uses_the_aspect_threshold(box, vertical):
    assert layout.is_vertical(box) is vertical


def test_segment_returns_nothing_for_a_blank_image():
    assert layout.segment(blank_image()) == (None, [])


def test_segment_keeps_a_single_line_whole():
    bbox, lines = layout.segment(glyph_image(rows=1, glyphs=4))
    assert lines == [bbox]


def test_segment_splits_stacked_lines():
    bbox, lines = layout.segment(glyph_image(rows=2, glyphs=4, gap=10))
    assert len(lines) == 2
    assert lines[0][3] <= lines[1][1]


def test_segment_keeps_vertical_text_as_one_column():
    bbox, lines = layout.segment(glyph_image(rows=4, glyphs=1, gap=4))
    assert lines == [bbox]


def test_crop_clamps_the_margin_to_the_image():
    cropped = layout.crop(blank_image(20, 20), (0, 0, 20, 20))
    assert cropped.size == (20, 20)


def test_crop_adds_a_margin_around_the_box():
    cropped = layout.crop(blank_image(100, 100), (40, 40, 60, 60))
    assert cropped.size == (26, 26)  # 20 + 2 * max(3, 20 * 0.15)


def test_chunks_leaves_a_square_line_alone():
    line = blank_image(40, 40)
    assert layout.chunks(line) == [line]


def test_chunks_splits_a_wide_line_into_the_expected_count():
    line = glyph_image(glyphs=12, size=10, gap=6)  # ~7.8x wider than tall
    assert len(layout.chunks(line)) == round(7.8 / layout.TARGET_ASPECT)


def test_chunks_cover_the_whole_line_width():
    line = glyph_image(glyphs=12, size=10, gap=6)
    assert sum(piece.size[0] for piece in layout.chunks(line)) == line.size[0]


def test_cut_points_prefer_a_gap_over_the_ideal_column():
    line = glyph_image(glyphs=12, size=10, gap=6)
    ink = (layout.text_mask(np.asarray(line.convert("L"))) > 0).sum(0)
    for cut in layout.cut_points(line, 2):
        assert ink[cut] == 0


def test_cut_points_falls_back_to_the_ideal_column_without_gaps():
    solid = Image.new("RGB", (100, 20), (0, 0, 0))
    assert layout.cut_points(solid, 2) == [50]
