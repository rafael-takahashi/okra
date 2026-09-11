"""Find where the text actually is inside a (loose) user selection.

manga-ocr squashes its input to 224x224, so empty margins and stacked lines
cost a lot of resolution. We locate glyph-like strokes, crop tightly, and
split horizontal text into lines that are recognized separately.
"""

import cv2
import numpy as np
from PIL import Image

Box = tuple[int, int, int, int]

MIN_GLYPH_AREA = 4
MIN_ROW_HEIGHT_RATIO = 0.35  # of the tallest row; below this it is stray noise
VERTICAL_ASPECT = 1.5  # taller than this much of its width -> vertical text


def text_mask(gray: np.ndarray) -> np.ndarray:
    """Binary mask of stroke pixels. Uses local gradient, so it is indifferent
    to light-on-dark vs dark-on-light and survives outlines and soft shadows."""
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, mask = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return mask


def is_frame_edge(width: int, height: int, shape) -> bool:
    """A full-width hairline or full-height hairline: a box border, not a glyph."""
    frame_height, frame_width = shape
    return ((width > 0.9 * frame_width and height < 0.1 * frame_height)
            or (height > 0.9 * frame_height and width < 0.1 * frame_width))


def is_hollow_rectangle(width: int, height: int, area: int, shape) -> bool:
    """A large outline enclosing mostly empty pixels: the dialogue box itself."""
    frame_height, frame_width = shape
    return (width > 0.6 * frame_width and height > 0.6 * frame_height
            and area < 0.1 * width * height)


def glyph_boxes(mask: np.ndarray, shape) -> list[Box]:
    """Connected stroke clusters that look like characters (not frames/noise)."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for left, top, width, height, area in stats[1:count]:
        if area < MIN_GLYPH_AREA:
            continue
        if is_frame_edge(width, height, shape) or is_hollow_rectangle(width, height, area, shape):
            continue
        boxes.append((left, top, left + width, top + height))
    return boxes


def spans(profile: np.ndarray, min_gap: int) -> list[tuple[int, int]]:
    """Contiguous non-zero spans of a projection, merging gaps < min_gap."""
    filled = np.flatnonzero(profile > 0)
    if filled.size == 0:
        return []
    found, start, previous = [], filled[0], filled[0]
    for index in filled[1:]:
        if index - previous > min_gap:
            found.append((int(start), int(previous) + 1))
            start = index
        previous = index
    found.append((int(start), int(previous) + 1))
    return found


def ink_mask(boxes: list[Box], shape) -> np.ndarray:
    """Glyph boxes painted solid, so projections see characters rather than strokes."""
    ink = np.zeros(shape, np.uint8)
    for left, top, right, bottom in boxes:
        ink[top:bottom, left:right] = 1
    return ink


def line_rows(ink: np.ndarray) -> list[tuple[int, int]]:
    height = ink.shape[0]
    rows = spans(ink.sum(1), min_gap=max(2, height // 60))
    if not rows:
        return []
    tallest = max(bottom - top for top, bottom in rows)
    return [(top, bottom) for top, bottom in rows
            if bottom - top >= MIN_ROW_HEIGHT_RATIO * tallest]


def line_boxes(ink: np.ndarray, rows: list[tuple[int, int]]) -> list[Box]:
    """Tighten each row horizontally to the columns that actually carry ink."""
    boxes = []
    for top, bottom in rows:
        columns = np.flatnonzero(ink[top:bottom].sum(0))
        boxes.append((int(columns[0]), int(top), int(columns[-1]) + 1, int(bottom)))
    return boxes


def bounding_box(boxes: list[Box]) -> Box:
    return (min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes))


def is_vertical(box: Box) -> bool:
    return (box[3] - box[1]) > VERTICAL_ASPECT * (box[2] - box[0])


def segment(image: Image.Image) -> tuple[Box | None, list[Box]]:
    """Returns (tight text bbox or None, per-line boxes; one box if not split)."""
    gray = np.asarray(image.convert("L"))
    boxes = glyph_boxes(text_mask(gray), gray.shape)
    if not boxes:
        return None, []
    ink = ink_mask(boxes, gray.shape)
    rows = line_rows(ink)
    if not rows:
        return None, []
    lines = line_boxes(ink, rows)
    bbox = bounding_box(lines)
    # vertical text reads as one column, so only stacked horizontal lines are split
    if is_vertical(bbox) or len(lines) == 1:
        return bbox, [bbox]
    return bbox, lines


def crop(image: Image.Image, box: Box, margin_frac: float = 0.15) -> Image.Image:
    left, top, right, bottom = box
    margin = max(3, int(min(right - left, bottom - top) * margin_frac))
    return image.crop((max(0, left - margin), max(0, top - margin),
                       min(image.width, right + margin), min(image.height, bottom + margin)))


# manga-ocr squashes every crop to 224x224, so a long line leaves only a few
# pixels per character and rare kanji collapse into commoner lookalikes
# (砥鹿 -> 西鹿). Splitting a wide line into chunks restores that resolution.
TARGET_ASPECT = 4.0
CUT_SEARCH_RATIO = 0.24  # how far from an ideal cut we will look for a gap


def cut_points(line: Image.Image, count: int) -> list[int]:
    """Columns to cut at: evenly spaced, nudged to the nearest inter-character gap."""
    width = line.size[0]
    ink = (text_mask(np.asarray(line.convert("L"))) > 0).sum(0)
    gaps = np.flatnonzero(ink == 0)
    cuts = []
    for index in range(1, count):
        ideal = index * width / count
        near = gaps[np.abs(gaps - ideal) < width * CUT_SEARCH_RATIO / count]
        cuts.append(int(min(near, key=lambda x: abs(x - ideal))) if near.size else int(ideal))
    return cuts


def chunks(line: Image.Image, target_aspect: float = TARGET_ASPECT) -> list[Image.Image]:
    """Split a wide line image at inter-character gaps nearest the ideal cuts."""
    width, height = line.size
    count = max(1, round((width / height) / target_aspect))
    if count == 1:
        return [line]
    edges = [0, *cut_points(line, count), width]
    return [line.crop((start, 0, end, height))
            for start, end in zip(edges, edges[1:]) if end > start]
