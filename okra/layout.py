"""Find where the text actually is inside a (loose) user selection.

manga-ocr squashes its input to 224x224, so empty margins and stacked lines
cost a lot of resolution. We locate glyph-like strokes, crop tightly, and
split horizontal text into lines that are recognized separately.
"""

import cv2
import numpy as np
from PIL import Image


def text_mask(gray: np.ndarray) -> np.ndarray:
    """Binary mask of stroke pixels. Uses local gradient, so it is indifferent
    to light-on-dark vs dark-on-light and survives outlines and soft shadows."""
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, m = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return m


def glyph_boxes(mask: np.ndarray, gray_shape) -> list[tuple[int, int, int, int]]:
    """Connected stroke clusters that look like characters (not frames/noise)."""
    h, w = gray_shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for x, y, bw, bh, area in stats[1:n]:
        if area < 4:
            continue  # speckle
        if (bw > 0.9 * w and bh < 0.1 * h) or (bh > 0.9 * h and bw < 0.1 * w):
            continue  # dialogue frame edge / separator line
        if bw > 0.6 * w and bh > 0.6 * h and area < 0.1 * bw * bh:
            continue  # hollow rectangle: box outline
        boxes.append((x, y, x + bw, y + bh))
    return boxes


def _runs(profile: np.ndarray, min_gap: int) -> list[tuple[int, int]]:
    """Contiguous non-zero spans of a projection, merging gaps < min_gap."""
    on = np.flatnonzero(profile > 0)
    if on.size == 0:
        return []
    spans, start, prev = [], on[0], on[0]
    for i in on[1:]:
        if i - prev > min_gap:
            spans.append((start, prev + 1))
            start = i
        prev = i
    spans.append((start, prev + 1))
    return spans


def segment(img: Image.Image) -> tuple[tuple[int, int, int, int] | None, list[tuple[int, int, int, int]]]:
    """Returns (tight text bbox or None, per-line boxes; one box if not split)."""
    gray = np.asarray(img.convert("L"))
    h, w = gray.shape
    boxes = glyph_boxes(text_mask(gray), gray.shape)
    if not boxes:
        return None, []

    ink = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in boxes:
        ink[y0:y1, x0:x1] = 1
    rows = _runs(ink.sum(1), min_gap=max(2, h // 60))
    # drop rows that are too thin relative to the tallest: stray noise
    tallest = max(b - a for a, b in rows)
    rows = [(a, b) for a, b in rows if b - a >= 0.35 * tallest]
    if not rows:
        return None, []

    lines = []
    for a, b in rows:
        cols = np.flatnonzero(ink[a:b].sum(0))
        lines.append((int(cols[0]), int(a), int(cols[-1]) + 1, int(b)))
    bbox = (min(l[0] for l in lines), lines[0][1], max(l[2] for l in lines), lines[-1][3])

    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    vertical = bh > 1.5 * bw
    if vertical or len(lines) == 1:
        return bbox, [bbox]
    return bbox, lines


def crop(img: Image.Image, box, margin_frac: float = 0.15) -> Image.Image:
    x0, y0, x1, y1 = box
    m = max(3, int(min(x1 - x0, y1 - y0) * margin_frac))
    return img.crop((max(0, x0 - m), max(0, y0 - m), min(img.width, x1 + m), min(img.height, y1 + m)))


# manga-ocr squashes every crop to 224x224, so a long line leaves only a few
# pixels per character and rare kanji collapse into commoner lookalikes
# (砥鹿 -> 西鹿). Splitting a wide line into chunks restores that resolution.
TARGET_ASPECT = 4.0


def chunks(line: Image.Image, target_aspect: float = TARGET_ASPECT) -> list[Image.Image]:
    """Split a wide line image at inter-character gaps nearest the ideal cuts."""
    w, h = line.size
    n = max(1, round((w / h) / target_aspect))
    if n == 1:
        return [line]
    ink = (text_mask(np.asarray(line.convert("L"))) > 0).sum(0)
    gaps = np.flatnonzero(ink == 0)
    edges = [0]
    for k in range(1, n):
        target = k * w / n
        near = gaps[np.abs(gaps - target) < w * 0.12 / n * 2]
        edges.append(int(min(near, key=lambda x: abs(x - target))) if near.size else int(target))
    edges.append(w)
    return [line.crop((a, 0, b, h)) for a, b in zip(edges, edges[1:]) if b > a]
