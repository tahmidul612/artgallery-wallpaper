"""Deterministic corner-to-frame reconstruction (no AI).

A frame-corner scan contains one mitred corner plus the start of two rails.
The full frame is built as four mirrored corner copies with the rail gaps
filled by mirror-tiling a rail segment, blended with overlapping triangular
weights. Free, instant, offline — the default backend and the fallback when
generative backends exhaust their retries.
"""

from typing import Optional

import cv2
import numpy as np

from artgallery_wallpaper.framegen.base import FrameSpec

# Rail thickness is sampled in this fraction range of the rail's length,
# far enough from both the ornamental corner block and the raw cut end.
RAIL_SAMPLE_RANGE = (0.60, 0.90)

#: Fraction of the rail-segment width that overlaps under each corner tile.
SEGMENT_TUCK = 0.25


def _largest_component_alpha(rgba: np.ndarray) -> np.ndarray:
    """Zero out every opaque blob except the largest (kills scan specks)."""
    alpha = (rgba[:, :, 3] > 8).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(alpha)
    if n_labels <= 2:
        return rgba
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cleaned = rgba.copy()
    cleaned[labels != largest] = 0
    return cleaned


def _normalize_corner(rgba: np.ndarray) -> np.ndarray:
    """Crop to the alpha bbox and flip so the corner block is top-left.

    The corner block sits opposite the (nearly) empty quadrant of an
    L-shaped piece.
    """
    alpha = rgba[:, :, 3] > 8
    ys, xs = np.where(alpha)
    if len(ys) == 0:
        raise ValueError("corner image has no opaque pixels")
    crop = rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    a = crop[:, :, 3] > 8
    h, w = a.shape
    quadrants = {
        "tl": a[: h // 2, : w // 2].sum(),
        "tr": a[: h // 2, w // 2 :].sum(),
        "bl": a[h // 2 :, : w // 2].sum(),
        "br": a[h // 2 :, w // 2 :].sum(),
    }
    empty = min(quadrants, key=quadrants.get)
    if empty == "tl":
        crop = crop[::-1, ::-1]
    elif empty == "tr":
        crop = crop[::-1, :]
    elif empty == "bl":
        crop = crop[:, ::-1]
    return np.ascontiguousarray(crop)


def _rail_thicknesses(rgba: np.ndarray) -> tuple[int, int]:
    """(top-rail, left-rail) thickness of a TL-normalized corner piece."""
    a = rgba[:, :, 3] > 8
    h, w = a.shape
    lo, hi = RAIL_SAMPLE_RANGE

    col_extents = []
    for x in range(int(lo * w), int(hi * w)):
        rows = np.nonzero(a[:, x])[0]
        if len(rows):
            col_extents.append(rows.max() + 1)
    row_extents = []
    for y in range(int(lo * h), int(hi * h)):
        cols = np.nonzero(a[y, :])[0]
        if len(cols):
            row_extents.append(cols.max() + 1)

    if not col_extents or not row_extents:
        raise ValueError("could not find rails in corner image")
    return int(np.median(col_extents)), int(np.median(row_extents))


def _feather_cut_edges(tile: np.ndarray, feather: int) -> np.ndarray:
    """Linear alpha ramp on the right and bottom (cut) edges of a TL tile."""
    if feather <= 1:
        return tile
    tile = tile.astype(np.float64)
    h, w = tile.shape[:2]
    ramp = np.linspace(1.0, 0.0, feather, endpoint=False)
    fx = min(feather, w)
    fy = min(feather, h)
    tile[:, w - fx :, 3] *= ramp[:fx][None, :]
    tile[h - fy :, :, 3] *= ramp[:fy][:, None]
    return tile.astype(np.uint8)


def _tile_strip(segment: np.ndarray, length: int) -> np.ndarray:
    """Tile ``segment`` horizontally to ``length`` px with mirrored copies
    and overlapping triangular-weight blending (hides repeat seams)."""
    seg_h, seg_w = segment.shape[:2]
    out_rgb = np.zeros((seg_h, length, 3), np.float64)
    out_alpha = np.zeros((seg_h, length), np.float64)
    weight_sum = np.zeros((seg_h, length), np.float64)

    window = np.bartlett(seg_w + 2)[1:-1]  # triangular, no zero endpoints
    step = max(1, (seg_w * 2) // 3)

    seg = segment.astype(np.float64)
    x, k = 0, 0
    while x < length:
        piece = seg if k % 2 == 0 else seg[:, ::-1]
        end = min(x + seg_w, length)
        width = end - x
        w_win = window[:width][None, :]
        alpha = piece[:, :width, 3] / 255.0
        out_rgb[:, x:end] += piece[:, :width, :3] * (alpha * w_win)[..., None]
        out_alpha[:, x:end] += alpha * w_win
        weight_sum[:, x:end] += w_win
        x += step
        k += 1

    strip = np.zeros((seg_h, length, 4), np.uint8)
    opaque = out_alpha > 1e-6
    strip[..., :3][opaque] = np.clip(
        out_rgb[opaque] / out_alpha[opaque][:, None], 0, 255
    ).astype(np.uint8)
    covered = weight_sum > 1e-6
    strip[..., 3][covered] = np.clip(
        out_alpha[covered] / weight_sum[covered] * 255.0, 0, 255
    ).astype(np.uint8)
    return strip


def _composite_over(canvas: np.ndarray, layer: np.ndarray, x: int, y: int) -> None:
    """Alpha-composite ``layer`` over ``canvas`` in place at (x, y)."""
    h, w = layer.shape[:2]
    region = canvas[y : y + h, x : x + w].astype(np.float64)
    src = layer.astype(np.float64)
    src_a = src[..., 3:4] / 255.0
    dst_a = region[..., 3:4] / 255.0
    out_a = src_a + dst_a * (1 - src_a)
    safe = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = (src[..., :3] * src_a + region[..., :3] * dst_a * (1 - src_a)) / safe
    region[..., :3] = out_rgb
    region[..., 3:4] = out_a * 255.0
    canvas[y : y + h, x : x + w] = np.clip(region, 0, 255).astype(np.uint8)


def build_frame(corner_rgba: np.ndarray, spec: FrameSpec) -> np.ndarray:
    """Build a full frame from one corner scan; opening is exactly the spec.

    Args:
        corner_rgba: Background-removed corner scan (HxWx4, any channel
            order; channels are passed through untouched).
        spec: Target geometry; ``spec.border_px`` sets the rail thickness.

    Returns:
        HxWx4 frame on a transparent background.
    """
    piece = _normalize_corner(_largest_component_alpha(corner_rgba))
    th_top, th_left = _rail_thicknesses(piece)

    target_t = spec.border_px
    scale = target_t / ((th_top + th_left) / 2.0)
    new_size = (
        max(1, round(piece.shape[1] * scale)),
        max(1, round(piece.shape[0] * scale)),
    )
    piece = cv2.resize(piece, new_size, interpolation=cv2.INTER_LANCZOS4)
    t_top = max(1, round(th_top * scale))
    t_left = max(1, round(th_left * scale))

    width = spec.inner_width + 2 * t_left
    height = spec.inner_height + 2 * t_top
    canvas = np.zeros((height, width, 4), np.uint8)

    ph, pw = piece.shape[:2]
    cw = min(pw, width // 2)
    ch = min(ph, height // 2)
    tile = piece[:ch, :cw]

    # Rail segments from the pure-rail zone, away from corner and cut end.
    lo, hi = RAIL_SAMPLE_RANGE
    seg_rows = min(ph, int(t_top * 1.8))
    top_segment = piece[:seg_rows, int(lo * pw) : int(hi * pw)]
    seg_cols = min(pw, int(t_left * 1.8))
    left_segment = piece[int(lo * ph) : int(hi * ph), :seg_cols]

    # Horizontal rail fill (top + mirrored bottom), tucked under the corners.
    gap_w = width - 2 * cw
    if gap_w > 0 and top_segment.shape[1] > 0:
        tuck = int(top_segment.shape[1] * SEGMENT_TUCK)
        strip = _tile_strip(top_segment, gap_w + 2 * tuck)
        x0 = cw - tuck
        _composite_over(canvas, strip, x0, 0)
        _composite_over(canvas, strip[::-1, :], x0, height - strip.shape[0])

    # Vertical rail fill (left + mirrored right), built sideways then rotated.
    gap_h = height - 2 * ch
    if gap_h > 0 and left_segment.shape[0] > 0:
        tuck = int(left_segment.shape[0] * SEGMENT_TUCK)
        sideways = np.ascontiguousarray(np.rot90(left_segment, k=-1))
        strip = _tile_strip(sideways, gap_h + 2 * tuck)
        strip = np.ascontiguousarray(np.rot90(strip, k=1))
        y0 = ch - tuck
        _composite_over(canvas, strip, 0, y0)
        _composite_over(canvas, strip[:, ::-1], width - strip.shape[1], y0)

    # Corner tiles on top, cut edges feathered so they melt into the rails.
    feather = max(2, target_t // 6)
    tile = _feather_cut_edges(tile, feather)
    _composite_over(canvas, tile, 0, 0)
    _composite_over(canvas, tile[:, ::-1], width - cw, 0)
    _composite_over(canvas, tile[::-1, :], 0, height - ch)
    _composite_over(canvas, tile[::-1, ::-1], width - cw, height - ch)

    # The opening must be exactly the spec: clear any ornament protrusion
    # bleed beyond a small allowance so measurement sees a clean hole.
    canvas[t_top : height - t_top, t_left : width - t_left] = 0

    return canvas


class MirrorFrameGenerator:
    """Deterministic, offline frame backend."""

    name = "mirror"

    def generate(
        self,
        corner_rgba: np.ndarray,
        spec: FrameSpec,
        *,
        attempt: int = 1,
        feedback: Optional[str] = None,
    ) -> np.ndarray:
        return build_frame(corner_rgba, spec)
