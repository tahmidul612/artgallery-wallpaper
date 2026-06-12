"""Composite an artwork into a frame with realistic depth.

The artwork is drawn slightly oversize *behind* the frame layer so ragged
generated inner edges overlap artwork rather than wall, then a rabbet shadow
and a faint top highlight sell the inset depth. Artwork pixels are decoded
once, resized once (LANCZOS, downscale only) and never recompressed.
"""

from typing import Optional

import cv2
import numpy as np

from artgallery_wallpaper.measure import FrameMeasurement, measure_frame

#: Artwork is scaled to cover the opening expanded by this much per side.
OVERSIZE = 0.02

#: Rabbet shadow: base width relative to the opening's short side, plus
#: per-edge (strength, width factor) pairs. The gallery light sits above
#: the frame (see ``wall.apply_spotlight``), so the top rail casts the
#: deepest and broadest shadow, the sides a moderate one, the bottom
#: barely any.
RABBET_WIDTH_RATIO = 0.030
RABBET_MIN_PX = 12
RABBET_TOP = (0.68, 2.4)
RABBET_SIDE = (0.52, 1.2)
RABBET_BOTTOM = (0.34, 0.8)

#: Faint highlight on the artwork's top edge (catching the picture light).
HIGHLIGHT_ROWS_RATIO = 0.004
HIGHLIGHT_STRENGTH = 0.10


class UpscaleError(ValueError):
    """Raised when placement would require upscaling the artwork."""


def inlay_artwork(
    frame_rgba: np.ndarray,
    artwork: np.ndarray,
    measurement: Optional[FrameMeasurement] = None,
    *,
    oversize: float = OVERSIZE,
    rabbet_shadow: bool = True,
    canvas_texture: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Place ``artwork`` behind ``frame_rgba`` and add inset depth cues.

    Both arrays must share a channel order (RGB(A) or BGR(A)); all
    operations are channel-order agnostic.

    Args:
        frame_rgba: HxWx4 frame with a transparent opening.
        artwork: HxWx3 artwork at native resolution.
        measurement: Pre-computed frame measurement; measured here if absent.
        oversize: Extra cover scale per side hidden behind the rails.
        rabbet_shadow: Darken the artwork along the frame's inner edge.
        canvas_texture: Multiply a ±2% seeded noise texture into the artwork
            (off by default: purist mode never alters artwork pixels).
        seed: RNG seed for the optional canvas texture.

    Returns:
        HxWx4 framed-artwork composite (same size as the frame image).

    Raises:
        UpscaleError: if the opening is larger than the artwork.
    """
    if measurement is None:
        measurement = measure_frame(frame_rgba)
    if measurement.inner is None:
        raise ValueError(f"frame has no measurable opening: {measurement.reason}")
    inner = measurement.inner

    art_h, art_w = artwork.shape[:2]
    target_w = inner.width * (1 + 2 * oversize)
    target_h = inner.height * (1 + 2 * oversize)
    scale = max(target_w / art_w, target_h / art_h)
    if scale > 1.0:
        raise UpscaleError(
            f"opening {inner.width}x{inner.height} needs artwork scale "
            f"{scale:.3f} > 1; downscale the frame, never upscale artwork"
        )

    new_w = max(1, round(art_w * scale))
    new_h = max(1, round(art_h * scale))
    art = cv2.resize(artwork, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    art = art.astype(np.float64)

    if canvas_texture:
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((new_h // 4 + 1, new_w // 4 + 1))
        noise = cv2.resize(noise, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        art *= 1.0 + 0.02 * np.clip(noise, -1.5, 1.5)[..., None]

    if rabbet_shadow:
        art = _apply_rabbet_shadow(art, inner, new_w, new_h)
        art = _apply_top_highlight(art, inner)

    # Artwork layer centered on the opening, drawn behind the frame.
    canvas_h, canvas_w = frame_rgba.shape[:2]
    canvas = np.zeros((canvas_h, canvas_w, 4), np.float64)
    cx = inner.x + inner.width / 2.0
    cy = inner.y + inner.height / 2.0
    x0 = round(cx - new_w / 2.0)
    y0 = round(cy - new_h / 2.0)

    ax0, ay0 = max(0, -x0), max(0, -y0)
    bx0, by0 = max(0, x0), max(0, y0)
    bw = min(new_w - ax0, canvas_w - bx0)
    bh = min(new_h - ay0, canvas_h - by0)
    canvas[by0 : by0 + bh, bx0 : bx0 + bw, :3] = art[ay0 : ay0 + bh, ax0 : ax0 + bw]
    canvas[by0 : by0 + bh, bx0 : bx0 + bw, 3] = 255.0

    # Frame over artwork.
    frame = frame_rgba.astype(np.float64)
    frame_a = frame[..., 3:4] / 255.0
    base_a = canvas[..., 3:4] / 255.0
    out_a = frame_a + base_a * (1 - frame_a)
    safe = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = (
        frame[..., :3] * frame_a + canvas[..., :3] * base_a * (1 - frame_a)
    ) / safe

    result = np.empty((canvas_h, canvas_w, 4), np.uint8)
    result[..., :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    result[..., 3] = np.clip(out_a[..., 0] * 255.0, 0, 255).astype(np.uint8)
    return result


def _apply_rabbet_shadow(art: np.ndarray, inner, new_w: int, new_h: int) -> np.ndarray:
    """Directional cast shadow along the opening edge, in artwork-layer coords.

    Each rail occludes the overhead light independently, so the four edge
    shadows multiply; smoothstep falloff keeps the penumbra soft instead of
    reading as a hard rim.
    """
    base_px = max(
        RABBET_MIN_PX, round(min(inner.width, inner.height) * RABBET_WIDTH_RATIO)
    )

    # Distance (in artwork pixels) from the visible-opening border. The
    # artwork is oversized: the opening edge sits inset from the layer edge.
    inset_x = (new_w - inner.width) // 2
    inset_y = (new_h - inner.height) // 2
    xs = np.arange(new_w, dtype=np.float64)
    ys = np.arange(new_h, dtype=np.float64)

    def edge(dist: np.ndarray, strength: float, width_factor: float) -> np.ndarray:
        t = np.clip(dist / (base_px * width_factor), 0.0, 1.0)
        return strength * (1.0 - t * t * (3.0 - 2.0 * t))

    top = edge(ys - inset_y, *RABBET_TOP)[:, None]
    bottom = edge((new_h - 1 - inset_y) - ys, *RABBET_BOTTOM)[:, None]
    left = edge(xs - inset_x, *RABBET_SIDE)[None, :]
    right = edge((new_w - 1 - inset_x) - xs, *RABBET_SIDE)[None, :]

    shade = (1.0 - top) * (1.0 - bottom) * (1.0 - left) * (1.0 - right)
    return art * shade[..., None]


def _apply_top_highlight(art: np.ndarray, inner) -> np.ndarray:
    """Faint brightening of the artwork's first visible rows."""
    new_h, new_w = art.shape[:2]
    inset_y = (new_h - inner.height) // 2
    rows = max(2, round(inner.height * HIGHLIGHT_ROWS_RATIO))
    ys = np.arange(new_h, dtype=np.float64)
    ramp = np.clip(1.0 - (ys - inset_y) / rows, 0.0, 1.0)
    ramp[ys < inset_y] = 0.0  # hidden behind the rail anyway
    gain = 1.0 + HIGHLIGHT_STRENGTH * ramp
    return np.clip(art * gain[:, None, None], 0, 255)
