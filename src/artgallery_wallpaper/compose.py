"""Final wallpaper assembly: layout, wall, framed artwork, lighting, text.

Render order (float64 BGR compositing, one 8-bit quantization at the end):
wall base+texture -> frame shadow -> framed artwork -> optional text layer
-> spotlight -> vignette.
"""

import random
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from artgallery_wallpaper.palette import WallColor, hex_to_rgb
from artgallery_wallpaper.wall import (
    add_frame_shadow,
    apply_spotlight,
    apply_vignette,
    quantize_to_uint8,
    render_wall,
)

#: Framed artwork height as a fraction of wallpaper height.
ART_HEIGHT_RATIO = 0.58

#: Text column width as a fraction of wallpaper width.
TEXT_COLUMN_RATIO = 0.26


@dataclass
class Layout:
    """Where everything sits on the wallpaper (pixels)."""

    side: str  # 'left' or 'right' — which half holds the artwork
    frame_x: int
    frame_y: int
    frame_width: int
    frame_height: int
    text_x: int  # text column left edge
    text_width: int
    text_center_y: int  # vertical anchor: frame visual center

    @property
    def frame_center_x(self) -> float:
        return self.frame_x + self.frame_width / 2.0

    @property
    def text_center_x(self) -> float:
        return self.text_x + self.text_width / 2.0


def plan_layout(
    wallpaper_width: int,
    wallpaper_height: int,
    framed_width: int,
    framed_height: int,
    seed: int,
    side: str = "auto",
) -> tuple[Layout, float]:
    """Choose the artwork side and compute placement.

    Returns the layout and the scale applied to the framed artwork
    (never above 1.0 — the framed composite is only ever downscaled).
    """
    if side == "auto":
        side = random.Random(seed).choice(["left", "right"])
    if side not in ("left", "right"):
        raise ValueError(f"side must be auto/left/right, got {side!r}")

    target_h = ART_HEIGHT_RATIO * wallpaper_height
    scale = min(1.0, target_h / framed_height)
    fw = round(framed_width * scale)
    fh = round(framed_height * scale)

    half_center_x = wallpaper_width * (0.25 if side == "left" else 0.75)
    frame_x = round(half_center_x - fw / 2)
    frame_y = round((wallpaper_height - fh) / 2)

    text_center_x = wallpaper_width * (0.75 if side == "left" else 0.25)
    text_width = round(TEXT_COLUMN_RATIO * wallpaper_width)
    text_x = round(text_center_x - text_width / 2)

    layout = Layout(
        side=side,
        frame_x=frame_x,
        frame_y=frame_y,
        frame_width=fw,
        frame_height=fh,
        text_x=text_x,
        text_width=text_width,
        text_center_y=frame_y + fh // 2,
    )
    return layout, scale


def _composite_rgba_over(base: np.ndarray, layer: np.ndarray, x: int, y: int) -> None:
    """Alpha-composite a uint8 BGRA layer over a float64 BGR base, in place."""
    lh, lw = layer.shape[:2]
    height, width = base.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(x + lw, width), min(y + lh, height)
    if x1 <= x0 or y1 <= y0:
        return
    src = layer[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float64)
    alpha = src[..., 3:4] / 255.0
    region = base[y0:y1, x0:x1]
    base[y0:y1, x0:x1] = src[..., :3] * alpha + region * (1 - alpha)


def compose_wallpaper(
    framed_bgra: np.ndarray,
    wall_color: WallColor,
    resolution: tuple[int, int],
    seed: int,
    *,
    side: str = "auto",
    text_layer: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Layout]:
    """Assemble the final wallpaper (uint8 BGR) and return it with the layout.

    Args:
        framed_bgra: Framed-artwork composite from the inlay stage (BGRA).
        wall_color: Palette entry for the wall.
        resolution: (width, height) of the wallpaper.
        seed: Layout/texture seed.
        side: 'auto' (seeded), 'left' or 'right'.
        text_layer: Optional full-size BGRA typography layer, composited
            before the spotlight pass so lighting affects text too.
    """
    width, height = resolution
    unit = height / 90.0

    layout, scale = plan_layout(
        width, height, framed_bgra.shape[1], framed_bgra.shape[0], seed, side
    )
    if scale < 1.0:
        framed = cv2.resize(
            framed_bgra,
            (layout.frame_width, layout.frame_height),
            interpolation=cv2.INTER_LANCZOS4,
        )
    else:
        framed = framed_bgra

    rgb = hex_to_rgb(wall_color.hex)
    img = render_wall(width, height, (rgb[2], rgb[1], rgb[0]), seed)
    img = add_frame_shadow(img, framed[..., 3], layout.frame_x, layout.frame_y, unit)
    _composite_rgba_over(img, framed, layout.frame_x, layout.frame_y)

    if text_layer is not None:
        _composite_rgba_over(img, text_layer, 0, 0)

    img = apply_spotlight(
        img,
        layout.frame_center_x,
        layout.frame_y,
        layout.frame_width,
        (layout.text_center_x, layout.text_center_y),
    )
    img = apply_vignette(img)

    return quantize_to_uint8(img), layout
