"""Wall rendering: velvet/satin texture, picture-light spotlight, vignette,
and the frame drop shadow.

All functions operate on float64 BGR arrays in [0, 255] (cv2-native channel
order; the pipeline works in BGR throughout) and are deterministic for a
given seed.
"""

import cv2
import numpy as np

# Texture: seeded value-noise octaves with anisotropic blur (satin sheen),
# applied as a small multiplicative lightness modulation (~±2-3 L*).
TEXTURE_OCTAVES = ((16, 0.55), (48, 0.30), (160, 0.15))  # (cell px, weight)
TEXTURE_STRENGTH = 0.035

SPOTLIGHT_STRENGTH = 0.13  # ~ +12 L* at the hotspot (screen blend)
WASH_STRENGTH = 0.055  # subtle lift over the text column
VIGNETTE_STRENGTH = 0.085  # ~ -6 L* in the far corners

SHADOW_OPACITY = 0.45
CONTACT_OPACITY = 0.30


def render_wall(
    width: int, height: int, bgr: tuple[int, int, int], seed: int
) -> np.ndarray:
    """Solid wall color with a procedural velvet/satin texture (float64 BGR)."""
    rng = np.random.default_rng(seed)

    noise = np.zeros((height, width), np.float64)
    for cell, weight in TEXTURE_OCTAVES:
        grid_h = max(2, height // cell + 2)
        grid_w = max(2, width // cell + 2)
        grid = rng.standard_normal((grid_h, grid_w))
        layer = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
        noise += weight * layer

    # Anisotropic blur: long horizontal softening reads as a satin sheen.
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=max(2.0, width / 600), sigmaY=1.0)
    noise = np.clip(noise, -2.5, 2.5) / 2.5

    wall = np.empty((height, width, 3), np.float64)
    wall[:] = np.array(bgr, np.float64)
    wall *= (1.0 + TEXTURE_STRENGTH * noise)[..., None]
    return np.clip(wall, 0, 255)


def add_frame_shadow(
    wall: np.ndarray,
    frame_alpha: np.ndarray,
    x: int,
    y: int,
    unit: float,
) -> np.ndarray:
    """Multiply a soft drop shadow + tighter contact shadow into the wall.

    Args:
        wall: float64 BGR wall image (modified copy returned).
        frame_alpha: HxW uint8 alpha of the framed artwork at placement size.
        x, y: top-left placement of the framed artwork on the wall.
        unit: layout unit in px (wallpaper_height / 90).
    """
    height, width = wall.shape[:2]
    mask = np.zeros((height, width), np.float64)
    fh, fw = frame_alpha.shape
    x1, y1 = min(x + fw, width), min(y + fh, height)
    mask[max(0, y) : y1, max(0, x) : x1] = (
        frame_alpha[max(0, -y) : y1 - y, max(0, -x) : x1 - x] / 255.0
    )

    soft = cv2.dilate(mask, np.ones((max(1, int(unit / 2)),) * 2))
    soft = cv2.GaussianBlur(soft, (0, 0), sigmaX=unit, sigmaY=unit)
    soft = np.roll(soft, int(0.6 * unit), axis=0)

    contact = cv2.GaussianBlur(mask, (0, 0), sigmaX=unit / 3, sigmaY=unit / 3)
    contact = np.roll(contact, int(0.25 * unit), axis=0)

    shade = (1.0 - SHADOW_OPACITY * soft) * (1.0 - CONTACT_OPACITY * contact)
    return wall * shade[..., None]


def _radial_falloff(
    width: int, height: int, cx: float, cy: float, rx: float, ry: float
) -> np.ndarray:
    xs = (np.arange(width) - cx) / rx
    ys = (np.arange(height) - cy) / ry
    d2 = xs[None, :] ** 2 + ys[:, None] ** 2
    return np.exp(-d2)


def apply_spotlight(
    img: np.ndarray,
    frame_center_x: float,
    frame_top_y: float,
    frame_width: float,
    text_center: tuple[float, float],
) -> np.ndarray:
    """Picture-light above the frame + a wide wash over the text column.

    Screen blend: lifts midtones without clipping highlights.
    """
    height, width = img.shape[:2]
    light = SPOTLIGHT_STRENGTH * _radial_falloff(
        width,
        height,
        cx=frame_center_x,
        cy=frame_top_y - 0.06 * height,
        rx=frame_width * 0.85,
        ry=height * 0.55,
    )
    light += WASH_STRENGTH * _radial_falloff(
        width, height, text_center[0], text_center[1], width * 0.30, height * 0.65
    )
    return img + (255.0 - img) * light[..., None]


def apply_vignette(img: np.ndarray) -> np.ndarray:
    """Corner darkening (multiply)."""
    height, width = img.shape[:2]
    xs = (np.arange(width) - width / 2) / (width / 2)
    ys = (np.arange(height) - height / 2) / (height / 2)
    r2 = (xs[None, :] ** 2 + ys[:, None] ** 2) / 2.0
    return img * (1.0 - VIGNETTE_STRENGTH * r2)[..., None]


def quantize_to_uint8(img: np.ndarray, seed: int = 0) -> np.ndarray:
    """Single 8-bit quantization with ordered (Bayer 8x8) dithering.

    The float pipeline keeps gradients smooth; a ±0.5 LSB ordered-dither
    offset at the final rounding kills banding deterministically.
    """
    bayer = np.array(
        [
            [0, 32, 8, 40, 2, 34, 10, 42],
            [48, 16, 56, 24, 50, 18, 58, 26],
            [12, 44, 4, 36, 14, 46, 6, 38],
            [60, 28, 52, 20, 62, 30, 54, 22],
            [3, 35, 11, 43, 1, 33, 9, 41],
            [51, 19, 59, 27, 49, 17, 57, 25],
            [15, 47, 7, 39, 13, 45, 5, 37],
            [63, 31, 55, 23, 61, 29, 53, 21],
        ],
        np.float64,
    )
    height, width = img.shape[:2]
    threshold = (bayer + 0.5) / 64.0 - 0.5  # [-0.5, 0.5)
    tiled = np.tile(threshold, (height // 8 + 1, width // 8 + 1))[:height, :width]
    return np.clip(img + tiled[..., None], 0, 255).astype(np.uint8)
