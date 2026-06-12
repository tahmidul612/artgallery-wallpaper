"""Museum-placard typography: layout, fitting, and foil text effects.

Text is rendered as 4x-supersampled alpha masks (Pillow + libraqm OpenType
features), filled with deterministic metallic gradients or textured paint,
then downsampled LANCZOS into a full-size BGRA layer for the compositor.

Fonts (bundled, OFL): Marcellus for the artist name (engraved Roman
capitals), EB Garamond regular/italic for everything else, with true small
caps via the ``smcp`` feature when libraqm is available.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from artgallery_wallpaper.compose import Layout
from artgallery_wallpaper.config import REFERENCE_PPI, assets_dir
from artgallery_wallpaper.palette import WallColor, hex_to_rgb

SUPERSAMPLE = 4

#: Canonical layout unit at the 109 ppi reference (px); scaled by ppi so
#: text keeps the same physical size across screens.
BASE_UNIT_PX = 18.0

SCALE_RATIO = 1.28
LINE_HEIGHT = 1.65
MAX_DESC_HEIGHT_RATIO = 0.35
MIN_CH, MAX_CH = 30, 70

GRADIENTS = {
    "gold": ("#9c7c35", "#f6e7ae", "#d2a958", "#9c7c35"),
    "silver": ("#7d848a", "#eef2f5", "#c2c8ce", "#7d848a"),
}
#: Gentler sweep for small/tall blocks: they must not fall to the dark stops.
BODY_GRADIENTS = {
    "gold": ("#d2ab5e", "#efdba2", "#d2ab5e"),
    "silver": ("#b2b8be", "#e6eaee", "#b2b8be"),
}
SOLIDS = {"white": "#f4f1ea", "black": "#1a1a1a"}

#: Representative mid-tone per text color, used for the contrast check.
MID_TONES = {
    "gold": "#d2ab5e",
    "silver": "#c2c8ce",
    "white": "#f4f1ea",
    "black": "#1a1a1a",
}
FALLBACK_ORDER = ["gold", "silver", "white", "black"]
BODY_CONTRAST_MIN = 4.5


@dataclass
class PlacardText:
    """The museum-caption fields rendered next to the artwork."""

    artist: str
    title: str
    year: str = ""
    artist_dates: str = ""  # e.g. "French, 1840-1926"
    period: str = ""  # e.g. "Impressionism"
    description: str = ""


def placeholder_placard(artwork_path: "str | Path") -> PlacardText:
    """Offline stub used when metadata fetching is unavailable."""
    stem = Path(artwork_path).stem
    # strip trailing accession-number-ish tokens: digits/dots after the name
    title = re.sub(r"[_\s]*[\d.]+$", "", stem).replace("_", " ").strip().title()
    return PlacardText(
        artist="Unknown Artist",
        title=title or stem,
        description=(
            "No catalogue information is available for this work. Set "
            "OPENAI_API_KEY to fetch artist, dates and a curatorial "
            "description automatically."
        ),
    )


def fonts_dir() -> Path:
    return assets_dir() / "fonts"


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(fonts_dir() / name), size)


def _rel_luminance(rgb: tuple[int, int, int]) -> float:
    channels = []
    for value in rgb:
        c = value / 255.0
        channels.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = channels
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(rgb_a: tuple[int, int, int], rgb_b: tuple[int, int, int]) -> float:
    la, lb = _rel_luminance(rgb_a), _rel_luminance(rgb_b)
    lighter, darker = max(la, lb), min(la, lb)
    return (lighter + 0.05) / (darker + 0.05)


def choose_text_color(wall: WallColor) -> str:
    """The wall's curated text color, unless it fails the contrast check."""
    wall_rgb = hex_to_rgb(wall.hex)
    candidates = [wall.text_color] + [c for c in FALLBACK_ORDER if c != wall.text_color]
    for candidate in candidates:
        mid = hex_to_rgb(MID_TONES[candidate])
        if contrast_ratio(mid, wall_rgb) >= BODY_CONTRAST_MIN:
            return candidate
    return "white"


def _smcp_available() -> bool:
    return features.check("raqm")


def _draw_tracked(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    tracking: float,
    text_features: Optional[list[str]] = None,
) -> float:
    """Draw text with letter-spacing as a fraction of the em; returns width."""
    x, y = xy
    extra = font.size * tracking
    for char in text:
        draw.text((x, y), char, fill=255, font=font, features=text_features)
        x += font.getlength(char, features=text_features) + extra
    return x - xy[0] - extra


def _tracked_length(
    text: str,
    font: ImageFont.FreeTypeFont,
    tracking: float,
    text_features: Optional[list[str]] = None,
) -> float:
    if not text:
        return 0.0
    extra = font.size * tracking
    return sum(font.getlength(c, features=text_features) for c in text) + extra * (
        len(text) - 1
    )


def wrap_text(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    """Greedy word wrap by measured advance width."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and font.getlength(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _truncate_at_sentence(text: str, max_sentences: int) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(sentences[:max_sentences])


def fit_description(
    text: str,
    column_width: float,
    max_height: float,
    unit: float,
    font_path: Path,
) -> tuple[int, list[str], float]:
    """Binary-search the body size in [0.75u, 1.25u] (largest that fits).

    Enforces the 30-70 ch readability band by narrowing the wrap width to
    70 ch when the column is wide, and requires >=10% bottom slack.

    Returns (font_size_px, wrapped_lines, wrap_width_px).
    """
    if not text:
        return max(1, round(0.75 * unit)), [], column_width

    def attempt(size: int) -> Optional[tuple[list[str], float]]:
        font = ImageFont.truetype(str(font_path), size)
        avg_char = font.getlength("abcdefghijklmnopqrstuvwxyz ") / 27.0
        wrap_width = min(column_width, MAX_CH * avg_char)
        if wrap_width < MIN_CH * avg_char:
            return None  # column too narrow for this size
        lines = wrap_text(text, font, wrap_width)
        height = len(lines) * size * LINE_HEIGHT
        if height > max_height * 0.9:
            return None
        return lines, wrap_width

    lo = max(1, round(0.75 * unit))
    hi = max(lo, round(1.25 * unit))
    best: Optional[tuple[int, list[str], float]] = None
    while lo <= hi:
        mid = (lo + hi) // 2
        result = attempt(mid)
        if result is not None:
            best = (mid, *result)
            lo = mid + 1
        else:
            hi = mid - 1

    if best is not None:
        return best

    # Even the minimum size overflows: truncate at sentence boundaries.
    size = max(1, round(0.75 * unit))
    sentences = len(re.split(r"(?<=[.!?])\s+", text.strip()))
    for keep in range(sentences - 1, 0, -1):
        truncated = _truncate_at_sentence(text, keep)
        font = ImageFont.truetype(str(font_path), size)
        avg_char = font.getlength("abcdefghijklmnopqrstuvwxyz ") / 27.0
        wrap_width = min(column_width, MAX_CH * avg_char)
        lines = wrap_text(truncated, font, wrap_width)
        if len(lines) * size * LINE_HEIGHT <= max_height * 0.9:
            return size, lines, wrap_width
    return size, [text.split()[0]], column_width


def _vertical_gradient(height: int, width: int, stops: tuple[str, ...]) -> np.ndarray:
    """4-stop vertical gradient as float RGB (h, w, 3)."""
    colors = np.array([hex_to_rgb(s) for s in stops], np.float64)
    positions = np.linspace(0.0, 1.0, len(colors))
    ys = np.linspace(0.0, 1.0, max(height, 2))
    channels = [np.interp(ys, positions, colors[:, c]) for c in range(3)]
    grad = np.stack(channels, axis=-1)  # (h, 3)
    return np.repeat(grad[:, None, :], width, axis=1)


def _value_noise(shape: tuple[int, int], seed: int, cell: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.standard_normal((shape[0] // cell + 2, shape[1] // cell + 2))
    img = Image.fromarray(((grid + 4) * 32).clip(0, 255).astype(np.uint8))
    img = img.resize((shape[1], shape[0]), Image.Resampling.BILINEAR)
    return (np.asarray(img, np.float64) / 32.0) - 4.0


def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    ys = slice(max(0, dy), min(h, h + dy))
    xs = slice(max(0, dx), min(w, w + dx))
    ys_src = slice(max(0, -dy), min(h, h - dy))
    xs_src = slice(max(0, -dx), min(w, w - dx))
    out[ys, xs] = mask[ys_src, xs_src]
    return out


def _fill_blocks(
    mask: np.ndarray,
    block_rows: list[tuple[int, int, bool]],
    text_color: str,
    seed: int,
    ss: int,
) -> np.ndarray:
    """Fill a glyph alpha mask (float 0..1) with foil or textured paint.

    Returns float RGB (h, w, 3). Gradients run per text block so every
    display block gets the full foil sweep; body blocks use a gentler
    mid-tone sweep for legibility. ``ss`` is the supersample factor: the
    emboss and grain are sized in final-resolution pixels so they survive
    the LANCZOS downsample instead of averaging away.
    """
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), np.float64)

    if text_color in GRADIENTS:
        for y0, y1, is_body in block_rows:
            stops = (BODY_GRADIENTS if is_body else GRADIENTS)[text_color]
            rgb[y0:y1] = _vertical_gradient(y1 - y0, w, stops)
        grain = _value_noise((h, w), seed, cell=3 * ss)
        rgb *= 1.0 + 0.05 * np.clip(grain, -1.5, 1.5)[..., None]
    else:
        rgb[:] = np.array(hex_to_rgb(SOLIDS[text_color]), np.float64)
        texture = _value_noise((h, w), seed, cell=3 * ss)
        rgb *= 1.0 + 0.12 * np.clip(texture, -1.0, 1.0)[..., None] * 0.25

    # 1px-at-final-scale emboss: light catches upper-left edges, shade on
    # lower-right.
    edge_light = np.clip(mask - _shift(mask, ss, ss), 0, 1)
    edge_dark = np.clip(mask - _shift(mask, -ss, -ss), 0, 1)
    rgb = rgb + (255.0 - rgb) * (0.22 * edge_light)[..., None]
    rgb = rgb * (1.0 - 0.25 * edge_dark)[..., None]
    return np.clip(rgb, 0, 255)


def render_text_layer(
    resolution: tuple[int, int],
    layout: Layout,
    ppi: float,
    text: PlacardText,
    wall: WallColor,
    seed: int,
) -> np.ndarray:
    """Render the placard column as a full-size BGRA layer.

    Deterministic for fixed inputs. The returned layer is composited over
    the wall before the spotlight pass so lighting affects the text.
    """
    width, height = resolution
    unit = BASE_UNIT_PX * (ppi / REFERENCE_PPI)
    ss = SUPERSAMPLE

    column_w = layout.text_width * ss
    canvas_h = height * ss
    mask_img = Image.new("L", (column_w, canvas_h), 0)
    draw = ImageDraw.Draw(mask_img)

    smcp = ["smcp"] if _smcp_available() else None
    artist_font = _font("Marcellus-Regular.ttf", round(unit * SCALE_RATIO**3 * ss))
    title_font = _font("EBGaramond-Italic.ttf", round(unit * SCALE_RATIO**2 * ss))
    year_font = _font("EBGaramond-Regular.ttf", round(unit * SCALE_RATIO**2 * ss))
    meta_font = _font("EBGaramond-Regular.ttf", round(unit * ss))

    body_size, body_lines, _ = fit_description(
        text.description,
        column_width=0.98 * layout.text_width,  # margin against 2x metric drift
        max_height=MAX_DESC_HEIGHT_RATIO * height,
        unit=unit,
        font_path=fonts_dir() / "EBGaramond-Regular.ttf",
    )
    body_font = _font("EBGaramond-Regular.ttf", body_size * ss)

    # Block stack with varied spacing rhythm (in supersampled px).
    y = 0.0
    block_rows: list[tuple[int, int, bool]] = []
    rule_row: Optional[tuple[int, int, int]] = None  # (y, x0, x1)

    def block_start() -> float:
        return y

    # Artist: engraved capitals, tracked.
    artist_text = text.artist.upper()
    y0 = block_start()
    _draw_tracked(draw, (0, y), artist_text, artist_font, tracking=0.10)
    y += artist_font.size * 1.25
    block_rows.append((int(y0), int(y), False))
    y += 1.0 * unit * ss

    # Title (italic) + year (regular), wrapped if needed.
    title = text.title
    y0 = block_start()
    title_lines = wrap_text(title, title_font, column_w * 0.96)
    for i, line in enumerate(title_lines):
        draw.text((0, y), line, fill=255, font=title_font)
        if i == len(title_lines) - 1 and text.year:
            x_end = title_font.getlength(line)
            draw.text((x_end, y), f", {text.year}", fill=255, font=year_font)
        y += title_font.size * 1.3
    block_rows.append((int(y0), int(y), False))
    y += 1.4 * unit * ss

    # Dates · period in tracked small caps. Small text gets the gentler
    # mid-tone sweep: the dark display stops are illegible at this size.
    meta_parts = " · ".join(p for p in (text.artist_dates, text.period) if p)
    if meta_parts:
        y0 = block_start()
        meta_text = meta_parts if smcp else meta_parts.upper()
        _draw_tracked(draw, (0, y), meta_text, meta_font, 0.08, smcp)
        y += meta_font.size * 1.3
        block_rows.append((int(y0), int(y), True))
        y += 0.9 * unit * ss

    # Hairline rule between metadata and description (40% opacity).
    if text.description:
        rule_w = int(column_w * 0.35)
        rule_row = (int(y), 0, rule_w)
        y += ss  # rule thickness: 1px at final scale
        y += 1.2 * unit * ss

        y0 = block_start()
        for line in body_lines:
            draw.text((0, y), line, fill=255, font=body_font)
            y += body_font.size * LINE_HEIGHT
        block_rows.append((int(y0), int(y), True))

    content_h = int(min(y, canvas_h))
    mask = np.asarray(mask_img, np.float64)[:content_h] / 255.0

    rgb = _fill_blocks(mask, block_rows, choose_text_color(wall), seed, ss)
    alpha = mask.copy()
    if rule_row is not None:
        ry, rx0, rx1 = rule_row
        if ry + ss <= content_h:
            alpha[ry : ry + ss, rx0:rx1] = 0.40
            rgb[ry : ry + ss, rx0:rx1] = hex_to_rgb(MID_TONES[choose_text_color(wall)])

    # Soft cast shadow (down-right, matching the emboss light direction):
    # lifts the letters off the wall texture and adds depth.
    shadow_src = Image.fromarray((alpha * 255.0).astype(np.uint8))
    shadow_src = shadow_src.filter(ImageFilter.GaussianBlur(1.2 * ss))
    shadow = _shift(np.asarray(shadow_src, np.float64) / 255.0, ss, ss)
    shadow_a = 0.45 * shadow * (1.0 - alpha)
    out_a = alpha + shadow_a
    shadow_rgb = np.array(hex_to_rgb("#14100e"), np.float64)
    premul = rgb * alpha[..., None] + shadow_rgb * shadow_a[..., None]
    rgb = premul / np.maximum(out_a, 1e-6)[..., None]
    alpha = out_a

    # Downsample to final resolution.
    final_w = layout.text_width
    final_h = max(1, content_h // ss)
    rgba = np.dstack([rgb[..., ::-1], alpha * 255.0]).astype(np.uint8)  # BGR + A
    img = Image.fromarray(rgba)  # 4-channel; labels irrelevant here
    img = img.resize((final_w, final_h), Image.Resampling.LANCZOS)
    small = np.asarray(img, np.uint8)

    # Place vertically centered on the frame's visual center, clamped.
    layer = np.zeros((height, width, 4), np.uint8)
    top = int(layout.text_center_y - final_h / 2)
    top = max(int(0.06 * height), min(top, height - final_h - int(0.06 * height)))
    top = max(0, top)
    y1 = min(height, top + final_h)
    layer[top:y1, layout.text_x : layout.text_x + final_w] = small[: y1 - top]
    return layer
