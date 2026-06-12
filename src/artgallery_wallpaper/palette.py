"""Wall color palette: loading, artwork color extraction, and selection.

Selection is fully deterministic: dominant colors come from Pillow's
median-cut quantizer (no RNG), scoring is pure arithmetic, and ties break by
palette order.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import typer
from PIL import Image
from rich.console import Console
from rich.table import Table

from artgallery_wallpaper.config import assets_dir

app = typer.Typer(help="Wall color palette tools.", no_args_is_help=True)

EXTRACT_MAX_SIZE = 256
N_DOMINANTS = 6

# Score weights per the design: harmony drives the pick, contrast keeps the
# wall darker than the art, temperature mildly prefers opposites.
W_HARMONY = 0.5
W_CONTRAST = 0.3
W_TEMPERATURE = 0.2

#: LCh hue (degrees) treated as peak warm; peak cool is 180 degrees away.
WARM_PEAK_HUE = 50.0

#: Below this chroma a color is treated as neutral (hue is meaningless).
NEUTRAL_CHROMA = 8.0


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB uint8/float [0..255] (..., 3) to CIELAB (D65)."""
    rgb = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    # sRGB D65 reference primaries
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = linear @ m.T
    white = np.array([0.95047, 1.0, 1.08883])
    xyz = xyz / white

    epsilon, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > epsilon, np.cbrt(xyz), (kappa * xyz + 16) / 116)

    lab = np.empty_like(xyz)
    lab[..., 0] = 116 * f[..., 1] - 16
    lab[..., 1] = 500 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200 * (f[..., 1] - f[..., 2])
    return lab


def lab_to_lch(lab: np.ndarray) -> np.ndarray:
    """CIELAB -> LCh; hue in degrees [0, 360)."""
    lab = np.asarray(lab, dtype=np.float64)
    lightness = lab[..., 0]
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    return np.stack([lightness, chroma, hue], axis=-1)


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


@dataclass(frozen=True)
class WallColor:
    name: str
    hex: str
    lab: tuple[float, float, float]
    finish: str
    text_color: str
    tags: tuple[str, ...]

    @property
    def rgb(self) -> tuple[int, int, int]:
        return hex_to_rgb(self.hex)

    @property
    def lch(self) -> tuple[float, float, float]:
        return tuple(lab_to_lch(np.array(self.lab)))


def palette_path() -> Path:
    return assets_dir() / "palette.json"


def load_palette(path: Optional[Path] = None) -> list[WallColor]:
    data = json.loads((path or palette_path()).read_text())
    return [
        WallColor(
            name=entry["name"],
            hex=entry["hex"],
            lab=tuple(entry["lab"]),
            finish=entry["finish"],
            text_color=entry["text_color"],
            tags=tuple(entry["tags"]),
        )
        for entry in data
    ]


def extract_dominant_colors(
    image: Image.Image, n_colors: int = N_DOMINANTS
) -> list[tuple[tuple[int, int, int], float]]:
    """Dominant colors with weights via deterministic median-cut quantization.

    Returns ``[(rgb, weight), ...]`` sorted by descending weight; weights sum
    to 1.
    """
    img = image.convert("RGB")
    img.thumbnail((EXTRACT_MAX_SIZE, EXTRACT_MAX_SIZE), Image.Resampling.LANCZOS)
    quantized = img.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)

    palette = quantized.getpalette()
    counts = quantized.getcolors(maxcolors=n_colors * 2) or []
    total = sum(count for count, _ in counts)

    result = []
    for count, index in sorted(counts, reverse=True):
        rgb = tuple(palette[index * 3 : index * 3 + 3])
        result.append((rgb, count / total))
    return result


def _hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _warmth(hue: float, chroma: float) -> float:
    """[-1, 1]: positive = warm, scaled down for near-neutral colors."""
    saturation_factor = min(chroma / 30.0, 1.0)
    return math.cos(math.radians(hue - WARM_PEAK_HUE)) * saturation_factor


def _artwork_stats(
    dominants: list[tuple[tuple[int, int, int], float]],
) -> tuple[float, float, float, float]:
    """Weighted (hue, chroma, mean L*, warmth) of the artwork's dominants.

    Hue is a chroma-and-coverage-weighted circular mean so near-grey
    dominants don't drag it around.
    """
    labs = srgb_to_lab(np.array([rgb for rgb, _ in dominants], dtype=np.float64))
    lchs = lab_to_lch(labs)
    weights = np.array([w for _, w in dominants])

    mean_lightness = float(np.sum(lchs[:, 0] * weights))

    hue_weights = weights * np.minimum(lchs[:, 1] / 20.0, 1.0)
    if hue_weights.sum() < 1e-9:
        hue_weights = weights
    radians = np.radians(lchs[:, 2])
    sin_sum = float(np.sum(np.sin(radians) * hue_weights))
    cos_sum = float(np.sum(np.cos(radians) * hue_weights))
    mean_hue = math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0

    mean_chroma = float(np.sum(lchs[:, 1] * weights))
    warmth = float(
        np.sum([_warmth(h, c) * w for (_, c, h), w in zip(lchs.tolist(), weights)])
    )
    return mean_hue, mean_chroma, mean_lightness, warmth


def score_wall_color(
    wall: WallColor,
    art_hue: float,
    art_lightness: float,
    art_warmth: float,
) -> float:
    """Deterministic suitability score in [0, 1]."""
    wall_l, wall_c, wall_h = wall.lch

    if wall_c < NEUTRAL_CHROMA:
        harmony = 0.5  # neutral walls neither clash nor harmonize
    else:
        delta = _hue_distance(wall_h, art_hue)
        analogous = math.exp(-((delta / 25.0) ** 2))
        complementary = math.exp(-(((delta - 180.0) / 30.0) ** 2))
        harmony = max(analogous, complementary)

    delta_l = art_lightness - wall_l
    contrast = min(max((delta_l - 10.0) / 25.0, 0.0), 1.0)

    wall_warmth = _warmth(wall_h, wall_c)
    temperature = (1.0 - art_warmth * wall_warmth) / 2.0

    return W_HARMONY * harmony + W_CONTRAST * contrast + W_TEMPERATURE * temperature


def pick_wall_color(
    image: Image.Image, palette: Optional[list[WallColor]] = None
) -> tuple[WallColor, dict[str, float]]:
    """Pick the best wall color for an artwork; ties break by palette order."""
    palette = palette or load_palette()
    dominants = extract_dominant_colors(image)
    art_hue, _, art_lightness, art_warmth = _artwork_stats(dominants)

    scores = {
        wall.name: score_wall_color(wall, art_hue, art_lightness, art_warmth)
        for wall in palette
    }
    best = palette[0]
    for wall in palette:
        if scores[wall.name] > scores[best.name]:
            best = wall
    return best, scores


def get_wall_color(name: str, palette: Optional[list[WallColor]] = None) -> WallColor:
    palette = palette or load_palette()
    for wall in palette:
        if wall.name == name:
            return wall
    known = ", ".join(w.name for w in palette)
    raise KeyError(f"Unknown wall color {name!r}. Known colors: {known}")


def _swatch_table(palette: list[WallColor], scores: Optional[dict] = None) -> Table:
    table = Table(title="Wall palette")
    table.add_column("")
    table.add_column("Name")
    table.add_column("Hex")
    table.add_column("Finish")
    table.add_column("Text")
    table.add_column("Tags")
    if scores:
        table.add_column("Score", justify="right")

    ordered = palette
    if scores:
        ordered = sorted(palette, key=lambda w: -scores[w.name])
    for wall in ordered:
        row = [
            f"[on {wall.hex}]      [/]",
            wall.name,
            wall.hex,
            wall.finish,
            wall.text_color,
            ", ".join(wall.tags),
        ]
        if scores:
            row.append(f"{scores[wall.name]:.3f}")
        table.add_row(*row)
    return table


@app.command("show")
def show_command() -> None:
    """Render the shipped wall palette as a swatch table."""
    Console().print(_swatch_table(load_palette()))


@app.command("pick")
def pick_command(
    art_path: Path = typer.Argument(..., exists=True, readable=True),
    show: bool = typer.Option(False, "--show", help="Show scores for all colors"),
) -> None:
    """Pick the wall color for an artwork."""
    console = Console()
    with Image.open(art_path) as image:
        best, scores = pick_wall_color(image)
    if show:
        console.print(_swatch_table(load_palette(), scores))
    console.print(
        f"[bold]{best.name}[/bold] {best.hex} "
        f"[on {best.hex}]      [/] (text: {best.text_color})"
    )


if __name__ == "__main__":
    app()
