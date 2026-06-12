import numpy as np
import pytest

from artgallery_wallpaper.compose import plan_layout
from artgallery_wallpaper.config import ppi_for
from artgallery_wallpaper.palette import WallColor, get_wall_color
from artgallery_wallpaper.typography import (
    PlacardText,
    choose_text_color,
    contrast_ratio,
    fit_description,
    fonts_dir,
    placeholder_placard,
    render_text_layer,
)

RESOLUTIONS = [(3440, 1440), (2560, 1440), (1920, 1080)]

LONG_TEXT = (
    "This is a deliberately long description used to exercise the fit "
    "algorithm at its lower bound. " * 12
)
SHORT_TEXT = "A short caption."

PLACARD = PlacardText(
    artist="Claude Monet",
    title="The Japanese Footbridge",
    year="1899",
    artist_dates="French, 1840-1926",
    period="Impressionism",
    description=(
        "In 1893 Monet purchased a plot of land adjacent to his house at "
        "Giverny and transformed it into a water garden. The water-lily "
        "pond became the obsessive subject of his late career."
    ),
)


def _body_font_path():
    return fonts_dir() / "EBGaramond-Regular.ttf"


def test_bundled_fonts_exist():
    for name in (
        "Marcellus-Regular.ttf",
        "EBGaramond-Regular.ttf",
        "EBGaramond-Italic.ttf",
    ):
        assert (fonts_dir() / name).exists(), name


def test_fit_short_text_lands_at_max():
    unit = 16.0
    size, lines, _ = fit_description(
        SHORT_TEXT,
        column_width=900,
        max_height=500,
        unit=unit,
        font_path=_body_font_path(),
    )
    assert size == round(1.25 * unit)
    assert len(lines) == 1


def test_fit_long_text_shrinks_or_truncates():
    unit = 16.0
    size, lines, _ = fit_description(
        LONG_TEXT,
        column_width=900,
        max_height=300,
        unit=unit,
        font_path=_body_font_path(),
    )
    assert size <= round(1.25 * unit)
    # whatever it chose must fit with the 10% slack rule
    assert len(lines) * size * 1.65 <= 300 * 0.9 + 1e-6


def test_fit_deterministic():
    args = dict(
        column_width=880, max_height=480, unit=16.0, font_path=_body_font_path()
    )
    assert fit_description(PLACARD.description, **args) == fit_description(
        PLACARD.description, **args
    )


def test_contrast_fallback():
    # curated color kept when legible
    wall = get_wall_color("oxblood-velvet")
    assert choose_text_color(wall) == wall.text_color
    # a hypothetical light wall with curated black keeps black; with a
    # curated color that fails contrast, the chain falls through
    light_wall = WallColor(
        name="test-cream",
        hex="#E8E0D0",
        lab=(90, 0, 8),
        finish="satin",
        text_color="white",
        tags=(),
    )
    picked = choose_text_color(light_wall)
    assert picked == "black"
    assert contrast_ratio((26, 26, 26), (232, 224, 208)) >= 4.5


@pytest.mark.parametrize("resolution", RESOLUTIONS)
def test_render_text_layer_geometry_and_determinism(resolution):
    wall = get_wall_color("aubergine-velvet")
    width, height = resolution
    layout, _ = plan_layout(width, height, 800, 640, seed=11)
    ppi = ppi_for(resolution)
    a = render_text_layer(resolution, layout, ppi, PLACARD, wall, seed=11)
    b = render_text_layer(resolution, layout, ppi, PLACARD, wall, seed=11)
    assert np.array_equal(a, b)
    assert a.shape == (height, width, 4)
    alpha = a[..., 3]
    assert alpha.max() > 200  # text is actually there
    ys, xs = np.nonzero(alpha)
    assert xs.min() >= layout.text_x
    assert xs.max() < layout.text_x + layout.text_width
    assert ys.min() >= 0.05 * height
    assert ys.max() <= 0.95 * height


def test_placeholder_placard_title():
    placard = placeholder_placard("assets/art/the_japanese_footbridge_1992.9.1.jpg")
    assert placard.title == "The Japanese Footbridge"
    assert placard.artist == "Unknown Artist"
    assert placard.description
