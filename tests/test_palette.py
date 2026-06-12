import numpy as np
import pytest
from PIL import Image

from artgallery_wallpaper.palette import (
    extract_dominant_colors,
    get_wall_color,
    lab_to_lch,
    load_palette,
    pick_wall_color,
    srgb_to_lab,
)

# Deterministic picks for the bundled artworks; a change here means the
# selection algorithm or palette changed.
EXPECTED_PICKS = {
    "farmhouse_in_provence_1970.17.34.jpg": "midnight-blue",
    "jerusalem_artichoke_flowers_1963.10.181.jpg": "midnight-blue",
    "landscape_at_les_patis_pontoise_1991.101.1.jpg": "aubergine-velvet",
    "meadow_1970.17.83.jpg": "aubergine-velvet",
    "roses_1991.67.1.jpg": "plum-shadow",
    "the_japanese_footbridge_1992.9.1.jpg": "aubergine-velvet",
}


def test_srgb_to_lab_reference_points():
    assert srgb_to_lab(np.array([255, 255, 255]))[0] == pytest.approx(100.0, abs=0.01)
    assert srgb_to_lab(np.array([0, 0, 0]))[0] == pytest.approx(0.0, abs=0.01)
    # mid grey is neutral: a* and b* near zero
    lab = srgb_to_lab(np.array([128, 128, 128]))
    assert abs(lab[1]) < 0.01 and abs(lab[2]) < 0.01


def test_lab_to_lch_hue_quadrants():
    # pure +a* (red direction) -> hue 0; pure +b* (yellow) -> hue 90
    assert lab_to_lch(np.array([50.0, 30.0, 0.0]))[2] == pytest.approx(0.0)
    assert lab_to_lch(np.array([50.0, 0.0, 30.0]))[2] == pytest.approx(90.0)


def test_palette_loads_20_dark_colors():
    palette = load_palette()
    assert len(palette) == 20
    assert len({w.name for w in palette}) == 20
    for wall in palette:
        assert wall.lab[0] < 30, f"{wall.name} is too light for a gallery wall"
        assert wall.text_color in {"gold", "silver", "white", "black"}


def test_extraction_deterministic(art_paths):
    with Image.open(art_paths[0]) as image:
        a = extract_dominant_colors(image)
    with Image.open(art_paths[0]) as image:
        b = extract_dominant_colors(image)
    assert a == b
    assert sum(w for _, w in a) == pytest.approx(1.0)


def test_expected_picks_for_bundled_artworks(art_paths):
    for path in art_paths:
        with Image.open(path) as image:
            best, _ = pick_wall_color(image)
        assert best.name == EXPECTED_PICKS[path.name], path.name


def test_get_wall_color_by_name():
    assert get_wall_color("oxblood-velvet").hex == "#3B1E20"
    with pytest.raises(KeyError):
        get_wall_color("hot-pink")
