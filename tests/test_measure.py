import cv2
import numpy as np
import pytest

from artgallery_wallpaper.background_removal import remove_background_array
from artgallery_wallpaper.measure import (
    aspect_within_tolerance,
    measure_frame,
    parse_aspect,
)


def make_frame(
    width=400, height=300, border=40, canvas_pad=20, borders=None
) -> np.ndarray:
    """Synthetic RGBA frame: opaque ring on a transparent canvas."""
    b = borders or {
        "left": border,
        "top": border,
        "right": border,
        "bottom": border,
    }
    rgba = np.zeros((height + 2 * canvas_pad, width + 2 * canvas_pad, 4), np.uint8)
    x0, y0 = canvas_pad, canvas_pad
    rgba[y0 : y0 + height, x0 : x0 + width] = (180, 150, 60, 255)
    rgba[
        y0 + b["top"] : y0 + height - b["bottom"],
        x0 + b["left"] : x0 + width - b["right"],
    ] = 0
    return rgba


def test_clean_frame_measures_correctly():
    rgba = make_frame(width=400, height=300, border=40)
    result = measure_frame(rgba)
    assert result.passed, result.reason
    assert (result.outer.width, result.outer.height) == (400, 300)
    assert (result.inner.width, result.inner.height) == (320, 220)
    assert result.borders == {"left": 40, "top": 40, "right": 40, "bottom": 40}


def test_inner_aspect_tolerance():
    rgba = make_frame(width=400, height=300, border=40)  # opening 320x220
    opening_aspect = 320 / 220
    assert measure_frame(rgba, target_inner_aspect=opening_aspect).passed
    assert measure_frame(rgba, target_inner_aspect=opening_aspect * 1.04).passed
    bad = measure_frame(rgba, target_inner_aspect=opening_aspect * 1.10)
    assert not bad.passed
    assert "opening aspect" in bad.reason


def test_outer_aspect_tolerance():
    rgba = make_frame(width=400, height=300, border=40)
    assert measure_frame(rgba, target_outer_aspect=400 / 300).passed
    assert not measure_frame(rgba, target_outer_aspect=16 / 9).passed


def test_uneven_borders_fail():
    rgba = make_frame(borders={"left": 20, "top": 20, "right": 20, "bottom": 40})
    result = measure_frame(rgba)
    assert not result.passed
    assert "uneven" in result.reason
    # a legitimately heavier bottom within 1.5x passes
    rgba = make_frame(borders={"left": 30, "top": 30, "right": 30, "bottom": 42})
    assert measure_frame(rgba).passed


def test_corner_only_input_fails_cleanly(corner_paths):
    img = cv2.imread(str(corner_paths[0]))
    rgba = remove_background_array(img)
    result = measure_frame(rgba)
    assert not result.passed
    assert result.reason  # human-readable failure, no exception


def test_solid_block_has_no_opening():
    rgba = np.zeros((100, 100, 4), np.uint8)
    rgba[10:90, 10:90] = (50, 50, 50, 255)
    result = measure_frame(rgba)
    assert not result.passed
    assert "no opening" in result.reason


def test_empty_image_fails():
    rgba = np.zeros((50, 50, 4), np.uint8)
    result = measure_frame(rgba)
    assert not result.passed
    assert "no opaque" in result.reason


def test_non_rectangular_blob_fails():
    rgba = np.zeros((200, 200, 4), np.uint8)
    cv2.circle(rgba, (100, 100), 80, (200, 200, 200, 255), thickness=30)
    result = measure_frame(rgba)
    assert not result.passed
    assert "rectangular" in result.reason


def test_parse_aspect():
    assert parse_aspect("4:3") == pytest.approx(4 / 3)
    assert parse_aspect("1.5") == pytest.approx(1.5)


def test_aspect_within_tolerance():
    assert aspect_within_tolerance(1.0, 1.0)
    assert aspect_within_tolerance(1.049, 1.0)
    assert not aspect_within_tolerance(1.051, 1.0)
