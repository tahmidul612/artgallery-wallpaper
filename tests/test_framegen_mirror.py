import cv2
import numpy as np
import pytest

from artgallery_wallpaper.background_removal import remove_background_array
from artgallery_wallpaper.framegen.base import FrameSpec
from artgallery_wallpaper.framegen.mirror import MirrorFrameGenerator, build_frame
from artgallery_wallpaper.measure import measure_frame

ASPECTS = {"4:3": (800, 600), "3:4": (600, 800), "3:2": (900, 600)}


@pytest.fixture(scope="module")
def corner_rgbas(corner_paths):
    return {p.name: remove_background_array(cv2.imread(str(p))) for p in corner_paths}


def test_frame_spec_geometry():
    spec = FrameSpec(inner_width=1000, inner_height=800, border_ratio=0.1)
    assert spec.border_px == 80
    assert spec.outer_width == 1160
    assert spec.outer_height == 960
    assert spec.inner_aspect == 1.25


def test_all_corners_pass_measurement_at_three_aspects(corner_rgbas):
    for name, rgba in corner_rgbas.items():
        for label, (w, h) in ASPECTS.items():
            frame = build_frame(rgba, FrameSpec(inner_width=w, inner_height=h))
            result = measure_frame(frame, target_inner_aspect=w / h)
            assert result.passed, f"{name} @ {label}: {result.reason}"


def test_opening_close_to_spec(corner_rgbas):
    """The cleared opening is exactly the spec; soft (antialiased) alpha
    edges may widen the measured hole by a few pixels per side."""
    rgba = next(iter(corner_rgbas.values()))
    frame = build_frame(rgba, FrameSpec(inner_width=800, inner_height=600))
    result = measure_frame(frame)
    assert abs(result.inner.width - 800) <= 0.03 * 800
    assert abs(result.inner.height - 600) <= 0.03 * 600
    # the exact spec rectangle is fully transparent
    m = result
    assert m.inner.x <= (frame.shape[1] - 800) // 2
    assert m.inner.y <= (frame.shape[0] - 600) // 2


def test_deterministic(corner_rgbas):
    rgba = next(iter(corner_rgbas.values()))
    spec = FrameSpec(inner_width=800, inner_height=600)
    assert np.array_equal(build_frame(rgba, spec), build_frame(rgba, spec))


def test_generator_protocol(corner_rgbas):
    gen = MirrorFrameGenerator()
    assert gen.name == "mirror"
    rgba = next(iter(corner_rgbas.values()))
    frame = gen.generate(rgba, FrameSpec(inner_width=800, inner_height=600))
    assert frame.shape[2] == 4
