import cv2
import numpy as np
import pytest

from artgallery_wallpaper import framegen
from artgallery_wallpaper.background_removal import remove_background_array
from artgallery_wallpaper.framegen import generate_frame, get_generator
from artgallery_wallpaper.framegen.base import FrameSpec
from artgallery_wallpaper.framegen.openai_backend import pick_size
from artgallery_wallpaper.framegen.prompts import (
    aspect_label,
    build_frame_prompt,
    build_text_only_prompt,
)
from tests.test_measure import make_frame

SPEC = FrameSpec(inner_width=800, inner_height=600)


def _good_bgr_frame() -> np.ndarray:
    """A measurable frame as a cloud backend would return it: BGR on white."""
    rgba = make_frame(width=1110, height=910, border=150, canvas_pad=40)
    white = np.full(rgba.shape[:2] + (3,), 255, np.uint8)
    alpha = rgba[..., 3:4].astype(float) / 255
    # saturated rails so HSV background removal keeps them
    colored = np.zeros_like(white)
    colored[:] = (40, 90, 200)
    return (colored * alpha + white * (1 - alpha)).astype(np.uint8)


def _bad_bgr_frame() -> np.ndarray:
    """Solid block: no opening, fails measurement."""
    img = np.full((600, 800, 3), 255, np.uint8)
    img[50:550, 50:750] = (30, 60, 180)
    return img


class ScriptedGenerator:
    name = "scripted"
    model = "scripted-model"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate(self, corner_rgba, spec, *, attempt=1, feedback=None):
        self.calls.append((attempt, feedback))
        return self.outputs.pop(0)


@pytest.fixture()
def corner(corner_paths):
    return remove_background_array(cv2.imread(str(corner_paths[0])))


def _install(monkeypatch, generator):
    monkeypatch.setitem(
        framegen.GENERATOR_FACTORIES, "scripted", lambda model: generator
    )


def test_pass_on_first_attempt(monkeypatch, corner):
    gen = ScriptedGenerator([_good_bgr_frame()])
    _install(monkeypatch, gen)
    result = generate_frame(corner, SPEC, backend="scripted")
    assert result.measurement.passed
    assert result.attempts == 1
    assert not result.fell_back
    assert result.rgba.shape[2] == 4  # cleaned to alpha


def test_feedback_propagates_on_retry(monkeypatch, corner):
    gen = ScriptedGenerator([_bad_bgr_frame(), _good_bgr_frame()])
    _install(monkeypatch, gen)
    result = generate_frame(corner, SPEC, backend="scripted")
    assert result.attempts == 2
    assert not result.fell_back
    first, second = gen.calls
    assert first == (1, None)
    assert second[0] == 2
    assert second[1]  # measurement failure reason passed as feedback


def test_mirror_fallback_after_exhaustion(monkeypatch, corner):
    gen = ScriptedGenerator([_bad_bgr_frame()] * 3)
    _install(monkeypatch, gen)
    result = generate_frame(corner, SPEC, backend="scripted")
    assert result.fell_back
    assert result.attempts == 3
    assert result.measurement.passed  # the mirror fallback passes
    assert len(gen.calls) == 3


def test_unknown_backend():
    with pytest.raises(ValueError, match="Unknown frame backend"):
        get_generator("dall-e-1")


def test_pick_size_fixed_models():
    landscape = FrameSpec(inner_width=900, inner_height=600)
    portrait = FrameSpec(inner_width=600, inner_height=900)
    square = FrameSpec(inner_width=700, inner_height=700)
    assert pick_size("gpt-image-1.5", landscape) == "1536x1024"
    assert pick_size("gpt-image-1.5", portrait) == "1024x1536"
    assert pick_size("gpt-image-1.5", square) == "1024x1024"
    # attempt 3 shakes up the parameters
    assert pick_size("gpt-image-1.5", landscape, attempt=3) == "1024x1024"


def test_pick_size_gpt_image_2_exact():
    spec = FrameSpec(inner_width=4000, inner_height=3000)
    w, h = map(int, pick_size("gpt-image-2", spec).split("x"))
    assert max(w, h) <= 3840
    assert w % 16 == 0 and h % 16 == 0
    assert abs(w / h - spec.outer_aspect) < 0.02


def test_prompts():
    a, b = aspect_label(SPEC.outer_width, SPEC.outer_height)
    base = build_frame_prompt(SPEC)
    assert f"{a}:{b}" in base
    retry = build_frame_prompt(SPEC, attempt=2, feedback="no opening detected")
    assert "no opening detected" in retry
    text_only = build_text_only_prompt(
        FrameSpec(inner_width=800, inner_height=600, style_hint="silver leaf")
    )
    assert "silver leaf" in text_only
