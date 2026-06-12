import numpy as np
import pytest

from artgallery_wallpaper.inlay import UpscaleError, inlay_artwork
from artgallery_wallpaper.measure import measure_frame
from tests.test_measure import make_frame


@pytest.fixture()
def frame():
    return make_frame(width=440, height=340, border=40)  # opening 360x260


@pytest.fixture()
def artwork():
    rng = np.random.default_rng(7)
    return rng.integers(40, 215, (520, 720, 3), dtype=np.uint8)


def test_composite_fills_opening(frame, artwork):
    out = inlay_artwork(frame, artwork)
    assert out.shape == frame.shape
    m = measure_frame(frame)
    cx = m.inner.x + m.inner.width // 2
    cy = m.inner.y + m.inner.height // 2
    assert out[cy, cx, 3] == 255  # opening now opaque
    # opening shows artwork, not frame color
    assert not np.array_equal(out[cy, cx, :3], frame[m.inner.y - 5, cx, :3])


def test_never_upscales(frame):
    tiny = np.zeros((100, 100, 3), np.uint8)
    with pytest.raises(UpscaleError):
        inlay_artwork(frame, tiny)


def test_no_lossy_resize_of_artwork_center(frame, artwork):
    """Center pixels pass through the downscale untouched by shadows."""
    out_with = inlay_artwork(frame, artwork, rabbet_shadow=True)
    out_without = inlay_artwork(frame, artwork, rabbet_shadow=False)
    m = measure_frame(frame)
    cx = m.inner.x + m.inner.width // 2
    cy = m.inner.y + m.inner.height // 2
    # rabbet shadow only affects the rim, not the center
    assert np.array_equal(out_with[cy, cx], out_without[cy, cx])


def test_rabbet_shadow_darkens_edge(frame, artwork):
    out_with = inlay_artwork(frame, artwork, rabbet_shadow=True)
    out_without = inlay_artwork(frame, artwork, rabbet_shadow=False)
    m = measure_frame(frame)
    edge_y = m.inner.y + 1
    xs = slice(m.inner.x + 20, m.inner.x + m.inner.width - 20)
    assert (
        out_with[edge_y, xs, :3].astype(int).sum()
        < out_without[edge_y, xs, :3].astype(int).sum()
    )


def test_deterministic(frame, artwork):
    a = inlay_artwork(frame, artwork, canvas_texture=True, seed=3)
    b = inlay_artwork(frame, artwork, canvas_texture=True, seed=3)
    assert np.array_equal(a, b)


def test_canvas_texture_off_by_default(frame, artwork):
    default = inlay_artwork(frame, artwork)
    explicit_off = inlay_artwork(frame, artwork, canvas_texture=False)
    assert np.array_equal(default, explicit_off)
