import numpy as np

from artgallery_wallpaper.compose import compose_wallpaper, plan_layout
from artgallery_wallpaper.palette import get_wall_color
from artgallery_wallpaper.wall import quantize_to_uint8, render_wall


def _framed_stub(width=300, height=240):
    framed = np.zeros((height, width, 4), np.uint8)
    framed[:, :] = (60, 120, 180, 255)
    return framed


def test_render_wall_deterministic_and_near_base():
    a = render_wall(320, 200, (40, 30, 60), seed=42)
    b = render_wall(320, 200, (40, 30, 60), seed=42)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, render_wall(320, 200, (40, 30, 60), seed=43))
    # texture stays a small modulation around the base color
    assert abs(a[..., 0].mean() - 40) < 2.0
    assert abs(a[..., 2].mean() - 60) < 2.0


def test_quantize_dither_deterministic():
    grad = np.linspace(20, 24, 320)[None, :, None].repeat(64, 0).repeat(3, 2)
    a = quantize_to_uint8(grad)
    assert a.dtype == np.uint8
    assert np.array_equal(a, quantize_to_uint8(grad))
    # dithering spreads the gradient over both neighboring levels
    assert len(np.unique(a)) >= 4


def test_plan_layout_seeded_side():
    layout1, _ = plan_layout(1720, 720, 300, 240, seed=5)
    layout2, _ = plan_layout(1720, 720, 300, 240, seed=5)
    assert layout1.side == layout2.side
    explicit, _ = plan_layout(1720, 720, 300, 240, seed=5, side="left")
    assert explicit.side == "left"
    # text column sits in the opposite half
    assert explicit.text_x > 1720 / 2


def test_plan_layout_never_upscales():
    _, scale = plan_layout(1720, 720, 300, 240, seed=1)
    assert scale == 1.0  # 240 < 0.58*720, placed at native size
    _, scale = plan_layout(1720, 720, 3000, 2400, seed=1)
    assert scale < 1.0


def test_compose_deterministic():
    framed = _framed_stub()
    wall = get_wall_color("midnight-blue")
    a, layout_a = compose_wallpaper(framed, wall, (860, 360), seed=9)
    b, layout_b = compose_wallpaper(framed, wall, (860, 360), seed=9)
    assert np.array_equal(a, b)
    assert layout_a == layout_b
    assert a.shape == (360, 860, 3)


def test_compose_places_framed_artwork():
    framed = _framed_stub()
    wall = get_wall_color("midnight-blue")
    out, layout = compose_wallpaper(framed, wall, (860, 360), seed=9)
    cx = layout.frame_x + layout.frame_width // 2
    cy = layout.frame_y + layout.frame_height // 2
    # the framed stub's color dominates at its center (lighting shifts it a bit)
    assert out[cy, cx, 2] > out[cy, cx, 0]
