import hashlib

import cv2
import pytest

from artgallery_wallpaper.config import PipelineConfig
from artgallery_wallpaper.framegen import generate_frame
from artgallery_wallpaper.framegen.base import FrameSpec
from artgallery_wallpaper.background_removal import remove_background_array
from artgallery_wallpaper.pipeline import (
    STAGES,
    default_corner_path,
    derive_frame_spec,
    list_bundled_corners,
    pick_corner,
    run_pipeline,
)


@pytest.fixture()
def config(art_paths, tmp_path):
    return PipelineConfig(
        artwork_path=art_paths[0],
        resolution=(1920, 1080),
        output_dir=tmp_path / "out",
    )


def test_default_corner_is_bundled():
    assert default_corner_path().exists()


def test_bundled_corners_available():
    corners = list_bundled_corners()
    assert len(corners) >= 4
    for path in corners:
        assert path.exists()


def test_pick_corner_returns_valid_bundled_corner():
    corners = list_bundled_corners()
    for _ in range(20):
        assert pick_corner() in corners


def test_derive_frame_spec_never_exceeds_artwork():
    config = PipelineConfig(artwork_path="x.jpg", resolution=(3440, 1440))
    spec = derive_frame_spec(800, 600, config)
    assert spec.inner_height <= 600
    assert spec.inner_width <= 800
    spec_big = derive_frame_spec(4000, 3000, config)
    assert spec_big.inner_height < 3000  # capped by wallpaper need, not art
    assert spec_big.inner_aspect == pytest.approx(4000 / 3000, rel=0.01)


def test_run_pipeline_end_to_end_offline(config):
    config.frame_path = default_corner_path()
    stages_seen = []
    run = run_pipeline(config, on_stage=stages_seen.append, fetch_placard=False)
    assert run.wallpaper_path.exists()
    assert stages_seen == list(STAGES)
    img = cv2.imread(str(run.wallpaper_path))
    assert img.shape == (1080, 1920, 3)
    assert run.frame_result.measurement.passed


def test_run_pipeline_deterministic(config):
    config.frame_path = default_corner_path()
    first = run_pipeline(config, fetch_placard=False)
    h1 = hashlib.sha256(first.wallpaper_path.read_bytes()).hexdigest()
    second = run_pipeline(config, fetch_placard=False)
    h2 = hashlib.sha256(second.wallpaper_path.read_bytes()).hexdigest()
    assert h1 == h2


def test_keep_intermediates(config):
    config.frame_path = default_corner_path()
    config.keep_intermediates = True
    run = run_pipeline(config, fetch_placard=False)
    inter = run.wallpaper_path.parent / (
        run.wallpaper_path.name.replace(".wallpaper.png", ".intermediates")
    )
    assert (inter / "frame.png").exists()
    assert (inter / "framed_artwork.png").exists()
    assert (inter / "text_layer.png").exists()


def test_full_frame_input_skips_generation(config, corner_paths, tmp_path):
    # build a complete frame matching the artwork aspect and feed it in
    art = cv2.imread(str(config.artwork_path))
    ah, aw = art.shape[:2]
    corner = remove_background_array(cv2.imread(str(corner_paths[0])))
    spec = FrameSpec(inner_width=aw // 4, inner_height=ah // 4)
    frame = generate_frame(corner, spec).rgba
    frame_path = tmp_path / "full_frame.png"
    cv2.imwrite(str(frame_path), frame)

    config.frame_path = frame_path
    run = run_pipeline(config, fetch_placard=False)
    assert run.frame_result.backend == "input"
    assert run.wallpaper_path.exists()
