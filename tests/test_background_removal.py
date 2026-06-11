import hashlib

import cv2
import numpy as np

from artgallery_wallpaper.background_removal import remove_background_array

# Pixel-level (encoder-independent) regression hashes of the BGRA output for
# the bundled MET corner scans with default parameters. These pin the
# pre-refactor behavior of the original script.
CORNER_HASHES = {
    "Cassetta_frame_MET_86AP_FRTS17R1.jpg": (
        "e38ae64fcae761f81e2f218cc8aaa843fd74db396306d540b71f125126a3c763"
    ),
    "Cassetta_frame_MET_86K_FRTS5R7.jpg": (
        "d228cabc04d0406e35cb1a83542d02e14421b488f0a345b24ec7c6a9ed37afa7"
    ),
    "Reverse_frame_MET_86AS_FRTS_6R1.jpg": (
        "8052cf474db73da30b5b35597be6b5eea09dae35f4ed71eb73cfeda7b243630c"
    ),
    "Sansovinesque_cassetta_frame_MET_86SS_FRTS_11R4_p.jpg": (
        "2374bb018c392dd4e1ac0d5cab4f7d603a5b14f8528b8dfbeefdfd35a59c4b14"
    ),
}


def _silver_frame_on_white(size: int = 200, border: int = 30) -> np.ndarray:
    """Synthetic low-saturation (grey) frame on a white background."""
    img = np.full((size, size, 3), 245, np.uint8)
    img[:border, :] = 128
    img[-border:, :] = 128
    img[:, :border] = 128
    img[:, -border:] = 128
    return img


def test_regression_bundled_corners(corner_paths):
    for path in corner_paths:
        img = cv2.imread(str(path))
        out = remove_background_array(img)
        digest = hashlib.sha256(out.tobytes()).hexdigest()
        assert digest == CORNER_HASHES[path.name], path.name


def test_output_shape_and_rgb_preserved():
    img = np.zeros((64, 64, 3), np.uint8)
    img[16:48, 16:48] = (0, 0, 255)  # saturated red square
    out = remove_background_array(img)
    assert out.shape == (64, 64, 4)
    assert out.dtype == np.uint8
    assert np.array_equal(out[:, :, :3], img)


def test_saturated_subject_kept_background_dropped():
    img = np.full((64, 64, 3), 255, np.uint8)
    img[16:48, 16:48] = (0, 0, 255)
    out = remove_background_array(img)
    assert out[32, 32, 3] == 255  # subject opaque
    assert out[4, 4, 3] == 0  # background transparent


def test_luminance_fallback_recovers_silver_frame():
    img = _silver_frame_on_white()
    out = remove_background_array(img)
    assert out[15, 100, 3] == 255  # grey rail kept
    assert out[100, 100, 3] == 0  # bright opening dropped


def test_luminance_fallback_can_be_disabled():
    img = _silver_frame_on_white()
    out = remove_background_array(img, luminance_fallback=False)
    # HSV saturation masking alone classifies the whole grey frame as
    # background.
    assert not out[:, :, 3].any()


def test_fallback_not_triggered_for_saturated_subject():
    img = np.full((64, 64, 3), 255, np.uint8)
    img[16:48, 16:48] = (0, 0, 255)
    with_fb = remove_background_array(img, luminance_fallback=True)
    without_fb = remove_background_array(img, luminance_fallback=False)
    assert np.array_equal(with_fb, without_fb)
