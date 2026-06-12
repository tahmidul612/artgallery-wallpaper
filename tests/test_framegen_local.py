import importlib.util

import numpy as np
import pytest

from artgallery_wallpaper.framegen.local import (
    DEFAULT_MODEL,
    LocalFrameGenerator,
    seam_mask,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_seam_mask_covers_rails_not_corners():
    mask = seam_mask(800, 600, border_px=72)
    t = int(72 * 1.5)
    assert mask[t // 2, 400] == 255  # top rail middle
    assert mask[600 - t // 2, 400] == 255  # bottom rail middle
    assert mask[300, t // 2] == 255  # left rail middle
    assert mask[300, 800 - t // 2] == 255  # right rail middle
    assert mask[0, 0] == 0  # corners untouched
    assert mask[0, 799] == 0
    assert mask[599, 0] == 0
    assert mask[300, 400] == 0  # opening untouched
    assert mask.dtype == np.uint8


@pytest.mark.skipif(HAS_TORCH, reason="torch installed; guard not exercised")
def test_missing_torch_raises_actionable_error(corner_paths):
    import cv2

    from artgallery_wallpaper.background_removal import remove_background_array
    from artgallery_wallpaper.framegen.base import FrameSpec

    gen = LocalFrameGenerator()
    assert gen.model == DEFAULT_MODEL
    corner = remove_background_array(cv2.imread(str(corner_paths[0])))
    with pytest.raises(ImportError, match="uv sync --extra local"):
        gen.generate(corner, FrameSpec(inner_width=400, inner_height=300))


def test_core_import_does_not_require_torch():
    # importing the framegen package (and registering the local factory)
    # must never import torch
    import artgallery_wallpaper.framegen as fg

    assert "local" in fg.GENERATOR_FACTORIES
