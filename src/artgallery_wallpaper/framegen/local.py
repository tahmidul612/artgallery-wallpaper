"""Local SDXL inpainting frame backend (``[local]`` extra).

Strategy: build the deterministic mirror frame first, then ask SDXL
inpainting to repair only the rail seam regions (mask over the tiled
gaps). This preserves the real scanned ornament and gives the model the
much easier job of blending seams, rather than hallucinating a whole
frame from one corner.

Requires the GPU stack: ``uv sync --extra local``. VRAM: ~8 GB with fp16
(fits a 10 GB RTX 3080); enable model CPU offload on smaller cards.

v1 runs a single pass at SDXL's native <=1024 px long edge — plenty for
frames placed at <=0.58x of a 1440p-class wallpaper. Tiled native-res
inpainting is a documented follow-up.
"""

import warnings
from typing import Optional

import cv2
import numpy as np

from artgallery_wallpaper.framegen.base import FrameSpec
from artgallery_wallpaper.framegen.mirror import build_frame
from artgallery_wallpaper.framegen.prompts import build_frame_prompt

warnings.filterwarnings(
    "ignore",
    message=r".*Siglip2ImageProcessorFast.*is deprecated",
    category=FutureWarning,
    module=r"transformers",
)
warnings.filterwarnings(
    "ignore",
    message=r".*local_dir_use_symlinks.*is deprecated",
    category=UserWarning,
    module=r"huggingface_hub",
)

DEFAULT_MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

NEGATIVE_PROMPT = (
    "painting, artwork, canvas, photograph inside frame, glass, mat, "
    "text, watermark, signature, person, hands, blurry, deformed"
)

INPAINT_STRENGTH = 0.5
GUIDANCE_SCALE = 7.0
NUM_STEPS = 30

#: Fraction of each rail's length (centered) treated as seam region.
SEAM_BAND = (0.25, 0.75)


def seam_mask(width: int, height: int, border_px: int) -> np.ndarray:
    """White where SDXL may repaint: the tiled rail middles, never corners."""
    mask = np.zeros((height, width), np.uint8)
    t = int(border_px * 1.5)
    x0, x1 = int(SEAM_BAND[0] * width), int(SEAM_BAND[1] * width)
    y0, y1 = int(SEAM_BAND[0] * height), int(SEAM_BAND[1] * height)
    mask[:t, x0:x1] = 255  # top rail
    mask[height - t :, x0:x1] = 255  # bottom rail
    mask[y0:y1, :t] = 255  # left rail
    mask[y0:y1, width - t :] = 255  # right rail
    return mask


def _require_torch():
    try:
        import torch  # noqa: F401
        from diffusers import AutoPipelineForInpainting  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "The local frame backend needs the GPU stack. Install it with: "
            "uv sync --extra local"
        ) from error


class LocalFrameGenerator:
    name = "local"

    def __init__(self, model: Optional[str] = None, seed: int = 0):
        self.model = model or DEFAULT_MODEL
        self.seed = seed
        self._pipeline = None

    def _load_pipeline(self):
        _require_torch()
        import os

        import torch
        from diffusers import AutoPipelineForInpainting

        if self._pipeline is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            token = os.environ.get("HF_TOKEN")
            self._pipeline = AutoPipelineForInpainting.from_pretrained(
                self.model,
                torch_dtype=dtype,
                variant="fp16" if device == "cuda" else None,
                token=token,
            )
            if device == "cuda":
                self._pipeline.enable_model_cpu_offload()
            else:
                self._pipeline.to(device)
        return self._pipeline

    def generate(
        self,
        corner_rgba: np.ndarray,
        spec: FrameSpec,
        *,
        attempt: int = 1,
        feedback: Optional[str] = None,
    ) -> np.ndarray:
        _require_torch()
        import torch
        from PIL import Image

        base = build_frame(corner_rgba, spec)  # BGRA mirror frame
        height, width = base.shape[:2]

        # SDXL works on RGB at <=1024; composite onto white first.
        scale = min(1.0, 1024 / max(width, height))
        new_w = max(64, int(width * scale) // 8 * 8)
        new_h = max(64, int(height * scale) // 8 * 8)
        resized = cv2.resize(base, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        alpha = resized[..., 3:4].astype(np.float64) / 255.0
        rgb = resized[..., [2, 1, 0]].astype(np.float64)
        on_white = (rgb * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)

        border_scaled = max(4, int(spec.border_px * scale))
        mask = seam_mask(new_w, new_h, border_scaled)

        pipeline = self._load_pipeline()
        generator = torch.Generator(
            "cuda" if torch.cuda.is_available() else "cpu"
        ).manual_seed(self.seed + attempt)
        result = pipeline(
            prompt=build_frame_prompt(spec, attempt, feedback),
            negative_prompt=NEGATIVE_PROMPT,
            image=Image.fromarray(on_white),
            mask_image=Image.fromarray(mask),
            width=new_w,
            height=new_h,
            strength=INPAINT_STRENGTH,
            guidance_scale=GUIDANCE_SCALE,
            num_inference_steps=NUM_STEPS,
            generator=generator,
        ).images[0]

        # BGR on white background; the pipeline's cleanup + measurement
        # gate takes it from here like any generative backend output.
        return np.asarray(result)[..., ::-1].copy()
