"""Google frame backend: Gemini image models (corner-conditioned) or
Imagen (text-to-image only — the corner cannot be sent; a style hint from
the spec drives the prompt instead, documented as lower fidelity).

All Google-generated images carry a non-removable SynthID watermark
(imperceptible). Returns BGR on a white-ish background for the pipeline's
background-removal + measurement gate.
"""

from typing import Optional

import cv2
import numpy as np

from artgallery_wallpaper.config import get_api_key
from artgallery_wallpaper.framegen.base import FrameSpec
from artgallery_wallpaper.framegen.prompts import (
    aspect_label,
    build_frame_prompt,
    build_text_only_prompt,
)

DEFAULT_MODEL = "gemini-3-pro-image-preview"
FALLBACK_MODEL = "gemini-2.5-flash-image"
DEFAULT_IMAGEN_MODEL = "imagen-4.0-generate-001"

#: Aspect ratios accepted by the Google image APIs.
SUPPORTED_ASPECTS = ["1:1", "3:4", "4:3", "9:16", "16:9"]


def nearest_supported_aspect(spec: FrameSpec) -> str:
    target = spec.outer_aspect

    def ratio(label: str) -> float:
        a, b = label.split(":")
        return int(a) / int(b)

    return min(SUPPORTED_ASPECTS, key=lambda label: abs(ratio(label) - target))


def _decode(image_bytes: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Google returned an undecodable image")
    return image


class GoogleFrameGenerator:
    name = "google"

    def __init__(self, model: Optional[str] = None):
        self.model = model or DEFAULT_MODEL

    def generate(
        self,
        corner_rgba: np.ndarray,
        spec: FrameSpec,
        *,
        attempt: int = 1,
        feedback: Optional[str] = None,
    ) -> np.ndarray:
        if self.model.startswith("imagen"):
            return _generate_imagen(self.model, spec)
        return _generate_gemini(self.model, corner_rgba, spec, attempt, feedback)


def _client():
    from google import genai

    return genai.Client(api_key=get_api_key("google", purpose="frame generation"))


def _generate_gemini(
    model: str,
    corner_rgba: np.ndarray,
    spec: FrameSpec,
    attempt: int,
    feedback: Optional[str],
) -> np.ndarray:
    """Image-conditioned generation: the right tool for corner -> frame."""
    from google.genai import types
    from PIL import Image

    prompt = build_frame_prompt(spec, attempt, feedback)
    corner = Image.fromarray(corner_rgba[..., [2, 1, 0, 3]])  # BGRA -> RGBA

    response = _client().models.generate_content(
        model=model,
        contents=[prompt, corner],
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=nearest_supported_aspect(spec)),
        ),
    )
    for part in response.candidates[0].content.parts:
        if part.inline_data:
            return _decode(part.inline_data.data)
    raise RuntimeError("Gemini response contained no image part")


def _generate_imagen(model: str, spec: FrameSpec) -> np.ndarray:
    """Text-to-image: cannot see the corner; prompts from the style hint."""
    from google.genai import types

    response = _client().models.generate_images(
        model=model,
        prompt=build_text_only_prompt(spec),
        config=types.GenerateImagesConfig(
            number_of_images=1,
            aspect_ratio=nearest_supported_aspect(spec),
        ),
    )
    return _decode(response.generated_images[0].image.image_bytes)


__all__ = [
    "GoogleFrameGenerator",
    "DEFAULT_MODEL",
    "FALLBACK_MODEL",
    "DEFAULT_IMAGEN_MODEL",
    "nearest_supported_aspect",
    "aspect_label",
]
