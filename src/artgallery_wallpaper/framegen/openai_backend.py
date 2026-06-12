"""OpenAI Images frame backend (`images.edit` over the corner scan).

Returns a BGR image on its generated (white-ish) background; the pipeline
runs background removal + measurement on it. Default model is
``gpt-image-1.5`` (fixed sizes); ``gpt-image-2`` accepts arbitrary sizes
(edges multiples of 16, max edge 3840).
"""

import base64
import io
from typing import Optional

import cv2
import numpy as np

from artgallery_wallpaper.config import get_api_key
from artgallery_wallpaper.framegen.base import FrameSpec
from artgallery_wallpaper.framegen.prompts import build_frame_prompt

DEFAULT_MODEL = "gpt-image-1.5"

#: Sizes supported by gpt-image-1.5 / gpt-image-1.
FIXED_SIZES = [(1024, 1024), (1536, 1024), (1024, 1536)]

GPT_IMAGE_2_MAX_EDGE = 3840
GPT_IMAGE_2_MULTIPLE = 16


def pick_size(model: str, spec: FrameSpec, attempt: int = 1) -> str:
    """Request size for the target outer aspect.

    For fixed-size models, the nearest of the three supported canvases
    (measurement applies to the cropped frame, not the canvas). Attempt 3
    switches to square as a parameter shake-up. gpt-image-2 takes the
    exact aspect, edges rounded to multiples of 16, max edge 3840.
    """
    target = spec.outer_aspect
    if model.startswith("gpt-image-2"):
        scale = min(
            1.0, GPT_IMAGE_2_MAX_EDGE / max(spec.outer_width, spec.outer_height)
        )
        w = max(GPT_IMAGE_2_MULTIPLE, round(spec.outer_width * scale / 16) * 16)
        h = max(GPT_IMAGE_2_MULTIPLE, round(spec.outer_height * scale / 16) * 16)
        return f"{w}x{h}"

    if attempt >= 3:
        return "1024x1024"
    best = min(FIXED_SIZES, key=lambda size: abs(size[0] / size[1] - target))
    return f"{best[0]}x{best[1]}"


def _encode_png(rgba: np.ndarray) -> io.BytesIO:
    ok, buf = cv2.imencode(".png", rgba)
    if not ok:
        raise RuntimeError("failed to encode corner image as PNG")
    stream = io.BytesIO(buf.tobytes())
    stream.name = "corner.png"
    return stream


class OpenAIFrameGenerator:
    name = "openai"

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
        from openai import OpenAI

        client = OpenAI(api_key=get_api_key("openai", purpose="frame generation"))
        prompt = build_frame_prompt(spec, attempt, feedback)
        size = pick_size(self.model, spec, attempt)

        response = client.images.edit(
            model=self.model,
            image=[_encode_png(corner_rgba)],
            prompt=prompt,
            size=size,
            output_format="png",
            quality="high",
        )
        png_bytes = base64.b64decode(response.data[0].b64_json)
        image = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("OpenAI returned an undecodable image")
        return image
