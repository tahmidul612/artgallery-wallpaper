"""Prompt templates for the generative frame backends."""

from math import gcd
from typing import Optional

from artgallery_wallpaper.framegen.base import FrameSpec

FRAME_PROMPT = (
    "Complete this ornate picture frame into a full rectangular picture "
    "frame with outer aspect ratio {a}:{b}, continuing the carving style, "
    "material and patina of the provided corner exactly. Photographed "
    "perfectly straight-on (no perspective), evenly lit, on a plain pure "
    "white background. The frame's opening must be completely empty white "
    "— no artwork, no glass, no mat — and centered, a clean {a}:{b} "
    "rectangle. No text, no watermark, nothing but the frame."
)

RETRY_SUFFIX = (
    " A previous attempt was rejected by automated measurement: {reason}. "
    "Correct this: the result must be one complete rectangular frame with "
    "an empty centered {a}:{b} opening and uniform rails."
)

TEXT_ONLY_PROMPT = (
    "An ornate antique picture frame, {style}, complete rectangular frame "
    "with outer aspect ratio {a}:{b}, photographed perfectly straight-on "
    "on a plain pure white background, empty white opening, museum "
    "catalogue photograph, no artwork inside, no text, no watermark."
)

DEFAULT_STYLE = "carved giltwood with gilded ornament"


def aspect_label(width: int, height: int, max_term: int = 64) -> tuple[int, int]:
    """Reduce a pixel aspect to a small W:H integer label for prompts."""
    divisor = gcd(width, height)
    a, b = width // divisor, height // divisor
    while max(a, b) > max_term:
        # fall back to a rounded approximation with a small denominator
        ratio = width / height
        best = (1, 1)
        best_err = float("inf")
        for denom in range(1, 17):
            numer = max(1, round(ratio * denom))
            err = abs(numer / denom - ratio)
            if err < best_err:
                best_err, best = err, (numer, denom)
        return best
    return a, b


def build_frame_prompt(
    spec: FrameSpec, attempt: int = 1, feedback: Optional[str] = None
) -> str:
    a, b = aspect_label(spec.outer_width, spec.outer_height)
    prompt = FRAME_PROMPT.format(a=a, b=b)
    if attempt > 1 and feedback:
        prompt += RETRY_SUFFIX.format(reason=feedback, a=a, b=b)
    return prompt


def build_text_only_prompt(spec: FrameSpec) -> str:
    a, b = aspect_label(spec.outer_width, spec.outer_height)
    return TEXT_ONLY_PROMPT.format(style=spec.style_hint or DEFAULT_STYLE, a=a, b=b)
