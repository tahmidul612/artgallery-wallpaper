"""Frame generation backends and the measurement-gated retry loop."""

from typing import Callable, Optional

import numpy as np

from artgallery_wallpaper.background_removal import remove_background_array
from artgallery_wallpaper.framegen.base import FrameGenerator, FrameResult, FrameSpec
from artgallery_wallpaper.framegen.mirror import MirrorFrameGenerator
from artgallery_wallpaper.measure import measure_frame

MAX_ATTEMPTS = 3

#: Backend name -> factory(model) -> generator. Cloud/local backends import
#: lazily so the core pipeline never needs their SDKs.
GENERATOR_FACTORIES: dict[str, Callable[[Optional[str]], FrameGenerator]] = {}


def _mirror_factory(model: Optional[str]) -> FrameGenerator:
    return MirrorFrameGenerator()


def _openai_factory(model: Optional[str]) -> FrameGenerator:
    from artgallery_wallpaper.framegen.openai_backend import OpenAIFrameGenerator

    return OpenAIFrameGenerator(model)


def _google_factory(model: Optional[str]) -> FrameGenerator:
    from artgallery_wallpaper.framegen.google_backend import GoogleFrameGenerator

    return GoogleFrameGenerator(model)


def _local_factory(model: Optional[str]) -> FrameGenerator:
    from artgallery_wallpaper.framegen.local import LocalFrameGenerator

    return LocalFrameGenerator(model)


GENERATOR_FACTORIES.update(
    mirror=_mirror_factory,
    openai=_openai_factory,
    google=_google_factory,
    local=_local_factory,
)


def get_generator(backend: str, model: Optional[str] = None) -> FrameGenerator:
    try:
        factory = GENERATOR_FACTORIES[backend]
    except KeyError:
        known = ", ".join(sorted(GENERATOR_FACTORIES))
        raise ValueError(f"Unknown frame backend {backend!r}. Known: {known}")
    return factory(model)


def _to_rgba(image: np.ndarray) -> np.ndarray:
    """Generative backends return BGR on a white-ish background; clean it.

    The luminance fallback in background removal handles low-saturation
    (silver/grey) frames.
    """
    if image.ndim == 3 and image.shape[2] == 4:
        return image
    return remove_background_array(image)


def generate_frame(
    corner_rgba: np.ndarray,
    spec: FrameSpec,
    backend: str = "mirror",
    model: Optional[str] = None,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    on_attempt: Optional[Callable[[int, Optional[str]], None]] = None,
) -> FrameResult:
    """Generate a frame and gate it through measurement.

    Generative backends get up to ``max_attempts`` tries — attempt 2
    re-prompts with the measurement failure appended, attempt 3 lets the
    backend switch size/aspect parameters — then fall back to the
    deterministic mirror backend. The mirror backend itself is measured
    but returned regardless (it is the fallback of last resort).

    Args:
        corner_rgba: Background-removed corner scan (BGRA).
        spec: Target frame geometry.
        on_attempt: Progress hook called as ``(attempt, feedback)``.
    """
    generator = get_generator(backend, model)
    model_name = getattr(generator, "model", None)

    attempts = 1 if backend == "mirror" else max_attempts
    feedback: Optional[str] = None
    for attempt in range(1, attempts + 1):
        if on_attempt is not None:
            on_attempt(attempt, feedback)
        raw = generator.generate(corner_rgba, spec, attempt=attempt, feedback=feedback)
        rgba = _to_rgba(raw)
        measurement = measure_frame(
            rgba,
            target_inner_aspect=spec.inner_aspect,
            target_outer_aspect=spec.outer_aspect,
        )
        if measurement.passed or backend == "mirror":
            return FrameResult(
                rgba=rgba,
                backend=backend,
                model=model_name,
                attempts=attempt,
                measurement=measurement,
            )
        feedback = measurement.reason

    # Retries exhausted: deterministic mirror fallback.
    mirror_result = generate_frame(corner_rgba, spec, backend="mirror")
    return FrameResult(
        rgba=mirror_result.rgba,
        backend=backend,
        model=model_name,
        attempts=attempts,
        measurement=mirror_result.measurement,
        fell_back=True,
    )


__all__ = [
    "FrameGenerator",
    "FrameResult",
    "FrameSpec",
    "GENERATOR_FACTORIES",
    "generate_frame",
    "get_generator",
]
