"""Shared frame-generation contracts."""

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np

from artgallery_wallpaper.measure import FrameMeasurement


@dataclass(frozen=True)
class FrameSpec:
    """Target frame geometry: opening matches the artwork exactly."""

    inner_width: int
    inner_height: int
    border_ratio: float = 0.12
    style_hint: str = ""

    @property
    def border_px(self) -> int:
        return max(
            1, round(self.border_ratio * min(self.inner_width, self.inner_height))
        )

    @property
    def outer_width(self) -> int:
        return self.inner_width + 2 * self.border_px

    @property
    def outer_height(self) -> int:
        return self.inner_height + 2 * self.border_px

    @property
    def inner_aspect(self) -> float:
        return self.inner_width / self.inner_height

    @property
    def outer_aspect(self) -> float:
        return self.outer_width / self.outer_height


@dataclass
class FrameResult:
    """A generated frame plus provenance for logging and intermediates."""

    rgba: np.ndarray  # HxWx4, transparent background, opening cut out
    backend: str
    model: Optional[str] = None
    attempts: int = 1
    measurement: Optional[FrameMeasurement] = None
    fell_back: bool = False  # generative attempts exhausted -> mirror result


@runtime_checkable
class FrameGenerator(Protocol):
    """A frame backend turns a corner scan + spec into a full frame image.

    ``feedback`` carries the previous attempt's measurement failure so
    generative backends can re-prompt; deterministic backends ignore it.
    """

    name: str

    def generate(
        self,
        corner_rgba: np.ndarray,
        spec: FrameSpec,
        *,
        attempt: int = 1,
        feedback: Optional[str] = None,
    ) -> np.ndarray: ...
