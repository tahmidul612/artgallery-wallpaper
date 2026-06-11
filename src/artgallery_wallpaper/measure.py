"""Deterministic frame measurement from an RGBA frame image.

Pure OpenCV over the alpha channel — no randomness. Used as the quality gate
for generated frames and as a standalone CLI for debugging.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import typer
from rich.console import Console

ALPHA_THRESHOLD = 8
RECTANGULARITY_MIN = 0.85
# Entablature-style frames (e.g. the bundled Sansovinesque corner) have a
# legitimately ~1.6x heavier top rail; lopsided generated openings typically
# exceed 2x, so 1.8 keeps the gate useful without rejecting real styles.
BORDER_UNIFORMITY_MAX = 1.8
ASPECT_TOLERANCE = 0.05


@dataclass
class Box:
    x: int
    y: int
    width: int
    height: int

    @property
    def aspect(self) -> float:
        return self.width / self.height


@dataclass
class FrameMeasurement:
    """Result of measuring a frame image; ``passed`` is the retry-loop gate."""

    outer: Box
    inner: Optional[Box]
    #: Median structural border width per side (left/right/top/bottom, px).
    #: Robust to ornament protruding beyond the rails (e.g. crests), unlike
    #: a plain outer-bbox minus inner-bbox difference.
    borders: Optional[dict[str, int]]
    passed: bool
    reason: Optional[str] = None

    @property
    def inner_aspect(self) -> Optional[float]:
        return self.inner.aspect if self.inner else None


def _fail(outer: Box, reason: str, inner: Optional[Box] = None) -> FrameMeasurement:
    return FrameMeasurement(
        outer=outer, inner=inner, borders=None, passed=False, reason=reason
    )


def _median_borders(alpha: np.ndarray, inner: Box) -> dict[str, int]:
    """Per-side median border widths, sampled along the central 80% of the
    opening span so corner blocks and protruding ornament don't skew them."""
    opaque = alpha > 0
    height, width = opaque.shape

    x_lo = inner.x + inner.width // 10
    x_hi = inner.x + inner.width - inner.width // 10
    y_lo = inner.y + inner.height // 10
    y_hi = inner.y + inner.height - inner.height // 10

    tops, bottoms, lefts, rights = [], [], [], []
    for x in range(x_lo, x_hi):
        rows = np.nonzero(opaque[: inner.y, x])[0]
        if len(rows):
            tops.append(inner.y - int(rows.min()))
        rows = np.nonzero(opaque[inner.y + inner.height :, x])[0]
        if len(rows):
            bottoms.append(int(rows.max()) + 1)
    for y in range(y_lo, y_hi):
        cols = np.nonzero(opaque[y, : inner.x])[0]
        if len(cols):
            lefts.append(inner.x - int(cols.min()))
        cols = np.nonzero(opaque[y, inner.x + inner.width :])[0]
        if len(cols):
            rights.append(int(cols.max()) + 1)

    return {
        "left": int(np.median(lefts)) if lefts else 0,
        "top": int(np.median(tops)) if tops else 0,
        "right": int(np.median(rights)) if rights else 0,
        "bottom": int(np.median(bottoms)) if bottoms else 0,
    }


def aspect_within_tolerance(
    actual: float, target: float, tolerance: float = ASPECT_TOLERANCE
) -> bool:
    return abs(actual / target - 1.0) <= tolerance


def measure_frame(
    rgba: np.ndarray,
    *,
    target_inner_aspect: Optional[float] = None,
    target_outer_aspect: Optional[float] = None,
    tolerance: float = ASPECT_TOLERANCE,
    rectangularity_min: float = RECTANGULARITY_MIN,
    border_uniformity_max: float = BORDER_UNIFORMITY_MAX,
) -> FrameMeasurement:
    """Measure outer bounds, inner opening, and per-side borders of a frame.

    Args:
        rgba: HxWx4 array; the alpha channel defines the frame silhouette.
        target_inner_aspect: Expected opening aspect (artwork W/H), optional.
        target_outer_aspect: Expected outer aspect, optional.
        tolerance: Relative aspect tolerance (0.05 = ±5%).

    Returns:
        FrameMeasurement with ``passed=False`` and a human-readable
        ``reason`` on any failed check.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("measure_frame expects an HxWx4 RGBA/BGRA array")

    alpha = (rgba[:, :, 3] > ALPHA_THRESHOLD).astype(np.uint8) * 255

    contours, _ = cv2.findContours(alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _fail(Box(0, 0, 0, 0), "no opaque pixels found")

    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    outer = Box(x, y, w, h)

    bbox_area = float(w * h)
    if bbox_area <= 0:
        return _fail(outer, "degenerate outer bounding box")
    rectangularity = cv2.contourArea(contour) / bbox_area
    if rectangularity < rectangularity_min:
        return _fail(
            outer,
            f"not a clean rectangular frame (rectangularity "
            f"{rectangularity:.2f} < {rectangularity_min})",
        )

    # Holes inside the outer silhouette: filled outer contour minus the alpha
    # mask. The hole containing the bbox centroid is the frame opening.
    filled = np.zeros_like(alpha)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    holes = cv2.bitwise_and(filled, cv2.bitwise_not(alpha))

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(holes)
    cx, cy = x + w // 2, y + h // 2
    centroid_label = int(labels[cy, cx])
    if centroid_label == 0 or holes[cy, cx] == 0:
        return _fail(outer, "no opening detected at frame center")

    ix = int(stats[centroid_label, cv2.CC_STAT_LEFT])
    iy = int(stats[centroid_label, cv2.CC_STAT_TOP])
    iw = int(stats[centroid_label, cv2.CC_STAT_WIDTH])
    ih = int(stats[centroid_label, cv2.CC_STAT_HEIGHT])
    inner = Box(ix, iy, iw, ih)

    borders = _median_borders(alpha, inner)
    thinnest = min(borders.values())
    if thinnest <= 0:
        return _fail(outer, "opening touches the outer edge", inner)
    uniformity = max(borders.values()) / thinnest
    if uniformity > border_uniformity_max:
        return _fail(
            outer,
            f"borders too uneven ({uniformity:.2f}x > "
            f"{border_uniformity_max}x): {borders}",
            inner,
        )

    if target_inner_aspect is not None and not aspect_within_tolerance(
        inner.aspect, target_inner_aspect, tolerance
    ):
        return FrameMeasurement(
            outer=outer,
            inner=inner,
            borders=borders,
            passed=False,
            reason=(
                f"opening aspect {inner.aspect:.3f} outside ±{tolerance:.0%} "
                f"of target {target_inner_aspect:.3f}"
            ),
        )

    if target_outer_aspect is not None and not aspect_within_tolerance(
        outer.aspect, target_outer_aspect, tolerance
    ):
        return FrameMeasurement(
            outer=outer,
            inner=inner,
            borders=borders,
            passed=False,
            reason=(
                f"outer aspect {outer.aspect:.3f} outside ±{tolerance:.0%} "
                f"of target {target_outer_aspect:.3f}"
            ),
        )

    return FrameMeasurement(outer=outer, inner=inner, borders=borders, passed=True)


def parse_aspect(value: str) -> float:
    """Parse ``W:H`` (e.g. ``4:3``) or a plain float string into a ratio."""
    if ":" in value:
        w_str, h_str = value.split(":")
        return float(w_str) / float(h_str)
    return float(value)


def measure_command(
    frame_path: Path = typer.Argument(..., exists=True, readable=True),
    target_aspect: Optional[str] = typer.Option(
        None, "--target-aspect", help="Expected opening aspect, e.g. 4:3"
    ),
) -> None:
    """Measure a frame image and report inner/outer boxes and borders."""
    console = Console()
    rgba = cv2.imread(str(frame_path), cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        console.print("[red]Input must be an RGBA image (run remove-bg first).[/red]")
        raise typer.Exit(1)

    target = parse_aspect(target_aspect) if target_aspect else None
    result = measure_frame(rgba, target_inner_aspect=target)

    o = result.outer
    console.print(
        f"outer:  {o.width}x{o.height} at ({o.x},{o.y}) aspect {o.aspect:.3f}"
    )
    if result.inner:
        i = result.inner
        console.print(
            f"inner:  {i.width}x{i.height} at ({i.x},{i.y}) aspect {i.aspect:.3f}"
        )
    if result.borders:
        console.print(f"borders: {result.borders}")
    if result.passed:
        console.print("[green]PASS[/green]")
    else:
        console.print(f"[red]FAIL[/red] {result.reason}")
        raise typer.Exit(2)
