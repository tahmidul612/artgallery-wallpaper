"""Pipeline orchestrator: artwork in, gallery-wall wallpaper out.

Stage sequence per artwork:
metadata -> frame (generate or accept full-frame input) -> measure gate
-> inlay -> palette -> typography -> compose -> save PNG.

Everything downstream of the frame PNG is deterministic for a given seed;
artwork pixels are decoded once, only ever downscaled (LANCZOS), and the
final save is PNG.
"""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from rich.console import Console

from artgallery_wallpaper.background_removal import remove_background_array
from artgallery_wallpaper.compose import (
    ART_HEIGHT_RATIO,
    Layout,
    compose_wallpaper,
    plan_layout,
)
from artgallery_wallpaper.config import PipelineConfig, assets_dir
from artgallery_wallpaper.framegen import FrameResult, FrameSpec, generate_frame
from artgallery_wallpaper.inlay import inlay_artwork
from artgallery_wallpaper.measure import measure_frame
from artgallery_wallpaper.metadata import fetch_metadata
from artgallery_wallpaper.palette import get_wall_color, pick_wall_color
from artgallery_wallpaper.typography import (
    PlacardText,
    placeholder_placard,
    render_text_layer,
)

#: Generate frames at this multiple of their final wallpaper size, so the
#: frame is only ever downscaled into place.
GENERATION_SUPERSAMPLE = 2.0

STAGES = ("metadata", "frame", "measure", "inlay", "wall", "text", "compose")


def default_corner_path() -> Path:
    return assets_dir() / "frames" / "default_corner.jpg"


def list_bundled_corners() -> list[Path]:
    corners_dir = assets_dir() / "frames" / "corners"
    if corners_dir.is_dir():
        corners = sorted(corners_dir.glob("*.jpg"))
        if corners:
            return corners
    return [default_corner_path()]


def pick_corner(seed: int) -> Path:
    corners = list_bundled_corners()
    return random.Random(seed).choice(corners)


@dataclass
class PipelineRun:
    """Everything produced for one artwork (for logging/intermediates)."""

    wallpaper_path: Path
    frame_result: Optional[FrameResult]
    wall_color_name: str
    layout: Layout
    placard: PlacardText


def derive_frame_spec(art_w: int, art_h: int, config: PipelineConfig) -> FrameSpec:
    """Frame geometry: opening matches the artwork, sized for the wallpaper.

    The frame's final height is ~``ART_HEIGHT_RATIO`` of the wallpaper;
    generation happens at a supersample of that, capped at the artwork's
    native size (the artwork is never upscaled into the opening).
    """
    _, wallpaper_h = config.resolution
    final_outer_h = ART_HEIGHT_RATIO * wallpaper_h
    final_inner_h = final_outer_h / (1.0 + 2.0 * config.border_ratio)
    gen_inner_h = min(art_h, round(final_inner_h * GENERATION_SUPERSAMPLE))
    gen_inner_w = max(1, round(gen_inner_h * art_w / art_h))
    return FrameSpec(
        inner_width=gen_inner_w,
        inner_height=gen_inner_h,
        border_ratio=config.border_ratio,
    )


def prepare_frame(
    frame_image_bgr: np.ndarray,
    spec: FrameSpec,
    config: PipelineConfig,
    console: Console,
    on_attempt=None,
) -> FrameResult:
    """Corner scan -> generated frame; full-frame input -> used directly.

    A full-frame input (closed opening already present) skips generation:
    if its opening matches the artwork aspect within tolerance it is used
    as-is; otherwise the corner pipeline reconstructs from it.
    """
    rgba = remove_background_array(frame_image_bgr)
    existing = measure_frame(rgba, target_inner_aspect=spec.inner_aspect)
    if existing.inner is not None and existing.passed:
        console.print(
            "[dim]input is already a complete frame; skipping generation[/dim]"
        )
        return FrameResult(rgba=rgba, backend="input", model=None, measurement=existing)
    if existing.inner is not None and not existing.passed:
        # A complete frame with the wrong opening: corner-ize it (top-left
        # quadrant of its outer box) and rebuild — corners stay rigid, the
        # mirror construction re-tiles the rails to the new lengths.
        console.print(
            f"[yellow]full-frame input rejected ({existing.reason}); "
            f"rebuilding from its corner with the {config.backend} backend[/yellow]"
        )
        outer = existing.outer
        cx = outer.x + outer.width // 2
        cy = outer.y + outer.height // 2
        rgba = rgba[:cy, :cx]

    return generate_frame(
        rgba,
        spec,
        backend=config.backend,
        model=config.model,
        on_attempt=on_attempt,
    )


def run_pipeline(
    config: PipelineConfig,
    console: Optional[Console] = None,
    on_stage=None,
    fetch_placard: bool = True,
) -> PipelineRun:
    """Run the full pipeline for one artwork.

    Args:
        config: All knobs for this artwork.
        on_stage: Hook called with each stage name as it starts.
        fetch_placard: Set False to skip the metadata stage (placeholder
            text; used by tests and offline determinism checks).
    """
    console = console or Console()
    seed = config.seed

    def stage(name: str) -> None:
        if on_stage is not None:
            on_stage(name)

    stage("metadata")
    if fetch_placard:
        placard = fetch_metadata(
            config.artwork_path, model=config.metadata_model, console=console
        )
    else:
        placard = placeholder_placard(config.artwork_path)

    artwork = cv2.imread(str(config.artwork_path))
    if artwork is None:
        raise FileNotFoundError(f"Could not read artwork: {config.artwork_path}")
    art_h, art_w = artwork.shape[:2]

    stage("frame")
    spec = derive_frame_spec(art_w, art_h, config)
    corner_path = config.frame_path or pick_corner(seed)
    frame_image = cv2.imread(str(corner_path))
    if frame_image is None:
        raise FileNotFoundError(f"Could not read frame image: {corner_path}")

    attempts_log: list[str] = []

    def on_attempt(attempt: int, feedback: Optional[str]) -> None:
        if attempt > 1 and feedback:
            attempts_log.append(feedback)
            console.print(f"[yellow]frame attempt {attempt}: {feedback}[/yellow]")

    frame_result = prepare_frame(frame_image, spec, config, console, on_attempt)

    stage("measure")
    if frame_result.fell_back:
        console.print(
            "[yellow]generative backend exhausted retries; using the "
            "deterministic mirror fallback[/yellow]"
        )
    measurement = frame_result.measurement

    stage("inlay")
    framed = inlay_artwork(frame_result.rgba, artwork, measurement, seed=seed)

    stage("wall")
    if config.wall_color:
        wall = get_wall_color(config.wall_color)
    else:
        from PIL import Image

        # palette extraction wants RGB; reuse the already-decoded pixels
        wall, _ = pick_wall_color(Image.fromarray(artwork[..., ::-1]))

    stage("text")
    layout, _ = plan_layout(
        config.resolution[0],
        config.resolution[1],
        framed.shape[1],
        framed.shape[0],
        seed,
        config.side,
    )
    text_layer = render_text_layer(
        config.resolution, layout, config.ppi, placard, wall, seed
    )

    stage("compose")
    wallpaper, layout = compose_wallpaper(
        framed,
        wall,
        config.resolution,
        seed,
        side=layout.side,
        text_layer=text_layer,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(config.artwork_path).stem
    out_path = config.output_dir / f"{stem}.wallpaper.png"
    cv2.imwrite(str(out_path), wallpaper)

    if config.keep_intermediates:
        inter = config.output_dir / f"{stem}.intermediates"
        inter.mkdir(exist_ok=True)
        cv2.imwrite(str(inter / "frame.png"), frame_result.rgba)
        cv2.imwrite(str(inter / "framed_artwork.png"), framed)
        cv2.imwrite(str(inter / "text_layer.png"), text_layer)

    return PipelineRun(
        wallpaper_path=out_path,
        frame_result=frame_result,
        wall_color_name=wall.name,
        layout=layout,
        placard=placard,
    )
