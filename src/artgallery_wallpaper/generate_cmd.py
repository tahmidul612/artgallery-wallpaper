"""The ``generate`` command: batch artworks through the pipeline with
Rich stage progress and verbosity levels."""

import time
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from artgallery_wallpaper.config import (
    DEFAULT_RESOLUTION,
    MissingAPIKeyError,
    PipelineConfig,
    parse_resolution,
    print_missing_key_panel,
)
from artgallery_wallpaper.pipeline import STAGES, run_pipeline


def generate_command(
    art_paths: List[Path] = typer.Argument(
        ..., exists=True, readable=True, help="Artwork image(s)"
    ),
    frame: Optional[Path] = typer.Option(
        None, "--frame", exists=True, help="Corner or full-frame image"
    ),
    backend: str = typer.Option(
        "mirror", "--backend", help="mirror | local | openai | google"
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="Backend-specific model override"
    ),
    metadata_model: str = typer.Option("gpt-5.4", "--metadata-model"),
    resolution: str = typer.Option("2560x1440", "--resolution", help="WxH"),
    screen_size: Optional[float] = typer.Option(
        None, "--screen-size", help="Screen diagonal in inches"
    ),
    side: str = typer.Option("auto", "--side", help="auto | left | right"),
    wall_color: Optional[str] = typer.Option(
        None, "--wall-color", help="Palette color name (default: auto)"
    ),
    border_ratio: float = typer.Option(0.12, "--border-ratio"),
    seed: int = typer.Option(0, "--seed", help="Layout/effects seed override"),
    output: Path = typer.Option(Path("output"), "--output", help="Output directory"),
    keep_intermediates: bool = typer.Option(False, "--keep-intermediates"),
    verbose: int = typer.Option(
        0, "--verbose", "-v", count=True, help="-v details, -vv debug + intermediates"
    ),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Errors only"),
) -> None:
    """Generate gallery-wall wallpapers from artwork images."""
    console = Console(quiet=quiet)
    try:
        res = parse_resolution(resolution)
    except ValueError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(2)
    if res == (0, 0):
        res = DEFAULT_RESOLUTION

    failures = 0
    start = time.monotonic()
    columns = [
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
    ]
    if len(art_paths) > 1:
        columns.append(TimeRemainingColumn())

    with Progress(*columns, console=console, disable=quiet) as progress:
        batch = progress.add_task("batch", total=len(art_paths) * len(STAGES))
        for art_path in art_paths:
            config = PipelineConfig(
                artwork_path=art_path,
                frame_path=frame,
                backend=backend,
                model=model,
                metadata_model=metadata_model,
                resolution=res,
                screen_size_inches=screen_size,
                side=side,
                wall_color=wall_color,
                border_ratio=border_ratio,
                user_seed=seed,
                output_dir=output,
                keep_intermediates=keep_intermediates or verbose >= 2,
            )

            def on_stage(name: str, _art=art_path) -> None:
                progress.update(batch, description=f"{_art.name}: {name}", advance=1)

            try:
                run = run_pipeline(config, console=console, on_stage=on_stage)
            except MissingAPIKeyError as error:
                print_missing_key_panel(error, console)
                failures += 1
                continue
            except Exception as error:
                console.print(f"[red]{art_path.name} failed:[/red] {error}")
                if verbose >= 2:
                    console.print_exception()
                failures += 1
                continue

            if verbose >= 1:
                fr = run.frame_result
                m = fr.measurement if fr else None
                console.print(
                    f"[green]✓[/green] {run.wallpaper_path}  "
                    f"wall={run.wall_color_name} side={run.layout.side} "
                    f"backend={fr.backend if fr else '-'}"
                    + (f" attempts={fr.attempts}" if fr else "")
                    + (
                        " [yellow](mirror fallback)[/yellow]"
                        if fr and fr.fell_back
                        else ""
                    )
                )
                if verbose >= 1 and m and m.borders:
                    console.print(
                        f"  measured inner {m.inner.width}x{m.inner.height} "
                        f"outer {m.outer.width}x{m.outer.height} borders {m.borders}"
                    )
            elif not quiet:
                console.print(f"[green]✓[/green] {run.wallpaper_path}")

    if not quiet:
        elapsed = time.monotonic() - start
        done = len(art_paths) - failures
        console.print(
            f"{done}/{len(art_paths)} wallpaper(s) in {elapsed:.1f}s"
            + (f", [red]{failures} failed[/red]" if failures else "")
        )
    if failures:
        raise typer.Exit(1)
