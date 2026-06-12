"""Pipeline configuration: resolution presets, seeds, and API-key handling."""

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()

REFERENCE_PPI = 109.0  # 27" 1440p — typography is sized relative to this

#: Wallpaper resolution -> (diagonal inches, pixels per inch).
RESOLUTION_PRESETS: dict[tuple[int, int], tuple[float, float]] = {
    (3440, 1440): (34.0, 110.0),
    (2560, 1440): (27.0, 109.0),
    (3840, 2160): (27.0, 163.0),
    (1920, 1080): (24.0, 92.0),
    (5120, 1440): (49.0, 109.0),
}

DEFAULT_RESOLUTION = (2560, 1440)


def ppi_for(
    resolution: tuple[int, int], screen_size_inches: Optional[float] = None
) -> float:
    """Pixels-per-inch for a resolution, from the preset table or a diagonal.

    Explicit ``screen_size_inches`` wins; unknown resolutions without a size
    assume the 109 ppi reference.
    """
    width, height = resolution
    if screen_size_inches is not None and screen_size_inches > 0:
        diagonal_px = (width**2 + height**2) ** 0.5
        return diagonal_px / screen_size_inches
    preset = RESOLUTION_PRESETS.get((width, height))
    if preset is not None:
        return preset[1]
    return REFERENCE_PPI


def parse_resolution(value: str) -> tuple[int, int]:
    """Parse a ``WxH`` string like ``3440x1440``."""
    try:
        w_str, h_str = value.lower().replace("×", "x").split("x")
        width, height = int(w_str), int(h_str)
    except ValueError:
        raise ValueError(f"Invalid resolution {value!r}; expected WxH, e.g. 3440x1440")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid resolution {value!r}; dimensions must be positive")
    return width, height


def derive_seed(artwork_path: "str | Path", user_seed: int = 0) -> int:
    """Deterministic layout/effects seed from artwork filename + user seed."""
    name = Path(artwork_path).name
    digest = hashlib.sha256(f"{name}:{user_seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


class MissingAPIKeyError(RuntimeError):
    def __init__(self, env_vars: list[str], purpose: str):
        self.env_vars = env_vars
        self.purpose = purpose
        super().__init__(f"Missing API key for {purpose}: set {' or '.join(env_vars)}")


#: Backend / service name -> accepted environment variables, first match wins.
API_KEY_ENV = {
    "openai": ["OPENAI_API_KEY"],
    "google": ["GOOGLE_API_KEY", "GEMINI_API_KEY"],
}


def get_api_key(service: str, *, purpose: Optional[str] = None) -> str:
    """Read the API key for a service from the environment.

    Raises:
        MissingAPIKeyError: if no accepted environment variable is set.
    """
    env_vars = API_KEY_ENV[service]
    for var in env_vars:
        value = os.environ.get(var)
        if value:
            return value
    raise MissingAPIKeyError(env_vars, purpose or service)


def print_missing_key_panel(error: MissingAPIKeyError, console: Console) -> None:
    console.print(
        Panel(
            f"[bold red]Missing API key[/bold red] for [bold]{error.purpose}[/bold].\n"
            f"Set [bold cyan]{'[/bold cyan] or [bold cyan]'.join(error.env_vars)}"
            f"[/bold cyan] in your environment and retry.",
            title="API key required",
            border_style="red",
        )
    )


@dataclass
class PipelineConfig:
    """Everything the wallpaper pipeline needs to run for one artwork."""

    artwork_path: Path
    frame_path: Optional[Path] = None  # None -> bundled default corner
    backend: str = "mirror"
    model: Optional[str] = None  # backend-specific default applied downstream
    metadata_model: str = "gpt-5.4"
    resolution: tuple[int, int] = DEFAULT_RESOLUTION
    screen_size_inches: Optional[float] = None
    side: str = "auto"  # auto | left | right
    wall_color: Optional[str] = None  # palette name; None -> auto selection
    border_ratio: float = 0.12
    user_seed: int = 0
    output_dir: Path = field(default_factory=lambda: Path("output"))
    keep_intermediates: bool = False

    @property
    def ppi(self) -> float:
        return ppi_for(self.resolution, self.screen_size_inches)

    @property
    def seed(self) -> int:
        return derive_seed(self.artwork_path, self.user_seed)


def assets_dir() -> Path:
    """Repo-bundled assets shipped inside the package."""
    return Path(__file__).resolve().parent / "assets"
