"""Artwork metadata fetching via the OpenAI Responses API.

The artwork image (plus its filename as a hint) is sent to a multimodal
model with the hosted ``web_search`` tool and a strict JSON schema; results
are cached as JSON keyed by the image file's content hash. Without an API
key the pipeline degrades gracefully to a placeholder placard.
"""

import base64
import hashlib
import json
import mimetypes
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from artgallery_wallpaper.config import (
    MissingAPIKeyError,
    get_api_key,
    print_missing_key_panel,
)
from artgallery_wallpaper.typography import PlacardText, placeholder_placard

DEFAULT_MODEL = "gpt-5.4"

METADATA_SCHEMA = {
    "type": "object",
    "properties": {
        "artist": {"type": "string", "description": "Artist's full name"},
        "title": {"type": "string", "description": "Title of the artwork"},
        "year": {"type": "string", "description": "Year(s) of creation"},
        "artist_dates": {
            "type": "string",
            "description": "Nationality and life dates, e.g. 'French, 1840-1926'",
        },
        "period": {
            "type": "string",
            "description": "Art-historical movement or period",
        },
        "description": {
            "type": "string",
            "description": "Curatorial description of the work, at most 80 words",
        },
    },
    "required": ["artist", "title", "year", "artist_dates", "period", "description"],
    "additionalProperties": False,
}

PROMPT = (
    "Identify this artwork and return museum-placard metadata. The source "
    "filename is {filename!r} (it may contain the title and a museum "
    "accession number). Use web search to verify the artist's dates, the "
    "exact title and year, and write a factual curatorial description of "
    "at most 80 words. If you cannot identify the work with confidence, "
    "derive a plausible title from the filename, use 'Unknown Artist', and "
    "leave year/dates/period empty rather than guessing."
)


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "artgallery-wallpaper" / "metadata"


def _cache_key(artwork_path: Path) -> str:
    return hashlib.sha256(artwork_path.read_bytes()).hexdigest()[:24]


def _image_data_url(artwork_path: Path) -> str:
    mime = mimetypes.guess_type(artwork_path.name)[0] or "image/jpeg"
    payload = base64.b64encode(artwork_path.read_bytes()).decode()
    return f"data:{mime};base64,{payload}"


def _call_openai(artwork_path: Path, model: str, api_key: str) -> dict:
    """One Responses API call; isolated for testability."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        tools=[{"type": "web_search"}],
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": PROMPT.format(filename=artwork_path.name),
                    },
                    {
                        "type": "input_image",
                        "image_url": _image_data_url(artwork_path),
                    },
                ],
            }
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "artwork_metadata",
                "schema": METADATA_SCHEMA,
                "strict": True,
            }
        },
    )
    return json.loads(response.output_text)


def fetch_metadata(
    artwork_path: "str | Path",
    *,
    model: str = DEFAULT_MODEL,
    refresh: bool = False,
    cache_dir: Optional[Path] = None,
    console: Optional[Console] = None,
) -> PlacardText:
    """Fetch (or load cached) placard metadata for an artwork.

    Degrades to :func:`placeholder_placard` with a warning when no API key
    is configured or the request fails.
    """
    console = console or Console()
    artwork_path = Path(artwork_path)
    cache_dir = cache_dir or default_cache_dir()
    cache_file = cache_dir / f"{_cache_key(artwork_path)}.json"

    if cache_file.exists() and not refresh:
        data = json.loads(cache_file.read_text())
        return PlacardText(**data)

    try:
        api_key = get_api_key("openai", purpose="artwork metadata fetch")
    except MissingAPIKeyError as error:
        print_missing_key_panel(error, console)
        console.print("[yellow]Falling back to placeholder placard text.[/yellow]")
        return placeholder_placard(artwork_path)

    try:
        data = _call_openai(artwork_path, model, api_key)
    except Exception as error:  # network/API errors must not kill the run
        console.print(f"[red]Metadata fetch failed:[/red] {error}")
        console.print("[yellow]Falling back to placeholder placard text.[/yellow]")
        return placeholder_placard(artwork_path)

    fields = {k: data.get(k, "") for k in PlacardText.__dataclass_fields__}
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(fields, indent=2) + "\n")
    return PlacardText(**fields)


def metadata_command(
    art_path: Path = typer.Argument(..., exists=True, readable=True),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore the cache"),
    model: str = typer.Option(DEFAULT_MODEL, "--model"),
) -> None:
    """Fetch and display placard metadata for an artwork."""
    console = Console()
    placard = fetch_metadata(art_path, model=model, refresh=refresh, console=console)
    for field in PlacardText.__dataclass_fields__:
        console.print(f"[bold]{field}:[/bold] {getattr(placard, field)}")
