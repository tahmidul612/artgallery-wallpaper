"""Root Typer application; subcommands are wired here."""

import typer

from artgallery_wallpaper.background_removal import remove_background
from artgallery_wallpaper.generate_cmd import generate_command
from artgallery_wallpaper.measure import measure_command
from artgallery_wallpaper.metadata import metadata_command
from artgallery_wallpaper.palette import app as palette_app

app = typer.Typer(
    help="Generate framed gallery-wall desktop wallpapers from artwork.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Generate framed gallery-wall desktop wallpapers from artwork."""


app.command("generate")(generate_command)
app.command("remove-bg")(remove_background)
app.add_typer(palette_app, name="palette")
app.command("measure")(measure_command)
app.command("metadata")(metadata_command)


if __name__ == "__main__":
    app()
