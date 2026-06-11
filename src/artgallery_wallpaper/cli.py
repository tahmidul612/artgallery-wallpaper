"""Root Typer application; subcommands are wired here."""

import typer

from artgallery_wallpaper.background_removal import remove_background

app = typer.Typer(
    help="Generate framed gallery-wall desktop wallpapers from artwork.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Generate framed gallery-wall desktop wallpapers from artwork."""


app.command("remove-bg")(remove_background)


if __name__ == "__main__":
    app()
