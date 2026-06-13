# CLI reference

Complete reference for the `artgallery-wallpaper` command-line interface. Run any
command with `--help` to see its options in the terminal:

```bash
uv run artgallery-wallpaper --help
uv run artgallery-wallpaper generate --help
```

## Commands

| Command | Purpose |
| --- | --- |
| `generate ART...` | Run the full pipeline and produce wallpaper PNG(s) from one or more artworks. |
| `remove-bg` | Remove an image's background with HSV masking (with a luminance fallback for silver or grey frames). |
| `measure FRAME` | Run the frame measurement gate on a frame image and report the result. |
| `metadata ART` | Fetch and cache museum-placard metadata for an artwork via OpenAI. |
| `palette show` | Render the wall-color palette as a swatch table. |
| `palette pick ART` | Show which wall color an artwork selects. |

## `generate`

Run the full pipeline: artwork(s) → wallpaper PNG(s).

```bash
uv run artgallery-wallpaper generate ART... [OPTIONS]
```

### Options

| Option | Default | Description |
| --- | --- | --- |
| `--frame PATH` | bundled corner | Corner scan **or** complete frame image. A full frame with a matching opening skips generation. |
| `--backend NAME` | `mirror` | Frame backend: `mirror`, `local`, `openai`, or `google`. |
| `--model NAME` | per backend | Backend-specific model override. |
| `--metadata-model NAME` | `gpt-5.4` | Model used for the metadata fetch. |
| `--resolution WxH` | `2560x1440` | Output size. Known presets are PPI-aware so text keeps its physical size. |
| `--screen-size IN` | from preset | Screen diagonal in inches, for resolutions without a known preset. |
| `--side VALUE` | `auto` | Which half the artwork hangs on: `auto`, `left`, or `right`. |
| `--wall-color NAME` | auto | Override the automatic palette selection. |
| `--border-ratio N` | `0.12` | Frame border thickness relative to the artwork's short side. |
| `--seed N` | `0` | Seed for layout and effects. |
| `--output DIR` | `output` | Output directory. |
| `--keep-intermediates` | off | Also save the frame, framed-artwork, and text-layer PNGs. |
| `-v` / `-vv` | off | `-v` prints per-stage detail; `-vv` adds debug output and intermediates. |
| `-q` | off | Print errors only. |

## `remove-bg`

Remove an image's background, writing transparent `.no_bg.png` output.

```bash
uv run artgallery-wallpaper remove-bg --image-path PATH [OPTIONS]
```

### Options

| Option | Default | Description |
| --- | --- | --- |
| `--image-path PATH` | required | Image file, or a folder when used with `--batch`. |
| `--batch` | off | Process every image in the given folder. |
| `--output-path PATH` | next to input | Where to write the output. |
| `--saturation-threshold N` | `40` | HSV saturation cutoff for the background mask. |
| `--open-kernel-size N` | `3` | Morphological opening kernel size. |
| `--close-kernel-size N` | `7` | Morphological closing kernel size. |

## `measure`

Run the frame measurement gate on a frame image.

```bash
uv run artgallery-wallpaper measure FRAME [--target-aspect W:H]
```

| Option | Description |
| --- | --- |
| `FRAME` | Path to the frame image to measure. |
| `--target-aspect W:H` | Aspect ratio to validate the opening against. |

## `metadata`

Fetch and cache museum-placard metadata for an artwork.

```bash
uv run artgallery-wallpaper metadata ART [--refresh]
```

| Option | Description |
| --- | --- |
| `ART` | Path to the artwork image. |
| `--refresh` | Ignore any cached result and fetch again. |

Requires `OPENAI_API_KEY`. Results are cached under
`~/.cache/artgallery-wallpaper/metadata/`, keyed by image content.

## `palette`

Inspect the wall-color palette.

```bash
uv run artgallery-wallpaper palette show
uv run artgallery-wallpaper palette pick ART [--show]
```

| Subcommand | Description |
| --- | --- |
| `show` | Render the full palette as a swatch table. |
| `pick ART` | Print the wall color the artwork selects. `--show` lists the scores for all colors. |

## Exit behavior

In a batch `generate` run, each artwork is processed independently — a failure on
one image is reported but does not stop the others.
