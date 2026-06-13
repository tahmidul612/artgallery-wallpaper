# Usage guide

Task-oriented recipes for everyday use. Each section solves one specific
problem. For a complete list of commands and flags, see the
[CLI reference](cli-reference.md).

## Generate wallpapers in a batch

Pass multiple files (or a glob) to process them in one run:

```bash
uv run artgallery-wallpaper generate ~/Pictures/art/*.jpg --output ~/Pictures/wallpapers
```

Each artwork is processed independently, so one failure does not stop the rest.

## Match your screen resolution

```bash
uv run artgallery-wallpaper generate my-artwork.jpg --resolution 3840x2160
```

Known presets are PPI-aware, so placard text keeps its physical size across
screen sizes. For an unusual resolution, also pass your screen diagonal so text
scales correctly:

```bash
uv run artgallery-wallpaper generate my-artwork.jpg \
    --resolution 5120x1440 --screen-size 49
```

## Choose which side the painting hangs on

By default the side is chosen deterministically per artwork. Force it with:

```bash
uv run artgallery-wallpaper generate my-artwork.jpg --side right
```

Valid values are `auto`, `left`, and `right`.

## Pick or supply a frame

The project bundles several real museum frame-corner scans under
`src/artgallery_wallpaper/assets/frames/corners/`. Choose one explicitly:

```bash
uv run artgallery-wallpaper generate my-artwork.jpg \
    --frame src/artgallery_wallpaper/assets/frames/corners/Cassetta_frame_MET_86AP_FRTS17R1.jpg
```

You can also pass your own image to `--frame`. It may be either a **corner scan**
(the frame is rebuilt from it) or a **complete frame** with a matching opening
(generation is skipped and the frame is used as-is).

## Choosing a frame backend

The `--backend` option selects how the frame is built:

| Backend | Description | Requirement |
| --- | --- | --- |
| `mirror` *(default)* | Rebuilds a full frame from a corner scan. Offline and deterministic. | none |
| `openai` | Completes the corner into a full frame using OpenAI image models. | `OPENAI_API_KEY` |
| `google` | Generates a frame with Google Gemini image models. | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| `local` | Repairs the rebuilt frame's seams with a local SDXL model. | `uv sync --extra local` and a CUDA GPU |

Example:

```bash
uv run artgallery-wallpaper generate my-artwork.jpg --backend openai
```

Override the model a backend uses with `--model`, for example
`--backend openai --model gpt-image-2`. Every generated frame must pass a
measurement check; if a generative backend fails three times, the pipeline
automatically falls back to the offline `mirror` reconstruction.

## Configuring API keys

API keys are only needed for optional features (museum metadata and the cloud
frame backends). The default workflow needs none.

1. Copy the example environment file:

   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and fill in the keys you have:

   | Variable | Used for |
   | --- | --- |
   | `OPENAI_API_KEY` | Artwork metadata and the `openai` frame backend |
   | `GOOGLE_API_KEY` or `GEMINI_API_KEY` | The `google` frame backend |
   | `HF_TOKEN` | Optional Hugging Face token for the `local` backend |

`.env` is gitignored — never commit real keys.

## Caption wallpapers with real artwork metadata

With `OPENAI_API_KEY` set, each artwork is identified and the placard shows the
artist, title, year, period, and a short description. Results are cached under
`~/.cache/artgallery-wallpaper/metadata/`, so repeat runs are fast and free.

Inspect or refresh the metadata for a single image without rendering a wallpaper:

```bash
uv run artgallery-wallpaper metadata my-artwork.jpg
uv run artgallery-wallpaper metadata my-artwork.jpg --refresh
```

Without a key, the pipeline renders a placeholder placard instead.

## Work with the wall color palette

The wall color is chosen automatically from the artwork's colors. To see the
full palette or which color a piece selects:

```bash
uv run artgallery-wallpaper palette show
uv run artgallery-wallpaper palette pick my-artwork.jpg --show
```

Override the automatic choice during generation:

```bash
uv run artgallery-wallpaper generate my-artwork.jpg --wall-color "Velvet Charcoal"
```

## Remove a frame's background

The background-removal step is also available on its own — useful for preparing a
new corner scan. It outputs transparent `.no_bg.png` files:

```bash
uv run artgallery-wallpaper remove-bg --image-path my-frame.jpg
```

Process a whole folder with `--batch`:

```bash
uv run artgallery-wallpaper remove-bg --image-path assets/frames/corners --batch
```

When the subject is low-saturation (for example a silver frame), a luminance
fallback kicks in automatically.

## Inspect a frame's measurements

Run the measurement gate by itself to check whether a frame image is usable:

```bash
uv run artgallery-wallpaper measure my-frame.png
```

## Keep debug intermediates

To save the intermediate frame, framed-artwork, and text-layer images alongside
the final wallpaper:

```bash
uv run artgallery-wallpaper generate my-artwork.jpg --keep-intermediates
```
