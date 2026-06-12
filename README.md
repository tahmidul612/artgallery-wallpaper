# artgallery-wallpaper

> A python application that generates framed wallpapers from artwork

Turn any artwork image into a desktop wallpaper that looks like a painting hanging in a museum: an ornate frame is built from a real frame-corner scan, the artwork is inlaid with realistic depth and shadows, placed on a dark velvet gallery wall under a picture light, and captioned with museum-placard typography.

![Gallery wallpaper example](assets/docs/images/farmhouse_provence_wallpaper.png)

*Vincent van Gogh, Farmhouse in Provence, 1888 — generated with the mirror backend on a Cassetta frame corner scan, 2560×1440.*

## Quick start

```bash
uv sync
uv run artgallery-wallpaper generate assets/art/*.jpg
```

That's it — the default pipeline runs fully offline: the deterministic `mirror` frame backend reconstructs a complete frame from the bundled MET corner scan, and the same artwork + seed always produces the same wallpaper, byte for byte.

```bash
# pick your screen, a specific corner scan, and keep debug intermediates
uv run artgallery-wallpaper generate assets/art/farmhouse_in_provence_1970.17.34.jpg \
    --resolution 2560x1440 \
    --frame src/artgallery_wallpaper/assets/frames/corners/Cassetta_frame_MET_86AP_FRTS17R1.jpg \
    --backend mirror --side right
```

## How it works

```text
artwork ─► metadata fetch (OpenAI, cached) ──────────────┐
   ├─► frame generation (mirror|local|openai|google)     │
   │        └─► measurement gate ──fail──► retry ≤3 ─► mirror fallback
   ├─► inlay (artwork behind frame + rabbet shadow)      │
   ├─► palette pick (artwork colors ─► wall color)       │
   └─► wall render + spotlight + vignette + typography ──┴─► wallpaper.png
```

Every generated frame must pass a deterministic OpenCV **measurement gate**: outer rectangularity, a detectable opening, border uniformity, and opening/outer aspect within ±5% of the artwork. Generative backends get three attempts (failure reasons are fed back into the prompt) before the pipeline falls back to the mirror reconstruction.

## Frame backends

| Backend | What it does | Needs |
| ------- | ------------ | ----- |
| `mirror` *(default)* | Deterministic reconstruction: 4 mirrored corner copies + seam-blended rail tiling. Offline, instant, free. | nothing |
| `openai` | `images.edit` completes the corner into a full frame. Default model `gpt-image-1.5`; pass `--model gpt-image-2` for exact-size output. | `OPENAI_API_KEY` |
| `google` | Gemini image models (corner-conditioned; default `gemini-3-pro-image-preview`). `--model imagen-4.0-generate-001` is text-to-image only (cannot see the corner; lower fidelity). Google images carry an imperceptible SynthID watermark. | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| `local` | SDXL inpainting repairs only the mirror frame's rail seams, preserving the real scanned ornament. ~8 GB VRAM with fp16. | `uv sync --extra local`, a CUDA GPU |

## Commands

| Command | Purpose |
| ------- | ------- |
| `generate ART...` | Full pipeline: artwork(s) → wallpaper PNG(s) |
| `remove-bg --image-path PATH [--batch]` | HSV background removal (with luminance fallback for silver/grey frames) |
| `measure FRAME [--target-aspect W:H]` | Run the frame measurement gate standalone |
| `palette show` | Render the 20-color wall palette as a swatch table |
| `palette pick ART [--show]` | Show which wall color the artwork selects |
| `metadata ART [--refresh]` | Fetch/cache museum-placard metadata via OpenAI |

### `generate` options

| Option | Default | Description |
| ------ | ------- | ----------- |
| `--frame PATH` | bundled MET corner | Corner scan **or** complete frame image (full frames with a matching opening skip generation) |
| `--backend` | `mirror` | One of `mirror`, `local`, `openai`, `google` |
| `--model` | per backend | Backend-specific model override |
| `--metadata-model` | `gpt-5.4` | Responses API model for metadata |
| `--resolution WxH` | `2560x1440` | Output size; known presets are PPI-aware so text keeps its physical size |
| `--screen-size IN` | from preset | Screen diagonal for unknown resolutions |
| `--side` | `auto` | Artwork half: `auto` (seeded), `left`, or `right` |
| `--wall-color NAME` | auto | Override the palette selection |
| `--border-ratio` | `0.12` | Frame border thickness vs. artwork short side |
| `--seed N` | `0` | Layout/effects seed override |
| `--output DIR` | `output` | Output directory |
| `--keep-intermediates` | off | Save frame / framed-artwork / text-layer PNGs |
| `-v` / `-vv` / `-q` | | Detail lines / debug + intermediates / errors only |

## Metadata & API keys

With `OPENAI_API_KEY` set, each artwork is identified by a multimodal Responses API call (image + filename hint, hosted `web_search`, strict JSON schema) and the placard shows artist, title, year, dates, period and an ≤80-word curatorial description. Results are cached under `~/.cache/artgallery-wallpaper/metadata` keyed by image content. Without a key the pipeline still runs and renders a placeholder placard.

## Design contracts

- **Deterministic:** palette choice, layout side, typography and all compositing are seeded from `sha256(artwork filename + --seed)`. Cloud frame generation is inherently non-deterministic; everything downstream of the frame is reproducible (the `local` backend honors a true seed).
- **Lossless:** artwork pixels are decoded once, resampled at most once (LANCZOS, downscale only — never upscaled), and saved as PNG. The wall/lighting pipeline composites in float and quantizes to 8-bit exactly once, with ordered dithering against banding.
- **Typography:** Marcellus (engraved Roman capitals) for the artist, EB Garamond for title/metadata/description with true small caps, gold/silver foil fills with grain and emboss, WCAG-checked against the wall color. Fonts are bundled under the SIL Open Font License.

## Background removal

The original standalone feature is unchanged (and is also the cleanup step for generated frames):

```bash
uv run artgallery-wallpaper remove-bg --image-path assets/frames/corners --batch
```

| Before | After |
| :---: | :---: |
| ![Cassetta Frame Before](assets/docs/images/Cassetta_frame_MET_86AP_FRTS17R1.before.png) | ![Cassetta Frame After](assets/docs/images/Cassetta_frame_MET_86AP_FRTS17R1.no_bg.png) |
| ![Reverse Frame Before](assets/docs/images/Reverse_frame_MET_86AS_FRTS_6R1.before.png) | ![Reverse Frame After](assets/docs/images/Reverse_frame_MET_86AS_FRTS_6R1.no_bg.png) |

Tuning flags: `--saturation-threshold` (default 40), `--open-kernel-size` (3), `--close-kernel-size` (7), `--output-path`, `--batch`. Outputs are transparent `.no_bg.png` files. When the subject itself is low-saturation (a silver frame), an Otsu luminance fallback kicks in automatically.

## Development

```bash
uv sync                  # core (cloud-capable) install
uv sync --extra local    # + torch/diffusers GPU stack
uv run pytest            # full suite, all offline
```

Python ≥3.10 · sources in `src/artgallery_wallpaper/` · conventional commits enforced by pre-commit/commitizen.

## Credits

- Frame corner scans: [The Metropolitan Museum of Art](https://www.metmuseum.org/) (public domain)
- Sample artworks: [National Gallery of Art](https://www.nga.gov/) open access
- Fonts: [Marcellus](https://fonts.google.com/specimen/Marcellus) (Astigmatic), [EB Garamond](https://github.com/octaviopardo/EBGaramond12) (Georg Duffner / Octavio Pardo) — SIL OFL
