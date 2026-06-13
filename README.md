# artgallery-wallpaper

> Turn any artwork into a desktop wallpaper that looks like a painting hanging in a museum.

[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE.md)
[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![Packaging: uv](https://img.shields.io/badge/packaging-uv-261230?style=for-the-badge&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230?style=for-the-badge&logo=ruff&logoColor=white)](https://docs.astral.sh/ruff/)

`artgallery-wallpaper` builds an ornate frame around your image from a real
frame-corner scan, inlays the artwork with realistic depth and shadow, hangs it
on a dark velvet gallery wall under a picture light, and captions it with
museum-placard typography.

![Gallery wallpaper example](assets/docs/images/farmhouse_provence_wallpaper.png)

*Vincent van Gogh, Farmhouse in Provence, 1888 — generated on a Cassetta frame
corner scan at 2560×1440.*

> [!NOTE]
> This project is vibe coded with **Claude Opus 4.8** and **Fable 5**.

## Features

- **Works offline out of the box.** The default frame engine rebuilds a full
  frame from a bundled museum corner scan — no API keys, no GPU, no network.
- **Deterministic.** The same artwork and seed always produce the exact same
  wallpaper, byte for byte.
- **Museum placards.** With an OpenAI key, each piece is identified and captioned
  with artist, title, year, and a short curatorial note.
- **Your screen, your style.** Pick the resolution, wall color, and which side of
  the screen the painting hangs on.
- **Optional AI frames.** Generate frames with OpenAI, Google Gemini, or a local
  SDXL model when you want something beyond the default reconstruction.

## Requirements

- Python 3.10–3.12
- [uv](https://docs.astral.sh/uv/) (the project's package manager)

## Quick start

Install dependencies and generate your first wallpaper from the bundled sample
artworks:

```bash
uv sync
uv run artgallery-wallpaper generate assets/art/*.jpg
```

Finished wallpapers are written to the `output/` folder as PNG files. That's it —
no keys or setup required.

To use your own image, point the command at any picture file:

```bash
uv run artgallery-wallpaper generate path/to/my-artwork.jpg
```

## Common tasks

Choose your screen resolution:

```bash
uv run artgallery-wallpaper generate my-artwork.jpg --resolution 3840x2160
```

Hang the painting on the left or right side of the screen:

```bash
uv run artgallery-wallpaper generate my-artwork.jpg --side left
```

Pick a specific frame from the bundled corner scans:

```bash
uv run artgallery-wallpaper generate my-artwork.jpg \
    --frame src/artgallery_wallpaper/assets/frames/corners/Cassetta_frame_MET_86AP_FRTS17R1.jpg
```

For the full list of commands and options, see the
[CLI reference](docs/cli-reference.md), and for more recipes see the
[usage guide](docs/usage.md).

## Frame backends

| Backend | What it does | Needs |
| --- | --- | --- |
| `mirror` *(default)* | Rebuilds a full frame from a corner scan. Offline, instant, free. | nothing |
| `openai` | Completes the corner into a full frame with OpenAI image models. | `OPENAI_API_KEY` |
| `google` | Generates a frame with Google Gemini image models. | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| `local` | Repairs the frame's seams with a local SDXL model. | `uv sync --extra local`, a CUDA GPU |

Select one with `--backend`, e.g. `--backend openai`. See the
[usage guide](docs/usage.md#choosing-a-frame-backend) for details.

## Museum metadata (optional)

Set an OpenAI key to caption each wallpaper with real artwork details:

```bash
cp .env.example .env   # then edit .env and add your key
```

Without a key, the pipeline still runs and renders a placeholder placard. See
[Configuring API keys](docs/usage.md#configuring-api-keys) for all supported
keys and how they are resolved.

## Documentation

- [Getting started](docs/getting-started.md) — a guided walkthrough of your first
  wallpaper.
- [Usage guide](docs/usage.md) — task-oriented recipes for everyday use.
- [CLI reference](docs/cli-reference.md) — every command and option.
- [Architecture](docs/architecture.md) — how the pipeline works and its design
  contracts.
- [Developer guide](docs/developer-guide.md) — setting up, testing, and
  contributing code.

## Contributing

Contributions are welcome. Please read the
[contributing guide](docs/CONTRIBUTING.md) and the
[code of conduct](docs/CODE_OF_CONDUCT.md) before opening a pull request. To
report a security issue, see the [security policy](docs/SECURITY.md).

## Credits

- Frame corner scans: [The Metropolitan Museum of Art](https://www.metmuseum.org/) (public domain)
- Sample artworks: [National Gallery of Art](https://www.nga.gov/) open access
- Fonts: [Marcellus](https://fonts.google.com/specimen/Marcellus) (Astigmatic) and [EB Garamond](https://github.com/octaviopardo/EBGaramond12) (Georg Duffner / Octavio Pardo), both under the SIL Open Font License

## License

Released under the [MIT License](LICENSE.md).
