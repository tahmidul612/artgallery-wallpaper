# Getting started

This walkthrough takes you from a fresh checkout to your first finished
wallpaper. It assumes no prior knowledge of the project and needs no API keys or
GPU — everything here runs fully offline.

By the end you will have:

- installed the project,
- generated a wallpaper from a bundled sample artwork, and
- generated one from your own image.

## 1. Install the prerequisites

You need:

- **Python 3.10–3.12**
- **[uv](https://docs.astral.sh/uv/)** — the package manager this project uses

If you don't have uv yet, install it with the official one-liner:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 2. Get the project

Clone the repository and move into it:

```bash
git clone https://github.com/tahmidul612/artgallery-wallpaper.git
cd artgallery-wallpaper
```

## 3. Install dependencies

```bash
uv sync
```

This creates a virtual environment and installs everything needed for the
default, offline workflow. It does **not** install the heavy GPU stack — that is
optional and covered in the [developer guide](developer-guide.md).

## 4. Generate your first wallpaper

The repository ships with six sample artworks under `assets/art/`. Generate
wallpapers from all of them at once:

```bash
uv run artgallery-wallpaper generate assets/art/*.jpg
```

You will see a progress display as each artwork moves through the pipeline. When
it finishes, look in the new `output/` folder:

```bash
ls output/
```

Each `.png` file is a finished wallpaper. Open one to see the framed artwork on a
gallery wall.

> [!TIP]
> Add `-v` for a detailed, per-stage log, or `-q` to print errors only.

## 5. Use your own artwork

Point the same command at any image file on your computer:

```bash
uv run artgallery-wallpaper generate ~/Pictures/my-painting.jpg
```

The result lands in `output/` alongside the samples.

## 6. Tailor the output

A few options cover most needs:

```bash
uv run artgallery-wallpaper generate ~/Pictures/my-painting.jpg \
    --resolution 3840x2160 \
    --side left \
    --output ~/Pictures/wallpapers
```

- `--resolution` matches your screen.
- `--side` hangs the painting on the `left` or `right`.
- `--output` chooses where finished files go.

## Where to go next

- Want recipes for specific tasks (batch runs, different frames, API metadata)?
  See the [usage guide](usage.md).
- Want the full list of commands and flags? See the
  [CLI reference](cli-reference.md).
- Curious how the wallpaper is actually built? See the
  [architecture overview](architecture.md).
