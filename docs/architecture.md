# Architecture

This document explains how a wallpaper is built and the design rules that hold
the system together. It is aimed at contributors and the curious; you don't need
any of it to *use* the tool (see [Getting started](getting-started.md) for that).

## The pipeline

A wallpaper is produced one artwork at a time by `pipeline.run_pipeline`. It runs
a fixed sequence of stages, named in `pipeline.STAGES`:

```text
metadata → frame → measure → inlay → wall → text → compose → PNG
```

| Stage | What happens |
| --- | --- |
| `metadata` | Identify the artwork (artist, title, year, description). Falls back to a placeholder placard without an API key. |
| `frame` | Build an ornate frame from a corner scan using the selected backend. |
| `measure` | Gate the generated frame through deterministic OpenCV checks. |
| `inlay` | Place the artwork behind the frame with a rabbet shadow. |
| `wall` | Pick a wall color from the artwork and render the gallery wall, spotlight, and vignette. |
| `text` | Render the museum placard with foil typography. |
| `compose` | Composite every layer and quantize to the final PNG. |

The `generate` CLI command (`generate_cmd.py`) drives these stages with a Rich
progress display. Each stage is also its own module with a standalone CLI
subcommand (`measure`, `palette`, `metadata`, `remove-bg`), wired together in
`cli.py`.

## Frame generation

`framegen.generate_frame()` is the single entry point for building a frame. It:

1. runs the chosen backend,
2. cleans the output (background removal),
3. gates it through the measurement check, and
4. retries generative backends up to three times — attempt 2 appends the failure
   reason to the prompt, attempt 3 adjusts the size parameters.

If a generative backend still fails, the pipeline falls back to the deterministic
`mirror` backend and marks the result with `FrameResult.fell_back`.

Backends follow a contract: `mirror` returns ready-to-use BGRA, while the
cloud and local backends return BGR on a white-ish background that the loop
cleans up. Cloud and Torch imports are **lazy**, so the core package imports
cleanly without `openai`, `google-genai`, or `torch` installed.

### The mirror backend

The `mirror` backend (`framegen/mirror.py`) is the offline default and the
fallback for everything else. It reconstructs a full frame from a single corner
scan by:

- isolating the largest connected component (scans contain specks and catalog
  marks),
- normalizing orientation so the corner block sits opposite the emptiest
  quadrant,
- estimating rail thickness from median column and row extents,
- assembling four mirrored corner tiles plus mirror-tiled rail strips, blended
  with triangular weights, and
- clearing the opening to the exact target rectangle.

## The measurement gate

Every frame — generated or supplied — must pass `measure.measure_frame` before
it is used. The gate checks:

- an alpha-contour outer box with rectangularity ≥ 0.85,
- a detectable opening (connected-component detection),
- per-side **median** border widths (robust to ornament and crests — deliberately
  not bounding-box differences),
- border uniformity within 1.8×, and
- opening and outer aspect ratios within ±5% of the artwork.

This is what lets generative backends be retried and, ultimately, replaced by the
mirror reconstruction when they drift.

## Design contracts

These rules are enforced by tests; breaking one breaks the suite.

### Channel order

Everything is **BGR/BGRA** (OpenCV-native) end to end. PIL/RGB appears at only
two boundaries: palette extraction and typography (which flips back to BGR before
returning its layer). Compositing helpers are deliberately channel-order
agnostic.

### Determinism

Everything downstream of the frame PNG is seeded from
`config.derive_seed(filename, user_seed)`, using only `np.random.default_rng` and
`random.Random` — no unseeded randomness. Full-pipeline reruns are asserted to be
hash-equal.

The one deliberate exception is `pipeline.pick_corner()`, which uses unseeded
`random.choice`: seeding it produced the same corner for every artwork at a given
seed, defeating variety. Tests that need a stable corner pin the frame path
explicitly.

Cloud frame generation is inherently non-deterministic, but everything *after*
the frame is reproducible; the `local` backend honors a true seed.

### Lossless, never upscale

Artwork pixels are decoded once, resampled at most once (LANCZOS, downscale only
— never upscaled; `inlay.UpscaleError` enforces this), and saved only as PNG.
Frames are generated oversize and only ever downscaled. The wall and lighting
pipeline composites in float and quantizes to 8-bit exactly once, with ordered
dithering against banding.

### Typography

Marcellus (engraved Roman capitals) sets the artist; EB Garamond sets the title,
metadata, and description with true small caps. Gold and silver foil fills carry
grain and emboss, and contrast is WCAG-checked against the wall color. Both fonts
are bundled under the SIL Open Font License.

## Asset locations

There are two asset trees, and they are not interchangeable:

- `src/artgallery_wallpaper/assets/` ships inside the wheel (palette JSON, OFL
  fonts, the default corner scan) and is accessed via `config.assets_dir()`.
- Top-level `assets/` is repo-only test and demo data (sample artworks, the four
  corner scans, and the README images under `assets/docs/images/`).

## Further reading

- [Developer guide](developer-guide.md) — setting up, testing, and contributing.
- [`AGENTS.md`](../AGENTS.md) — the canonical, in-repo engineering notes that this
  document summarizes.
