# ScrollWeave

Stitch scrolling screenshots into a clean page. The Python API calls a Rust core; both use only their standard libraries, and NumPy, Pillow and SciPy are not required. The optional learned mask predictor requires PyTorch.

[![PyPI](https://img.shields.io/pypi/v/scrollweave.svg)](https://pypi.org/project/scrollweave/)
[![CI](https://github.com/xtr-hub/scrollweave/actions/workflows/python-rust.yml/badge.svg)](https://github.com/xtr-hub/scrollweave/actions/workflows/python-rust.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

ScrollWeave reconstructs a long page from overlapping screenshots. It estimates the
scroll motion, detects persistent browser chrome such as fixed headers and sidebars,
and copies the original image pixels into the output.

## Features

- Layered reconstruction of vertically scrolling pages, with multi-band 2D gradient NCC
  and graph consensus for automatic scroll offsets
- Automatic detection of fixed headers, footers, and left and right sidebars, plus
  inner-pane detection for fixed application windows and small horizontal
  capture-drift correction
- Optional `Viewport` for explicit content regions, and basic 2D alignment and
  compositing through `stitch_basic` and `compose`
- Clean reconstruction with supplied UI masks or the optional learned
  stationary-UI mask predictor through `stitch_basic(mask_model=True)`
- Configurable general 2D piece assembly through `AssembleTuning`
- Optional stitching modes: order recovery for shuffled frames (`unordered`),
  whole-frame placement (`place_only`) and fixed-band cropping (`crop_ui`)
- Per-pixel `confidence`, `support_fraction` and `unverified_fraction` on every result
- PNG, BMP and PPM support

## Install

```shell
python -m pip install scrollweave
```

Prebuilt wheels are available for Linux, Windows and macOS. On a platform without a
wheel, pip builds the source distribution and needs Rust/Cargo and a linker.

To use the optional learned stationary-UI mask predictor:

```shell
python -m pip install "scrollweave[mask]"
```

PyTorch is imported only when the mask model is used.

To install a checkout:

```shell
python -m pip install .
```

## Quick start

```python
from scrollweave import stitch_layered

result = stitch_layered(['top.png', 'middle.png', 'bottom.png'])
result.save('page.png')
```

Scroll positions are optional and are estimated when omitted. If the screenshots
contain lots of blank space, repeated patterns or heavy occlusion, pass the positions
explicitly:

```python
result = stitch_layered(
    ['top.png', 'middle.png', 'bottom.png'],
    scroll=[0, 640, 1280],
)
```

To crop a known content region, pass a `Viewport`:

```python
from scrollweave import Viewport

result = stitch_layered(
    ['top.png', 'bottom.png'],
    scroll=[625, 0],
    viewport=Viewport(top=75, bottom=1035, left=357, right=1910),
)
```

`Viewport` uses source-frame coordinates; `bottom` and `right` are exclusive. If a
viewport is omitted, ScrollWeave tries to detect fixed chrome and infer the content
region automatically.

## Python API

The main operations are:

```python
from scrollweave import (
    Image,
    LayeredOptions,
    PlanOptions,
    Viewport,
    compose,
    plan_views,
    stitch_basic,
    stitch_layered,
)

# Layered reconstruction
result = stitch_layered(images_or_paths, scroll=[0, 640, 1280])

# Basic 2D alignment/compositing
basic = stitch_basic(images_or_paths, positions=[0, 640])

# Clean 2D stitching with the optional learned stationary-UI mask predictor
clean = stitch_basic(images_or_paths, mask_model=True)

# Layout without alignment
combined = compose(images_or_paths, layout='vertical', gap=8)

# Recommend additional views from an existing layered result
suggestions = plan_views(result, PlanOptions(count=2))
```

`stitch_basic` also accepts `ui_masks=PriorMasks(width, height, frames)` to
exclude masked pixels from clean compositing, or `mask_model=True` to predict
stationary-UI masks with the optional model. Pixels without a clean unmasked
observation remain white.

`stitch_layered` returns `LayeredResult` with the output image, scroll positions,
viewport, evidence maps and optional diagnostics. `Image` accepts raw RGB bytes:

```python
frame = Image(width=32, height=32, rgb=b'\xff\x00\x00' * (32 * 32))
```

See `docs/ARCHITECTURE.md` for the processing pipeline and `docs/PORT_STATUS.md` for
the current implementation status.

## Stitching modes

`stitch_basic` accepts three optional modes through `AlignOptions`. Each mode
targets a different capture situation, and they can be combined.

### Recover order from shuffled frames

Automatic alignment normally assumes the frames arrive in scroll order. Set
`unordered=True` when the capture order is unknown or the files were shuffled.
ScrollWeave finds the common scroll step, chains the frames that follow it, and
attaches a short final scroll by matching content rows.

```python
from scrollweave import AlignOptions, stitch_basic

result = stitch_basic(frames, options=AlignOptions(unordered=True))
```

This mode suits a regular vertical scroll capture. The two pages below are
stitched from the same frames in order and in shuffled order, and they match pixel
for pixel.

![Ordered and shuffled input produce the same page](docs/images/unordered.jpg)

### Place whole frames without blending

The default compositor votes across frames at every pixel. Set `place_only=True`
to copy each pixel from the single frame where it sits farthest from the frame
edge, then crop overlaps. Every output pixel equals a source pixel, so fixed
interface elements stay whole and no mixed fragments appear.

```python
result = stitch_basic(
    frames, positions=scrolls, options=AlignOptions(place_only=True)
)
```

Use this when you want a faithful rearrangement of the original frames. The left
band shows per-pixel voting fragments; the right band shows whole-frame placement.

![Voting fragments versus whole-frame placement](docs/images/place_only.jpg)

### Crop fixed interface bands

Set `crop_ui=True` to remove headers, footers and side rails that repeat across
frames. ScrollWeave detects the bands that look the same in every frame and cuts
them from the frame width and height before stitching. All frames must share one
size. When no explicit `ui_masks` are given, `crop_ui` calls the learned predictor
automatically so semi-transparent rails and floating elements are cleaned too; this
requires the `mask` extra. Without PyTorch it falls back to `place_only`.

```python
result = stitch_basic(frames, options=AlignOptions(crop_ui=True))
```

Use this for application screenshots with fixed chrome. The left page keeps the
fixed bands; the right page removes them by cropping.

![Fixed bands kept versus cropped](docs/images/crop_ui.jpg)

## Reliability of every result

Every `BasicResult` and `LayeredResult` reports three fields, even when diagnostics
are off:

- `confidence` is the mean per-pixel trust from 0 to 1. A white unobserved pixel
  scores 0, a pixel seen in one frame scores 0.3, two frames 0.6, and three or more
  frames 1.0.
- `support_fraction` is the share of pixels confirmed by at least two independent
  frames.
- `unverified_fraction` is the share of pixels left white because no frame covered
  them.

```python
result = stitch_basic(frames, mask_model=True)
print(result.confidence, result.support_fraction, result.unverified_fraction)
```

A high `confidence` with a low `unverified_fraction` means most of the page is
corroborated by multiple frames. Pass `diagnostics=True` to also receive the
per-pixel confidence, coverage, provenance and screen mask images.

![Clean result and its per-pixel confidence map](docs/images/confidence.jpg)

## CLI

```shell
# Reconstruct a page; positions are estimated when omitted
scrollweave stitch shot-*.png -o page.png

# Explicit positions and an explicit content band
scrollweave stitch shot-*.png -o page.png --positions 0,640,1280 --viewport 75:1035

# Basic matcher
scrollweave stitch shot-*.png -o page.png --algorithm basic

# Recover order from shuffled frames and crop fixed interface bands
scrollweave stitch shot-*.png -o page.png --unordered --crop-ui

# Compose images without alignment
scrollweave compose a.png b.png -o combined.png --layout horizontal
```

The Python module is also runnable directly with `python -m scrollweave`. Every
stitch prints confidence, supported and unobserved pixel percentages.

## Errors

ScrollWeave raises specific exception types:

```python
from scrollweave import Image, ImageFormatError, ImageIOError, InvalidArgumentError

try:
    Image.open('missing.png')
except ImageIOError as exc:
    print(exc)  # includes the path and a human-readable reason
```

The exception hierarchy is:

| Exception | Meaning | Inherits from |
|---|---|---|
| `ScrollWeaveError` | Base class for all ScrollWeave errors | `Exception` |
| `InvalidArgumentError` | Invalid or inconsistent API arguments | `ScrollWeaveError`, `ValueError` |
| `LimitError` | A size, count or allocation limit was exceeded | `ScrollWeaveError`, `ValueError` |
| `UnsupportedError` | Unsupported operation | `ScrollWeaveError`, `ValueError` |
| `UnsupportedFormatError` | Unsupported image or output format | `UnsupportedError` |
| `ImageError` | Image read or write failure | `ScrollWeaveError` |
| `ImageIOError` | File could not be opened, created or written | `ImageError`, `OSError` |
| `ImageFormatError` | Image bytes are corrupt or malformed | `ImageError`, `ValueError` |
| `NativeError` | Native engine failure | `ScrollWeaveError`, `RuntimeError` |
| `NativeUnavailable` | Native library is missing or has an ABI mismatch | `NativeError` |
| `InternalError` | Unexpected native panic or invariant failure | `NativeError` |

## Limitations

- Layered reconstruction handles vertical scrolling and same-sized frames. Use
  `stitch_basic` for arbitrary 2D positions, different frame sizes and clean UI
  masking.
- Input formats are PNG, BMP and PPM; JPEG, HEIC and video are not supported.
- OCR and semantic segmentation are not included. The optional `mask_model`
  predictor estimates stationary UI masks for `stitch_basic`; `stitch_layered`
  does not use it.
- Automatic scroll estimation can be ambiguous on blank or periodic pages; explicit
  positions are the reliable option there.
- Output pixels are copied from input frames; pixels without a clean unmasked
  observation remain white and ScrollWeave does not synthesize missing content.

## Development

```shell
cargo test --workspace --all-targets
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
python -m unittest discover -s tests/python
python -m ruff format --check .
python -m ruff check .
```

For an end-to-end browser regression, build the native library and run the corpus
harness. It needs Node 22+ and Chrome or Chromium:

```shell
cargo build --release -p scrollweave-ffi
python tools/web_smoke.py --count 120
```

It generates 120 local HTML pages with fixed headers, footers, sidebars, themes,
responsive viewports and assorted content, captures scrolling viewport frames
plus full-page truth in headless Chrome, and reports automatic and
known-geometry reconstruction metrics in `output/web_smoke/`. Use
`--no-capture` to re-evaluate an existing capture and `--explicit` to add the
known-geometry reference run. See `docs/WEB_SMOKE.md` for the protocol and pass
criteria. The dataset is deterministic and is not committed; the generator is
`tools/web_corpus.py` and the DevTools capture helper is `tools/web_capture.mjs`.
Documentation and comment conventions are in `AGENTS.md`.

The same capture and evaluation pipeline can crawl arbitrary HTTP(S) pages:

```shell
python tools/web_crawl.py https://example.com --root output/web_crawl --explicit
python tools/web_crawl.py https://docs.python.org/3/ --discover-depth 2 --max-pages 25
```

`web_crawl.py` warms up lazy content, detects fixed and sticky edge chrome from
computed CSS, and reports the same metrics. Capture failures are isolated per
page, stale captures are cleared, and oversized or tall pages fail with a clear
per-page diagnostic while the rest of the crawl continues. Real pages may still
contain animations or consent overlays, so treat this crawl as a diagnostic suite;
pixel-exact results are not expected on every production site.

`research/reference/` contains a frozen Python research reference used for future
parity work. The package does not import or install it.

## License

MIT
