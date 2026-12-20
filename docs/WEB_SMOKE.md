# Browser smoke corpus

ScrollWeave's browser regression renders ordinary HTML in headless Chrome, scrolls
real viewports, and compares the reconstructed page with full-page truth. It is
separate from the small PNG fixtures: it exercises text rendering, fixed chrome,
responsive layout, gradients, images, tables and real scroll positions.

## Dataset

`tools/web_corpus.py` deterministically generates the pages. The default corpus
has 120 pages and varies:

- viewport: 390x844, 430x932, 768x1024, 900x700, 1024x768, 1280x800, 1440x900,
  1600x900;
- chrome: none, top header, bottom footer, left rail, right rail and all
  combinations;
- header styles: solid, gradient, translucent/backdrop-blur, dark, bordered,
  inset-shadow; header height 56-112 px;
- footer height 40-72 px, left rail 112-264 px, right rail 96-224 px;
- light, dark, warm and high-contrast themes; system serif, sans and monospace
  fonts; English and Chinese text;
- content: hero blocks, cards, code, tables, SVG figures, lists, quotes and
  disclosure blocks; 2-7 viewport heights;
- capture steps with deterministic jitter, always leaving useful overlap;
- pages with no fixed chrome as controls.

The generator and captures are development artifacts and are not committed.
`output/web_smoke/` contains the generated HTML, viewport frames, full-page
truth, per-page metrics and the aggregate report after a run.

## Capture protocol

`tools/web_capture.mjs` uses Node built-ins and the Chrome DevTools Protocol,
without Playwright, Puppeteer or npm packages.

1. Open the local page and set the requested device metrics.
2. Scroll to each position and capture the viewport.
3. Hide `[data-chrome]` elements with `visibility:hidden`, keeping their layout
   space, and capture the complete document as truth.
4. Record the measured DOM rectangle of every fixed element and the actual
   scroll positions.

Truth is cropped to the content rectangle measured from the DOM and used only for
evaluation. Reconstruction runs on the viewport frames alone.

## Evaluation

`tools/web_smoke.py` first runs the default public API without explicit positions or
viewport, in the `auto` mode. With `--explicit`, it also runs a reference using the
measured content rectangle and exact scroll positions.

An automatic page passes when:

- output width equals truth width;
- height differs by at most one pixel;
- MAE is at most 1.0 on the 0-255 scale;
- at least 97% of pixels are byte-exact;
- no truth pixel is missing.

The known-geometry reference is stricter: exact width and height, MAE at most
0.1 and at least 99.8% byte-exact pixels. Chrome can still change a handful of
subpixel text pixels between scroll positions.

The report records both automatic and known-geometry results, per-page sizes,
scroll estimates, MAE, exact-pixel fraction and failure reasons.

## Reproduce

```shell
cargo build --release -p scrollweave-ffi
python tools/web_smoke.py --count 120
```

Requirements: Python 3.10+, Node 22+ with global `WebSocket`, and Chrome or
Chromium. Set `CHROME=/path/to/chrome` if it is not in a standard location.

Useful development options:

```shell
# Reuse an existing capture and evaluate only selected pages
python tools/web_smoke.py --count 120 --no-capture --only 0,1,2

# Small corpus while editing the algorithm
python tools/web_smoke.py --count 8 --allow-small

# Add the known-geometry reference run
python tools/web_smoke.py --count 120 --no-capture --explicit
```

## Real pages and same-origin discovery

The deterministic corpus is the regression gate. For real pages, use the same
capture and evaluation pipeline with `tools/web_crawl.py`:

```shell
# Explicit URLs
python tools/web_crawl.py https://example.com https://example.org \
    --root output/web_crawl --viewport 1280x800 --explicit

# Same-origin BFS discovery from one or more seed pages
python tools/web_crawl.py https://docs.python.org/3/ --discover-depth 2 \
    --max-pages 25 --root output/web_crawl
```

For HTTP(S) and `file://` URL jobs, the capture helper warms up lazy content,
disables CSS and Web Animations and media playback, identifies fixed or sticky
elements attached to a viewport edge from computed CSS, hides those edge elements in
the full-page truth, and records their rectangles. The generated corpus uses explicit
`data-chrome` markers. The default URL viewport is 1280x800; use `--viewport`,
`--wait-ms`, `--step-fraction` and `--jitter` to tune captures.

The primary URL-crawl result uses the browser viewport with automatic positions:
DOM edge geometry fixes the content rectangle, while ScrollWeave still estimates
scroll positions itself. The report also includes a pure automatic viewport and
position result, which is more fragile on real sites with complex chrome.

Real sites may animate, rotate ads, show consent dialogs or load content after the
last warm-up pass. This mode is diagnostic for such pages; when a page fails, inspect
the captured truth, frames and `metrics.json`. `--discover-depth` uses a
standard-library HTML link scan, so JavaScript-only navigation menus may need an
explicit URL list.

### Robustness behavior

- A navigation failure or one bad URL does not abort the crawl: the page gets an
  `error.json`, and the remaining URLs continue. Navigations retry once.
- Pages taller than `--max-height`, which defaults to 30000 px, or requiring more than
  64 viewport frames are rejected with a clear per-page error.
- Stale capture directories are removed before recapture, so a previous
  successful run cannot mask a current failure.
- Very short pages use the full frame; the activity-envelope fallback can
  otherwise mistake page padding for fixed chrome.
- When a frame cannot be matched, automatic scroll estimation retries with lower
  overlap floors and interpolates an isolated missing position from neighboring
  frames so the full reconstruction still completes.
- Content-region inference rejects crops smaller than 25% of the frame width or
  height.

## Verified result, 2026-11-01

Windows 11, Chrome 156, Python 3.12.7, Rust 1.93.1, release FFI build:

| Mode | Pass | Pages | Max MAE | Median MAE | Min exact | Median exact |
|---|---|---|---|---|---|---|
| automatic viewport + positions | 120/120 | 120 | 0.069 | 0.000 | 99.848% | 100% |
| known viewport + positions | 120/120 | 120 | 0.069 | 0.000 | 99.848% | 100% |

All 120 outputs match the truth width and height exactly, with height difference 0,
and have zero missing pixels. The comparison covers 446,559,168 truth pixels.
Automatic scroll estimation and four-side chrome inference recover the same content
rectangle as the DOM oracle on every page; the residual MAE comes from a few
subpixel text-compositing differences.

Re-run the same capture without Chrome for evaluation:

```shell
python tools/web_smoke.py --count 120 --root output/web_smoke --no-capture --explicit --workers 4
```

The earlier 32-page development corpus also passes 32/32 in both modes, and the
pre-existing six-scenario and 15-frame regressions remain in the native suite.

### Real-world URL smoke run, 2026-11-02

A 20-URL public corpus including example.com, IANA, Python, Rust, MDN, Wikipedia,
W3C, Debian, kernel.org, Apache, IETF, RFC Editor, NumPy, pandas, React and Node.js
captured 19 pages; `gnu.org` timed out during navigation and was isolated as a
per-page error.

| Mode | Pass |
|---|---|
| browser viewport + automatic positions | 16/19 |
| known viewport + known positions | 10/19 |
| pure automatic viewport + positions | 9/19 |

The three remaining primary failures are dynamic or sticky-overlay pages:
`w3.org/WAI`, `numpy.org` and `nodejs.org`. They contain fixed back-to-top or sticky
footer widgets and small changing content bands. Their reconstructed dimensions are
exact; the residual differs only in those moving or overlay regions. These runs
surface real-page instability and edge-case chrome; they do not guarantee pixel-exact
results on arbitrary production sites.

