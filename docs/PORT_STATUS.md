# ScrollWeave Rust/Python port: implementation and verification status

Date: 2026-11-02. Goal: a Python package that executes image and UI reconstruction
algorithms in Rust using only the Rust and Python standard libraries.

## Coverage matrix

| Python research capability | Rust module | Status |
|---|---|---|
| Basic PNG, BMP and PPM input plus raw RGB, integer source-pixel copying | `codec`, `image`, `compose` | Compiled and tested on Windows |
| Image-only pair motion and global graph | `feature`, `align`, `graph`, `stitch` | Compiled and tested on Windows |
| Stable full-width screen borders and activity envelope | `geometry` | Implemented with slightly different aggregation |
| Automatic fixed header, footer and sidebar content region | `layered` | Implemented from four-side persistent edges, stable plateaus and temporal-variance jumps; 120-page headless-Chrome regression |
| Automatic inner scroll pane | `layered` + Python API | Implemented from temporal motion bounds with fixed chrome on all sides; stitches the pane only |
| Small horizontal capture drift | `layered` | Implemented as automatic grayscale registration before content-region inference; fixes doubled text between real frames |
| Temporal screen and document witness labels | `layered` | Implemented with evidence smoothing |
| Screen-stationary edges | `layered` | Implemented with neighborhood dilation; median edges approximate |
| Transient local masks and morphology | `layered` | Implemented as opt-in; not enabled by default |
| Adaptive 16³-bin UI RGB histogram | `layered` | Implemented; separable 3-tap smoothing in place of SciPy Gaussian |
| Edge-attached persistent narrow rail | `layered` | Implemented with candidate ranking |
| Broad flat-prior calibration near viewport | `layered` | Implemented with image-derived activity |
| Duplicate-safe independent witness audit | `evidence` | Implemented |
| Active view verification planning | `planner` | Implemented; plans from existing evidence only |
| Expected repair selection | `planner` | Implemented, default heuristic weights |
| Optional binary screen-layer graph cut | `graphcut` | Implemented with Rust Dinic; not default |
| Image provenance and uncertainty maps | `ffi` + `layered` | Implemented and available as Python fields |
| Existing object segmentation ablation | n/a | Not integrated; the original experiment produced no measurable improvement |
| `spatial_strength` auxiliary non-default prior | n/a | Not ported; default layered path did not expose it |
| Exact numerical/pixel parity with research baseline | n/a | Not established |
| Rust binary successfully compiled | n/a | Verified on Windows: Rust 1.93.1, `cargo test --workspace --all-targets` passes |
| Real Japanese video fully restored with zero UI | n/a | Not demonstrated |

## Testing completed

- Python 3.10+ API syntax validation with `compileall` passed.
- Python `unittest`, including API dispatch and PEP 517 packaging: 32 passed, 0 skipped
  with the native library built.
- `cargo test --workspace --all-targets`, `cargo build --release --workspace` and the
  native FFI round trip passed on Windows with Rust 1.93.1. The 18 library, 5
  integration, 6 layered and 8 edge-case tests pass.
- Quality gates: `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo doc --workspace --no-deps`, `ruff format --check`, `ruff check`: passed.
- `pip install . --no-build-isolation` in a clean venv passed. The wheel builds, the
  console script runs, and the Python API loads native ABI v5.
- `python tools/smoke_test.py` passed against both the source tree and the installed
  wheel. Its 23 checks cover ABI, fixtures, pixel-exact stitching, codec round trips,
  debug output, compose, CLI and the error path.
- The shipped 3-frame fixture against `fixtures/expected_long.png` at positions
  `0,90,180` produced the exact 120x330 page, with MAE 0 and height difference 0.
- The 15-frame full regression ZIP passed on Windows. Truth 512x3306; output 512x3307;
  missing pixels 0. With masks: MAE 0.1267, exact 99.819%. Without masks: MAE 0.1822,
  exact 99.728%. Research-prototype numerical parity is still not established.
- A six-scenario headless-browser regression with 1440x900 to 1600x900 viewports,
  fixed headers 48-130 px, fixed sidebars 0-360 px and 2-3 scrolling frames removed
  fixed chrome with content MAE 0.010-0.533 after page padding; the no-fixed-UI
  control was not cropped. The capture dataset is development-only and is not shipped.
- A 120-page deterministic headless-Chrome corpus with 390x844 to 1600x900 viewports,
  opaque, gradient, glass and dark headers, chrome on any combination of top, bottom,
  left and right edges, and 2-7 viewport pages passed 120/120 in automatic mode and
  120/120 with known geometry. Every output has the exact truth width and height, zero
  missing pixels, max MAE 0.069 and min exact 99.848%; median MAE 0.000 and median
  exact 100% over 446,559,168 compared pixels. See `docs/WEB_SMOKE.md`; the generated
  data is not shipped.
- Robustness work adds arbitrary URL crawling with same-origin discovery, lazy-content
  warm-up, animation and media freezing, per-page navigation retry and failure
  isolation, tall-page and frame guards, stale-capture cleanup, full-frame fallback
  for very short pages, lower-overlap retry, interpolation of isolated missing scroll
  positions, and content-crop sanity limits.
- The 2026-11-02 real-world URL smoke run covered 20 public URLs and captured 19.
  Browser-viewport with automatic positions passed 16/19, known geometry 10/19 and
  pure automatic 9/19. The remaining primary failures were dynamic or sticky-overlay
  pages: `w3.org/WAI`, `numpy.org` and `nodejs.org`; `gnu.org` timed out and was
  isolated. These results are diagnostics and do not establish universal pixel parity.
- Automatic position estimation on the bundled periodic fixture selects a
  content-equivalent alias. This is a known limitation; use explicit offsets for that
  fixture.

## Acceptance checklist

1. `cargo test --workspace` must succeed, including `tests/layered.rs`. Passed on
   Windows.
2. `python -m pip install . --no-build-isolation` must produce an importable
   `scrollweave` with native v5 ABI. Passed in a clean venv.
3. Python integration tests must run with no skips. Passed: 32/32.
4. Compare the 15-frame, 30-frame, UI and Japanese datasets against the same full-page
   truth, same positions and viewport, same coverage and masks. Track 1px geometry
   differences as a separate failure. The 15-frame suite passed on Windows; the 30,
   UI and Japanese suites were not available here.
5. Measure MAE against the original research Python baseline. No improvement over the
   baseline has been claimed.

## Build and tooling

`pyproject.toml` declares no Python build requirements; `Cargo.toml` declares no
third-party crates. The host must supply Python 3.10+, Rust/Cargo and an OS linker.
The `.tar.gz` distribution is a source distribution and requires a native build. PyPI
0.9.6 includes Linux, Windows and macOS wheels plus an sdist.
