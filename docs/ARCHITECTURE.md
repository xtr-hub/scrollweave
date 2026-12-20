# How ScrollWeave works

The algorithmic core is entirely Rust and builds from a dependency-free `Cargo.toml`
with a standard Rust toolchain; the Python frontend uses only the standard library. The
core accepts `RGB8` buffers and also supports PNG, BMP and PPM input.

## Workspace layout

The Cargo workspace separates target types so the library, C ABI and CLI do not
compete for platform-specific artifacts:

- root package `scrollweave`: core algorithm rlib, tests, fixtures
- `crates/scrollweave-ffi`: `scrollweave_ffi` cdylib exposing the stable C ABI to Python
- `crates/scrollweave-cli`: `scrollweave` CLI binary

`pip install .` builds only `scrollweave-ffi`; Rust users depend on the core
`scrollweave` library; the CLI is an optional workspace member.

## Repository layout

```text
src/                         core Rust rlib
crates/scrollweave-ffi/      Python C ABI cdylib
crates/scrollweave-cli/      optional Rust CLI package
scrollweave/                 Python package
tests/                       Rust integration tests
tests/python/                Python unittest suite
fixtures/                    shared image fixtures
docs/                        architecture and status documents
tools/                       smoke test, browser corpus and benchmark tools
research/reference/          frozen research reference, not built
examples/                    small usage examples
```

## Processing

1. Build a continuous grayscale and gradient feature field with horizontal and
   vertical projections, without fixed non-overlapping patch grids.
2. Estimate which screen rows have variation across images. Weight permanent chrome
   lower in translation search.
3. Generate plausible offsets from row and column projections and masked multi-band
   2D gradient NCC, verify with 2D robust gradient and color scores, and refine in
   integer pixels.
4. Build an ordered or unordered pairwise constraint graph. Use a confidence-weighted
   spanning forest only as initialization; reject inconsistent redundant edges and
   update node positions via weighted median votes.
5. Compare each aligned frame in screen space and document space to identify
   persistent UI that is inconsistent with document motion.
6. Estimate small horizontal capture drift between overlapping frames from
   grayscale registration and translate frames to a common horizontal origin.
7. When no explicit viewport is supplied, infer a rectangular content region from
   persistent top, bottom, left and right edges, stable chrome plateaus and
   temporal-variance jumps. The inference covers opaque, gradient and translucent
   headers. Crop fixed headers, footers and sidebar rails before layered
   reconstruction; skip cropping when no persistent chrome is found.
8. At each document coordinate, compare available original RGB observations;
   prefer different-screen-origin agreement and penalize probable UI pixels.
9. Save the unfiltered original RGB pixels along with provenance, coverage and
   uncertainty diagnostics.

## Basic stitching and general assembly

`stitch_basic` uses two reconstruction paths. For equal-sized vertical captures it
uses `source_selection` in `stitch.rs`, copying source pixels from frames at supplied
or estimated scroll positions. Without masks, source selection prefers agreement
across distinct screen origins and penalizes probable UI pixels. Optional per-frame
occlusion masks exclude masked samples. When masks are present, a pixel is accepted
only when all unmasked observations agree within a per-channel tolerance of 2;
conflicting or fully masked pixels remain white and contribute to the reported
unknown ratio.

Frames of different sizes or layouts that the uniform scrolling path cannot align use
the general assembler in `src/assemble.rs`. It combines keypoint votes, row and column
profiles, profile seams, duplicate detection, adjacent matching and graph consistency
scoring to place pieces. `AssembleTuning` exposes its thresholds and cost weights
through `AlignOptions.tuning`; defaults preserve the built-in behavior. With occlusion
masks, the assembler validates one mask of `width * height` bytes per frame, crops masks to
the requested viewport and applies the same clean-observation rule before compositing.

## Optional stationary-UI mask model

`scrollweave/mask_model.py` provides `predict_ui_masks`, a lazily imported PyTorch
predictor used by `stitch_basic(mask_model=True)`. The model is a small U-Net that reads
a 9-channel stack of the previous, current and next RGB frames, resized so the longest
side is 512 pixels and dimensions are multiples of 16. Per-frame probabilities are
upsampled to native resolution, optionally refined with a guided filter of radius 3
and epsilon 1e-3, thresholded at 0.01 and kept when they exceed the threshold in at
least 10% of frames. A morphological closing of radius 6 fills small gaps in the
voted mask. The resulting shared binary mask marks stationary screen UI and is
passed through the occlusion-mask input. PyTorch is imported only when the predictor is
used; the `mask` extra installs it.

## Known gaps

Inconsistent loop constraints can remain when the strongest initial geometry edge is
wrong, and multiple conflicting images cannot always be disambiguated without
independent validation. Initialization and graph relaxation are heuristic, and
ScrollWeave does not generate synthetic details.

Earlier Python research covered UI object trajectories, temporal segmentation,
self-supervised appearance models, full multi-label graph cuts and active observation
suggestion. Those modules have not been ported to this Rust codebase.

The basic matcher supports 2D integer translation only; rotations, rescaling and
perspective changes are outside its scope.

The PNG encoder writes uncompressed DEFLATE blocks for portability, so its files are
larger than optimized libpng output. The pure-Rust PNG decoder handles non-interlaced
8-bit PNGs only.

Numerical parity with the research prototype has not been verified, and there are no
performance benchmarks against the full regression suite. Correctness tests ran on
Windows with Rust 1.93.1.

## Future backlog

- Optional JPEG and video codecs behind independent crates and feature flags,
  keeping the base crate dependency-free.
- True dynamic object tracklets with UI appearance and temporal correspondence.
- Minimal source-label cut paths near seams as a cheaper alternative to full-frame
  graph cuts.
- Bound the compositing runtime by indexed frame coverage intervals.
- Whole-document loss and UI leak rate with known synthetic masks and full-height
  geometry metrics, in addition to common-crop MAE.

## Python-facing architecture

`pip install .` uses `build_backend.py`, a standard-library-only PEP 517 backend, to
run `cargo build --release --lib -p scrollweave-ffi`. The resulting
`libscrollweave_ffi.so`, `.dylib` or `scrollweave_ffi.dll` is included inside a
platform-specific `py3-none-<platform>` wheel. The PyPI 0.9.6 release includes Linux,
Windows and macOS wheels plus a source distribution.

At runtime, `scrollweave.api` provides `Image`, the option dataclasses, and
`BasicResult` and `LayeredResult`. It calls through `scrollweave._binding` using the
standard-library `ctypes` bridge into `crates/scrollweave-ffi/src/lib.rs`, which implements C ABI version
7 and keeps the legacy basic symbols. Rust dispatches to the
core codec, stitch, assemble, layered and planner modules. The Python layer owns the bytes
passed to the call; Rust clones them into engine-owned buffers. Rust makes result
allocations and frees them with the matching `sw_*_free_*` function after
`ctypes.string_at` copies the data to Python. The native library is a Rust `cdylib`;
it is not a CPython extension module.

The v6 protocol exposes layered reconstruction with an optional rectangular content
region, basic stitching with optional `AssembleTuning` and occlusion masks, and returns
image, coverage, confidence, provenance, screen mask,
document-space evidence arrays, screen-space UI masks, source IDs, the content
viewport, geometry mode, and an opaque planning handle. `plan_views()` reuses that
handle, so planning does not reconstruct the page again. In Python, `scrollweave.api`
also detects inner panes and estimates scroll positions, including retry and
interpolation for unmatched frames. Rust runs alignment, segmentation, filtering,
compositing, image encoding and layered reconstruction.

## Library-interface conformance

| Area | Current status |
|---|---|
| Runtime dependencies | Python standard library at runtime; no external Cargo crates; optional mask model requires PyTorch through the `mask` extra |
| Rust API shape | 0.x: crate-root re-exports are the stable surface; modules remain public for now |
| Error model | `SwError { kind: ErrorKind, message }` with Input, Unsupported, Limit, Io, Internal and Other kinds; Python maps these to `InvalidArgumentError`, `UnsupportedError`, `LimitError`, `ImageIOError`, `NativeError` or `InternalError`, adding operation and file context |
| FFI safety | `repr(C)` structs, version query, `catch_unwind`, Rust-owned result buffers, explicit free functions |
| Python packaging | Standard-library PEP 517 backend; platform wheel; license file included |
| Python typing | PEP 561 marker included; API annotations are inline; result array fields are typed as `array.array` |
| Wheel portability | Linux wheels are repaired with auditwheel; Windows and macOS wheels use native platform tags |
| CI | Linux, Windows and macOS matrix; Python 3.10 and 3.13; `cargo test --workspace`, `cargo doc --workspace`, unittest, smoke test and wheel build |
| Lint/docs | CI runs `cargo fmt`, `cargo clippy -- -D warnings`, `cargo doc --no-deps` and Ruff format and lint checks |
| MSRV | Declared `rust-version = "1.73"`; CI checks with Rust 1.73.0 |
| Platform verification | Verified locally on Windows with Rust 1.93.1 and Python 3.12.7; other platforms remain untested |

On Windows the core library and CLI binary are both named `scrollweave`, so the FFI
library is named `scrollweave_ffi` to avoid a PDB collision. The Python console
command is also `scrollweave`.
