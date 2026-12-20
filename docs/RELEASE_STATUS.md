# Release status: ScrollWeave Python/Rust 0.9.6

ScrollWeave is a Rust-core Python library. The native build and regression tests were
verified on Windows with Rust 1.93.1 and Python 3.12.7. Published to PyPI as
[scrollweave 0.9.6](https://pypi.org/project/scrollweave/0.9.6/) with Linux, Windows and
macOS wheels plus an sdist. A clean `pip install scrollweave==0.9.6` environment passes
`tools/smoke_test.py` and the stitching-mode checks. GitHub Release:
[v0.9.6](https://github.com/xtr-hub/scrollweave/releases/tag/v0.9.6).

The core package declares no runtime dependencies: the Python frontend uses the standard
library and the Rust core uses no external crates. The optional `mask` extra installs
PyTorch for the learned stationary-UI mask predictor. Building from source requires
Rust/Cargo and a platform linker. Native reconstruction runs in Rust; Python calls it
through ctypes, coordinates viewport and scroll estimation, and copies results.

## Verification on Windows

`cargo test --workspace --all-targets` passes 46 tests, Python `unittest` passes 43/43
with no skips, and `tools/smoke_test.py --source` passes against the source tree at ABI
version 7. The shipped 3-frame fixture reconstructs its 120x330 truth page byte-exactly
with known positions, and the CLI stitch output is pixel-exact. `cargo clippy -D warnings`,
`cargo fmt --check`, `ruff format --check` and `ruff check` are clean.

The 120-page deterministic headless-Chrome corpus passes 120/120 automatic and
120/120 known-geometry through the layered pipeline: exact truth width and height on
every page, zero missing pixels, max MAE 0.069, min exact 99.848%, median MAE 0.000
and median exact 100% over 446,559,168 compared pixels.

A 100-page synthetic mobile corpus covers ten layout families with ten pages each,
390x844 viewports and 1851 frames total. With `stitch_basic(mask_model=True)` the
reconstruction leaves zero pixels at color difference 8 or more from the hidden-UI
truth on all 100 pages. Direct stitching without occlusion detection leaves 8,342,057
such pixels on the same corpus. The mask path blanks 1,375,496 observed content pixels,
which remain white; mean per-page pixel agreement is 94.4%. Content under the UI is
never fabricated.

Timing at 390x844: CUDA end-to-end averages 23.9 ms per frame with 12.5 ms per frame
for mask prediction alone; CPU end-to-end measures about 175 ms per frame. The speed
targets for this release are 50 ms per frame on GPU and 300 ms per frame on CPU.

## Changes in 0.9.6

Version 0.9.6 adds the optional learned stationary-UI mask predictor behind the `mask`
extra. `stitch_basic(mask_model=True)` predicts one shared binary mask from a small
U-Net over previous, current and next frame stacks, with guided-filter refinement,
cross-frame voting at threshold 0.01 and vote fraction 0.1, and morphological closing
of radius 6. Explicit `ui_masks=PriorMasks(...)` input remains supported. The
rule-based visibility detector was removed from the Rust core; occlusion handling now
requires explicit masks or the learned predictor.

The general assembler exposes its thresholds and cost weights through `AssembleTuning`,
about 80 fields with defaults that preserve the previous behavior. The structure passes
through Rust `AssembleOptions.tuning` and `BasicOptions.assemble`, the FFI
`SwAssembleTuning`, and Python `AlignOptions(tuning=...)`. Seam matching fixes cover the
vertical second-difference pivots, the continuity residual as the default seam cost, a
narrow color band, an adjacency coverage gate, deterministic overlap vote ordering,
informative-fraction gating for overlap verification, and arbitration between uniform
and general layouts by pixel agreement and tiling coverage.

Three optional stitching modes join `AlignOptions`, each defaulting to off so the
standard ordered pipeline is unchanged. `unordered=True` recovers the scroll order from
the frames themselves: it finds the common scroll step, chains the frames that follow
it, and attaches a short final scroll by matching content rows, so shuffled input
produces the same page as ordered input. `place_only=True` copies each output pixel from
the single frame where it sits farthest from the frame edge and crops overlaps, with no
per-pixel blending, so every output pixel equals a source pixel. `crop_ui=True` removes
fixed headers, footers and side rails that repeat across frames by cropping width and
height before stitching, and requires all frames to share one size. On the ten-layout
mobile showcase, shuffled input matches ordered output byte for byte on all ten layouts
and the mask-clean path leaves zero dirty pixels on all ten.

Every `BasicResult` and `LayeredResult` now carries `confidence`, `support_fraction` and
`unverified_fraction`, even when diagnostics are off. `confidence` is the mean per-pixel
trust from 0 to 1: a white unobserved pixel scores 0, one frame 0.3, two frames 0.6, and
three or more frames 1.0. `support_fraction` is the share of pixels confirmed by at least
two independent frames, and `unverified_fraction` is the share left white because no
frame covered them. The C ABI moves from version 6 to version 7 to carry these fields.

## Limitations

The mask model is trained on synthetic pages; generalization to real applications is
not established. Pixels covered by UI in every frame remain white. Full
research-prototype numerical parity, the 30-frame, UI and Japanese suites, and
cross-platform verification are still not established. JPEG, video, HEIC, OCR and
semantic segmentation are not supported. See `PORT_STATUS.md` for detailed differences
and acceptance tests.
