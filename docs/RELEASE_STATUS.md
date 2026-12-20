# Release status: ScrollWeave Python/Rust 0.9.8

ScrollWeave is a Rust-core Python library. The native build and regression tests were
verified on Windows with Rust 1.93.1 and Python 3.12.7. Published to PyPI as
[scrollweave 0.9.8](https://pypi.org/project/scrollweave/0.9.8/) with Linux, Windows and
macOS wheels plus an sdist. A clean `pip install scrollweave==0.9.8` environment passes
`tools/smoke_test.py` and the stitching-mode checks, including `crop_ui` without PyTorch.
GitHub Release: [v0.9.8](https://github.com/xtr-hub/scrollweave/releases/tag/v0.9.8).

The core package declares no runtime dependencies: the Python frontend uses the standard
library and the Rust core uses no external crates. The optional `mask` extra installs
PyTorch for the learned stationary-UI mask predictor. Building from source requires
Rust/Cargo and a platform linker. Native reconstruction runs in Rust; Python calls it
through ctypes, coordinates viewport and scroll estimation, and copies results.

## Verification on Windows

`cargo test --workspace --all-targets` passes 49 tests (30 library, 8 edge-case,
5 integration, 6 layered), Python `unittest` passes 45/45 with no skips, and
`tools/smoke_test.py --source` passes against the source tree at ABI version 7. The
shipped 3-frame fixture reconstructs its 120x330 truth page byte-exactly with known
positions, and the CLI stitch output is pixel-exact. `cargo clippy -D warnings`,
`cargo fmt --check`, `ruff format --check` and `ruff check` are clean.

The 120-page deterministic headless-Chrome corpus passes 120/120 automatic and
120/120 known-geometry through the layered pipeline: exact truth width and height on
every page, zero missing pixels, max MAE 0.069, min exact 99.848%, median MAE 0.000
and median exact 100% over 446,559,168 compared pixels.

A 100-page synthetic mobile corpus covers ten layout families with ten pages each,
390x844 viewports and 1851 frames total. With `stitch_basic(mask_model=True)` the
reconstruction leaves zero pixels at color difference 8 or more from the hidden-UI
truth on all 100 pages, re-verified for this release. Direct stitching without
occlusion detection leaves 8,342,057 such pixels on the same corpus. The mask path
blanks 1,375,496 observed content pixels, which remain white; mean per-page pixel
agreement is 94.4%. Content under the UI is never fabricated.

## Expanded randomized corpus

A larger corpus stresses every mode under random capture and shuffle seeds. It has
180 pages: ten layout families, three capture seeds (11, 29, 47) and six repetitions
each, 390x844 viewports, 3119 frames, and a constant per-page scroll step ranging
from 186 to 520 pixels. Each page is evaluated in five modes against the hidden-UI
truth. Two residue counts are reported: full-frame dirty8, and content dirty8 that
excludes the union of the UI label regions so content quality is judged independently
of kept interface pixels.

Ordered and `place_only` reconstruct every content pixel exactly on all 180 pages
(content dirty8 zero). Both keep the fixed interface, so their full-frame residue is
the retained UI.

`crop_ui` and `mask_clean` remove the interface and leave zero content dirty8 on all
180 pages. They reach a fully clean page on 174 of 180. The six layout-7 pages carry a
thin UI-edge residue from the learned predictor, 2372 pixels for `crop_ui` and 2400
for `mask_clean`, all inside UI regions.

`unordered` matches the ordered page byte for byte on 174 of 180 pages. The six
exceptions are large captures of 18 to 32 frames with repeating content, where the
true adjacent scroll offsets cannot be separated from content-row aliases; ordered
input reconstructs those pages exactly.

On the ten-layout mobile showcase, shuffled input matches ordered output byte for
byte on all ten layouts and the mask-clean path leaves zero dirty pixels on all ten.

Timing at 390x844: CUDA end-to-end averages 23.9 ms per frame with 12.5 ms per frame
for mask prediction alone; CPU end-to-end measures about 175 ms per frame. The speed
targets for this release are 50 ms per frame on GPU and 300 ms per frame on CPU.

## Changes in 0.9.8

Version 0.9.8 fixes the `crop_ui` fallback when PyTorch is absent. The automatic
predictor call now catches the import error raised by a missing `torch` and falls back
to `place_only`, so a default zero-dependency install returns a clean cropped page
instead of raising `ModuleNotFoundError`. A regression test covers the fallback. The
0.9.7 hardening of every stitching mode on the larger randomized corpus is included.

`crop_ui=True` now yields a clean page by itself. When no explicit `ui_masks` are
supplied it calls the learned stationary-UI predictor automatically, aligns the full
frames, crops the fixed bands and composites at the recovered positions. Without
PyTorch it falls back to `place_only` so the result carries no per-pixel voting ghosts.
The reported poses are the cropped positions and the viewport top is shifted by the
cropped header height.

`unordered=True` recovers the scroll order more reliably on repeating content and
large frame counts. Each pair contributes several offset hypotheses: exact content-row
support that ignores stationary UI, and both NCC directions verified against content
rows so a fixed-band alias cannot pass. The fundamental scroll step is detected from
the k=1 confidence, a second pass adds the best step-multiple candidate per pair, and
an integer-index consensus assigns each frame a unique scroll index anchored on the
most connected frame. Frames outside the step chain, such as a short final scroll,
attach by their best verified match, preferring placements that extend the covered
range and rejecting any position already taken.

The ordered path gains an interior step-consistency check. Interior scroll steps share
one step size and only the final scroll may be short. When an interior step departs
from the median, the consensus estimate replaces the adjacent match even if the
positions still increase. This repairs pages where a repeating-content alias compressed
one interior step while keeping the sequence monotonic.

The 0.9.6 feature set is unchanged: the optional learned stationary-UI mask predictor
behind the `mask` extra, `stitch_basic(mask_model=True)` with guided-filter refinement
and cross-frame voting, explicit `ui_masks=PriorMasks(...)` input, the `AssembleTuning`
thresholds, the three optional modes `unordered`, `place_only` and `crop_ui`, and the
`confidence`, `support_fraction` and `unverified_fraction` fields on every result at
C ABI version 7.

## Limitations

The mask model is trained on synthetic pages; generalization to real applications is
not established. Pixels covered by UI in every frame remain white. On the expanded
corpus, six large repeating-content pages remain where the unordered consensus cannot
separate the true adjacent offsets from aliases; ordered input reconstructs them
exactly. The learned predictor leaves a thin UI-edge residue on six layout-7 pages;
the residue stays inside UI regions and content pixels are exact. Full
research-prototype numerical parity, the 30-frame, UI and Japanese suites, and
cross-platform verification are still not established. JPEG, video, HEIC, OCR and
semantic segmentation are not supported. See `PORT_STATUS.md` for detailed differences
and acceptance tests.