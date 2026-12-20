//! Basic 2D document reconstruction. Original RGB source pixels are copied into
//! the output at integer coordinates and no pixels are fabricated.
use crate::align::{match_pair, Match};
use crate::assemble::{self, AssembleOptions, AssembleTuning};
use crate::codec::write_image;
use crate::feature::{screen_activity, Feature};
use crate::graph::{self, Edge};
use crate::image::{err, Image, SwResult};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct BasicOptions {
    /// Exact per-frame document origins when supplied. Skips geometric estimation.
    pub known_positions: Option<Vec<(i32, i32)>>,
    /// Top and exclusive bottom of content in the source viewport. When omitted,
    /// the viewport is trimmed automatically and conservatively.
    pub viewport: Option<(usize, usize)>,
    pub min_overlap: f64,
    pub min_match_score: f64,
    pub auto_trim: bool,
    pub diagnostics: bool,
    /// Tunables for the general assembler used when frames differ in size or
    /// the uniform scrolling path fails.
    pub assemble: AssembleTuning,
    /// Optional per-frame occlusion masks, one byte per pixel. Non-zero
    /// pixels are excluded from reconstruction; a pixel left without a clean
    /// observation stays unobserved.
    pub occlusion_masks: Option<Vec<Vec<u8>>>,
    /// Recover the scroll order from the frames so the input order does not
    /// matter. Finds the common scroll step, chains the frames that follow it,
    /// and attaches leftover frames by matching content rows. Default off keeps
    /// the faster ordered matching.
    pub unordered: bool,
    /// Copy each output pixel from the one frame where it is most central.
    /// Skips cross frame voting so fixed UI stays whole and does not break
    /// into fragments.
    pub place_only: bool,
    /// Crop bands that look the same in every frame before stitching. Removes
    /// fixed headers footers and side rails with simple width and height cuts.
    pub crop_ui: bool,
}
impl Default for BasicOptions {
    fn default() -> Self {
        Self {
            known_positions: None,
            viewport: None,
            min_overlap: 0.18,
            min_match_score: 0.54,
            auto_trim: true,
            diagnostics: true,
            assemble: AssembleTuning::default(),
            occlusion_masks: None,
            unordered: false,
            place_only: false,
            crop_ui: false,
        }
    }
}
/// Reliability of a reconstruction. Always computed so a caller can tell how
/// much of the output to trust without asking for diagnostic images.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reliability {
    /// Fraction of output pixels confirmed by more than one independent frame.
    pub support_fraction: f64,
    /// Fraction of output pixels left white because no clean frame saw them.
    pub unobserved_fraction: f64,
    /// Overall trust score in 0..1. Corroborated pixels count fully, single
    /// frame pixels count partly, white pixels count zero.
    pub confidence: f64,
}
#[derive(Clone, Debug)]
pub struct StitchDiagnostics {
    pub coverage: Image,
    pub confidence: Image,
    pub provenance: Image,
    pub screen_mask: Image,
    pub independent_support_ratio: f64,
    pub unknown_ratio: f64,
}
#[derive(Clone, Debug)]
pub struct StitchResult {
    pub image: Image,
    pub positions: Vec<Option<(i32, i32)>>,
    pub viewport: (usize, usize),
    pub graph_edges: usize,
    pub graph_rejected: usize,
    pub graph_residual: f64,
    pub warnings: Vec<String>,
    pub reliability: Reliability,
    pub diagnostics: Option<StitchDiagnostics>,
}
impl StitchResult {
    pub fn save(&self, path: impl AsRef<Path>) -> SwResult<()> {
        write_image(path, &self.image)
    }
    pub fn save_debug(&self, directory: impl AsRef<Path>) -> SwResult<()> {
        std::fs::create_dir_all(&directory)?;
        if let Some(ref d) = self.diagnostics {
            let p = directory.as_ref();
            write_image(p.join("coverage.png"), &d.coverage)?;
            write_image(p.join("confidence.png"), &d.confidence)?;
            write_image(p.join("provenance.png"), &d.provenance)?;
            write_image(p.join("screen_mask.png"), &d.screen_mask)?
        }
        Ok(())
    }
}
/// Run the basic 2D pipeline with a fixed robust matching mode.
pub fn stitch_basic(images: &[Image], options: &BasicOptions) -> SwResult<StitchResult> {
    reconstruct_basic(images, options)
}
fn automatic_viewport(images: &[Image], feats: &[Feature], auto_trim: bool) -> (usize, usize) {
    let h = images[0].height;
    if !auto_trim || images.len() < 3 {
        return (0, h);
    }
    let a = screen_activity(feats);
    let minrun = (h / 50).max(8);
    let maxtrim = (h / 3).max(15);
    let active = |y: usize| a[y] >= 0.26;
    let mut top = 0;
    let mut candidate = 0;
    for y in 0..maxtrim.min(h) {
        if active(y) {
            candidate += 1;
            if candidate >= minrun {
                top = y + 1 - minrun;
                break;
            }
        } else {
            candidate = 0
        }
    }
    let mut bottom = h;
    candidate = 0;
    for y in (h - maxtrim.min(h)..h).rev() {
        if active(y) {
            candidate += 1;
            if candidate >= minrun {
                bottom = y + minrun;
                break;
            }
        } else {
            candidate = 0
        }
    }
    // Trim a border only when a run of `minrun` active rows is found within
    // `maxtrim` rows; a border shorter than `minrun` rows is left intact.
    if top < minrun {
        top = 0
    }
    if h - bottom < minrun {
        bottom = h
    }
    if bottom <= top + (h / 4) {
        (0, h)
    } else {
        (top, bottom)
    }
}
/// Find bands that look the same in every frame. A fixed header footer or rail
/// does not move when the page scrolls so its rows or columns match across all
/// frames. Returns the content bounds top bottom left right to keep.
fn fixed_ui_bounds(images: &[Image]) -> (usize, usize, usize, usize) {
    let w = images[0].width;
    let h = images[0].height;
    if images.len() < 2 {
        return (0, h, 0, w);
    }
    let row_fixed = |y: usize| -> bool {
        for x in (0..w).step_by((w / 32).max(1)) {
            let base = images[0].pixel(x, y);
            if images
                .iter()
                .skip(1)
                .any(|im| difference(base, im.pixel(x, y)) > 6)
            {
                return false;
            }
        }
        true
    };
    let col_fixed = |x: usize| -> bool {
        for y in (0..h).step_by((h / 32).max(1)) {
            let base = images[0].pixel(x, y);
            if images
                .iter()
                .skip(1)
                .any(|im| difference(base, im.pixel(x, y)) > 6)
            {
                return false;
            }
        }
        true
    };
    let max_v = h / 3;
    let max_h = w / 3;
    let mut top = 0;
    while top < max_v && row_fixed(top) {
        top += 1;
    }
    let mut bottom = h;
    while bottom > h - max_v && bottom > top && row_fixed(bottom - 1) {
        bottom -= 1;
    }
    let mut left = 0;
    while left < max_h && col_fixed(left) {
        left += 1;
    }
    let mut right = w;
    while right > w - max_h && right > left && col_fixed(right - 1) {
        right -= 1;
    }
    (top, bottom, left, right)
}
fn palette(i: usize) -> [u8; 3] {
    let colors = [
        [68, 139, 225],
        [244, 132, 65],
        [73, 194, 132],
        [185, 90, 196],
        [220, 185, 64],
        [84, 197, 204],
        [231, 102, 136],
        [147, 163, 75],
    ];
    colors[i % colors.len()]
}
fn difference(a: [u8; 3], b: [u8; 3]) -> i32 {
    (a[0] as i32 - b[0] as i32)
        .abs()
        .max((a[1] as i32 - b[1] as i32).abs())
        .max((a[2] as i32 - b[2] as i32).abs())
}
#[derive(Clone, Copy)]
struct Candidate {
    frame: usize,
    src_idx: usize,
    sx: usize,
    sy: usize,
    color: [u8; 3],
}
/// Largest per-channel difference allowed between independent unmasked
/// observations for a pixel to count as cleanly reconstructed.
const CLEAN_COLOR_TOLERANCE: i32 = 2;

fn source_selection(
    images: &[Image],
    poses: &[Option<(i32, i32)>],
    keep: &[bool],
    viewport: (usize, usize),
    masks: &[Vec<u8>],
    opts: &BasicOptions,
) -> SwResult<(Image, Option<StitchDiagnostics>, Reliability)> {
    let include_debug = opts.diagnostics;
    let require_clean = opts.occlusion_masks.is_some();
    let place_only = opts.place_only;
    let (top, bottom) = viewport;
    let mut left = i32::MAX;
    let mut upper = i32::MAX;
    let mut right = i32::MIN;
    let mut lower = i32::MIN;
    for (i, p) in poses.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        if let Some((x, y)) = p {
            left = left.min(*x);
            upper = upper.min(*y + top as i32);
            right = right.max(*x + images[i].width as i32);
            lower = lower.max(*y + bottom as i32)
        }
    }
    if left >= right || upper >= lower {
        return err("no connected content geometry");
    }
    let width = (right - left) as usize;
    let height = (lower - upper) as usize;
    let mut output = Image::solid(width, height, [255, 255, 255])?;
    let mut coverage = if include_debug {
        Some(Image::solid(width, height, [0, 0, 0])?)
    } else {
        None
    };
    let mut conf = if include_debug {
        Some(Image::solid(width, height, [0, 0, 0])?)
    } else {
        None
    };
    let mut provenance = if include_debug {
        Some(Image::solid(width, height, [0, 0, 0])?)
    } else {
        None
    };
    let mut verified = 0usize;
    let mut white = 0usize;
    let mut confidence_sum = 0f64;
    let mut samples = Vec::<Candidate>::new();
    for y in 0..height {
        for x in 0..width {
            let gx = x as i32 + left;
            let gy = y as i32 + upper;
            samples.clear();
            for (i, pose) in poses.iter().enumerate() {
                if !keep[i] {
                    continue;
                }
                if let Some((px, py)) = pose {
                    let sx = gx - *px;
                    let sy = gy - *py;
                    if sx >= 0
                        && sx < images[i].width as i32
                        && sy >= top as i32
                        && sy < bottom as i32
                    {
                        let sx = sx as usize;
                        let sy = sy as usize;
                        let src_idx = sy * images[i].width + sx;
                        samples.push(Candidate {
                            frame: i,
                            src_idx,
                            sx,
                            sy,
                            color: images[i].pixel(sx, sy),
                        })
                    }
                }
            }
            if samples.is_empty() {
                white += 1;
                continue;
            }
            let chosen: (usize, usize);
            if require_clean {
                let mut first_clean: Option<usize> = None;
                let mut clean_count = 0usize;
                let mut disagree = false;
                let mut best_margin = -1f64;
                let mut best_index = 0usize;
                for (k, c) in samples.iter().enumerate() {
                    if masks[c.frame][c.src_idx] != 0 {
                        continue;
                    }
                    if let Some(first) = first_clean {
                        if difference(c.color, samples[first].color) > CLEAN_COLOR_TOLERANCE {
                            disagree = true;
                            break;
                        }
                    } else {
                        first_clean = Some(k);
                    }
                    clean_count += 1;
                    let margin =
                        c.sx.min(images[c.frame].width - 1 - c.sx)
                            .min(c.sy - top)
                            .min(bottom - 1 - c.sy) as f64;
                    if margin > best_margin {
                        best_margin = margin;
                        best_index = k;
                    }
                }
                if first_clean.is_none() || disagree {
                    // Leave the pixel unobserved when no unmasked observation
                    // exists or independent clean frames disagree; copying a
                    // potentially contaminated observation would be unsafe.
                    white += 1;
                    if let Some(ref mut cov) = coverage {
                        let val = (samples.len() * 35).min(255) as u8;
                        cov.set(x, y, [val, val, val]);
                    }
                    if let Some(ref mut cf) = conf {
                        cf.set(x, y, [20, 20, 20]);
                    }
                    if let Some(ref mut pr) = provenance {
                        pr.set(x, y, [0, 0, 0]);
                    }
                    continue;
                }
                chosen = (best_index, clean_count.saturating_sub(1));
            } else if place_only {
                let mut best_k = 0usize;
                let mut best_margin = -1f64;
                for (k, c) in samples.iter().enumerate() {
                    let margin =
                        c.sx.min(images[c.frame].width - 1 - c.sx)
                            .min(c.sy - top)
                            .min(bottom - 1 - c.sy) as f64;
                    if margin > best_margin {
                        best_margin = margin;
                        best_k = k;
                    }
                }
                let c = samples[best_k];
                let mut support = 0usize;
                for other in samples.iter() {
                    if c.frame == other.frame {
                        continue;
                    }
                    let dd = (c.sx as i32 - other.sx as i32).abs()
                        + (c.sy as i32 - other.sy as i32).abs();
                    if dd >= 8 && difference(c.color, other.color) <= 11 {
                        support += 1;
                    }
                }
                chosen = (best_k, support);
            } else {
                let mut best: Option<(usize, f64, usize)> = None;
                for (k, c) in samples.iter().enumerate() {
                    let mut matches = 0usize;
                    let mut distinct = 0usize;
                    let mut distance = 0f64;
                    let mut count = 0usize;
                    for other in samples.iter() {
                        if c.frame == other.frame {
                            continue;
                        }
                        let dd = (c.sx as i32 - other.sx as i32).abs()
                            + (c.sy as i32 - other.sy as i32).abs();
                        if dd >= 8 {
                            distinct += 1;
                            if difference(c.color, other.color) <= 11 {
                                matches += 1
                            }
                        }
                        let d = difference(c.color, other.color) as f64;
                        distance += d.min(65.);
                        count += 1
                    }
                    let margin =
                        c.sx.min(images[c.frame].width - 1 - c.sx)
                            .min(c.sy - top)
                            .min(bottom - 1 - c.sy) as f64;
                    let score = matches as f64 * 22. + (if distinct >= 2 { 5. } else { 0. })
                        - distance / (count.max(1) as f64) * 0.35
                        + (margin / 45.).min(3.);
                    if best.map_or(true, |(_, best_score, _)| score > best_score) {
                        best = Some((k, score, matches))
                    }
                }
                let (k, _, support) = best.expect("samples is non-empty");
                chosen = (k, support);
            }
            let (best, best_support) = chosen;
            let c = samples[best];
            // Output pixels are copied directly from a source frame.
            output.set(x, y, c.color);
            confidence_sum += match best_support {
                0 => 0.3,
                1 => 0.6,
                _ => 1.0,
            };
            if best_support > 0 {
                verified += 1
            }
            if let Some(ref mut cov) = coverage {
                let val = (samples.len() * 35).min(255) as u8;
                cov.set(x, y, [val, val, val]);
            }
            if let Some(ref mut cf) = conf {
                let val = if best_support >= 2 {
                    230
                } else if best_support == 1 {
                    165
                } else {
                    70
                };
                cf.set(x, y, [val, val, val]);
            }
            if let Some(ref mut pr) = provenance {
                pr.set(x, y, palette(c.frame));
            }
        }
    }
    let ratio = verified as f64 / (width * height).max(1) as f64;
    let unknown_ratio = white as f64 / (width * height).max(1) as f64;
    let debug = if include_debug {
        let mut mask = Image::solid(images[0].width, images[0].height, [0, 0, 0])?;
        for (i, m) in masks.iter().enumerate() {
            if !keep[i] {
                continue;
            }
            for (k, &v) in m.iter().enumerate() {
                if v > 0 {
                    mask.rgb[3 * k] = mask.rgb[3 * k].saturating_add(85);
                    mask.rgb[3 * k + 1] = 20
                }
            }
        }
        Some(StitchDiagnostics {
            coverage: coverage.unwrap(),
            confidence: conf.unwrap(),
            provenance: provenance.unwrap(),
            screen_mask: mask,
            independent_support_ratio: ratio,
            unknown_ratio,
        })
    } else {
        None
    };
    let total = (width * height).max(1) as f64;
    let reliability = Reliability {
        support_fraction: ratio,
        unobserved_fraction: unknown_ratio,
        confidence: confidence_sum / total,
    };
    Ok((output, debug, reliability))
}
fn reconstruct_basic_uniform(images: &[Image], opts: &BasicOptions) -> SwResult<StitchResult> {
    if images.is_empty() {
        return err("no images");
    }
    let w = images[0].width;
    let h = images[0].height;
    if images.iter().any(|i| i.width != w || i.height != h) {
        return err(
            "stitch currently requires identical source dimensions; use compose for mixed sizes",
        );
    }
    if images.len() > 128 {
        return err("limit of 128 input frames; batch or subsample before reconstruction");
    }
    if let Some(p) = &opts.known_positions {
        if p.len() != images.len() {
            return err("known_positions must match input length");
        }
    }
    // crop_ui cuts bands that look the same in every frame before stitching.
    // Reported positions and viewport stay in original source coordinates.
    if opts.crop_ui && images.len() >= 2 {
        let (top, bottom, left, right) = fixed_ui_bounds(images);
        if top > 0 || bottom < h || left > 0 || right < w {
            let cropped = images
                .iter()
                .map(|im| im.crop(left, top, right - left, bottom - top))
                .collect::<SwResult<Vec<_>>>()?;
            let mut inner = opts.clone();
            inner.crop_ui = false;
            inner.viewport = opts.viewport.map(|(vt, vb)| {
                (
                    vt.saturating_sub(top),
                    vb.saturating_sub(top).min(bottom - top),
                )
            });
            if let Some(known) = &opts.known_positions {
                inner.known_positions = Some(
                    known
                        .iter()
                        .map(|&(x, y)| (x - left as i32, y - top as i32))
                        .collect(),
                );
            }
            if let Some(masks) = &opts.occlusion_masks {
                inner.occlusion_masks = Some(
                    masks
                        .iter()
                        .map(|m| {
                            let mut out = Vec::with_capacity((right - left) * (bottom - top));
                            for y in top..bottom {
                                out.extend_from_slice(&m[y * w + left..y * w + right]);
                            }
                            out
                        })
                        .collect(),
                );
            }
            let mut result = reconstruct_basic_uniform(&cropped, &inner)?;
            result.viewport = (result.viewport.0 + top, result.viewport.1 + top);
            for (x, y) in result.positions.iter_mut().flatten() {
                *x += left as i32;
                *y += top as i32;
            }
            return Ok(result);
        }
    }
    let feats = images.iter().map(Feature::extract).collect::<Vec<_>>();
    let activity = screen_activity(&feats);
    let viewport = opts
        .viewport
        .unwrap_or_else(|| automatic_viewport(images, &feats, opts.auto_trim));
    if viewport.1 > h || viewport.0 >= viewport.1 {
        return err("invalid viewport");
    }
    let mut warnings = Vec::new();
    let mut edges = Vec::<Edge>::new();
    let mut rejected = 0usize;
    let mut graph_residual = 0f64;
    let mut poses = vec![None; images.len()];
    let mut keep = vec![true; images.len()];
    if let Some(p) = &opts.known_positions {
        for (i, &xy) in p.iter().enumerate() {
            poses[i] = Some(xy)
        }
    } else {
        let count = images.len();
        let pairs = (0..count.saturating_sub(1))
            .map(|i| (i, i + 1))
            .chain((0..count.saturating_sub(2)).map(|i| (i, i + 2)))
            .collect::<Vec<_>>();
        let allow_horizontal = false;
        for (a, b) in pairs {
            let m: Option<Match> = match_pair(
                &feats[a],
                &feats[b],
                Some(&activity),
                allow_horizontal,
                opts.min_overlap,
            );
            if let Some(m) = m {
                if m.score >= opts.min_match_score && m.confidence >= 0.10 {
                    edges.push(Edge::new(a, b, &m))
                }
            }
        }
        if edges.is_empty() {
            if count == 1 {
                poses[0] = Some((0, 0))
            } else {
                return err("no reliable overlap matches; no forced guessing");
            }
        } else {
            let solution = graph::solve(count, edges.clone());
            rejected = solution.rejected.len();
            graph_residual = solution.residual;
            let mut labels = vec![usize::MAX; count];
            let mut adj = vec![Vec::new(); count];
            for e in &solution.accepted {
                adj[e.a].push(e.b);
                adj[e.b].push(e.a)
            }
            let mut sizes = Vec::new();
            let mut comp = 0;
            for i in 0..count {
                if labels[i] != usize::MAX {
                    continue;
                }
                labels[i] = comp;
                let mut stack = vec![i];
                let mut size = 0;
                while let Some(a) = stack.pop() {
                    size += 1;
                    for &b in &adj[a] {
                        if labels[b] == usize::MAX {
                            labels[b] = comp;
                            stack.push(b)
                        }
                    }
                }
                sizes.push(size);
                comp += 1
            }
            let largest = sizes
                .iter()
                .enumerate()
                .max_by_key(|(_, v)| *v)
                .map(|(i, _)| i)
                .unwrap_or(0);
            for i in 0..count {
                keep[i] = labels[i] == largest;
                if keep[i] {
                    poses[i] = solution.positions[i]
                }
            }
            if sizes.len() > 1 {
                warnings.push(format!(
                    "{} disconnected components; only largest component ({}/{}) was rendered",
                    sizes.len(),
                    sizes[largest],
                    count
                ))
            }
            if rejected > 0 {
                warnings.push(format!("{} inconsistent geometry edges excluded", rejected))
            }
        }
    }
    let mut masks = vec![vec![0u8; w * h]; images.len()];
    if let Some(user) = &opts.occlusion_masks {
        if user.len() != images.len() || user.iter().any(|m| m.len() != w * h) {
            return err("occlusion_masks must supply width*height bytes per frame");
        }
        for i in 0..images.len() {
            if keep[i] {
                masks[i].copy_from_slice(&user[i]);
            }
        }
    }
    // Rows outside the viewport cannot be observed, so mark them excluded in
    // diagnostics.
    for m in &mut masks {
        for y in 0..viewport.0 {
            m[y * w..(y + 1) * w].fill(255)
        }
        for y in viewport.1..h {
            m[y * w..(y + 1) * w].fill(255)
        }
    }
    let (image, diagnostics, reliability) =
        source_selection(images, &poses, &keep, viewport, &masks, opts)?;
    if reliability.unobserved_fraction > 0. {
        warnings.push(format!(
            "unobserved area: {:.2}% (white, not synthesized)",
            reliability.unobserved_fraction * 100.
        ))
    }
    if let Some(ref d) = diagnostics {
        if d.independent_support_ratio < 0.5 {
            warnings.push("less than half the output has independent pixel agreement; check UI and missing observations".into())
        }
    }
    Ok(StitchResult {
        image,
        positions: poses,
        viewport,
        graph_edges: edges.len(),
        graph_rejected: rejected,
        graph_residual,
        warnings,
        reliability,
        diagnostics,
    })
}

fn general_stitch(
    images: &[Image],
    opts: &BasicOptions,
    known_positions: Option<&[(i32, i32)]>,
) -> SwResult<StitchResult> {
    if images.is_empty() {
        return err("no images");
    }
    if images.len() > 128 {
        return err("limit of 128 input frames; batch or subsample before reconstruction");
    }
    let (frames, viewport) = if let Some((top, bottom)) = opts.viewport {
        if top >= bottom || images.iter().any(|image| bottom > image.height) {
            return err("invalid viewport");
        }
        let cropped = images
            .iter()
            .map(|image| image.crop(0, top, image.width, bottom - top))
            .collect::<SwResult<Vec<_>>>()?;
        (cropped, Some((top, bottom)))
    } else {
        (images.to_vec(), None)
    };
    let occlusion_masks = match &opts.occlusion_masks {
        None => None,
        Some(masks) => {
            if masks.len() != images.len()
                || masks
                    .iter()
                    .zip(images)
                    .any(|(mask, image)| mask.len() != image.width * image.height)
            {
                return err("occlusion_masks must supply width*height bytes per frame");
            }
            let cropped = match opts.viewport {
                Some((top, bottom)) => masks
                    .iter()
                    .zip(images)
                    .map(|(mask, image)| mask[top * image.width..bottom * image.width].to_vec())
                    .collect(),
                None => masks.clone(),
            };
            Some(cropped)
        }
    };
    let result = assemble::assemble(
        &frames,
        &AssembleOptions {
            min_overlap: opts.min_overlap,
            diagnostics: opts.diagnostics,
            known_positions: known_positions.map(|values| values.to_vec()),
            occlusion_masks,
            tuning: opts.assemble.clone(),
        },
    )?;
    let viewport = viewport.unwrap_or((
        0,
        frames.iter().map(|image| image.height).max().unwrap_or(1),
    ));
    let diagnostics = result.diagnostics.map(|d| StitchDiagnostics {
        coverage: d.coverage,
        confidence: d.confidence,
        provenance: d.provenance,
        screen_mask: d.screen_mask,
        independent_support_ratio: d.support_ratio,
        unknown_ratio: d.unknown_ratio,
    });
    Ok(StitchResult {
        image: result.image,
        positions: result.positions,
        viewport,
        graph_edges: result.edges,
        graph_rejected: result.rejected,
        graph_residual: result.residual,
        warnings: result.warnings,
        reliability: Reliability {
            support_fraction: result.support_ratio,
            unobserved_fraction: result.unknown_ratio,
            confidence: result.confidence,
        },
        diagnostics,
    })
}

const LAYOUT_AGREEMENT_DELTA: i32 = 12;

/// How well a layout explains the frames. Overlapping frames are scored by the
/// fraction of pixel pairs that agree within [`LAYOUT_AGREEMENT_DELTA`]; layouts
/// without overlap are scored by how completely they tile their bounding box.
/// Unplaced frames score zero.
fn layout_agreement(images: &[Image], positions: &[Option<(i32, i32)>]) -> f64 {
    let n = images.len();
    let mut agreeing = 0u64;
    let mut total = 0u64;
    let mut placed = 0usize;
    for i in 0..n {
        let Some((xi, yi)) = positions[i] else {
            continue;
        };
        placed += 1;
        let a = &images[i];
        for (j, b) in images.iter().enumerate().skip(i + 1) {
            let Some((xj, yj)) = positions[j] else {
                continue;
            };
            let x0 = (xi as i64).max(xj as i64);
            let x1 = (xi as i64 + a.width as i64).min(xj as i64 + b.width as i64);
            let y0 = (yi as i64).max(yj as i64);
            let y1 = (yi as i64 + a.height as i64).min(yj as i64 + b.height as i64);
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            let width = (x1 - x0) as usize;
            let height = (y1 - y0) as usize;
            let ax = (x0 - xi as i64) as usize;
            let ay = (y0 - yi as i64) as usize;
            let bx = (x0 - xj as i64) as usize;
            let by = (y0 - yj as i64) as usize;
            for row in 0..height {
                let pa = ((ay + row) * a.width + ax) * 3;
                let pb = ((by + row) * b.width + bx) * 3;
                for column in 0..width {
                    let ia = pa + column * 3;
                    let ib = pb + column * 3;
                    total += 1;
                    if (a.rgb[ia] as i32 - b.rgb[ib] as i32).abs() <= LAYOUT_AGREEMENT_DELTA
                        && (a.rgb[ia + 1] as i32 - b.rgb[ib + 1] as i32).abs()
                            <= LAYOUT_AGREEMENT_DELTA
                        && (a.rgb[ia + 2] as i32 - b.rgb[ib + 2] as i32).abs()
                            <= LAYOUT_AGREEMENT_DELTA
                    {
                        agreeing += 1;
                    }
                }
            }
        }
    }
    if placed < n {
        return 0.0;
    }
    if total == 0 {
        // Pieces that abut without overlap are scored by how completely
        // they tile their bounding box.
        let mut min_x = i64::MAX;
        let mut min_y = i64::MAX;
        let mut max_x = i64::MIN;
        let mut max_y = i64::MIN;
        let mut area = 0i64;
        for (image, position) in images.iter().zip(positions) {
            let Some((x, y)) = *position else {
                return 0.0;
            };
            min_x = min_x.min(x as i64);
            min_y = min_y.min(y as i64);
            max_x = max_x.max(x as i64 + image.width as i64);
            max_y = max_y.max(y as i64 + image.height as i64);
            area += (image.width * image.height) as i64;
        }
        let bounds = (max_x - min_x).max(1) * (max_y - min_y).max(1);
        return (area as f64 / bounds as f64).clamp(0.0, 1.0);
    }
    agreeing as f64 / total as f64
}

/// Recover the scroll order of shuffled frames. Match every pair, find the
/// scroll step shared by the most matches, and keep only offsets that are whole
/// multiples of that step. Repeating fixed UI produces false offsets that are
/// not step multiples, so this drops them. Returns frame indices sorted by
/// scroll position.
fn recover_scroll_order(images: &[Image], opts: &BasicOptions) -> SwResult<Vec<usize>> {
    let n = images.len();
    if n <= 1 {
        return Ok((0..n).collect());
    }
    let feats = images.iter().map(Feature::extract).collect::<Vec<_>>();
    let activity = screen_activity(&feats);
    let mut edges = Vec::<(usize, usize, i32, f64)>::new();
    for i in 0..n {
        for j in i + 1..n {
            if let Some(m) = match_pair(
                &feats[i],
                &feats[j],
                Some(&activity),
                false,
                opts.min_overlap,
            ) {
                if m.score >= opts.min_match_score && m.confidence >= 0.10 {
                    edges.push((i, j, m.dy, m.overlap));
                }
            }
        }
    }
    if edges.is_empty() {
        return err("no reliable overlap matches; no forced guessing");
    }
    // The scroll step is the offset shared by the most matches. Repeating
    // chrome creates false offsets, but they are not whole multiples of the
    // step, so keeping only step multiples drops them.
    let mut step = 0i32;
    let mut step_weight = 0f64;
    for &(_, _, cand, _) in &edges {
        let s = cand.abs();
        if s == 0 {
            continue;
        }
        let mut wt = 0.;
        for &(_, _, dy, w) in &edges {
            if (dy.abs() - s).abs() <= 3 {
                wt += w;
            }
        }
        if wt > step_weight {
            step_weight = wt;
            step = s;
        }
    }
    if step == 0 {
        return err("no reliable overlap matches; no forced guessing");
    }
    let is_step = |dy: i32| {
        let a = dy.abs();
        let k = (a as f64 / step as f64).round() as i32;
        k >= 1 && (a - k * step).abs() <= 3
    };
    let mut clean: Vec<(usize, usize, i32, f64)> = edges
        .iter()
        .copied()
        .filter(|&(_, _, dy, _)| is_step(dy))
        .collect();
    if clean.is_empty() {
        clean = edges.clone();
    }
    clean.sort_by(|a, b| b.3.total_cmp(&a.3));
    // Build the chain from the highest-overlap step edges. True scroll
    // neighbors share the most pixels; a false alias that happens to land near
    // a step multiple has far less overlap and must not place a frame.
    let max_w = clean.iter().map(|e| e.3).fold(0f64, f64::max);
    let backbone: Vec<(usize, usize, i32, f64)> = clean
        .iter()
        .copied()
        .filter(|e| e.3 >= 0.8 * max_w)
        .collect();
    let tree_edges = if backbone.is_empty() {
        &clean
    } else {
        &backbone
    };
    fn root(parent: &mut [usize], a: usize) -> usize {
        let mut x = a;
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut parent = (0..n).collect::<Vec<_>>();
    let mut adj = vec![Vec::<(usize, i32)>::new(); n];
    for &(a, b, dy, _) in tree_edges {
        let ra = root(&mut parent, a);
        let rb = root(&mut parent, b);
        if ra != rb {
            parent[ra] = rb;
            adj[a].push((b, dy));
            adj[b].push((a, -dy));
        }
    }
    let mut y = vec![i32::MAX; n];
    y[0] = 0;
    let mut stack = vec![0];
    while let Some(a) = stack.pop() {
        for &(b, dy) in &adj[a] {
            if y[b] == i32::MAX {
                y[b] = y[a].saturating_add(dy);
                stack.push(b);
            }
        }
    }
    // Frames left out of the step chain, such as a short final scroll, attach
    // to a placed frame by counting pixel-identical rows. The true neighbor
    // shares hundreds of rows; a repeated-chrome alias shares only a few.
    fn row_offset(a: &Image, b: &Image) -> Option<(i32, usize)> {
        use std::collections::HashMap;
        use std::hash::{Hash, Hasher};
        let stride = a.width * 3;
        let mut buckets: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
        for (k, im) in [a, b].iter().enumerate() {
            for y in 0..a.height {
                let row = &im.rgb[y * stride..(y + 1) * stride];
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                row.hash(&mut hasher);
                buckets.entry(hasher.finish()).or_default().push((k, y));
            }
        }
        let mut votes: HashMap<i32, usize> = HashMap::new();
        for entries in buckets.values() {
            for &(ka, ya) in entries {
                for &(kb, yb) in entries {
                    if ka == 0 && kb == 1 {
                        let dy = ya as i32 - yb as i32;
                        if dy != 0 {
                            *votes.entry(dy).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        votes.into_iter().max_by_key(|&(_, c)| c)
    }
    let min_votes = (images[0].height / 20).max(8);
    loop {
        let mut progress = false;
        let placed: Vec<i32> = y.iter().copied().filter(|&v| v != i32::MAX).collect();
        let ymin = placed.iter().copied().min().unwrap_or(0);
        let ymax = placed.iter().copied().max().unwrap_or(0);
        for u in 0..n {
            if y[u] != i32::MAX {
                continue;
            }
            let mut best_ext: Option<(i32, usize)> = None;
            let mut best_any: Option<(i32, usize)> = None;
            for v in 0..n {
                if y[v] == i32::MAX {
                    continue;
                }
                if let Some((dy, votes)) = row_offset(&images[v], &images[u]) {
                    if votes >= min_votes {
                        let pos = y[v].saturating_add(dy);
                        if best_any.map_or(true, |(_, bv)| votes > bv) {
                            best_any = Some((pos, votes));
                        }
                        // A leftover scroll frame extends the covered range
                        // instead of landing inside it, which repeated chrome
                        // can otherwise fake.
                        if (pos > ymax || pos < ymin) && best_ext.map_or(true, |(_, bv)| votes > bv)
                        {
                            best_ext = Some((pos, votes));
                        }
                    }
                }
            }
            if let Some((pos, _)) = best_ext.or(best_any) {
                y[u] = pos;
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_by_key(|&i| (y[i] == i32::MAX, y[i], i));
    Ok(order)
}

/// Stitch frames whose input order is unknown. Recover the scroll order, run
/// the reliable adjacent path on the reordered frames, then map positions back
/// to the original input order.
fn reconstruct_basic_unordered(images: &[Image], opts: &BasicOptions) -> SwResult<StitchResult> {
    let order = recover_scroll_order(images, opts)?;
    let reordered = order.iter().map(|&i| images[i].clone()).collect::<Vec<_>>();
    let mut inner = opts.clone();
    inner.unordered = false;
    let mut result = reconstruct_basic_uniform(&reordered, &inner)?;
    let mut poses = vec![None; images.len()];
    for (k, &orig) in order.iter().enumerate() {
        poses[orig] = result.positions[k];
    }
    result.positions = poses;
    Ok(result)
}

fn reconstruct_basic(images: &[Image], opts: &BasicOptions) -> SwResult<StitchResult> {
    if images.is_empty() {
        return err("no images");
    }
    let uniform = images
        .iter()
        .all(|image| image.width == images[0].width && image.height == images[0].height);
    if opts.crop_ui {
        if !uniform {
            return err("crop_ui requires identical source dimensions");
        }
        if opts.unordered {
            return reconstruct_basic_unordered(images, opts);
        }
        return reconstruct_basic_uniform(images, opts);
    }
    if !uniform {
        if let Some(known) = &opts.known_positions {
            if known.len() != images.len() {
                return err("known_positions must match input length");
            }
            return general_stitch(images, opts, Some(known));
        }
        return general_stitch(images, opts, None);
    }
    if let Some(known) = &opts.known_positions {
        if known.len() != images.len() {
            return err("known_positions must match input length");
        }
        // Known geometry stays on the exact-pixel screenshot path when the
        // requested source band is compatible with every frame.
        if opts.viewport.map_or(true, |(top, bottom)| {
            top < bottom && bottom <= images[0].height
        }) {
            match reconstruct_basic_uniform(images, opts) {
                Ok(result) => return Ok(result),
                Err(_) => return general_stitch(images, opts, Some(known)),
            }
        }
        return general_stitch(images, opts, Some(known));
    }
    if opts.unordered {
        return reconstruct_basic_unordered(images, opts);
    }
    if opts.viewport.is_some() {
        return match reconstruct_basic_uniform(images, opts) {
            Ok(result) => Ok(result),
            Err(uniform_error) => match general_stitch(images, opts, None) {
                Ok(result) => Ok(result),
                Err(_) => Err(uniform_error),
            },
        };
    }
    match reconstruct_basic_uniform(images, opts) {
        Ok(result) => {
            let agreement = layout_agreement(images, &result.positions);
            if agreement >= opts.assemble.uniform_agreement_threshold {
                return Ok(result);
            }
            // The scrolling layout does not fit the frames pixel-wise. Try
            // the general assembler and keep it only when it fits better.
            match general_stitch(images, opts, None) {
                Ok(general) => {
                    let general_agreement = layout_agreement(images, &general.positions);
                    if general_agreement > agreement {
                        Ok(general)
                    } else {
                        Ok(result)
                    }
                }
                Err(_) => Ok(result),
            }
        }
        Err(uniform_error) => match general_stitch(images, opts, None) {
            Ok(result) => Ok(result),
            Err(general_error) => {
                if images.len() > 1 && uniform_error.message.contains("no reliable overlap") {
                    Err(general_error)
                } else {
                    Err(uniform_error)
                }
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_position_recover() {
        let mut doc = Image::solid(35, 180, [255, 255, 255]).unwrap();
        for y in 0..180 {
            for x in 0..35 {
                doc.set(
                    x,
                    y,
                    [
                        ((y * 13 + x * 37) % 256) as u8,
                        ((x * 11 + y * 19) % 256) as u8,
                        ((x * y + 123) % 256) as u8,
                    ],
                )
            }
        }
        let images = vec![
            doc.crop(0, 0, 35, 90).unwrap(),
            doc.crop(0, 40, 35, 90).unwrap(),
            doc.crop(0, 90, 35, 90).unwrap(),
        ];
        let options = BasicOptions {
            known_positions: Some(vec![(0, 0), (0, 40), (0, 90)]),
            auto_trim: false,
            ..BasicOptions::default()
        };
        let res = stitch_basic(&images, &options).unwrap();
        assert_eq!(res.image, doc);
    }

    #[test]
    fn occlusion_masks_leave_only_clean_observations() {
        let mut doc = Image::solid(16, 70, [255, 255, 255]).unwrap();
        for y in 0..70 {
            for x in 0..16 {
                doc.set(
                    x,
                    y,
                    [
                        (y * 7 % 251) as u8,
                        (x * 19 % 251) as u8,
                        ((x + y) % 251) as u8,
                    ],
                );
            }
        }
        let images = vec![
            doc.crop(0, 0, 16, 30).unwrap(),
            doc.crop(0, 20, 16, 30).unwrap(),
            doc.crop(0, 40, 16, 30).unwrap(),
        ];
        let mut frame_mask = vec![0u8; 16 * 30];
        for y in 20..25 {
            for x in 0..16 {
                frame_mask[y * 16 + x] = 255;
            }
        }
        let mut second_mask = vec![0u8; 16 * 30];
        for y in 0..5 {
            for x in 0..16 {
                second_mask[y * 16 + x] = 255;
            }
        }
        let options = BasicOptions {
            known_positions: Some(vec![(0, 0), (0, 20), (0, 40)]),
            viewport: Some((0, 30)),
            auto_trim: false,
            occlusion_masks: Some(vec![frame_mask, second_mask, vec![0u8; 16 * 30]]),
            ..BasicOptions::default()
        };
        let res = stitch_basic(&images, &options).unwrap();
        assert_eq!((res.image.width, res.image.height), (16, 70));
        for y in 0..70 {
            for x in 0..16 {
                let got = res.image.pixel(x, y);
                if (20..25).contains(&y) {
                    assert_eq!(got, [255, 255, 255], "masked pixel {x},{y} was not blank");
                } else {
                    assert_eq!(got, doc.pixel(x, y), "clean pixel {x},{y} changed");
                }
            }
        }
    }

    fn texture(w: usize, h: usize) -> Image {
        let mut doc = Image::solid(w, h, [255, 255, 255]).unwrap();
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 17 + y * 11 + (x * y) % 173) % 256) as u8;
                doc.set(
                    x,
                    y,
                    [v, v.wrapping_add((y % 19) as u8), v ^ ((x * 3) % 256) as u8],
                );
            }
        }
        doc
    }

    #[test]
    fn unordered_shuffled_input_recover() {
        let doc = texture(40, 200);
        let frames = [
            doc.crop(0, 0, 40, 120).unwrap(),
            doc.crop(0, 40, 40, 120).unwrap(),
            doc.crop(0, 80, 40, 120).unwrap(),
        ];
        let shuffled = vec![frames[2].clone(), frames[0].clone(), frames[1].clone()];
        let options = BasicOptions {
            auto_trim: false,
            unordered: true,
            ..BasicOptions::default()
        };
        let res = stitch_basic(&shuffled, &options).unwrap();
        assert_eq!(res.image, doc);
    }

    #[test]
    fn place_only_reproduces_source_pixels() {
        let doc = texture(40, 200);
        let frames = vec![
            doc.crop(0, 0, 40, 120).unwrap(),
            doc.crop(0, 40, 40, 120).unwrap(),
            doc.crop(0, 80, 40, 120).unwrap(),
        ];
        let options = BasicOptions {
            known_positions: Some(vec![(0, 0), (0, 40), (0, 80)]),
            auto_trim: false,
            place_only: true,
            ..BasicOptions::default()
        };
        let res = stitch_basic(&frames, &options).unwrap();
        assert_eq!(res.image, doc);
        assert!(res.reliability.confidence > 0.0);
    }

    #[test]
    fn crop_ui_removes_fixed_bands() {
        let (w, h, head, foot, rail) = (40usize, 120usize, 12usize, 8usize, 6usize);
        let content_h = h - head - foot;
        let doc = texture(w - rail, 200);
        let mut frames = Vec::new();
        for origin in [0usize, 40, 80] {
            let content = doc.crop(0, origin, w - rail, content_h).unwrap();
            let mut f = Image::solid(w, h, [0, 0, 0]).unwrap();
            for y in 0..content_h {
                for x in 0..w - rail {
                    f.set(rail + x, head + y, content.pixel(x, y));
                }
            }
            for y in 0..head {
                for x in 0..w {
                    f.set(x, y, [10, 10, 10]);
                }
            }
            for y in h - foot..h {
                for x in 0..w {
                    f.set(x, y, [10, 10, 10]);
                }
            }
            for y in 0..h {
                for x in 0..rail {
                    f.set(x, y, [200, 0, 0]);
                }
            }
            frames.push(f);
        }
        let options = BasicOptions {
            auto_trim: false,
            crop_ui: true,
            ..BasicOptions::default()
        };
        let res = stitch_basic(&frames, &options).unwrap();
        assert_eq!(res.image.width, w - rail);
        assert_eq!(res.image, doc.crop(0, 0, w - rail, 180).unwrap());
        for y in 0..res.image.height {
            for x in 0..res.image.width {
                let p = res.image.pixel(x, y);
                assert_ne!(p, [200, 0, 0], "rail residue at {x},{y}");
                assert_ne!(p, [10, 10, 10], "header residue at {x},{y}");
            }
        }
    }

    #[test]
    fn unordered_crop_ui_place_only_combine() {
        let (w, h, head, foot, rail) = (40usize, 120usize, 12usize, 8usize, 6usize);
        let content_h = h - head - foot;
        let doc = texture(w - rail, 200);
        let mut frames = Vec::new();
        for origin in [0usize, 40, 80] {
            let content = doc.crop(0, origin, w - rail, content_h).unwrap();
            let mut f = Image::solid(w, h, [0, 0, 0]).unwrap();
            for y in 0..content_h {
                for x in 0..w - rail {
                    f.set(rail + x, head + y, content.pixel(x, y));
                }
            }
            for y in 0..head {
                for x in 0..w {
                    f.set(x, y, [10, 10, 10]);
                }
            }
            for y in h - foot..h {
                for x in 0..w {
                    f.set(x, y, [10, 10, 10]);
                }
            }
            for y in 0..h {
                for x in 0..rail {
                    f.set(x, y, [200, 0, 0]);
                }
            }
            frames.push(f);
        }
        let shuffled = vec![frames[2].clone(), frames[0].clone(), frames[1].clone()];
        let options = BasicOptions {
            auto_trim: false,
            unordered: true,
            crop_ui: true,
            place_only: true,
            ..BasicOptions::default()
        };
        let res = stitch_basic(&shuffled, &options).unwrap();
        assert_eq!(res.image, doc.crop(0, 0, w - rail, 180).unwrap());
    }

    #[test]
    fn reliability_reported_without_diagnostics() {
        let doc = texture(40, 200);
        let frames = vec![
            doc.crop(0, 0, 40, 120).unwrap(),
            doc.crop(0, 40, 40, 120).unwrap(),
            doc.crop(0, 80, 40, 120).unwrap(),
        ];
        let options = BasicOptions {
            known_positions: Some(vec![(0, 0), (0, 40), (0, 80)]),
            auto_trim: false,
            diagnostics: false,
            ..BasicOptions::default()
        };
        let res = stitch_basic(&frames, &options).unwrap();
        assert!(res.diagnostics.is_none());
        assert!(res.reliability.confidence > 0.0 && res.reliability.confidence <= 1.0);
        assert!(res.reliability.support_fraction > 0.0);
        assert_eq!(res.reliability.unobserved_fraction, 0.0);
    }
}
