//! General-purpose 2D piece assembly for arbitrary photos and cut pieces.
//!
//! Unlike the scrolling-screenshot pipeline, this path makes no assumption about
//! web chrome, frame dimensions, input order or vertical-only motion. It combines
//! two complementary matchers:
//!
//! 1. Translation-invariant local keypoint matching with displacement voting and
//!    photometric verification for overlapping crops.
//! 2. Border-continuation matching for exact cuts that share no overlapping pixels.
//!
//! Relations are solved as a robust pose graph and composited by copying original
//! source pixels without synthesis or blending.

use crate::image::{err, Image, SwResult};
use std::collections::HashMap;

const MAX_IMAGES: usize = 128;
const MAX_CANVAS_WIDTH: i64 = 20_000;
const MAX_CANVAS_HEIGHT: i64 = 200_000;
const MAX_CANVAS_BYTES: i64 = 900_000_000;

const PROFILE_DEPTH: [usize; 2] = [1, 2];
const CLEAN_COLOR_TOLERANCE: i32 = 2;

const LUMA_R: f64 = 0.299;
const LUMA_G: f64 = 0.587;
const LUMA_B: f64 = 0.114;

/// Decision thresholds and cost weights for the general piece assembler.
///
/// Every field has a default used by [`AssembleOptions::default`]. Callers can
/// override individual fields without touching the solver.
#[derive(Clone, Debug)]
pub struct AssembleTuning {
    /// Spatial buckets per axis used to spread keypoints over an image.
    pub keypoint_cells: usize,
    /// Strong corners kept per keypoint bucket.
    pub keypoints_per_cell: usize,
    /// Minimum luminance step from the corner center to its ring.
    pub corner_contrast: i32,
    /// Ring positions that must pass `corner_contrast` for a corner.
    pub corner_min_points: usize,
    /// Minimum image side for keypoint extraction.
    pub keypoint_min_side: usize,
    /// Minimum descriptor dot product for a keypoint match.
    pub descriptor_min_similarity: f32,
    /// Displacement bin width, in pixels, for vote clustering.
    pub vote_bin: i32,
    /// Minimum votes in one bin for a displacement hypothesis.
    pub vote_min_support: usize,
    /// Verified overlap displacements accepted per image pair.
    pub max_overlap_candidates: usize,
    /// Scale applied to `min_overlap` to obtain the overlap verification floor.
    pub verify_fraction_scale: f64,
    /// Lower clamp for the overlap verification floor.
    pub verify_fraction_floor: f64,
    /// Upper clamp for the overlap verification floor.
    pub verify_fraction_ceiling: f64,
    /// Minimum side length, in pixels, of a verified overlap rectangle.
    pub verify_min_side: usize,
    /// Approximate pixel budget sampled inside each overlap rectangle.
    pub verify_sampling_area: f64,
    /// Minimum sampled pixels for a verification verdict.
    pub verify_min_samples: usize,
    /// Per-channel difference allowed for a pixel to count as close.
    pub pixel_close_delta: i32,
    /// Local gradient magnitude that marks a pixel as carrying structure.
    pub informed_gradient_delta: i32,
    /// Per-channel difference allowed on informative pixels.
    pub informed_close_delta: i32,
    /// Maximum mean absolute error for a smooth-region match.
    pub smooth_max_mae: f64,
    /// Minimum luma correlation for a smooth-region match.
    pub smooth_min_correlation: f64,
    /// Minimum luma standard deviation for a smooth-region match.
    pub smooth_min_std: f64,
    /// Cap, in sampled pixels, on the informative-pixel quorum.
    pub informed_quorum_cap: usize,
    /// Fraction of the capped count that the informative quorum requires.
    pub informed_quorum_fraction: f64,
    /// Fraction of all sampled pixels that the informative quorum requires.
    pub informed_quorum_area_fraction: f64,
    /// Lower bound on the informative-pixel quorum.
    pub informed_quorum_floor: usize,
    /// Minimum fraction of informative pixels that must match closely.
    pub informed_close_fraction: f64,
    /// Maximum mean absolute error on informative pixels.
    pub informed_max_mae: f64,
    /// Maximum mean absolute error over the whole overlap.
    pub textured_max_mae: f64,
    /// Minimum close-pixel fraction over the whole overlap.
    pub textured_close_fraction: f64,
    /// Weight of the close-pixel fraction in the similarity score.
    pub similarity_close_weight: f64,
    /// Weight of the luma correlation in the similarity score.
    pub similarity_correlation_weight: f64,
    /// Weight of the error term in the similarity score.
    pub similarity_mae_weight: f64,
    /// Error value at which the error term reaches zero.
    pub similarity_mae_scale: f64,
    /// Overlap fraction at which the confidence bonus saturates.
    pub overlap_confidence_scale: f64,
    /// Confidence multiplier before the overlap bonus.
    pub overlap_confidence_base: f64,
    /// Confidence multiplier gained at full overlap.
    pub overlap_confidence_gain: f64,
    /// Bonus added to the score at full overlap fraction.
    pub overlap_score_bonus: f64,
    /// Minimum informative fraction of sampled overlap pixels.
    pub informed_min_fraction: f64,
    /// Minimum fraction of the shorter side that an adjacency match must cover.
    pub adjacency_min_fraction: f64,
    /// Divisions of the edge length used for the coarse shift scan.
    pub adjacency_coarse_divisions: f64,
    /// Divisions of the edge length used for the fine shift refinement.
    pub adjacency_fine_divisions: f64,
    /// Coarse shift hypotheses refined at full resolution.
    pub adjacency_top_candidates: usize,
    /// Penalty applied to uncovered edge length when ranking shifts.
    pub adjacency_overlap_penalty: f64,
    /// Tie-breaker that favors smaller absolute shifts.
    pub adjacency_shift_tiebreak: f64,
    /// Pixel radius around a coarse shift refined at full resolution.
    pub adjacency_refine_radius: i32,
    /// Largest normalized seam cost accepted as an adjacency edge.
    pub adjacency_max_cost: f64,
    /// Cost range mapped onto the relative quality score.
    pub adjacency_cost_span: f64,
    /// Fraction of the shorter side used as the uniqueness distance.
    pub adjacency_uniqueness_distance_fraction: f64,
    /// Minimum pixel distance between distinct shift hypotheses.
    pub adjacency_uniqueness_min_distance: i32,
    /// Uniqueness factor when a distinct runner-up exists.
    pub adjacency_uniqueness_base: f64,
    /// Uniqueness gain as the runner-up margin grows.
    pub adjacency_uniqueness_gain: f64,
    /// Runner-up cost margin at which the uniqueness gain saturates.
    pub adjacency_uniqueness_margin_scale: f64,
    /// Uniqueness factor when every runner-up has the same shift.
    pub adjacency_uniqueness_same_shift: f64,
    /// Confidence floor of an accepted adjacency shift.
    pub edge_confidence_floor: f64,
    /// Confidence gained as the seam cost approaches zero.
    pub edge_confidence_gain: f64,
    /// Confidence multiplier at zero overlap length.
    pub edge_confidence_length_floor: f64,
    /// Confidence multiplier gained at full edge overlap.
    pub edge_confidence_length_gain: f64,
    /// Upper clamp on adjacency edge confidence.
    pub edge_confidence_cap: f64,
    /// Weight of the seam cost in the edge score.
    pub edge_score_cost_weight: f64,
    /// Normalized seam cost at which the cost term reaches zero.
    pub edge_score_cost_scale: f64,
    /// Weight of the overlap length in the edge score.
    pub edge_score_length_weight: f64,
    /// Weight of the boundary gap in the seam cost.
    pub profile_gap_weight: f64,
    /// Weight of the vertical continuity residual in the seam cost.
    pub profile_seam_weight: f64,
    /// Seam-row variation at which adjacency evidence reaches half weight.
    pub profile_activity_scale: f64,
    /// Evidence floor kept for seams whose rows are completely blank.
    pub blank_seam_evidence: f64,
    /// Weight of the interior gap in the edge's base continuity cost.
    pub profile_base_gap_weight: f64,
    /// Weight of the interior curvature in the edge's base continuity cost.
    pub profile_base_curvature_weight: f64,
    /// Offset added to the base continuity cost before normalization.
    pub profile_cost_baseline: f64,
    /// Weight of the boundary cost in the normalized edge cost.
    pub profile_boundary_weight: f64,
    /// Weight of the strip colour difference in the normalized edge cost.
    pub profile_strip_weight: f64,
    /// Strip colour difference that counts as a full mismatch.
    pub profile_strip_color_scale: f64,
    /// Width, in pixels, of the band averaged along each side of a seam.
    pub profile_strip_width: usize,
    /// Minimum pixel count along an edge for an adjacency match.
    pub min_edge_samples: usize,
    /// Edges below this confidence are dropped.
    pub min_edge_confidence: f32,
    /// Priority bonus that ranks overlap edges above adjacency edges.
    pub overlap_edge_priority_bonus: f32,
    /// Largest coordinate disagreement, in pixels, for an accepted edge.
    pub edge_consistency_tolerance: i32,
    /// Rounds of weighted-median position refinement.
    pub edge_refine_iterations: usize,
    /// Maximum spanning-tree edge swaps tried by the layout search.
    pub solver_swap_limit: usize,
    /// Deterministic tree restarts for the layout search.
    pub solver_restarts: usize,
    /// Score weight kept for an edge that is off by one pixel.
    pub solver_residual_one_weight: f64,
    /// Reward for how completely a layout covers its bounding box.
    pub layout_coverage_weight: f64,
    /// Penalty for disagreeing pixels where a layout stacks two pieces.
    pub layout_conflict_weight: f64,
    /// Preference for compact bounding boxes among equal tiling score.
    pub layout_compactness_weight: f64,
    /// Pixel agreement below which a uniform-frame scrolling layout is
    /// re-checked with the general assembler.
    pub uniform_agreement_threshold: f64,
}

impl Default for AssembleTuning {
    fn default() -> Self {
        Self {
            keypoint_cells: 8,
            keypoints_per_cell: 4,
            corner_contrast: 16,
            corner_min_points: 9,
            keypoint_min_side: 12,
            descriptor_min_similarity: 0.84,
            vote_bin: 3,
            vote_min_support: 3,
            max_overlap_candidates: 5,
            verify_fraction_scale: 0.25,
            verify_fraction_floor: 0.02,
            verify_fraction_ceiling: 0.20,
            verify_min_side: 8,
            verify_sampling_area: 4096.0,
            verify_min_samples: 16,
            pixel_close_delta: 18,
            informed_gradient_delta: 5,
            informed_close_delta: 24,
            smooth_max_mae: 4.0,
            smooth_min_correlation: 0.96,
            smooth_min_std: 0.02,
            informed_quorum_cap: 32,
            informed_quorum_fraction: 0.5,
            informed_quorum_area_fraction: 0.02,
            informed_quorum_floor: 8,
            informed_close_fraction: 0.60,
            informed_max_mae: 20.0,
            textured_max_mae: 14.0,
            textured_close_fraction: 0.50,
            similarity_close_weight: 0.45,
            similarity_correlation_weight: 0.35,
            similarity_mae_weight: 0.20,
            similarity_mae_scale: 64.0,
            overlap_confidence_scale: 0.5,
            overlap_confidence_base: 0.65,
            overlap_confidence_gain: 0.35,
            overlap_score_bonus: 0.05,
            informed_min_fraction: 0.10,
            adjacency_min_fraction: 0.50,
            adjacency_coarse_divisions: 48.0,
            adjacency_fine_divisions: 512.0,
            adjacency_top_candidates: 6,
            adjacency_overlap_penalty: 2.0,
            adjacency_shift_tiebreak: 0.05,
            adjacency_refine_radius: 1,
            adjacency_max_cost: 1.42,
            adjacency_cost_span: 0.72,
            adjacency_uniqueness_distance_fraction: 0.2,
            adjacency_uniqueness_min_distance: 4,
            adjacency_uniqueness_base: 0.55,
            adjacency_uniqueness_gain: 0.45,
            adjacency_uniqueness_margin_scale: 0.25,
            adjacency_uniqueness_same_shift: 0.90,
            edge_confidence_floor: 0.12,
            edge_confidence_gain: 0.68,
            edge_confidence_length_floor: 0.72,
            edge_confidence_length_gain: 0.28,
            edge_confidence_cap: 0.82,
            edge_score_cost_weight: 0.70,
            edge_score_cost_scale: 2.5,
            edge_score_length_weight: 0.30,
            profile_gap_weight: 0.0,
            profile_seam_weight: 1.0,
            profile_activity_scale: 2.0,
            blank_seam_evidence: 0.20,
            profile_base_gap_weight: 0.5,
            profile_base_curvature_weight: 0.5,
            profile_cost_baseline: 9.0,
            profile_boundary_weight: 1.0,
            profile_strip_weight: 0.0,
            profile_strip_color_scale: 64.0,
            profile_strip_width: 2,
            min_edge_samples: 4,
            min_edge_confidence: 0.02,
            overlap_edge_priority_bonus: 0.30,
            edge_consistency_tolerance: 1,
            edge_refine_iterations: 6,
            solver_swap_limit: 64,
            solver_restarts: 6,
            solver_residual_one_weight: 0.30,
            layout_coverage_weight: 1.0,
            layout_conflict_weight: 8.0,
            layout_compactness_weight: 1.0,
            uniform_agreement_threshold: 0.98,
        }
    }
}

impl AssembleTuning {
    fn overlap_verify_fraction(&self, min_overlap: f64) -> f64 {
        (min_overlap * self.verify_fraction_scale)
            .clamp(self.verify_fraction_floor, self.verify_fraction_ceiling)
    }

    fn strip_span(&self, length: usize) -> usize {
        self.profile_strip_width.clamp(1, length.max(1))
    }
}

#[derive(Clone, Debug)]
pub struct AssembleOptions {
    pub min_overlap: f64,
    pub diagnostics: bool,
    /// Explicit piece top-left positions in a shared coordinate system.
    pub known_positions: Option<Vec<(i32, i32)>>,
    /// Optional per-frame occlusion masks, one byte per pixel. Non-zero
    /// pixels are excluded from compositing.
    pub occlusion_masks: Option<Vec<Vec<u8>>>,
    pub tuning: AssembleTuning,
}

impl Default for AssembleOptions {
    fn default() -> Self {
        Self {
            min_overlap: 0.18,
            diagnostics: false,
            known_positions: None,
            occlusion_masks: None,
            tuning: AssembleTuning::default(),
        }
    }
}

pub struct AssembleDiagnostics {
    pub coverage: Image,
    pub confidence: Image,
    pub provenance: Image,
    pub screen_mask: Image,
    pub support_ratio: f64,
    pub unknown_ratio: f64,
}

pub struct AssembleResult {
    pub image: Image,
    pub positions: Vec<Option<(i32, i32)>>,
    pub edges: usize,
    pub rejected: usize,
    pub residual: f64,
    pub warnings: Vec<String>,
    /// Fraction of output pixels confirmed by two or more independent frames.
    pub support_ratio: f64,
    /// Fraction of output pixels left white because no clean frame saw them.
    pub unknown_ratio: f64,
    /// Overall trust score in 0..1 averaged over all output pixels.
    pub confidence: f64,
    pub diagnostics: Option<AssembleDiagnostics>,
}

#[derive(Clone, Debug)]
struct Edge {
    a: usize,
    b: usize,
    dx: i32,
    dy: i32,
    confidence: f32,
    score: f32,
    overlap: bool,
}

impl Edge {
    fn priority(&self, tuning: &AssembleTuning) -> f32 {
        self.confidence
            * if self.overlap {
                1.0 + tuning.overlap_edge_priority_bonus
            } else {
                1.0
            }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_edge(
    edges: &mut Vec<Edge>,
    from: usize,
    to: usize,
    dx: i32,
    dy: i32,
    confidence: f32,
    score: f32,
    overlap: bool,
    tuning: &AssembleTuning,
) {
    if from == to || confidence <= tuning.min_edge_confidence {
        return;
    }
    let (a, b, dx, dy) = if from < to {
        (from, to, dx, dy)
    } else {
        (to, from, -dx, -dy)
    };
    edges.push(Edge {
        a,
        b,
        dx,
        dy,
        confidence,
        score,
        overlap,
    });
}

#[derive(Clone, Debug)]
struct Keypoint {
    x: usize,
    y: usize,
    descriptor: [f32; 16],
}

const DESCRIPTOR_OFFSETS: [i32; 4] = [-3, -1, 1, 3];
const PATCH_MARGIN: usize = 4;
const DESCRIPTOR_MIN_NORM: f32 = 1e-3;

const CORNER_RING: [(i32, i32); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];

fn gray_image(image: &Image) -> Vec<u8> {
    let mut gray = vec![0u8; image.width * image.height];
    for (index, pixel) in image.rgb.chunks_exact(3).enumerate() {
        let luma = pixel[0] as u64 * 77 + pixel[1] as u64 * 150 + pixel[2] as u64 * 29;
        gray[index] = (luma >> 8) as u8;
    }
    gray
}

fn descriptor(gray: &[u8], width: usize, x: usize, y: usize) -> Option<[f32; 16]> {
    let mut values = [0f32; 16];
    let mut index = 0;
    for &oy in &DESCRIPTOR_OFFSETS {
        for &ox in &DESCRIPTOR_OFFSETS {
            let sample = gray[(y as i32 + oy) as usize * width + (x as i32 + ox) as usize];
            values[index] = sample as f32;
            index += 1;
        }
    }
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    let mut norm = 0f32;
    for value in &mut values {
        *value -= mean;
        norm += *value * *value;
    }
    norm = norm.sqrt();
    if norm < DESCRIPTOR_MIN_NORM {
        return None;
    }
    for value in &mut values {
        *value /= norm;
    }
    Some(values)
}

fn extract_keypoints(image: &Image, tuning: &AssembleTuning) -> Vec<Keypoint> {
    let (w, h) = (image.width, image.height);
    if w < tuning.keypoint_min_side || h < tuning.keypoint_min_side {
        return Vec::new();
    }
    let gray = gray_image(image);
    // Spatial buckets keep strong corners distributed over the image so they do
    // not cluster on one high-contrast edge.
    let cells_x = tuning.keypoint_cells.max(1);
    let cells_y = tuning.keypoint_cells.max(1);
    let cell_w = w.div_ceil(cells_x).max(1);
    let cell_h = h.div_ceil(cells_y).max(1);
    let per_cell = tuning.keypoints_per_cell.max(1);
    let mut buckets = vec![Vec::<(u32, usize, usize)>::new(); cells_x * cells_y];
    for y in PATCH_MARGIN..h.saturating_sub(PATCH_MARGIN) {
        for x in PATCH_MARGIN..w.saturating_sub(PATCH_MARGIN) {
            let center = gray[y * w + x] as i32;
            let mut positive = 0usize;
            let mut negative = 0usize;
            let mut score = 0u32;
            for &(dx, dy) in &CORNER_RING {
                let value = gray[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize] as i32;
                let diff = value - center;
                if diff >= tuning.corner_contrast {
                    positive += 1;
                    score += diff as u32;
                } else if diff <= -tuning.corner_contrast {
                    negative += 1;
                    score += (-diff) as u32;
                }
            }
            if positive < tuning.corner_min_points && negative < tuning.corner_min_points {
                continue;
            }
            let bx = (x / cell_w).min(cells_x - 1);
            let by = (y / cell_h).min(cells_y - 1);
            let bucket = &mut buckets[by * cells_x + bx];
            if bucket.len() < per_cell {
                bucket.push((score, x, y));
                bucket.sort_by(|a, b| b.0.cmp(&a.0));
            } else if score > bucket[per_cell - 1].0 {
                bucket[per_cell - 1] = (score, x, y);
                bucket.sort_by(|a, b| b.0.cmp(&a.0));
            }
        }
    }
    let mut points = Vec::new();
    for bucket in buckets {
        for (_, x, y) in bucket {
            if let Some(descriptor) = descriptor(&gray, w, x, y) {
                points.push(Keypoint { x, y, descriptor });
            }
        }
    }
    points.sort_by(|a, b| a.y.cmp(&b.y).then(a.x.cmp(&b.x)));
    points
}

fn overlap_rect(
    a: &Image,
    b: &Image,
    dx: i32,
    dy: i32,
) -> Option<(usize, usize, usize, usize, usize, usize)> {
    let ax0 = dx.max(0) as i64;
    let ax1 = (a.width as i64).min(dx as i64 + b.width as i64);
    let ay0 = dy.max(0) as i64;
    let ay1 = (a.height as i64).min(dy as i64 + b.height as i64);
    if ax1 <= ax0 || ay1 <= ay0 {
        return None;
    }
    let (ax0, ay0) = (ax0 as usize, ay0 as usize);
    let (ax1, ay1) = (ax1 as usize, ay1 as usize);
    let bx0 = (ax0 as i32 - dx) as usize;
    let by0 = (ay0 as i32 - dy) as usize;
    Some((ax0, ay0, ax1, ay1, bx0, by0))
}

struct OverlapMetrics {
    fraction: f64,
    count: usize,
    info_count: usize,
    info_close_fraction: f64,
    info_mae: f64,
    close_fraction: f64,
    mae: f64,
    correlation: f64,
    std_dev: f64,
}

fn overlap_metrics(
    a: &Image,
    b: &Image,
    dx: i32,
    dy: i32,
    min_fraction: f64,
    tuning: &AssembleTuning,
) -> Option<OverlapMetrics> {
    let (ax0, ay0, ax1, ay1, bx0, by0) = overlap_rect(a, b, dx, dy)?;
    let width = ax1 - ax0;
    let height = ay1 - ay0;
    if width < tuning.verify_min_side || height < tuning.verify_min_side {
        return None;
    }
    let area = width * height;
    let smaller = (a.width * a.height).min(b.width * b.height);
    let fraction = area as f64 / smaller.max(1) as f64;
    if fraction < min_fraction {
        return None;
    }
    let step = ((area as f64 / tuning.verify_sampling_area.max(1.0))
        .sqrt()
        .ceil() as usize)
        .max(1);
    let mut count = 0usize;
    let mut sum_abs = 0u64;
    let mut close = 0usize;
    let mut sum_a = 0f64;
    let mut sum_b = 0f64;
    let mut sum_aa = 0f64;
    let mut sum_bb = 0f64;
    let mut sum_ab = 0f64;
    let mut info_count = 0usize;
    let mut info_close = 0usize;
    let mut info_abs = 0u64;
    let mut yy = 0usize;
    while yy < height {
        let ay = ay0 + yy;
        let by = by0 + yy;
        let row_a = ay * a.width;
        let row_b = by * b.width;
        let mut xx = 0usize;
        while xx < width {
            let ax = ax0 + xx;
            let bx = bx0 + xx;
            let pa = (row_a + ax) * 3;
            let pb = (row_b + bx) * 3;
            let dr = a.rgb[pa] as i32 - b.rgb[pb] as i32;
            let dg = a.rgb[pa + 1] as i32 - b.rgb[pb + 1] as i32;
            let db = a.rgb[pa + 2] as i32 - b.rgb[pb + 2] as i32;
            let abs = dr.abs() + dg.abs() + db.abs();
            sum_abs += abs as u64;
            let is_close = dr.abs() <= tuning.pixel_close_delta
                && dg.abs() <= tuning.pixel_close_delta
                && db.abs() <= tuning.pixel_close_delta;
            if is_close {
                close += 1;
            }
            let ga = (a.rgb[pa] as f64 * LUMA_R
                + a.rgb[pa + 1] as f64 * LUMA_G
                + a.rgb[pa + 2] as f64 * LUMA_B)
                / 255.0;
            let gb = (b.rgb[pb] as f64 * LUMA_R
                + b.rgb[pb + 1] as f64 * LUMA_G
                + b.rgb[pb + 2] as f64 * LUMA_B)
                / 255.0;
            sum_a += ga;
            sum_b += gb;
            sum_aa += ga * ga;
            sum_bb += gb * gb;
            sum_ab += ga * gb;
            // Flat white margins match at almost any displacement. Score local
            // contrast so blank areas cannot vote for a false overlap.
            let pa_r = if ax + 1 < a.width { pa + 3 } else { pa };
            let pa_d = if ay + 1 < a.height {
                pa + a.width * 3
            } else {
                pa
            };
            let pb_r = if bx + 1 < b.width { pb + 3 } else { pb };
            let pb_d = if by + 1 < b.height {
                pb + b.width * 3
            } else {
                pb
            };
            let grad_a = (a.rgb[pa] as i32 - a.rgb[pa_r] as i32).abs()
                + (a.rgb[pa] as i32 - a.rgb[pa_d] as i32).abs();
            let grad_b = (b.rgb[pb] as i32 - b.rgb[pb_r] as i32).abs()
                + (b.rgb[pb] as i32 - b.rgb[pb_d] as i32).abs();
            if grad_a.max(grad_b) >= tuning.informed_gradient_delta {
                info_count += 1;
                info_abs += abs as u64;
                if dr.abs() <= tuning.informed_close_delta
                    && dg.abs() <= tuning.informed_close_delta
                    && db.abs() <= tuning.informed_close_delta
                {
                    info_close += 1;
                }
            }
            count += 1;
            xx += step;
        }
        yy += step;
    }
    let mae = sum_abs as f64 / (count * 3).max(1) as f64;
    let close_fraction = close as f64 / count.max(1) as f64;
    let n = count.max(1) as f64;
    let var_a = (sum_aa - sum_a * sum_a / n).max(0.0);
    let var_b = (sum_bb - sum_b * sum_b / n).max(0.0);
    let std_dev = (var_a.max(var_b) / n).sqrt();
    let correlation = if var_a > 1e-9 && var_b > 1e-9 {
        ((sum_ab - sum_a * sum_b / n) / (var_a * var_b).sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let info_close_fraction = if info_count > 0 {
        info_close as f64 / info_count as f64
    } else {
        0.0
    };
    let info_mae = if info_count > 0 {
        info_abs as f64 / (info_count * 3) as f64
    } else {
        255.0
    };
    Some(OverlapMetrics {
        fraction,
        count,
        info_count,
        info_close_fraction,
        info_mae,
        close_fraction,
        mae,
        correlation,
        std_dev,
    })
}

fn verify_overlap(
    a: &Image,
    b: &Image,
    dx: i32,
    dy: i32,
    min_fraction: f64,
    tuning: &AssembleTuning,
) -> Option<(f32, f32)> {
    let m = overlap_metrics(a, b, dx, dy, min_fraction, tuning)?;
    if m.count < tuning.verify_min_samples {
        return None;
    }
    let smooth_exact = m.mae <= tuning.smooth_max_mae
        && m.correlation >= tuning.smooth_min_correlation
        && m.std_dev >= tuning.smooth_min_std;
    let quorum = m.count.min(tuning.informed_quorum_cap) as f64 * tuning.informed_quorum_fraction
        + (m.count as f64 * tuning.informed_quorum_area_fraction)
            .ceil()
            .max(tuning.informed_quorum_floor as f64);
    let textured_match = m.info_count as f64 >= quorum
        && m.info_close_fraction >= tuning.informed_close_fraction
        && m.info_mae <= tuning.informed_max_mae
        && m.mae <= tuning.textured_max_mae
        && m.close_fraction >= tuning.textured_close_fraction;
    // Photometric agreement only counts when the overlap contains enough
    // structure to tell one displacement from another.
    let strong = m.info_count as f64 >= quorum && (smooth_exact || textured_match);
    if !strong {
        return None;
    }
    // A thin line or a one-dimensional streak slides along itself: nearby
    // displacements then agree almost as well. Reject offsets that are not a
    // distinct peak over their neighbours.
    // Photometric agreement only counts when the overlap holds enough
    // structured pixels to distinguish one displacement from another.
    let informative_fraction = m.info_count as f64 / m.count.max(1) as f64;
    if informative_fraction < tuning.informed_min_fraction {
        return None;
    }
    let similarity = tuning.similarity_close_weight * m.close_fraction
        + tuning.similarity_correlation_weight * m.correlation.max(0.0)
        + tuning.similarity_mae_weight
            * (1.0 - (m.mae / tuning.similarity_mae_scale)).clamp(0.0, 1.0);
    // Repeated cell or glyph patterns can align by coincidence with a few
    // percent error; decay confidence with the informative-pixel error so a
    // near-exact overlap clearly outranks a look-alike.
    let quality = (1.0 - m.info_mae / tuning.informed_max_mae.max(f64::EPSILON)).clamp(0.0, 1.0);
    let confidence = (similarity
        * (tuning.overlap_confidence_base
            + tuning.overlap_confidence_gain
                * (m.fraction / tuning.overlap_confidence_scale).min(1.0))
        * quality)
        .clamp(0.0, 1.0) as f32;
    let score = (similarity + tuning.overlap_score_bonus * m.fraction.min(1.0)) as f32;
    Some((confidence, score))
}

#[allow(clippy::too_many_arguments)]
fn overlap_candidates(
    a_index: usize,
    b_index: usize,
    keypoints_a: &[Keypoint],
    keypoints_b: &[Keypoint],
    a: &Image,
    b: &Image,
    min_fraction: f64,
    tuning: &AssembleTuning,
    edges: &mut Vec<Edge>,
) {
    if keypoints_a.is_empty() || keypoints_b.is_empty() {
        return;
    }
    let bin = tuning.vote_bin.max(1);
    let mut votes: HashMap<(i32, i32), Vec<(i32, i32)>> = HashMap::new();
    for ka in keypoints_a {
        let mut best = -2f32;
        let mut best_b: Option<&Keypoint> = None;
        for kb in keypoints_b {
            let mut dot = 0f32;
            for k in 0..ka.descriptor.len() {
                dot += ka.descriptor[k] * kb.descriptor[k];
            }
            if dot > best {
                best = dot;
                best_b = Some(kb);
            }
        }
        if best >= tuning.descriptor_min_similarity {
            if let Some(kb) = best_b {
                let dx = ka.x as i32 - kb.x as i32;
                let dy = ka.y as i32 - kb.y as i32;
                votes
                    .entry((dx.div_euclid(bin), dy.div_euclid(bin)))
                    .or_default()
                    .push((dx, dy));
            }
        }
    }
    for kb in keypoints_b {
        let mut best = -2f32;
        let mut best_a: Option<&Keypoint> = None;
        for ka in keypoints_a {
            let mut dot = 0f32;
            for k in 0..ka.descriptor.len() {
                dot += ka.descriptor[k] * kb.descriptor[k];
            }
            if dot > best {
                best = dot;
                best_a = Some(ka);
            }
        }
        if best >= tuning.descriptor_min_similarity {
            if let Some(ka) = best_a {
                let dx = ka.x as i32 - kb.x as i32;
                let dy = ka.y as i32 - kb.y as i32;
                votes
                    .entry((dx.div_euclid(bin), dy.div_euclid(bin)))
                    .or_default()
                    .push((dx, dy));
            }
        }
    }
    let mut bins = votes
        .into_iter()
        .filter(|(_, list)| list.len() >= tuning.vote_min_support)
        .collect::<Vec<_>>();
    bins.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
    let mut accepted = Vec::<(i32, i32)>::new();
    for (_, mut list) in bins.into_iter().take(tuning.max_overlap_candidates) {
        list.sort_unstable();
        let dx = list[list.len() / 2].0;
        let dy = list[list.len() / 2].1;
        if accepted.iter().any(|&(px, py)| {
            (px - dx).abs() <= tuning.vote_bin && (py - dy).abs() <= tuning.vote_bin
        }) {
            continue;
        }
        if let Some((confidence, score)) = verify_overlap(a, b, dx, dy, min_fraction, tuning) {
            accepted.push((dx, dy));
            add_edge(
                edges, a_index, b_index, dx, dy, confidence, score, true, tuning,
            );
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ProfileSample {
    p0: [i16; 3],
    p1: [i16; 3],
    p2: [i16; 3],
}

struct EdgeProfiles {
    left: Vec<ProfileSample>,
    right: Vec<ProfileSample>,
    top: Vec<ProfileSample>,
    bottom: Vec<ProfileSample>,
    left_strip: Vec<[f32; 3]>,
    right_strip: Vec<[f32; 3]>,
    top_strip: Vec<[f32; 3]>,
    bottom_strip: Vec<[f32; 3]>,
}

fn pixel_at(image: &Image, x: usize, y: usize) -> [i16; 3] {
    let p = (y * image.width + x) * 3;
    [
        image.rgb[p] as i16,
        image.rgb[p + 1] as i16,
        image.rgb[p + 2] as i16,
    ]
}

fn build_profiles(image: &Image, tuning: &AssembleTuning) -> EdgeProfiles {
    let (w, h) = (image.width, image.height);
    let d1 = PROFILE_DEPTH[0].min(w.saturating_sub(1));
    let d2 = PROFILE_DEPTH[1].min(w.saturating_sub(1));
    let mut left = Vec::with_capacity(h);
    let mut right = Vec::with_capacity(h);
    for y in 0..h {
        left.push(ProfileSample {
            p0: pixel_at(image, 0, y),
            p1: pixel_at(image, d1, y),
            p2: pixel_at(image, d2, y),
        });
        right.push(ProfileSample {
            p0: pixel_at(image, w - 1, y),
            p1: pixel_at(image, w - 1 - d1, y),
            p2: pixel_at(image, w - 1 - d2, y),
        });
    }
    let dy1 = PROFILE_DEPTH[0].min(h.saturating_sub(1));
    let dy2 = PROFILE_DEPTH[1].min(h.saturating_sub(1));
    let mut top = Vec::with_capacity(w);
    let mut bottom = Vec::with_capacity(w);
    for x in 0..w {
        top.push(ProfileSample {
            p0: pixel_at(image, x, 0),
            p1: pixel_at(image, x, dy1),
            p2: pixel_at(image, x, dy2),
        });
        bottom.push(ProfileSample {
            p0: pixel_at(image, x, h - 1),
            p1: pixel_at(image, x, h - 1 - dy1),
            p2: pixel_at(image, x, h - 1 - dy2),
        });
    }
    let strip_cols = tuning.strip_span(w);
    let strip_rows = tuning.strip_span(h);
    let mut left_strip = vec![[0f32; 3]; h];
    let mut right_strip = vec![[0f32; 3]; h];
    for y in 0..h {
        let row = y * w * 3;
        let mut l = [0f32; 3];
        let mut r = [0f32; 3];
        for x in 0..strip_cols {
            for c in 0..3 {
                l[c] += image.rgb[row + x * 3 + c] as f32;
                r[c] += image.rgb[row + (w - 1 - x) * 3 + c] as f32;
            }
        }
        for c in 0..3 {
            l[c] /= strip_cols as f32;
            r[c] /= strip_cols as f32;
        }
        left_strip[y] = l;
        right_strip[y] = r;
    }
    let mut top_strip = vec![[0f32; 3]; w];
    let mut bottom_strip = vec![[0f32; 3]; w];
    for x in 0..w {
        let mut t = [0f32; 3];
        let mut b = [0f32; 3];
        for y in 0..strip_rows {
            for c in 0..3 {
                t[c] += image.rgb[(y * w + x) * 3 + c] as f32;
                b[c] += image.rgb[((h - 1 - y) * w + x) * 3 + c] as f32;
            }
        }
        for c in 0..3 {
            t[c] /= strip_rows as f32;
            b[c] /= strip_rows as f32;
        }
        top_strip[x] = t;
        bottom_strip[x] = b;
    }
    EdgeProfiles {
        left,
        right,
        top,
        bottom,
        left_strip,
        right_strip,
        top_strip,
        bottom_strip,
    }
}

#[inline]
fn abs_sum(a: [i32; 3]) -> i32 {
    a[0].abs() + a[1].abs() + a[2].abs()
}

#[inline]
fn diff_sum(a: [i16; 3], b: [i16; 3]) -> i32 {
    abs_sum([
        a[0] as i32 - b[0] as i32,
        a[1] as i32 - b[1] as i32,
        a[2] as i32 - b[2] as i32,
    ])
}

#[inline]
fn curvature_sum(a: [i16; 3], b: [i16; 3], c: [i16; 3]) -> i32 {
    abs_sum([
        a[0] as i32 - 2 * b[0] as i32 + c[0] as i32,
        a[1] as i32 - 2 * b[1] as i32 + c[1] as i32,
        a[2] as i32 - 2 * b[2] as i32 + c[2] as i32,
    ])
}

#[inline]
fn strip_diff(a: [f32; 3], b: [f32; 3]) -> f64 {
    ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) as f64
}

#[inline]
fn profile_pair_cost(
    a: &ProfileSample,
    b: &ProfileSample,
    strip_a: [f32; 3],
    strip_b: [f32; 3],
    tuning: &AssembleTuning,
) -> (f64, f64, f64, f64, f64, f64) {
    let gap = diff_sum(a.p0, b.p0) as f64;
    // Extrapolate each side across the seam. A slanted edge continues
    // smoothly at the true offset, so the second difference stays small.
    let seam_left = curvature_sum(a.p1, a.p0, b.p0) as f64;
    let seam_right = curvature_sum(a.p0, b.p0, b.p1) as f64;
    let join = tuning.profile_gap_weight * gap
        + tuning.profile_seam_weight * 0.5 * (seam_left + seam_right);
    let base_gap = 0.5 * (diff_sum(a.p0, a.p1) + diff_sum(b.p0, b.p1)) as f64;
    let base_curv =
        0.5 * (curvature_sum(a.p0, a.p1, a.p2) + curvature_sum(b.p0, b.p1, b.p2)) as f64;
    let base = tuning.profile_base_gap_weight * base_gap
        + tuning.profile_base_curvature_weight * base_curv;
    (
        join,
        base,
        base_gap,
        diff_sum(a.p0, a.p1) as f64,
        diff_sum(b.p0, b.p1) as f64,
        strip_diff(strip_a, strip_b),
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_shift(
    pa: &[ProfileSample],
    pb: &[ProfileSample],
    sa: &[[f32; 3]],
    sb: &[[f32; 3]],
    shift: i32,
    min_len: usize,
    step: usize,
    tuning: &AssembleTuning,
) -> Option<(f64, f64, usize, f64)> {
    let la = pa.len() as i32;
    let lb = pb.len() as i32;
    let b0 = (-shift).max(0);
    let b1 = lb.min(la - shift);
    let len = (b1 - b0).max(0) as usize;
    if len < min_len {
        return None;
    }
    let mut join_sum = 0f64;
    let mut base_sum = 0f64;
    let mut ride_sum = 0f64;
    let mut strip_sum = 0f64;
    let mut count = 0usize;
    let mut yb = b0;
    while yb < b1 {
        let ya = shift + yb;
        let (join, base, _, ride_a, ride_b, strip) = profile_pair_cost(
            &pa[ya as usize],
            &pb[yb as usize],
            sa[ya as usize],
            sb[yb as usize],
            tuning,
        );
        join_sum += join;
        base_sum += base;
        // Evidence must exist on both sides of the cut; a varying row
        // against a blank row is not a reliable continuation.
        ride_sum += ride_a.min(ride_b);
        strip_sum += strip;
        count += 1;
        yb += step as i32;
    }
    if count == 0 {
        return None;
    }
    let join_avg = join_sum / count as f64;
    let base_avg = base_sum / count as f64;
    let ride_avg = ride_sum / count as f64;
    let strip_avg = strip_sum / count as f64;
    let boundary = join_avg / (base_avg + tuning.profile_cost_baseline);
    let normalized = tuning.profile_boundary_weight * boundary
        + tuning.profile_strip_weight * (strip_avg / tuning.profile_strip_color_scale);
    Some((normalized, join_avg, len, ride_avg))
}

fn best_edge_shift(
    pa: &[ProfileSample],
    pb: &[ProfileSample],
    sa: &[[f32; 3]],
    sb: &[[f32; 3]],
    min_fraction: f64,
    tuning: &AssembleTuning,
) -> Option<(i32, f32, f32)> {
    let la = pa.len();
    let lb = pb.len();
    if la < tuning.min_edge_samples || lb < tuning.min_edge_samples {
        return None;
    }
    let min_len = ((la.min(lb) as f64 * min_fraction).ceil() as usize).max(tuning.min_edge_samples);
    if min_len > la.min(lb) {
        return None;
    }
    let coarse_step = ((la.min(lb) as f64) / tuning.adjacency_coarse_divisions.max(1.0))
        .floor()
        .max(1.0) as usize;
    let max_len = la.min(lb) as f64;
    let mut top: Vec<(f64, i32)> = Vec::new();
    for shift in -(lb as i32 - 1)..=(la as i32 - 1) {
        if let Some((normalized, _, len, _)) =
            evaluate_shift(pa, pb, sa, sb, shift, min_len, coarse_step, tuning)
        {
            let overlap_loss = 1.0 - len as f64 / max_len;
            let key = normalized
                + tuning.adjacency_overlap_penalty * overlap_loss
                + tuning.adjacency_shift_tiebreak * shift.unsigned_abs() as f64;
            if top.len() < tuning.adjacency_top_candidates
                || key < top.last().map_or(f64::INFINITY, |v| v.0)
            {
                top.push((key, shift));
                top.sort_by(|a, b| a.0.total_cmp(&b.0));
                top.truncate(tuning.adjacency_top_candidates.max(1));
            }
        }
    }
    if top.is_empty() {
        return None;
    }
    let full_step = ((la.min(lb) as f64) / tuning.adjacency_fine_divisions.max(1.0))
        .floor()
        .max(1.0) as usize;
    let radius = tuning.adjacency_refine_radius.max(0);
    let mut candidates = Vec::<(i32, f64, f64, f64)>::new();
    for &(_, shift) in &top {
        for delta in -radius..=radius {
            let candidate = shift + delta;
            if candidate < -(lb as i32 - 1) || candidate > la as i32 - 1 {
                continue;
            }
            if candidates.iter().any(|&(s, _, _, _)| s == candidate) {
                continue;
            }
            if let Some((normalized, _, len, base)) =
                evaluate_shift(pa, pb, sa, sb, candidate, min_len, full_step, tuning)
            {
                candidates.push((candidate, normalized, len as f64 / max_len, base));
            }
        }
    }
    let rank = |a: &(i32, f64, f64, f64)| {
        a.1 + tuning.adjacency_overlap_penalty * (1.0 - a.2)
            + tuning.adjacency_shift_tiebreak * a.0.unsigned_abs() as f64
    };
    candidates.sort_by(|a, b| rank(a).total_cmp(&rank(b)));
    let (shift, normalized, overlap_fraction, activity) = *candidates.first()?;
    if normalized > tuning.adjacency_max_cost {
        return None;
    }
    let length_bonus = overlap_fraction.sqrt().clamp(0.0, 1.0);
    let relative = ((tuning.adjacency_max_cost - normalized)
        / tuning.adjacency_cost_span.max(f64::EPSILON))
    .clamp(0.0, 1.0);
    let uniqueness = if candidates.len() > 1 {
        let second = candidates[1];
        let distinct_distance =
            ((la.min(lb) as f64 * tuning.adjacency_uniqueness_distance_fraction)
                .max(tuning.adjacency_uniqueness_min_distance as f64)) as i32;
        if (second.0 - shift).abs() > distinct_distance {
            let margin = (rank(&second) - rank(&candidates[0])).max(0.0);
            (tuning.adjacency_uniqueness_base
                + (margin / tuning.adjacency_uniqueness_margin_scale.max(f64::EPSILON)).min(1.0)
                    * tuning.adjacency_uniqueness_gain)
                .clamp(0.0, 1.0)
        } else {
            tuning.adjacency_uniqueness_same_shift
        }
    } else {
        1.0
    };
    // Flat seams carry little positional evidence, so scale confidence down
    // as the interior continuity activity approaches zero.
    let evidence = (activity / (activity + tuning.profile_activity_scale.max(f64::EPSILON)))
        .max(tuning.blank_seam_evidence);
    let confidence = ((tuning.edge_confidence_floor + tuning.edge_confidence_gain * relative)
        * (tuning.edge_confidence_length_floor
            + tuning.edge_confidence_length_gain * length_bonus)
        * uniqueness
        * evidence)
        .clamp(0.0, tuning.edge_confidence_cap);
    let cost_score = (normalized + tuning.adjacency_overlap_penalty * (1.0 - overlap_fraction))
        / tuning.edge_score_cost_scale.max(f64::EPSILON);
    let score = (tuning.edge_score_cost_weight * (1.0 - cost_score.min(1.0))
        + tuning.edge_score_length_weight * length_bonus) as f32;
    Some((shift, confidence as f32, score))
}

fn match_adjacent(
    images: &[Image],
    profiles: &[EdgeProfiles],
    min_fraction: f64,
    tuning: &AssembleTuning,
    edges: &mut Vec<Edge>,
) {
    let n = images.len();
    for i in 0..n {
        for j in i + 1..n {
            // j to the right of i.
            if let Some((shift, confidence, score)) = best_edge_shift(
                &profiles[i].right,
                &profiles[j].left,
                &profiles[i].right_strip,
                &profiles[j].left_strip,
                min_fraction,
                tuning,
            ) {
                add_edge(
                    edges,
                    i,
                    j,
                    images[i].width as i32,
                    shift,
                    confidence,
                    score,
                    false,
                    tuning,
                );
            }
            // i to the right of j.
            if let Some((shift, confidence, score)) = best_edge_shift(
                &profiles[j].right,
                &profiles[i].left,
                &profiles[j].right_strip,
                &profiles[i].left_strip,
                min_fraction,
                tuning,
            ) {
                add_edge(
                    edges,
                    j,
                    i,
                    images[j].width as i32,
                    shift,
                    confidence,
                    score,
                    false,
                    tuning,
                );
            }
            // j below i.
            if let Some((shift, confidence, score)) = best_edge_shift(
                &profiles[i].bottom,
                &profiles[j].top,
                &profiles[i].bottom_strip,
                &profiles[j].top_strip,
                min_fraction,
                tuning,
            ) {
                add_edge(
                    edges,
                    i,
                    j,
                    shift,
                    images[i].height as i32,
                    confidence,
                    score,
                    false,
                    tuning,
                );
            }
            // i below j.
            if let Some((shift, confidence, score)) = best_edge_shift(
                &profiles[j].bottom,
                &profiles[i].top,
                &profiles[j].bottom_strip,
                &profiles[i].top_strip,
                min_fraction,
                tuning,
            ) {
                add_edge(
                    edges,
                    j,
                    i,
                    shift,
                    images[j].height as i32,
                    confidence,
                    score,
                    false,
                    tuning,
                );
            }
        }
    }
}

struct Dsu {
    parent: Vec<usize>,
}
impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn root(&mut self, a: usize) -> usize {
        if self.parent[a] != a {
            self.parent[a] = self.root(self.parent[a]);
        }
        self.parent[a]
    }
    fn join(&mut self, a: usize, b: usize) -> bool {
        let ra = self.root(a);
        let rb = self.root(b);
        if ra == rb {
            false
        } else {
            self.parent[ra] = rb;
            true
        }
    }
}

const LAYOUT_PIXEL_DELTA: i32 = 12;
const MAX_PACKING_PIECES: usize = 24;
const PACKING_SAMPLES: f64 = 256.0;

/// Geometry and pixel check for one candidate layout. Coverage rewards a
/// complete tiling of the bounding box; conflict penalizes stacking pieces
/// whose overlapping pixels disagree, which catches wrong pairings even when
/// the seam rows are blank and edge scores tie.
fn layout_packing_score(
    images: &[Image],
    positions: &[(i32, i32)],
    tuning: &AssembleTuning,
) -> f64 {
    let n = images.len();
    if !(2..=MAX_PACKING_PIECES).contains(&n) {
        return 0.0;
    }
    let mut min_x = i64::MAX;
    let mut min_y = i64::MAX;
    let mut max_x = i64::MIN;
    let mut max_y = i64::MIN;
    let mut total_area = 0i64;
    let mut xs = Vec::with_capacity(n * 2);
    for (image, &(px, py)) in images.iter().zip(positions) {
        let x0 = px as i64;
        let y0 = py as i64;
        let x1 = x0 + image.width as i64;
        let y1 = y0 + image.height as i64;
        min_x = min_x.min(x0);
        min_y = min_y.min(y0);
        max_x = max_x.max(x1);
        max_y = max_y.max(y1);
        total_area += (image.width * image.height) as i64;
        xs.push(x0);
        xs.push(x1);
    }
    let bbox_area = (max_x - min_x).max(1) * (max_y - min_y).max(1);
    xs.sort_unstable();
    xs.dedup();
    let mut union_area = 0i64;
    for window in xs.windows(2) {
        let x0 = window[0];
        let x1 = window[1];
        if x1 <= x0 {
            continue;
        }
        let mut intervals = Vec::<(i64, i64)>::new();
        for (index, image) in images.iter().enumerate() {
            let left = positions[index].0 as i64;
            if left < x1 && left + image.width as i64 > x0 {
                let top = positions[index].1 as i64;
                intervals.push((top, top + image.height as i64));
            }
        }
        intervals.sort_unstable();
        let mut covered = 0i64;
        let mut current: Option<(i64, i64)> = None;
        for (start, end) in intervals {
            match current {
                None => current = Some((start, end)),
                Some((cs, ce)) => {
                    if start <= ce {
                        current = Some((cs, ce.max(end)));
                    } else {
                        covered += ce - cs;
                        current = Some((start, end));
                    }
                }
            }
        }
        if let Some((cs, ce)) = current {
            covered += ce - cs;
        }
        union_area += covered * (x1 - x0);
    }
    let coverage = (union_area as f64 / bbox_area.max(1) as f64).clamp(0.0, 1.0);
    let mut conflict_weighted = 0.0f64;
    for i in 0..n {
        let a = &images[i];
        let (axi, ayi) = positions[i];
        for j in i + 1..n {
            let b = &images[j];
            let (bxi, byi) = positions[j];
            let x0 = (axi as i64).max(bxi as i64);
            let x1 = (axi as i64 + a.width as i64).min(bxi as i64 + b.width as i64);
            let y0 = (ayi as i64).max(byi as i64);
            let y1 = (ayi as i64 + a.height as i64).min(byi as i64 + b.height as i64);
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            let ow = (x1 - x0) as usize;
            let oh = (y1 - y0) as usize;
            let area = (ow * oh) as f64;
            let samples = ((area.min(PACKING_SAMPLES)) as usize).clamp(1, 256);
            let step = (((ow * oh) as f64 / samples as f64).sqrt().ceil() as usize).max(1);
            let ax0 = (x0 - axi as i64) as usize;
            let ay0 = (y0 - ayi as i64) as usize;
            let bx0 = (x0 - bxi as i64) as usize;
            let by0 = (y0 - byi as i64) as usize;
            let mut count = 0usize;
            let mut close = 0usize;
            let mut state = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (j as u64 + 3).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let mut index = 0usize;
            let total = ow * oh;
            let stride = step.max(1);
            while index < total && count < 256 {
                let pos = if count < 8 {
                    index
                } else {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state % total as u64) as usize
                };
                let xx = pos % ow;
                let yy = pos / ow;
                let pa = ((ay0 + yy) * a.width + ax0 + xx) * 3;
                let pb = ((by0 + yy) * b.width + bx0 + xx) * 3;
                count += 1;
                if (a.rgb[pa] as i32 - b.rgb[pb] as i32).abs() <= LAYOUT_PIXEL_DELTA
                    && (a.rgb[pa + 1] as i32 - b.rgb[pb + 1] as i32).abs() <= LAYOUT_PIXEL_DELTA
                    && (a.rgb[pa + 2] as i32 - b.rgb[pb + 2] as i32).abs() <= LAYOUT_PIXEL_DELTA
                {
                    close += 1;
                }
                index += stride * stride;
            }
            if count > 0 {
                let disagree = (1.0 - close as f64 / count as f64).clamp(0.0, 1.0);
                // Small colour differences already matter: two unrelated dark
                // or white backgrounds share most pixels, so the disagreement
                // is square-rooted before weighting.
                conflict_weighted += area * disagree.sqrt();
            }
        }
    }
    let conflict = conflict_weighted / total_area.max(1) as f64;
    // Among layouts with the same edge and coverage score, prefer the most
    // compact bounding box. For one area this is minimal for a square tiling
    // and grows for elongated or scattered arrangements.
    let perimeter = 2.0 * ((max_x - min_x + max_y - min_y) as f64).max(1.0);
    let square_perimeter = 4.0 * (total_area.max(1) as f64).sqrt();
    let elongation = (perimeter / square_perimeter - 1.0).max(0.0);
    tuning.layout_coverage_weight * coverage
        - tuning.layout_conflict_weight * conflict
        - tuning.layout_compactness_weight * elongation
}

struct TreeLayout {
    positions: Vec<(i32, i32)>,
    residuals: Vec<i32>,
    accepted: Vec<usize>,
    rejected: Vec<usize>,
    score: f64,
}

fn build_layout(
    n: usize,
    images: &[Image],
    edges: &[Edge],
    tree: &[usize],
    tolerance: i32,
    tuning: &AssembleTuning,
) -> Option<TreeLayout> {
    let mut adjacency = vec![Vec::<(usize, i32, i32)>::new(); n];
    for &edge_index in tree {
        let e = &edges[edge_index];
        adjacency[e.a].push((e.b, e.dx, e.dy));
        adjacency[e.b].push((e.a, -e.dx, -e.dy));
    }
    let mut positions = vec![None; n];
    positions[0] = Some((0, 0));
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(0usize);
    while let Some(node) = queue.pop_front() {
        let (x, y) = positions[node].unwrap();
        for &(other, dx, dy) in &adjacency[node] {
            if positions[other].is_none() {
                positions[other] = Some((x + dx, y + dy));
                queue.push_back(other);
            }
        }
    }
    let positions = positions.into_iter().collect::<Option<Vec<_>>>()?;
    let mut residuals = Vec::with_capacity(edges.len());
    let mut accepted = Vec::new();
    let mut rejected = Vec::new();
    let mut score = 0.0;
    for (index, e) in edges.iter().enumerate() {
        let pa = positions[e.a];
        let pb = positions[e.b];
        let residual = (pb.0 - pa.0 - e.dx).abs().max((pb.1 - pa.1 - e.dy).abs());
        residuals.push(residual);
        if residual <= tolerance {
            accepted.push(index);
            if residual == 0 {
                score += e.priority(tuning) as f64;
            } else {
                score += tuning.solver_residual_one_weight * e.priority(tuning) as f64;
            }
        } else {
            rejected.push(index);
        }
    }
    score += layout_packing_score(images, &positions, tuning);
    Some(TreeLayout {
        positions,
        residuals,
        accepted,
        rejected,
        score,
    })
}

fn tree_path_slots(
    n: usize,
    edges: &[Edge],
    tree: &[usize],
    start: usize,
    goal: usize,
) -> Vec<usize> {
    let mut adjacency = vec![Vec::<(usize, usize)>::new(); n];
    for (slot, &edge_index) in tree.iter().enumerate() {
        let e = &edges[edge_index];
        adjacency[e.a].push((e.b, slot));
        adjacency[e.b].push((e.a, slot));
    }
    let mut parent = vec![None::<(usize, usize)>; n];
    let mut visited = vec![false; n];
    visited[start] = true;
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(start);
    while let Some(node) = queue.pop_front() {
        if node == goal {
            break;
        }
        for &(other, slot) in &adjacency[node] {
            if !visited[other] {
                visited[other] = true;
                parent[other] = Some((node, slot));
                queue.push_back(other);
            }
        }
    }
    if !visited[goal] {
        return Vec::new();
    }
    let mut slots = Vec::new();
    let mut node = goal;
    while node != start {
        let (previous, slot) = parent[node].unwrap();
        slots.push(slot);
        node = previous;
    }
    slots
}

const MAX_SWAP_EDGES: usize = 512;
const MAX_SWAP_CANDIDATES: usize = 64;

fn restart_noise(restart: usize, edge: usize) -> f64 {
    let mut z = (restart as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (edge as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    0.55 + 0.9 * ((z >> 11) as f64 / (1u64 << 53) as f64)
}

fn kruskal_tree(n: usize, edges: &[Edge], order: &[usize]) -> Option<Vec<usize>> {
    let mut dsu = Dsu::new(n);
    let mut tree = Vec::<usize>::with_capacity(n.saturating_sub(1));
    for &edge_index in order {
        let e = &edges[edge_index];
        if dsu.join(e.a, e.b) {
            tree.push(edge_index);
        }
    }
    if tree.len() + 1 == n {
        Some(tree)
    } else {
        None
    }
}

type EdgeSolution = (Vec<(i32, i32)>, usize, usize, f64);

fn solve_edges(
    n: usize,
    images: &[Image],
    edges: &[Edge],
    tuning: &AssembleTuning,
) -> SwResult<EdgeSolution> {
    if n == 0 {
        return err("no images");
    }
    if n == 1 {
        return Ok((vec![(0, 0)], 0, 0, 0.0));
    }
    let mut base_order = (0..edges.len()).collect::<Vec<_>>();
    base_order.sort_by(|&ia, &ib| {
        edges[ib]
            .priority(tuning)
            .total_cmp(&edges[ia].priority(tuning))
            .then(edges[ib].score.total_cmp(&edges[ia].score))
    });
    let mut check = Dsu::new(n);
    for &edge_index in &base_order {
        let e = &edges[edge_index];
        check.join(e.a, e.b);
    }
    let components = (0..n).filter(|&i| check.root(i) == i).count();
    if components > 1 {
        return err(&format!(
            "could not determine a complete layout: {components} disconnected groups remain"
        ));
    }
    let tolerance = tuning.edge_consistency_tolerance.max(0);
    let restarts = tuning.solver_restarts.max(1);
    let mut best: Option<TreeLayout> = None;
    for restart in 0..restarts {
        let mut order = base_order.clone();
        if restart > 0 && edges.len() <= MAX_SWAP_EDGES {
            order.sort_by(|&ia, &ib| {
                let ka = edges[ia].priority(tuning) as f64 * restart_noise(restart, ia);
                let kb = edges[ib].priority(tuning) as f64 * restart_noise(restart, ib);
                kb.total_cmp(&ka)
                    .then(edges[ib].score.total_cmp(&edges[ia].score))
            });
        }
        let Some(mut tree) = kruskal_tree(n, edges, &order) else {
            continue;
        };
        let Some(mut current) = build_layout(n, images, edges, &tree, tolerance, tuning) else {
            continue;
        };
        // Local search over spanning trees. A single greedy tree decides every
        // placement from the first few edges, so blank seams or repeated
        // patterns can lock in a wrong pairing. Swapping one tree edge for a
        // conflicting edge and rescoring the whole layout by all satisfied
        // edges lets cycle evidence and packing constraints correct the tree.
        if edges.len() <= MAX_SWAP_EDGES {
            let mut in_tree = vec![false; edges.len()];
            for &edge_index in &tree {
                in_tree[edge_index] = true;
            }
            for _ in 0..tuning.solver_swap_limit {
                let mut candidates = (0..edges.len())
                    .filter(|&i| !in_tree[i] && current.residuals[i] > 0)
                    .collect::<Vec<_>>();
                if candidates.is_empty() {
                    break;
                }
                candidates.sort_by(|&a, &b| {
                    edges[b]
                        .priority(tuning)
                        .total_cmp(&edges[a].priority(tuning))
                        .then(b.cmp(&a))
                });
                candidates.truncate(MAX_SWAP_CANDIDATES);
                let mut swap: Option<(f64, usize, usize, TreeLayout)> = None;
                for &candidate in &candidates {
                    let e = &edges[candidate];
                    for slot in tree_path_slots(n, edges, &tree, e.a, e.b) {
                        let replaced = tree[slot];
                        tree[slot] = candidate;
                        if let Some(layout) =
                            build_layout(n, images, edges, &tree, tolerance, tuning)
                        {
                            if layout.score > current.score + 1e-9
                                && swap.as_ref().map_or(true, |b| layout.score > b.0)
                            {
                                swap = Some((layout.score, candidate, slot, layout));
                            }
                        }
                        tree[slot] = replaced;
                    }
                }
                match swap {
                    Some((_, candidate, slot, layout)) => {
                        let replaced = tree[slot];
                        in_tree[replaced] = false;
                        in_tree[candidate] = true;
                        tree[slot] = candidate;
                        current = layout;
                    }
                    None => break,
                }
            }
        }
        if best
            .as_ref()
            .map_or(true, |b| current.score > b.score + 1e-9)
        {
            best = Some(current);
        }
    }
    let Some(current) = best else {
        return err("could not place every image");
    };
    let accepted = current.accepted;
    let rejected = current.rejected;
    // Weighted median relaxation over mutually consistent edges. This removes
    // sub-pixel/1-pixel cycle noise while keeping inconsistent edges rejected.
    let mut refined = current.positions;
    for _ in 0..tuning.edge_refine_iterations {
        let old = refined.clone();
        for (node, slot) in refined.iter_mut().enumerate().skip(1) {
            let mut xs = Vec::<(i32, f64)>::new();
            let mut ys = Vec::<(i32, f64)>::new();
            for &index in &accepted {
                let e = &edges[index];
                let (target, weight) = if e.a == node {
                    (
                        (old[e.b].0 - e.dx, old[e.b].1 - e.dy),
                        e.confidence.max(0.001) as f64,
                    )
                } else if e.b == node {
                    (
                        (old[e.a].0 + e.dx, old[e.a].1 + e.dy),
                        e.confidence.max(0.001) as f64,
                    )
                } else {
                    continue;
                };
                xs.push((target.0, weight));
                ys.push((target.1, weight));
            }
            if !xs.is_empty() {
                *slot = (weighted_median(xs), weighted_median(ys));
            }
        }
        refined[0] = (0, 0);
    }
    let mut residual_sum = 0f64;
    let mut residual_count = 0usize;
    for &index in &accepted {
        let e = &edges[index];
        residual_sum += ((refined[e.b].0 - refined[e.a].0 - e.dx).abs()
            + (refined[e.b].1 - refined[e.a].1 - e.dy).abs()) as f64;
        residual_count += 1;
    }
    let average_residual = if residual_count > 0 {
        residual_sum / (2 * residual_count) as f64
    } else {
        0.0
    };
    Ok((refined, accepted.len(), rejected.len(), average_residual))
}

fn weighted_median(mut values: Vec<(i32, f64)>) -> i32 {
    if values.is_empty() {
        return 0;
    }
    values.sort_by_key(|v| v.0);
    let total: f64 = values.iter().map(|v| v.1).sum();
    let mut acc = 0f64;
    for (value, weight) in values {
        acc += weight;
        if acc >= total / 2.0 {
            return value;
        }
    }
    0
}

fn palette(i: usize) -> [u8; 3] {
    const COLORS: [[u8; 3]; 8] = [
        [68, 139, 225],
        [244, 132, 65],
        [73, 194, 132],
        [185, 90, 196],
        [220, 185, 64],
        [84, 197, 204],
        [231, 102, 136],
        [147, 163, 75],
    ];
    COLORS[i % COLORS.len()]
}

pub fn assemble(images: &[Image], options: &AssembleOptions) -> SwResult<AssembleResult> {
    if images.is_empty() {
        return err("no images");
    }
    if images.len() > MAX_IMAGES {
        return err(&format!("limit of {MAX_IMAGES} input images"));
    }
    let tuning = &options.tuning;
    let n = images.len();
    let masks = options.occlusion_masks.as_ref();
    if let Some(masks) = masks {
        if masks.len() != n
            || masks
                .iter()
                .zip(images)
                .any(|(mask, image)| mask.len() != image.width * image.height)
        {
            return err("occlusion_masks must supply width*height bytes per frame");
        }
    }
    if n == 1 {
        let image = images[0].clone();
        if let Some(masks) = masks {
            let mask = &masks[0];
            let (w, h) = (image.width, image.height);
            let mut clean = Image::solid(w, h, [255, 255, 255])?;
            let mut covered = 0usize;
            for (k, &masked) in mask.iter().enumerate() {
                if masked == 0 {
                    clean.rgb[k * 3..k * 3 + 3].copy_from_slice(&image.rgb[k * 3..k * 3 + 3]);
                    covered += 1;
                }
            }
            let total = (w * h).max(1) as f64;
            let observed = covered as f64 / total;
            // A single frame cannot corroborate itself so support stays zero.
            let support = 0.0;
            let unknown = 1.0 - observed;
            let confidence = observed * 0.3;
            let diagnostics = if options.diagnostics {
                let mut coverage = Image::solid(w, h, [0, 0, 0])?;
                let mut confidence = Image::solid(w, h, [0, 0, 0])?;
                let mut provenance = Image::solid(w, h, [0, 0, 0])?;
                for (k, &masked) in mask.iter().enumerate() {
                    if masked == 0 {
                        coverage.rgb[k * 3..k * 3 + 3].fill(35);
                        confidence.rgb[k * 3..k * 3 + 3].fill(230);
                        provenance.rgb[k * 3..k * 3 + 3].copy_from_slice(&palette(0));
                    }
                }
                let screen_mask = Image::solid(w, h, [0, 0, 0])?;
                Some(AssembleDiagnostics {
                    coverage,
                    confidence,
                    provenance,
                    screen_mask,
                    support_ratio: support,
                    unknown_ratio: unknown,
                })
            } else {
                None
            };
            let warnings = if unknown > 0.0 {
                vec![format!(
                    "unobserved area: {:.2}% (white, not synthesized)",
                    unknown * 100.0
                )]
            } else {
                Vec::new()
            };
            return Ok(AssembleResult {
                image: clean,
                positions: vec![Some((0, 0))],
                edges: 0,
                rejected: 0,
                residual: 0.0,
                warnings,
                support_ratio: support,
                unknown_ratio: unknown,
                confidence,
                diagnostics,
            });
        }
        let diagnostics = if options.diagnostics {
            let (w, h) = (image.width, image.height);
            let coverage = Image::solid(w, h, [35, 35, 35])?;
            let confidence = Image::solid(w, h, [230, 230, 230])?;
            let provenance = Image::solid(w, h, palette(0))?;
            let screen_mask = Image::solid(w, h, [0, 0, 0])?;
            Some(AssembleDiagnostics {
                coverage,
                confidence,
                provenance,
                screen_mask,
                support_ratio: 0.0,
                unknown_ratio: 0.0,
            })
        } else {
            None
        };
        return Ok(AssembleResult {
            image,
            positions: vec![Some((0, 0))],
            edges: 0,
            rejected: 0,
            residual: 0.0,
            warnings: Vec::new(),
            support_ratio: 0.0,
            unknown_ratio: 0.0,
            confidence: 0.3,
            diagnostics,
        });
    }
    let (placed, edge_count, rejected, residual) = if let Some(known) = &options.known_positions {
        if known.len() != n {
            return err("known_positions must match input length");
        }
        (known.clone(), 0, 0, 0.0)
    } else {
        let keypoints = images
            .iter()
            .map(|image| extract_keypoints(image, tuning))
            .collect::<Vec<_>>();
        let profiles = images
            .iter()
            .map(|image| build_profiles(image, tuning))
            .collect::<Vec<_>>();
        let min_fraction = tuning.overlap_verify_fraction(options.min_overlap);
        let mut edges = Vec::<Edge>::new();
        for i in 0..n {
            for j in i + 1..n {
                overlap_candidates(
                    i,
                    j,
                    &keypoints[i],
                    &keypoints[j],
                    &images[i],
                    &images[j],
                    min_fraction,
                    tuning,
                    &mut edges,
                );
            }
        }
        match_adjacent(
            images,
            &profiles,
            tuning.adjacency_min_fraction,
            tuning,
            &mut edges,
        );
        if edges.is_empty() {
            return err("no reliable matches between images; cannot determine layout");
        }
        solve_edges(n, images, &edges, tuning)?
    };
    let mut min_x = i64::MAX;
    let mut min_y = i64::MAX;
    let mut max_x = i64::MIN;
    let mut max_y = i64::MIN;
    for (image, &(x, y)) in images.iter().zip(&placed) {
        min_x = min_x.min(x as i64);
        min_y = min_y.min(y as i64);
        max_x = max_x.max(x as i64 + image.width as i64);
        max_y = max_y.max(y as i64 + image.height as i64);
    }
    let width_i = max_x - min_x;
    let height_i = max_y - min_y;
    if width_i <= 0
        || height_i <= 0
        || width_i > MAX_CANVAS_WIDTH
        || height_i > MAX_CANVAS_HEIGHT
        || width_i.saturating_mul(height_i).saturating_mul(3) > MAX_CANVAS_BYTES
    {
        return err("assembled canvas exceeds supported dimensions");
    }
    let width = width_i as usize;
    let height = height_i as usize;
    let normalized = placed
        .iter()
        .map(|&(x, y)| ((x as i64 - min_x) as i32, (y as i64 - min_y) as i32))
        .collect::<Vec<(i32, i32)>>();
    let mut output = Image::solid(width, height, [255, 255, 255])?;
    // Counts are always tracked so reliability is reported even when the
    // diagnostic images are off.
    let mut counts = Some(vec![0u16; width * height]);
    let mut owners = if options.diagnostics {
        Some(vec![-1i32; width * height])
    } else {
        None
    };
    let mut clean_state = masks.map(|_| vec![0u8; width * height]);
    if let (Some(masks), Some(state)) = (masks, clean_state.as_mut()) {
        for (index, (image, &(px, py))) in images.iter().zip(&normalized).enumerate() {
            let ox = px.max(0) as usize;
            let oy = py.max(0) as usize;
            if ox + image.width > width || oy + image.height > height {
                return err("assembled image placed outside canvas");
            }
            let mask = &masks[index];
            for row in 0..image.height {
                let base = (oy + row) * width + ox;
                let src_row = row * image.width;
                for x in 0..image.width {
                    if mask[src_row + x] != 0 {
                        continue;
                    }
                    let dst_index = base + x;
                    if state[dst_index] == 2 {
                        continue;
                    }
                    let sp = (src_row + x) * 3;
                    let dp = dst_index * 3;
                    let color = [image.rgb[sp], image.rgb[sp + 1], image.rgb[sp + 2]];
                    if state[dst_index] == 0 {
                        output.rgb[dp..dp + 3].copy_from_slice(&color);
                        state[dst_index] = 1;
                    } else {
                        let diff = (output.rgb[dp] as i32 - color[0] as i32)
                            .abs()
                            .max((output.rgb[dp + 1] as i32 - color[1] as i32).abs())
                            .max((output.rgb[dp + 2] as i32 - color[2] as i32).abs());
                        if diff > CLEAN_COLOR_TOLERANCE {
                            state[dst_index] = 2;
                            continue;
                        }
                    }
                    if let Some(counts) = counts.as_mut() {
                        counts[dst_index] = counts[dst_index].saturating_add(1);
                        if let Some(owners) = owners.as_mut() {
                            owners[dst_index] = index as i32;
                        }
                    }
                }
            }
        }
        for k in 0..width * height {
            if state[k] != 1 {
                output.rgb[k * 3..k * 3 + 3].copy_from_slice(&[255, 255, 255]);
                if state[k] == 2 {
                    if let Some(counts) = counts.as_mut() {
                        counts[k] = 0;
                    }
                    if let Some(owners) = owners.as_mut() {
                        owners[k] = -1;
                    }
                }
            }
        }
    } else {
        for (index, (image, &(px, py))) in images.iter().zip(&normalized).enumerate() {
            let ox = px.max(0) as usize;
            let oy = py.max(0) as usize;
            if ox + image.width > width || oy + image.height > height {
                return err("assembled image placed outside canvas");
            }
            for row in 0..image.height {
                let dst = ((oy + row) * width + ox) * 3;
                let src = row * image.width * 3;
                output.rgb[dst..dst + image.width * 3]
                    .copy_from_slice(&image.rgb[src..src + image.width * 3]);
                if let Some(counts) = counts.as_mut() {
                    let base = (oy + row) * width + ox;
                    for x in 0..image.width {
                        counts[base + x] = counts[base + x].saturating_add(1);
                        if let Some(owners) = owners.as_mut() {
                            owners[base + x] = index as i32;
                        }
                    }
                }
            }
        }
    }
    let total = (width * height).max(1) as f64;
    let mut covered2 = 0usize;
    let mut white = 0usize;
    let mut confidence_sum = 0f64;
    if let Some(counts) = counts.as_ref() {
        for &count in counts.iter() {
            match count {
                0 => white += 1,
                1 => confidence_sum += 0.3,
                2 => {
                    covered2 += 1;
                    confidence_sum += 0.6;
                }
                _ => {
                    covered2 += 1;
                    confidence_sum += 1.0;
                }
            }
        }
    }
    let support_ratio = covered2 as f64 / total;
    let unknown_ratio = white as f64 / total;
    let confidence = confidence_sum / total;
    let diagnostics = if let (Some(counts), Some(owners)) = (counts, owners) {
        let mut coverage = Image::solid(width, height, [0, 0, 0])?;
        let mut confidence_image = Image::solid(width, height, [0, 0, 0])?;
        let mut provenance = Image::solid(width, height, [0, 0, 0])?;
        for k in 0..width * height {
            let count = counts[k];
            if count > 0 {
                let cov = (count as u32 * 35).min(255) as u8;
                coverage.rgb[k * 3..k * 3 + 3].fill(cov);
                let conf = if count > 1 { 235 } else { 190 };
                confidence_image.rgb[k * 3..k * 3 + 3].fill(conf);
                let owner = owners[k];
                if owner >= 0 {
                    let color = palette(owner as usize);
                    provenance.rgb[k * 3..k * 3 + 3].copy_from_slice(&color);
                }
            }
        }
        let screen_mask = Image::solid(images[0].width, images[0].height, [0, 0, 0])?;
        Some(AssembleDiagnostics {
            coverage,
            confidence: confidence_image,
            provenance,
            screen_mask,
            support_ratio,
            unknown_ratio,
        })
    } else {
        None
    };
    let mut warnings = Vec::new();
    if unknown_ratio > 0.0 {
        warnings.push(format!(
            "unobserved area: {:.2}% (white, not synthesized)",
            unknown_ratio * 100.0
        ));
    }
    Ok(AssembleResult {
        image: output,
        positions: normalized.into_iter().map(Some).collect(),
        edges: edge_count,
        rejected,
        residual,
        warnings,
        support_ratio,
        unknown_ratio,
        confidence,
        diagnostics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn photo(w: usize, h: usize) -> Image {
        let mut im = Image::solid(w, h, [0, 0, 0]).unwrap();
        for y in 0..h {
            for x in 0..w {
                let fx = x as f64;
                let fy = y as f64;
                let mut r = 128.0
                    + 60.0 * (fx / 37.0).sin()
                    + 45.0 * (fy / 53.0).cos()
                    + 20.0 * ((fx + fy) / 11.0).sin();
                let mut g = 110.0 + 55.0 * (fx / 61.0 + fy / 47.0).cos() + 35.0 * (fy / 29.0).sin();
                let mut b = 120.0 + 50.0 * ((fx - fy) / 43.0).sin() + 30.0 * (fx / 23.0).cos();
                if ((fx - 70.0).powi(2) + (fy - 90.0).powi(2)) < 22.0 * 22.0 {
                    r = 220.0;
                    g = 70.0;
                    b = 50.0;
                }
                if 30.0 < fx && fx < 150.0 && 140.0 < fy && fy < 155.0 {
                    r = 30.0;
                    g = 40.0;
                    b = 60.0;
                }
                if 160.0 < fx && fx < 230.0 && 40.0 < fy && fy < 180.0 {
                    r = 240.0;
                    g = 230.0;
                    b = 200.0;
                }
                im.set(
                    x,
                    y,
                    [
                        r.clamp(0.0, 255.0) as u8,
                        g.clamp(0.0, 255.0) as u8,
                        b.clamp(0.0, 255.0) as u8,
                    ],
                );
            }
        }
        im
    }

    fn cut_grid(page: &Image, xs: &[usize], ys: &[usize]) -> Vec<Image> {
        let mut pieces = Vec::new();
        for pair in ys.windows(2) {
            for columns in xs.windows(2) {
                pieces.push(
                    page.crop(
                        columns[0],
                        pair[0],
                        columns[1] - columns[0],
                        pair[1] - pair[0],
                    )
                    .unwrap(),
                );
            }
        }
        pieces
    }

    fn assert_cut_layout(page: &Image, pieces: &[Image], expected: &[(i32, i32)]) {
        let mut order = (0..pieces.len()).collect::<Vec<_>>();
        order.sort_by_key(|&i| (expected[i].1, expected[i].0));
        let shuffled = order.iter().map(|&i| pieces[i].clone()).collect::<Vec<_>>();
        let expected_positions = order.iter().map(|&i| Some(expected[i])).collect::<Vec<_>>();
        let result = assemble(
            &shuffled,
            &AssembleOptions {
                min_overlap: 0.18,
                diagnostics: false,
                known_positions: None,
                tuning: AssembleTuning::default(),
                occlusion_masks: None,
            },
        )
        .unwrap();
        assert_eq!(
            (result.image.width, result.image.height),
            (page.width, page.height)
        );
        assert_eq!(result.positions, expected_positions);
        assert_eq!(result.image.rgb, page.rgb);
    }

    #[test]
    fn strips_and_grids_are_reassembled_exactly() {
        let page = photo(260, 220);
        let horizontal = vec![
            page.crop(0, 137, 260, 83).unwrap(),
            page.crop(0, 0, 260, 137).unwrap(),
        ];
        assert_cut_layout(&page, &horizontal, &[(0, 137), (0, 0)]);

        let vertical = cut_grid(&page, &[0, 83, 175, 260], &[0, 220]);
        assert_cut_layout(&page, &vertical, &[(0, 0), (83, 0), (175, 0)]);

        let grid = cut_grid(&page, &[0, 113, 260], &[0, 95, 220]);
        assert_cut_layout(&page, &grid, &[(0, 0), (113, 0), (0, 95), (113, 95)]);

        let grid23 = cut_grid(&page, &[0, 92, 171, 260], &[0, 117, 220]);
        assert_cut_layout(
            &page,
            &grid23,
            &[(0, 0), (92, 0), (171, 0), (0, 117), (92, 117), (171, 117)],
        );
    }

    #[test]
    fn white_margins_do_not_reverse_the_page() {
        // A page with blank top and bottom margins cut into a 2 by 3 grid.
        // Blank margin pairs must not outrank genuine seams and wrap the
        // bottom row around to the top of the page.
        let mut page = Image::solid(200, 300, [250, 249, 245]).unwrap();
        for y in 30..270 {
            for x in 20..180 {
                let fx = x as f64;
                let fy = y as f64;
                let r = 128.0
                    + 60.0 * (fx / 11.0).sin()
                    + 45.0 * (fy / 17.0).cos()
                    + 20.0 * ((fx + fy) / 7.0).sin();
                let g = 110.0 + 55.0 * (fx / 13.0 + fy / 9.0).cos() + 35.0 * (fy / 7.0).sin();
                let b = 120.0 + 50.0 * ((fx - fy) / 15.0).sin() + 30.0 * (fx / 5.0).cos();
                page.set(
                    x,
                    y,
                    [
                        r.clamp(0.0, 255.0) as u8,
                        g.clamp(0.0, 255.0) as u8,
                        b.clamp(0.0, 255.0) as u8,
                    ],
                );
            }
        }
        let pieces = cut_grid(&page, &[0, 70, 140, 200], &[0, 150, 300]);
        let expected = [(0, 0), (70, 0), (140, 0), (0, 150), (70, 150), (140, 150)];
        let order = [5usize, 0, 3, 1, 4, 2];
        let shuffled = order.iter().map(|&i| pieces[i].clone()).collect::<Vec<_>>();
        let expected_positions = order.iter().map(|&i| Some(expected[i])).collect::<Vec<_>>();
        let result = assemble(&shuffled, &AssembleOptions::default()).unwrap();
        assert_eq!(result.positions, expected_positions);
        assert_eq!(result.image.rgb, page.rgb);
    }

    #[test]
    fn occlusion_masks_leave_only_consistent_clean_pixels() {
        let doc = photo(40, 60);
        let frames = vec![
            doc.crop(0, 0, 40, 36).unwrap(),
            doc.crop(0, 24, 40, 36).unwrap(),
        ];
        let mut first_mask = vec![0u8; 40 * 36];
        for y in 28..34 {
            first_mask[y * 40..(y + 1) * 40].fill(255);
        }
        let mut second_mask = vec![0u8; 40 * 36];
        for y in 4..10 {
            second_mask[y * 40..(y + 1) * 40].fill(255);
        }
        let options = AssembleOptions {
            known_positions: Some(vec![(0, 0), (0, 24)]),
            occlusion_masks: Some(vec![first_mask, second_mask]),
            ..AssembleOptions::default()
        };
        let result = assemble(&frames, &options).unwrap();
        assert_eq!((result.image.width, result.image.height), (40, 60));
        for y in 0..60 {
            for x in 0..40 {
                let expected = if (28..34).contains(&y) {
                    [255, 255, 255]
                } else {
                    doc.pixel(x, y)
                };
                assert_eq!(result.image.pixel(x, y), expected, "pixel {x},{y}");
            }
        }
        let mut conflicting = frames.clone();
        conflicting[1].set(5, 10, [1, 2, 3]);
        let mut masks = options.occlusion_masks.clone().unwrap();
        masks[0].fill(0);
        masks[1].fill(0);
        let result = assemble(
            &conflicting,
            &AssembleOptions {
                known_positions: Some(vec![(0, 0), (0, 24)]),
                occlusion_masks: Some(masks),
                ..AssembleOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.image.pixel(5, 34), [255, 255, 255]);
        assert_eq!(result.image.pixel(6, 34), doc.pixel(6, 34));
    }

    #[test]
    fn tuning_is_read_from_options() {
        let page = photo(200, 160);
        let pieces = cut_grid(&page, &[0, 70, 200], &[0, 160]);
        let options = AssembleOptions {
            min_overlap: 0.18,
            diagnostics: false,
            known_positions: None,
            tuning: AssembleTuning {
                adjacency_min_fraction: 1.0,
                ..AssembleTuning::default()
            },
            occlusion_masks: None,
        };
        let result = assemble(&pieces, &options).unwrap();
        assert_eq!((result.image.width, result.image.height), (200, 160));
    }
}
