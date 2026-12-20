"""Python API for the ScrollWeave native engine.

stitch_basic aligns and composites frames at 2D positions. stitch_layered
reconstructs a vertically scrolling page. plan_views suggests verification or
repair views for a layered result, and compose lays images out without
alignment. Tuning options live in the dataclasses; each result carries the
output page, positions and the pipeline's evidence or graph statistics.
Diagnostics are present only when diagnostics=True.
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

from .errors import (
    ImageIOError,
    InvalidArgumentError,
    ScrollWeaveError,
)


class GeometryMode(str, Enum):
    INSUFFICIENT_MOTION = 'insufficient_motion'
    STABLE_BORDERS = 'stable_screen_borders'
    ACTIVITY_ENVELOPE = 'temporal_activity_envelope'


class Segmentation(str, Enum):
    TEMPORAL = 'temporal'
    GRAPH_CUT = 'graphcut'


class Goal(str, Enum):
    VERIFICATION = 'verification'
    REPAIR = 'repair'


@dataclass(frozen=True, slots=True)
class Image:
    """RGB888 frame that owns its pixel bytes: width * height * 3 bytes."""

    width: int
    height: int
    rgb: bytes

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise InvalidArgumentError('image dimensions must be positive')
        if self.width > 2**32 - 1 or self.height > 2**32 - 1:
            raise InvalidArgumentError('image dimensions exceed Rust ABI range')
        if not isinstance(self.rgb, bytes):
            object.__setattr__(self, 'rgb', bytes(self.rgb))
        if len(self.rgb) != self.width * self.height * 3:
            raise InvalidArgumentError('invalid RGB888 buffer length')

    @classmethod
    def open(cls, path: str | Path) -> Image:
        from ._binding import read_image

        return read_image(path)

    def save(self, path: str | Path) -> None:
        from ._binding import write_image

        write_image(path, self)

    def __len__(self):
        return len(self.rgb)


@dataclass(frozen=True, slots=True)
class Viewport:
    """Content region in source-frame coordinates. bottom and right are exclusive."""

    top: int
    bottom: int
    left: int = 0
    right: int | None = None

    def __post_init__(self):
        if self.top < 0 or self.bottom <= self.top:
            raise InvalidArgumentError('viewport must satisfy 0 <= top < bottom')
        if self.left < 0:
            raise InvalidArgumentError('viewport left must be non-negative')
        if self.right is not None and self.right <= self.left:
            raise InvalidArgumentError('viewport right must be greater than left')

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def pair(self) -> tuple[int, int]:
        return self.top, self.bottom

    def bounds(self, width: int) -> tuple[int, int, int, int] | None:
        right = width if self.right is None else self.right
        if self.left >= right or right > width:
            raise InvalidArgumentError('viewport is outside frame bounds')
        if self.left == 0 and right == width:
            return None
        return self.left, self.top, right, self.bottom


@dataclass(frozen=True, slots=True)
class PriorMasks:
    """Per-frame UI priors, one width * height byte mask per frame."""

    width: int
    height: int
    frames: tuple[bytes, ...]

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise InvalidArgumentError('mask dimensions must be positive')
        if not self.frames:
            raise InvalidArgumentError('at least one prior mask is required')
        expected = self.width * self.height
        for index, mask in enumerate(self.frames):
            if len(mask) != expected:
                raise InvalidArgumentError(
                    f'prior mask {index} has {len(mask)} bytes; expected {expected}'
                )

    def raw(self) -> bytes:
        return b''.join(self.frames)


@dataclass(frozen=True, slots=True)
class AssembleTuning:
    """Decision thresholds and cost weights for the general piece assembler.

    ``stitch_basic`` uses these values when frames differ in size or when the
    uniform scrolling path cannot align them. Defaults reproduce the built-in
    behaviour; override individual fields to tune matching for a scene.
    """

    keypoint_cells: int = 8
    keypoints_per_cell: int = 4
    corner_contrast: int = 16
    corner_min_points: int = 9
    keypoint_min_side: int = 12
    descriptor_min_similarity: float = 0.84
    vote_bin: int = 3
    vote_min_support: int = 3
    max_overlap_candidates: int = 5
    verify_fraction_scale: float = 0.25
    verify_fraction_floor: float = 0.02
    verify_fraction_ceiling: float = 0.20
    verify_min_side: int = 8
    verify_sampling_area: float = 4096.0
    verify_min_samples: int = 16
    pixel_close_delta: int = 18
    informed_gradient_delta: int = 5
    informed_close_delta: int = 24
    smooth_max_mae: float = 4.0
    smooth_min_correlation: float = 0.96
    smooth_min_std: float = 0.02
    informed_quorum_cap: int = 32
    informed_quorum_fraction: float = 0.5
    informed_quorum_area_fraction: float = 0.02
    informed_quorum_floor: int = 8
    informed_close_fraction: float = 0.60
    informed_max_mae: float = 20.0
    textured_max_mae: float = 14.0
    textured_close_fraction: float = 0.50
    similarity_close_weight: float = 0.45
    similarity_correlation_weight: float = 0.35
    similarity_mae_weight: float = 0.20
    similarity_mae_scale: float = 64.0
    overlap_confidence_scale: float = 0.5
    overlap_confidence_base: float = 0.65
    overlap_confidence_gain: float = 0.35
    overlap_score_bonus: float = 0.05
    informed_min_fraction: float = 0.10
    adjacency_min_fraction: float = 0.50
    adjacency_coarse_divisions: float = 48.0
    adjacency_fine_divisions: float = 512.0
    adjacency_top_candidates: int = 6
    adjacency_overlap_penalty: float = 2.0
    adjacency_shift_tiebreak: float = 0.05
    adjacency_refine_radius: int = 1
    adjacency_max_cost: float = 1.42
    adjacency_cost_span: float = 0.72
    adjacency_uniqueness_distance_fraction: float = 0.2
    adjacency_uniqueness_min_distance: int = 4
    adjacency_uniqueness_base: float = 0.55
    adjacency_uniqueness_gain: float = 0.45
    adjacency_uniqueness_margin_scale: float = 0.25
    adjacency_uniqueness_same_shift: float = 0.90
    edge_confidence_floor: float = 0.12
    edge_confidence_gain: float = 0.68
    edge_confidence_length_floor: float = 0.72
    edge_confidence_length_gain: float = 0.28
    edge_confidence_cap: float = 0.82
    edge_score_cost_weight: float = 0.70
    edge_score_cost_scale: float = 2.5
    edge_score_length_weight: float = 0.30
    profile_gap_weight: float = 0.0
    profile_seam_weight: float = 1.0
    profile_activity_scale: float = 2.0
    blank_seam_evidence: float = 0.20
    profile_base_gap_weight: float = 0.5
    profile_base_curvature_weight: float = 0.5
    profile_cost_baseline: float = 9.0
    profile_boundary_weight: float = 1.0
    profile_strip_weight: float = 0.0
    profile_strip_color_scale: float = 64.0
    profile_strip_width: int = 2
    min_edge_samples: int = 4
    min_edge_confidence: float = 0.02
    overlap_edge_priority_bonus: float = 0.30
    edge_consistency_tolerance: int = 1
    edge_refine_iterations: int = 6
    solver_swap_limit: int = 64
    solver_restarts: int = 6
    solver_residual_one_weight: float = 0.30
    layout_coverage_weight: float = 1.0
    layout_conflict_weight: float = 8.0
    layout_compactness_weight: float = 1.0
    uniform_agreement_threshold: float = 0.98

    def __post_init__(self):
        if not math.isfinite(self.descriptor_min_similarity) or self.descriptor_min_similarity < 0:
            raise InvalidArgumentError(
                'descriptor_min_similarity must be a finite non-negative number'
            )
        if not math.isfinite(self.verify_fraction_scale) or self.verify_fraction_scale < 0:
            raise InvalidArgumentError('verify_fraction_scale must be a finite non-negative number')
        if not math.isfinite(self.verify_fraction_floor) or self.verify_fraction_floor < 0:
            raise InvalidArgumentError('verify_fraction_floor must be a finite non-negative number')
        if not math.isfinite(self.verify_fraction_ceiling) or self.verify_fraction_ceiling < 0:
            raise InvalidArgumentError(
                'verify_fraction_ceiling must be a finite non-negative number'
            )
        if not math.isfinite(self.verify_sampling_area) or self.verify_sampling_area < 0:
            raise InvalidArgumentError('verify_sampling_area must be a finite non-negative number')
        if not math.isfinite(self.smooth_max_mae) or self.smooth_max_mae < 0:
            raise InvalidArgumentError('smooth_max_mae must be a finite non-negative number')
        if not math.isfinite(self.smooth_min_correlation) or self.smooth_min_correlation < 0:
            raise InvalidArgumentError(
                'smooth_min_correlation must be a finite non-negative number'
            )
        if not math.isfinite(self.smooth_min_std) or self.smooth_min_std < 0:
            raise InvalidArgumentError('smooth_min_std must be a finite non-negative number')
        if not math.isfinite(self.informed_quorum_fraction) or self.informed_quorum_fraction < 0:
            raise InvalidArgumentError(
                'informed_quorum_fraction must be a finite non-negative number'
            )
        if (
            not math.isfinite(self.informed_quorum_area_fraction)
            or self.informed_quorum_area_fraction < 0
        ):
            raise InvalidArgumentError(
                'informed_quorum_area_fraction must be a finite non-negative number'
            )
        if not math.isfinite(self.informed_close_fraction) or self.informed_close_fraction < 0:
            raise InvalidArgumentError(
                'informed_close_fraction must be a finite non-negative number'
            )
        if not math.isfinite(self.informed_max_mae) or self.informed_max_mae < 0:
            raise InvalidArgumentError('informed_max_mae must be a finite non-negative number')
        if not math.isfinite(self.textured_max_mae) or self.textured_max_mae < 0:
            raise InvalidArgumentError('textured_max_mae must be a finite non-negative number')
        if not math.isfinite(self.textured_close_fraction) or self.textured_close_fraction < 0:
            raise InvalidArgumentError(
                'textured_close_fraction must be a finite non-negative number'
            )
        if not math.isfinite(self.similarity_close_weight) or self.similarity_close_weight < 0:
            raise InvalidArgumentError(
                'similarity_close_weight must be a finite non-negative number'
            )
        if (
            not math.isfinite(self.similarity_correlation_weight)
            or self.similarity_correlation_weight < 0
        ):
            raise InvalidArgumentError(
                'similarity_correlation_weight must be a finite non-negative number'
            )
        if not math.isfinite(self.similarity_mae_weight) or self.similarity_mae_weight < 0:
            raise InvalidArgumentError('similarity_mae_weight must be a finite non-negative number')
        if not math.isfinite(self.similarity_mae_scale) or self.similarity_mae_scale < 0:
            raise InvalidArgumentError('similarity_mae_scale must be a finite non-negative number')
        if not math.isfinite(self.overlap_confidence_scale) or self.overlap_confidence_scale < 0:
            raise InvalidArgumentError(
                'overlap_confidence_scale must be a finite non-negative number'
            )
        if not math.isfinite(self.overlap_confidence_base) or self.overlap_confidence_base < 0:
            raise InvalidArgumentError(
                'overlap_confidence_base must be a finite non-negative number'
            )
        if not math.isfinite(self.overlap_confidence_gain) or self.overlap_confidence_gain < 0:
            raise InvalidArgumentError(
                'overlap_confidence_gain must be a finite non-negative number'
            )
        if not math.isfinite(self.overlap_score_bonus) or self.overlap_score_bonus < 0:
            raise InvalidArgumentError('overlap_score_bonus must be a finite non-negative number')
        if not math.isfinite(self.adjacency_min_fraction) or self.adjacency_min_fraction < 0:
            raise InvalidArgumentError(
                'adjacency_min_fraction must be a finite non-negative number'
            )
        if (
            not math.isfinite(self.adjacency_coarse_divisions)
            or self.adjacency_coarse_divisions < 0
        ):
            raise InvalidArgumentError(
                'adjacency_coarse_divisions must be a finite non-negative number'
            )
        if not math.isfinite(self.adjacency_fine_divisions) or self.adjacency_fine_divisions < 0:
            raise InvalidArgumentError(
                'adjacency_fine_divisions must be a finite non-negative number'
            )
        if not math.isfinite(self.adjacency_overlap_penalty) or self.adjacency_overlap_penalty < 0:
            raise InvalidArgumentError(
                'adjacency_overlap_penalty must be a finite non-negative number'
            )
        if not math.isfinite(self.adjacency_shift_tiebreak) or self.adjacency_shift_tiebreak < 0:
            raise InvalidArgumentError(
                'adjacency_shift_tiebreak must be a finite non-negative number'
            )
        if not math.isfinite(self.adjacency_max_cost) or self.adjacency_max_cost < 0:
            raise InvalidArgumentError('adjacency_max_cost must be a finite non-negative number')
        if not math.isfinite(self.adjacency_cost_span) or self.adjacency_cost_span < 0:
            raise InvalidArgumentError('adjacency_cost_span must be a finite non-negative number')
        if (
            not math.isfinite(self.adjacency_uniqueness_distance_fraction)
            or self.adjacency_uniqueness_distance_fraction < 0
        ):
            raise InvalidArgumentError(
                'adjacency_uniqueness_distance_fraction must be a finite non-negative number'
            )
        if not math.isfinite(self.adjacency_uniqueness_base) or self.adjacency_uniqueness_base < 0:
            raise InvalidArgumentError(
                'adjacency_uniqueness_base must be a finite non-negative number'
            )
        if not math.isfinite(self.adjacency_uniqueness_gain) or self.adjacency_uniqueness_gain < 0:
            raise InvalidArgumentError(
                'adjacency_uniqueness_gain must be a finite non-negative number'
            )
        if (
            not math.isfinite(self.adjacency_uniqueness_margin_scale)
            or self.adjacency_uniqueness_margin_scale < 0
        ):
            raise InvalidArgumentError(
                'adjacency_uniqueness_margin_scale must be a finite non-negative number'
            )
        if (
            not math.isfinite(self.adjacency_uniqueness_same_shift)
            or self.adjacency_uniqueness_same_shift < 0
        ):
            raise InvalidArgumentError(
                'adjacency_uniqueness_same_shift must be a finite non-negative number'
            )
        if not math.isfinite(self.edge_confidence_floor) or self.edge_confidence_floor < 0:
            raise InvalidArgumentError('edge_confidence_floor must be a finite non-negative number')
        if not math.isfinite(self.edge_confidence_gain) or self.edge_confidence_gain < 0:
            raise InvalidArgumentError('edge_confidence_gain must be a finite non-negative number')
        if (
            not math.isfinite(self.edge_confidence_length_floor)
            or self.edge_confidence_length_floor < 0
        ):
            raise InvalidArgumentError(
                'edge_confidence_length_floor must be a finite non-negative number'
            )
        if (
            not math.isfinite(self.edge_confidence_length_gain)
            or self.edge_confidence_length_gain < 0
        ):
            raise InvalidArgumentError(
                'edge_confidence_length_gain must be a finite non-negative number'
            )
        if not math.isfinite(self.edge_confidence_cap) or self.edge_confidence_cap < 0:
            raise InvalidArgumentError('edge_confidence_cap must be a finite non-negative number')
        if not math.isfinite(self.edge_score_cost_weight) or self.edge_score_cost_weight < 0:
            raise InvalidArgumentError(
                'edge_score_cost_weight must be a finite non-negative number'
            )
        if not math.isfinite(self.edge_score_cost_scale) or self.edge_score_cost_scale < 0:
            raise InvalidArgumentError('edge_score_cost_scale must be a finite non-negative number')
        if not math.isfinite(self.edge_score_length_weight) or self.edge_score_length_weight < 0:
            raise InvalidArgumentError(
                'edge_score_length_weight must be a finite non-negative number'
            )
        if not math.isfinite(self.profile_gap_weight) or self.profile_gap_weight < 0:
            raise InvalidArgumentError('profile_gap_weight must be a finite non-negative number')
        if not math.isfinite(self.profile_seam_weight) or self.profile_seam_weight < 0:
            raise InvalidArgumentError('profile_seam_weight must be a finite non-negative number')
        if not math.isfinite(self.profile_base_gap_weight) or self.profile_base_gap_weight < 0:
            raise InvalidArgumentError(
                'profile_base_gap_weight must be a finite non-negative number'
            )
        if (
            not math.isfinite(self.profile_base_curvature_weight)
            or self.profile_base_curvature_weight < 0
        ):
            raise InvalidArgumentError(
                'profile_base_curvature_weight must be a finite non-negative number'
            )
        if not math.isfinite(self.profile_cost_baseline) or self.profile_cost_baseline < 0:
            raise InvalidArgumentError('profile_cost_baseline must be a finite non-negative number')
        if not math.isfinite(self.profile_boundary_weight) or self.profile_boundary_weight < 0:
            raise InvalidArgumentError(
                'profile_boundary_weight must be a finite non-negative number'
            )
        if not math.isfinite(self.profile_strip_weight) or self.profile_strip_weight < 0:
            raise InvalidArgumentError('profile_strip_weight must be a finite non-negative number')
        if not math.isfinite(self.profile_strip_color_scale) or self.profile_strip_color_scale < 0:
            raise InvalidArgumentError(
                'profile_strip_color_scale must be a finite non-negative number'
            )
        if not math.isfinite(self.min_edge_confidence) or self.min_edge_confidence < 0:
            raise InvalidArgumentError('min_edge_confidence must be a finite non-negative number')
        if (
            not math.isfinite(self.overlap_edge_priority_bonus)
            or self.overlap_edge_priority_bonus < 0
        ):
            raise InvalidArgumentError(
                'overlap_edge_priority_bonus must be a finite non-negative number'
            )
        if self.keypoint_cells < 1:
            raise InvalidArgumentError('keypoint_cells must be at least 1')
        if self.keypoints_per_cell < 1:
            raise InvalidArgumentError('keypoints_per_cell must be at least 1')
        if self.corner_min_points < 1:
            raise InvalidArgumentError('corner_min_points must be at least 1')
        if self.keypoint_min_side < 1:
            raise InvalidArgumentError('keypoint_min_side must be at least 1')
        if self.vote_min_support < 1:
            raise InvalidArgumentError('vote_min_support must be at least 1')
        if self.max_overlap_candidates < 1:
            raise InvalidArgumentError('max_overlap_candidates must be at least 1')
        if self.verify_min_side < 1:
            raise InvalidArgumentError('verify_min_side must be at least 1')
        if self.verify_min_samples < 1:
            raise InvalidArgumentError('verify_min_samples must be at least 1')
        if self.informed_quorum_cap < 1:
            raise InvalidArgumentError('informed_quorum_cap must be at least 1')
        if self.informed_quorum_floor < 1:
            raise InvalidArgumentError('informed_quorum_floor must be at least 1')
        if self.adjacency_top_candidates < 1:
            raise InvalidArgumentError('adjacency_top_candidates must be at least 1')
        if self.profile_strip_width < 1:
            raise InvalidArgumentError('profile_strip_width must be at least 1')
        if self.min_edge_samples < 1:
            raise InvalidArgumentError('min_edge_samples must be at least 1')
        if self.blank_seam_evidence > 1:
            raise InvalidArgumentError('blank_seam_evidence must be in [0, 1]')
        if self.solver_restarts < 1:
            raise InvalidArgumentError('solver_restarts must be at least 1')
        if self.solver_residual_one_weight > 1:
            raise InvalidArgumentError('solver_residual_one_weight must be in [0, 1]')
        if self.uniform_agreement_threshold > 1:
            raise InvalidArgumentError('uniform_agreement_threshold must be in [0, 1]')
        if self.edge_refine_iterations < 1:
            raise InvalidArgumentError('edge_refine_iterations must be at least 1')
        if self.vote_bin < 1:
            raise InvalidArgumentError('vote_bin must be at least 1')
        if self.pixel_close_delta < 1:
            raise InvalidArgumentError('pixel_close_delta must be at least 1')
        if self.informed_gradient_delta < 1:
            raise InvalidArgumentError('informed_gradient_delta must be at least 1')
        if self.informed_close_delta < 1:
            raise InvalidArgumentError('informed_close_delta must be at least 1')
        if self.informed_min_fraction > 1:
            raise InvalidArgumentError('informed_min_fraction must be in [0, 1]')
        if self.corner_contrast < 0:
            raise InvalidArgumentError('corner_contrast must be non-negative')
        if self.adjacency_refine_radius < 0:
            raise InvalidArgumentError('adjacency_refine_radius must be non-negative')
        if self.edge_consistency_tolerance < 0:
            raise InvalidArgumentError('edge_consistency_tolerance must be non-negative')
        if self.adjacency_uniqueness_min_distance < 0:
            raise InvalidArgumentError('adjacency_uniqueness_min_distance must be non-negative')
        if not 0 <= self.smooth_min_correlation <= 1:
            raise InvalidArgumentError('smooth_min_correlation must be in [0, 1]')
        if not 0 <= self.informed_close_fraction <= 1:
            raise InvalidArgumentError('informed_close_fraction must be in [0, 1]')
        if not 0 <= self.textured_close_fraction <= 1:
            raise InvalidArgumentError('textured_close_fraction must be in [0, 1]')
        if not 0 <= self.overlap_confidence_base <= 1:
            raise InvalidArgumentError('overlap_confidence_base must be in [0, 1]')
        if not 0 <= self.overlap_confidence_gain <= 1:
            raise InvalidArgumentError('overlap_confidence_gain must be in [0, 1]')
        if not 0 <= self.overlap_score_bonus <= 1:
            raise InvalidArgumentError('overlap_score_bonus must be in [0, 1]')
        if not 0 <= self.adjacency_uniqueness_base <= 1:
            raise InvalidArgumentError('adjacency_uniqueness_base must be in [0, 1]')
        if not 0 <= self.adjacency_uniqueness_gain <= 1:
            raise InvalidArgumentError('adjacency_uniqueness_gain must be in [0, 1]')
        if not 0 <= self.adjacency_uniqueness_same_shift <= 1:
            raise InvalidArgumentError('adjacency_uniqueness_same_shift must be in [0, 1]')
        if not 0 <= self.edge_confidence_floor <= 1:
            raise InvalidArgumentError('edge_confidence_floor must be in [0, 1]')
        if not 0 <= self.edge_confidence_gain <= 1:
            raise InvalidArgumentError('edge_confidence_gain must be in [0, 1]')
        if not 0 <= self.edge_confidence_length_floor <= 1:
            raise InvalidArgumentError('edge_confidence_length_floor must be in [0, 1]')
        if not 0 <= self.edge_confidence_length_gain <= 1:
            raise InvalidArgumentError('edge_confidence_length_gain must be in [0, 1]')
        if not 0 <= self.edge_confidence_cap <= 1:
            raise InvalidArgumentError('edge_confidence_cap must be in [0, 1]')
        if not 0 <= self.edge_score_cost_weight <= 1:
            raise InvalidArgumentError('edge_score_cost_weight must be in [0, 1]')
        if not 0 <= self.edge_score_length_weight <= 1:
            raise InvalidArgumentError('edge_score_length_weight must be in [0, 1]')
        if not 0 <= self.profile_gap_weight <= 1:
            raise InvalidArgumentError('profile_gap_weight must be in [0, 1]')
        if not 0 <= self.profile_seam_weight <= 1:
            raise InvalidArgumentError('profile_seam_weight must be in [0, 1]')
        if not 0 <= self.profile_base_gap_weight <= 1:
            raise InvalidArgumentError('profile_base_gap_weight must be in [0, 1]')
        if not 0 <= self.profile_base_curvature_weight <= 1:
            raise InvalidArgumentError('profile_base_curvature_weight must be in [0, 1]')
        if not 0 <= self.profile_boundary_weight <= 1:
            raise InvalidArgumentError('profile_boundary_weight must be in [0, 1]')
        if not 0 <= self.profile_strip_weight <= 1:
            raise InvalidArgumentError('profile_strip_weight must be in [0, 1]')
        if not 0 <= self.min_edge_confidence <= 1:
            raise InvalidArgumentError('min_edge_confidence must be in [0, 1]')
        if not 0 <= self.overlap_edge_priority_bonus <= 1:
            raise InvalidArgumentError('overlap_edge_priority_bonus must be in [0, 1]')
        if not 0 <= self.similarity_close_weight <= 1:
            raise InvalidArgumentError('similarity_close_weight must be in [0, 1]')
        if not 0 <= self.similarity_correlation_weight <= 1:
            raise InvalidArgumentError('similarity_correlation_weight must be in [0, 1]')
        if not 0 <= self.similarity_mae_weight <= 1:
            raise InvalidArgumentError('similarity_mae_weight must be in [0, 1]')
        if not 0 <= self.verify_fraction_floor <= 1:
            raise InvalidArgumentError('verify_fraction_floor must be in [0, 1]')
        if not 0 <= self.verify_fraction_ceiling <= 1:
            raise InvalidArgumentError('verify_fraction_ceiling must be in [0, 1]')
        if not 0 < self.adjacency_min_fraction <= 1:
            raise InvalidArgumentError('adjacency_min_fraction must be in (0, 1]')
        if self.verify_fraction_floor > self.verify_fraction_ceiling:
            raise InvalidArgumentError(
                'verify_fraction_floor cannot exceed verify_fraction_ceiling'
            )
        if self.verify_fraction_scale <= 0:
            raise InvalidArgumentError('verify_fraction_scale must be positive')
        if self.adjacency_coarse_divisions <= 0:
            raise InvalidArgumentError('adjacency_coarse_divisions must be positive')
        if self.adjacency_fine_divisions <= 0:
            raise InvalidArgumentError('adjacency_fine_divisions must be positive')
        if self.adjacency_cost_span <= 0:
            raise InvalidArgumentError('adjacency_cost_span must be positive')
        if self.adjacency_uniqueness_margin_scale <= 0:
            raise InvalidArgumentError('adjacency_uniqueness_margin_scale must be positive')
        if self.edge_score_cost_scale <= 0:
            raise InvalidArgumentError('edge_score_cost_scale must be positive')
        if self.profile_strip_color_scale <= 0:
            raise InvalidArgumentError('profile_strip_color_scale must be positive')
        if self.similarity_mae_scale <= 0:
            raise InvalidArgumentError('similarity_mae_scale must be positive')
        if self.overlap_confidence_scale <= 0:
            raise InvalidArgumentError('overlap_confidence_scale must be positive')
        if self.informed_quorum_fraction > 1 or self.informed_quorum_area_fraction > 1:
            raise InvalidArgumentError('informed quorum fractions must be in [0, 1]')


@dataclass(frozen=True, slots=True)
class AlignOptions:
    """Settings for stitch_basic. The defaults keep the standard ordered pipeline."""

    min_overlap: float = 0.18
    min_match_score: float = 0.54
    auto_trim: bool = True
    # Recover the scroll order from the frames themselves, so the input order
    # does not matter. Applies when positions are not supplied.
    unordered: bool = False
    # Place whole frames and crop overlaps without per-pixel blending, so every
    # output pixel comes from a single source frame.
    place_only: bool = False
    # Remove fixed interface bands repeated across frames by cropping width and
    # height, and clean the remaining stationary UI with the learned predictor
    # when PyTorch is available. Requires all frames to share one size.
    crop_ui: bool = False
    tuning: AssembleTuning = field(default_factory=AssembleTuning)

    def __post_init__(self):
        if not 0 < self.min_overlap < 1:
            raise InvalidArgumentError('min_overlap must be in (0, 1)')
        if not 0 < self.min_match_score <= 1:
            raise InvalidArgumentError('min_match_score must be in (0, 1]')
        if not isinstance(self.tuning, AssembleTuning):
            raise InvalidArgumentError('tuning must be an AssembleTuning')


@dataclass(frozen=True, slots=True)
class LayeredOptions:
    """Tuning knobs for stitch_layered."""

    appearance: bool = True
    appearance_threshold: float = 0.60
    texture_strength: float = 80.0
    segmentation: Segmentation = Segmentation.TEMPORAL
    include_transients: bool = False
    calibrate_prior: bool = True
    recurrent_mask: PriorMasks | None = None
    flat_mask: PriorMasks | None = None
    training_indices: tuple[int, ...] | None = None

    def __post_init__(self):
        if not 0 <= self.appearance_threshold <= 1:
            raise InvalidArgumentError('appearance_threshold must be in [0, 1]')
        if self.texture_strength < 0:
            raise InvalidArgumentError('texture_strength must be non-negative')
        if not isinstance(self.segmentation, Segmentation):
            object.__setattr__(self, 'segmentation', Segmentation(self.segmentation))
        if self.training_indices is not None and (
            not self.training_indices or any(index < 0 for index in self.training_indices)
        ):
            raise InvalidArgumentError('training_indices must be non-empty and non-negative')


@dataclass(frozen=True, slots=True)
class PlanOptions:
    """Settings for plan_views."""

    count: int = 3
    goal: Goal = Goal.REPAIR
    step: int = 32
    minimum_separation: int = 48
    candidates: tuple[int, ...] | None = None
    document_height: int | None = None

    def __post_init__(self):
        if self.count < 0:
            raise InvalidArgumentError('count must be non-negative')
        if self.step <= 0:
            raise InvalidArgumentError('step must be positive')
        if self.minimum_separation < 0:
            raise InvalidArgumentError('minimum_separation must be non-negative')
        if self.document_height is not None and self.document_height <= 0:
            raise InvalidArgumentError('document_height must be positive')
        if not isinstance(self.goal, Goal):
            object.__setattr__(self, 'goal', Goal(self.goal))


@dataclass(frozen=True, slots=True)
class ViewSuggestion:
    """One candidate view position proposed by plan_views."""

    scroll_position: int
    estimated_gain: float
    target_pixels: int
    predicted_clean_fraction: float
    goal: Goal


@dataclass(frozen=True, slots=True)
class Evidence:
    """Document-space evidence arrays and screen-space UI maps from stitch_layered."""

    source_ids: array
    support: array
    views: array
    conflict: bytes
    unverified: bytes
    invalid_source: bytes
    estimated_ui: bytes
    ui_probability: bytes
    rejected_prior_rows: bytes


@dataclass(frozen=True, slots=True)
class Diagnostics:
    """Optional diagnostic images populated when diagnostics=True."""

    coverage: Image | None = None
    confidence: Image | None = None
    provenance: Image | None = None
    screen_mask: Image | None = None


@dataclass(frozen=True, slots=True)
class GraphStats:
    """Alignment graph statistics reported by stitch_basic."""

    edges: int
    rejected: int
    residual: float


@dataclass(frozen=True, slots=True)
class BasicResult:
    """Stitched page, positions and reliability returned by stitch_basic.

    confidence is the mean per-pixel trust from 0 to 1. A white unobserved pixel
    scores 0, a pixel seen in one frame scores 0.3, two frames 0.6, and three or
    more frames 1.0. support_fraction is the share of pixels confirmed by at
    least two independent frames. unverified_fraction is the share of pixels left
    white because no frame covered them. These three fields are always present,
    even when diagnostics are off.
    """

    image: Image
    positions: tuple[tuple[int, int] | None, ...]
    viewport: Viewport
    graph: GraphStats
    support_fraction: float
    unverified_fraction: float
    confidence: float
    diagnostics: Diagnostics | None = None

    def save(self, path: str | Path) -> None:
        self.image.save(path)

    def save_debug(self, directory: str | Path) -> None:
        _save_debug(self, directory)


@dataclass(frozen=True, slots=True)
class LayeredResult:
    """Stitched page, scroll offsets, evidence and reliability from stitch_layered.

    confidence, support_fraction and unverified_fraction carry the same meaning
    as in BasicResult and are always present.
    """

    image: Image
    scroll: tuple[int, ...]
    viewport: Viewport
    evidence: Evidence
    geometry_mode: GeometryMode
    support_fraction: float
    unverified_fraction: float
    confidence: float
    diagnostics: Diagnostics | None = None
    _native: object | None = field(default=None, repr=False, compare=False)

    def save(self, path: str | Path) -> None:
        self.image.save(path)

    def save_debug(self, directory: str | Path) -> None:
        _save_debug(self, directory)


def _save_debug(result: BasicResult | LayeredResult, directory: str | Path) -> None:
    root = Path(directory)
    try:
        root.mkdir(parents=True, exist_ok=True)
        if result.diagnostics is not None:
            for name in ('coverage', 'confidence', 'provenance', 'screen_mask'):
                image = getattr(result.diagnostics, name)
                if image is not None:
                    image.save(root / f'{name}.png')
        if isinstance(result, LayeredResult):
            evidence = result.evidence
            width, height = result.image.width, result.image.height
            for name in ('conflict', 'unverified', 'invalid_source'):
                values = getattr(evidence, name)
                if len(values) != width * height:
                    continue
                data = bytearray(width * height * 3)
                for index, value in enumerate(values):
                    data[index * 3 : index * 3 + 3] = bytes((255 if value else 0,)) * 3
                Image(width, height, bytes(data)).save(root / f'{name}.png')
            (root / 'source_ids.i32le').write_bytes(evidence.source_ids.tobytes())
        elif result.positions:
            from array import array as _array

            values = _array('i')
            for position in result.positions:
                values.extend(position if position is not None else (-(2**31), -(2**31)))
            (root / 'positions.i32le').write_bytes(values.tobytes())
    except ScrollWeaveError:
        raise
    except OSError as error:
        raise ImageIOError(f'cannot write debug output to {str(directory)!r}: {error}') from error


def _images(values: Sequence[str | Path | Image]) -> list[Image]:
    frames = []
    for index, value in enumerate(values):
        if isinstance(value, Image):
            frames.append(value)
        elif isinstance(value, (str, Path)):
            frames.append(Image.open(value))
        else:
            raise TypeError(
                f'images[{index}] must be an Image or a PNG/BMP/PPM path, '
                f'got {type(value).__name__}'
            )
    return frames


def _viewport(
    value: Viewport | tuple[int, int] | None, height: int, width: int | None = None
) -> Viewport | None:
    if value is None:
        return None
    viewport = value if isinstance(value, Viewport) else Viewport(*value)
    if viewport.bottom > height:
        raise InvalidArgumentError(
            f'viewport bottom {viewport.bottom} exceeds frame height {height}'
        )
    if width is not None and viewport.right is not None and viewport.right > width:
        raise InvalidArgumentError(f'viewport right {viewport.right} exceeds frame width {width}')
    return viewport


def _positions(
    values: Sequence[int | tuple[int, int]] | None,
) -> tuple[tuple[int, int], ...] | None:
    if values is None:
        return None
    result = []
    for index, value in enumerate(values):
        if isinstance(value, int):
            result.append((0, value))
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            result.append((int(value[0]), int(value[1])))
        else:
            raise InvalidArgumentError(
                f'positions[{index}] must be an integer or an (x, y) pair, got {value!r}'
            )
        if any(not (-(2**31) < coordinate < 2**31) for coordinate in result[-1]):
            raise InvalidArgumentError(f'positions[{index}] is outside the signed 32-bit range')
    return tuple(result)


def _scroll(values: Sequence[int]) -> tuple[int, ...]:
    result = []
    for index, value in enumerate(values):
        if isinstance(value, (tuple, list)):
            raise InvalidArgumentError(
                f'scroll[{index}] must be a vertical integer; got {value!r}. '
                'Use the basic API for horizontal/2D positions.'
            )
        result.append(int(value))
    result = tuple(result)
    if any(value < 0 for value in result):
        raise InvalidArgumentError('scroll positions must be non-negative')
    if any(value > 2**31 - 1 for value in result):
        raise InvalidArgumentError('scroll position is outside the signed 32-bit range')
    return result


def stitch_basic(
    images: Sequence[str | Path | Image],
    *,
    positions: Sequence[int | tuple[int, int]] | None = None,
    viewport: Viewport | tuple[int, int] | None = None,
    options: AlignOptions | None = None,
    diagnostics: bool = False,
    ui_masks: PriorMasks | None = None,
    mask_model: bool = False,
) -> BasicResult:
    """Stitch frames into one page and report how reliable each pixel is.

    By default frames are matched in the supplied order. Set options.unordered to
    recover the order automatically, options.place_only to composite whole frames
    without per-pixel blending, or options.crop_ui to remove fixed interface bands
    by cropping. crop_ui also cleans the remaining stationary UI with the learned
    predictor when PyTorch is available, so the cropped page has no UI residue.
    The result always carries confidence, support_fraction and unverified_fraction.
    Pass diagnostics=True for the per-pixel confidence, coverage, provenance and
    screen mask images.
    """
    from ._binding import stitch_basic as native_stitch

    options = AlignOptions() if options is None else options
    frames = _images(images)
    if not frames:
        raise InvalidArgumentError('stitch_basic: at least one image is required')
    poses = _positions(positions)
    if poses is not None and len(poses) != len(frames):
        raise InvalidArgumentError(
            f'stitch_basic: positions has {len(poses)} entries but {len(frames)} images were supplied'
        )
    if mask_model and ui_masks is not None:
        raise InvalidArgumentError('stitch_basic: pass ui_masks or mask_model, not both')
    if ui_masks is not None:
        if not isinstance(ui_masks, PriorMasks):
            raise InvalidArgumentError('stitch_basic: ui_masks must be a PriorMasks instance')
        if any(
            frame.width != ui_masks.width or frame.height != ui_masks.height for frame in frames
        ):
            raise InvalidArgumentError('stitch_basic: ui_masks dimensions do not match frames')
        if len(ui_masks.frames) != len(frames):
            raise InvalidArgumentError('stitch_basic: ui_masks frame count does not match images')
    if mask_model:
        from .mask_model import predict_ui_masks

        ui_masks = predict_ui_masks(frames)
    if options.crop_ui and ui_masks is None:
        # Geometric cropping removes rigid fixed bands. Semi-transparent rails
        # and floating elements need the learned predictor, so call it
        # automatically to yield a clean page. Without PyTorch, fall back to
        # whole-frame placement to avoid per-pixel voting ghosts.
        try:
            from .mask_model import predict_ui_masks

            ui_masks = predict_ui_masks(frames)
        except (InvalidArgumentError, ImportError):
            options = replace(options, place_only=True)
    band = _viewport(viewport, frames[0].height, frames[0].width)
    return native_stitch(frames, poses, band, options, diagnostics, ui_masks)


def _crop_frame(image: Image, left: int, top: int, right: int, bottom: int) -> Image:
    return Image(
        right - left,
        bottom - top,
        b''.join(
            image.rgb[(y * image.width + left) * 3 : (y * image.width + right) * 3]
            for y in range(top, bottom)
        ),
    )


def _motion_span(counts, total, threshold, max_gap):
    active = [index for index, value in enumerate(counts) if value / total >= threshold]
    if not active:
        return None
    spans = []
    start = previous = active[0]
    for index in active[1:]:
        if index - previous <= max_gap:
            previous = index
        else:
            spans.append((start, previous))
            start = previous = index
    spans.append((start, previous))
    return max(spans, key=lambda span: (span[1] - span[0], sum(counts[span[0] : span[1] + 1])))


def _side_texture(
    frames: Sequence[Image], side: str, left: int, top: int, right: int, bottom: int
) -> float:
    """Fraction of sampled pixels in a margin band that carry local texture."""
    width, height = frames[0].width, frames[0].height
    if side in ('left', 'right'):
        if side == 'left':
            xs = range(max(0, left - 12), max(0, left - 1))
        else:
            xs = range(right, min(width, right + 12))
        ys = range(top + 2, max(top + 3, bottom - 2), 3)
        coords = [(x, y) for x in xs for y in ys]
        horizontal = True
    else:
        if side == 'top':
            ys = range(max(0, top - 12), max(0, top - 1))
        else:
            ys = range(bottom, min(height, bottom + 12))
        xs = range(left + 2, max(left + 3, right - 2), 3)
        coords = [(x, y) for y in ys for x in xs]
        horizontal = False
    total = textured = 0
    for x, y in coords:
        for frame in frames:
            base = (y * width + x) * 3
            if horizontal:
                neighbor = (y * width + min(width - 1, x + 1)) * 3
            else:
                neighbor = (min(height - 1, y + 1) * width + x) * 3
            if max(abs(frame.rgb[base + c] - frame.rgb[neighbor + c]) for c in range(3)) > 10:
                textured += 1
            total += 1
    return textured / max(1, total)


def _detect_inner_scroll_region(frames: Sequence[Image]) -> tuple[int, int, int, int] | None:
    """Find a moving pane surrounded by fixed application chrome."""
    if len(frames) < 2:
        return None
    width, height = frames[0].width, frames[0].height
    if any(frame.width != width or frame.height != height for frame in frames):
        return None
    step = 4
    column_samples = len(range(0, width, step))
    row_samples = len(range(0, height, step))
    row_hits = [0] * height
    column_hits = [0] * width
    for y in range(0, height, step):
        base_row = y * width
        for x in range(0, width, step):
            offset = (base_row + x) * 3
            base = frames[0].rgb[offset : offset + 3]
            changed = False
            for frame in frames[1:]:
                other = frame.rgb[offset : offset + 3]
                if max(abs(base[channel] - other[channel]) for channel in range(3)) > 12:
                    changed = True
                    break
            if changed:
                row_hits[y] += 1
                column_hits[x] += 1
    rows = _motion_span(row_hits, column_samples, 0.02, 48)
    columns = _motion_span(column_hits, row_samples, 0.02, 48)
    if rows is None or columns is None:
        return None
    # The moving pane should sit inside fixed chrome. Motion that reaches a
    # frame edge indicates a normal full-page scroll, so skip pane detection.
    if rows[0] < 16 or rows[1] > height - 16 or columns[0] < 16 or columns[1] > width - 16:
        return None
    margin = 12
    top = max(16, rows[0] - margin)
    bottom = min(height - 16, rows[1] + 1 + margin)
    left = max(16, columns[0] - margin)
    right = min(width - 16, columns[1] + 1 + margin)
    if right - left < 32 or bottom - top < 32:
        return None
    area = (right - left) * (bottom - top)
    if area < width * height * 0.05 or area > width * height * 0.92:
        return None
    # Centered page content can look like an inner pane because its side
    # margins stay temporally stable. Real application chrome has textured
    # toolbars, labels or controls on every side of the pane.
    margins = [
        _side_texture(frames, side, left, top, right, bottom)
        for side in ('left', 'right', 'top', 'bottom')
    ]
    if min(margins) < 0.004:
        return None
    return left, top, right, bottom


def _estimate_scroll(frames: Sequence[Image], viewport: Viewport | None = None) -> tuple[int, ...]:
    """Estimate vertical positions, optionally on a cropped content pane."""
    from ._binding import stitch_basic as native_stitch

    matching_frames = frames
    if viewport is not None:
        right = frames[0].width if viewport.right is None else viewport.right
        matching_frames = [
            _crop_frame(frame, viewport.left, viewport.top, right, viewport.bottom)
            for frame in frames
        ]
    if not matching_frames:
        raise InvalidArgumentError('stitch_layered: no frames were supplied')
    if len(matching_frames) == 1:
        return (0,)

    def attempt(overlap: float):
        try:
            estimated = native_stitch(
                matching_frames, None, None, AlignOptions(min_overlap=overlap), False
            )
        except InvalidArgumentError:
            return None
        return [None if position is None else int(position[1]) for position in estimated.positions]

    def quality(values):
        if values is None:
            return (10**9, 10**9)
        missing = sum(value is None for value in values)
        known = [value for value in values if value is not None]
        negative = sum(1 for a, b in zip(known, known[1:], strict=False) if b <= a)
        return missing, negative

    # The default overlap handles normal captures. Retry with a lower floor
    # only when a frame is missing or a consecutive step is not forward; clean
    # captures stop at the default overlap.
    candidates = []
    for overlap in (0.18, 0.12, 0.08):
        values = attempt(overlap)
        candidates.append(values)
        if quality(values) == (0, 0):
            break
    chosen = min(candidates, key=quality)
    if chosen is None:
        raise InvalidArgumentError(
            'stitch_layered: could not estimate scroll positions; pass scroll=[...] explicitly'
        )
    ys = chosen
    known = [(index, value) for index, value in enumerate(ys) if value is not None]
    if not known:
        raise InvalidArgumentError(
            'stitch_layered: could not estimate any scroll position; pass scroll=[...] explicitly'
        )
    positive = sorted(
        value - known[i - 1][1]
        for i, (_, value) in enumerate(known)
        if i > 0 and value - known[i - 1][1] > 0
    )
    if not positive:
        raise InvalidArgumentError(
            'stitch_layered: no forward scroll motion found; pass scroll=[...] explicitly'
        )
    median = positive[len(positive) // 2]
    # Fill isolated unmatched frames from the nearest reliable positions. The
    # page pixels still come from source frames; only their document placement
    # is interpolated.
    for index, value in enumerate(ys):
        if value is not None:
            continue
        previous = next(((i, v) for i, v in reversed(known) if i < index), None)
        following = next(((i, v) for i, v in known if i > index), None)
        if previous is not None and following is not None:
            span = following[0] - previous[0]
            ys[index] = int(
                round(previous[1] + (following[1] - previous[1]) * (index - previous[0]) / span)
            )
        elif previous is not None:
            ys[index] = previous[1] + median
        else:
            ys[index] = following[1] - median
    # Frames are supplied in capture order, so a negative step indicates a
    # periodic-content alias and a zero step a stalled match. Replace each
    # non-positive step with a positive neighboring step, using the larger of
    # the two when both are positive, or with the upper median of all positive
    # steps when neither neighbor is positive, so one bad pair cannot drag
    # the whole page.
    if len(ys) > 1:
        steps = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
        for index, step in enumerate(steps):
            if step <= 0:
                neighbours = [
                    steps[j] for j in (index - 1, index + 1) if 0 <= j < len(steps) and steps[j] > 0
                ]
                steps[index] = sorted(neighbours)[len(neighbours) // 2] if neighbours else median
        ys = [ys[0]]
        for step in steps:
            ys.append(ys[-1] + step)
    origin = min(ys)
    return tuple(y - origin for y in ys)


def stitch_layered(
    images: Sequence[str | Path | Image],
    *,
    scroll: Sequence[int] | None = None,
    viewport: Viewport | tuple[int, int] | None = None,
    options: LayeredOptions | None = None,
    diagnostics: bool = False,
) -> LayeredResult:
    """Reconstruct a vertically scrolling page using layered evidence.

    When viewport is omitted, the code looks for a moving pane surrounded by
    fixed application chrome and uses it as the content region. If there is no
    such pane, the native layer infers the content region. scroll is optional;
    explicit positions help with periodic or heavily occluded pages.
    """
    from ._binding import reconstruct_layered as native_reconstruct

    options = LayeredOptions() if options is None else options
    frames = _images(images)
    if not frames:
        raise InvalidArgumentError('stitch_layered: at least one image is required')
    if len({(frame.width, frame.height) for frame in frames}) != 1:
        sizes = ', '.join(f'{frame.width}x{frame.height}' for frame in frames)
        raise InvalidArgumentError(f'stitch_layered: all frames must share dimensions; got {sizes}')
    if viewport is None:
        region = _detect_inner_scroll_region(frames)
        if region is not None:
            left, top, right, bottom = region
            viewport = Viewport(top=top, bottom=bottom, left=left, right=right)
        else:
            from ._binding import detect_layered_content

            content = detect_layered_content(frames)
            if content is not None:
                left, top, right, bottom = content
                viewport = Viewport(top=top, bottom=bottom, left=left, right=right)
    band = _viewport(viewport, frames[0].height, frames[0].width)
    positions = _scroll(scroll) if scroll is not None else _estimate_scroll(frames, band)
    # With very little vertical motion, the activity-envelope fallback can
    # mistake ordinary page padding for fixed chrome and crop visible content.
    # When viewport is still unset, keep the full frame.
    if viewport is None and len(positions) > 1:
        span = max(positions) - min(positions)
        if span <= max(48, int(frames[0].height * 0.5)):
            viewport = Viewport(0, frames[0].height)
            band = viewport
    if len(positions) != len(frames):
        raise InvalidArgumentError(
            f'stitch_layered: scroll has {len(positions)} entries but {len(frames)} images were supplied'
        )
    for mask in (options.recurrent_mask, options.flat_mask):
        if mask is not None:
            if (mask.width, mask.height) != (frames[0].width, frames[0].height):
                raise InvalidArgumentError(
                    'stitch_layered: prior mask dimensions '
                    f'{mask.width}x{mask.height} do not match frame '
                    f'{frames[0].width}x{frames[0].height}'
                )
            if len(mask.frames) != len(frames):
                raise InvalidArgumentError(
                    f'stitch_layered: prior mask has {len(mask.frames)} frames but {len(frames)} images were supplied'
                )
    return native_reconstruct(frames, positions, band, options, diagnostics)


def plan_views(
    result: LayeredResult, options: PlanOptions | None = None
) -> tuple[ViewSuggestion, ...]:
    """Plan verification or repair views for an existing layered result."""
    options = PlanOptions() if options is None else options
    if not isinstance(result, LayeredResult):
        raise TypeError(f'plan_views expects a LayeredResult, got {type(result).__name__}')
    if result._native is None:
        raise InvalidArgumentError(
            'plan_views: result does not carry a native planning handle; '
            'reconstruct it with stitch_layered first'
        )
    from ._binding import plan_layered

    return plan_layered(result, options)


def compose(
    images: Sequence[str | Path | Image],
    *,
    layout: str = 'vertical',
    columns: int = 2,
    gap: int = 0,
    background: tuple[int, int, int] = (255, 255, 255),
) -> Image:
    """Layout images without alignment."""
    from ._binding import compose as native_compose

    layouts = {'vertical': 0, 'horizontal': 1, 'grid': 2, 'overlay': 3}
    if layout not in layouts:
        raise InvalidArgumentError(
            f'compose: unknown layout {layout!r}; expected vertical, horizontal, grid or overlay'
        )
    if not isinstance(columns, int) or columns <= 0:
        raise InvalidArgumentError('compose: columns must be a positive integer')
    if not isinstance(gap, int) or not 0 <= gap <= 100000:
        raise InvalidArgumentError('compose: gap must be an integer between 0 and 100000')
    if len(background) != 3 or any(not isinstance(v, int) or not 0 <= v <= 255 for v in background):
        raise InvalidArgumentError('compose: background must be an RGB tuple of 0..255 integers')
    frames = _images(images)
    if not frames:
        raise InvalidArgumentError('compose: at least one image is required')
    return native_compose(frames, layouts[layout], columns, gap, tuple(background))


def read_image(path: str | Path) -> Image:
    return Image.open(path)


def write_image(path: str | Path, image: Image) -> None:
    image.save(path)
