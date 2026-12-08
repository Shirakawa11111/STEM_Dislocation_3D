"""Open-set evidence gate for view-conditioned forward-image candidates."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

_TERMINAL_STATES = frozenset(
    (
        "MATCH",
        "AMBIGUOUS",
        "NO_MATCH",
        "INSUFFICIENT_EVIDENCE",
    )
)


@dataclass(frozen=True)
class ForwardEvidenceGateConfig:
    """Frozen thresholds for candidate-independent open-set decisions."""

    highpass_sigma_px: float = 8.0
    maximum_translation_px: int = 2
    minimum_views: int = 2
    per_view_correlation_min: float = 0.55
    supported_view_fraction_min: float = 2.0 / 3.0
    median_correlation_min: float = 0.65
    best_second_loss_margin_min: float = 0.10
    minimum_signature_norm: float = 1.0e-10

    def __post_init__(self):
        if not math.isfinite(self.highpass_sigma_px) or self.highpass_sigma_px <= 0.0:
            raise ValueError("highpass_sigma_px must be positive and finite")
        if self.maximum_translation_px < 0:
            raise ValueError("maximum_translation_px must be nonnegative")
        if self.minimum_views < 2:
            raise ValueError("minimum_views must be at least two")
        for name in ("per_view_correlation_min", "median_correlation_min"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not -1.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [-1,1]")
        if not 0.0 < self.supported_view_fraction_min <= 1.0:
            raise ValueError("supported_view_fraction_min must lie in (0,1]")
        if (
            not math.isfinite(self.best_second_loss_margin_min)
            or self.best_second_loss_margin_min < 0.0
        ):
            raise ValueError("best_second_loss_margin_min must be nonnegative")
        if (
            not math.isfinite(self.minimum_signature_norm)
            or self.minimum_signature_norm <= 0.0
        ):
            raise ValueError("minimum_signature_norm must be positive and finite")


@dataclass(frozen=True)
class ViewEvidenceScore:
    view_id: str
    correlation: float
    loss: float
    shift_xy_px: tuple[int, int]
    supported: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "correlation": self.correlation,
            "loss": self.loss,
            "shift_xy_px": list(self.shift_xy_px),
            "supported": self.supported,
        }


@dataclass(frozen=True)
class CandidateEvidenceScore:
    candidate_id: str
    eligible: bool
    reason_code: str
    aggregate_loss: float
    median_correlation: float
    supported_view_fraction: float
    absolute_evidence_pass: bool
    per_view: tuple[ViewEvidenceScore, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "eligible": self.eligible,
            "reason_code": self.reason_code,
            "aggregate_loss": (
                self.aggregate_loss if math.isfinite(self.aggregate_loss) else None
            ),
            "median_correlation": (
                self.median_correlation
                if math.isfinite(self.median_correlation)
                else None
            ),
            "supported_view_fraction": self.supported_view_fraction,
            "absolute_evidence_pass": self.absolute_evidence_pass,
            "per_view": [item.to_dict() for item in self.per_view],
        }


@dataclass(frozen=True)
class ForwardLibraryEvidenceDecision:
    status: str
    reason_code: str
    selected_candidate_id: str | None
    best_candidate_id: str | None
    second_candidate_id: str | None
    best_second_loss_margin: float | None
    n_observed_views: int
    scores: tuple[CandidateEvidenceScore, ...]

    def __post_init__(self):
        if self.status not in _TERMINAL_STATES:
            raise ValueError(f"unsupported forward evidence status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason_code": self.reason_code,
            "selected_candidate_id": self.selected_candidate_id,
            "best_candidate_id": self.best_candidate_id,
            "second_candidate_id": self.second_candidate_id,
            "best_second_loss_margin": self.best_second_loss_margin,
            "n_observed_views": self.n_observed_views,
            "scores": [item.to_dict() for item in self.scores],
        }


def _validate_signature(value: Any, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or min(array.shape) < 5 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 2-D array with both dimensions >=5")
    return array


def _highpass(value: np.ndarray, sigma: float) -> np.ndarray:
    output = value - gaussian_filter(value, sigma)
    return output - float(np.mean(output))


def _overlap_slices(shape, dx: int, dy: int):
    height, width = shape
    observation_x = slice(max(0, dx), min(width, width + dx))
    candidate_x = slice(max(0, -dx), min(width, width - dx))
    observation_y = slice(max(0, dy), min(height, height + dy))
    candidate_y = slice(max(0, -dy), min(height, height - dy))
    return observation_y, observation_x, candidate_y, candidate_x


def _best_shift_correlation(
    observation: np.ndarray,
    candidate: np.ndarray,
    *,
    maximum_translation_px: int,
    minimum_norm: float,
) -> tuple[float, tuple[int, int]]:
    if observation.shape != candidate.shape:
        raise ValueError("observation and candidate signatures must have equal shape")
    best = -math.inf
    best_shift = (0, 0)
    for dy in range(-maximum_translation_px, maximum_translation_px + 1):
        for dx in range(-maximum_translation_px, maximum_translation_px + 1):
            oy, ox, cy, cx = _overlap_slices(observation.shape, dx, dy)
            left = observation[oy, ox].ravel()
            right = candidate[cy, cx].ravel()
            left = left - float(np.mean(left))
            right = right - float(np.mean(right))
            denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
            if denominator <= minimum_norm:
                continue
            correlation = float(np.dot(left, right) / denominator)
            if correlation > best + 1.0e-15:
                best = correlation
                best_shift = (dx, dy)
    if not math.isfinite(best):
        raise ValueError("signature has insufficient high-pass energy")
    return float(np.clip(best, -1.0, 1.0)), best_shift


def score_forward_candidate(
    observations: Mapping[str, Any],
    candidate_id: str,
    signatures: Mapping[str, Any],
    *,
    config: ForwardEvidenceGateConfig = ForwardEvidenceGateConfig(),
) -> CandidateEvidenceScore:
    """Score one candidate using all and only the supplied observed views."""

    view_ids = tuple(sorted(str(item) for item in observations))
    missing = tuple(view_id for view_id in view_ids if view_id not in signatures)
    if missing:
        return CandidateEvidenceScore(
            str(candidate_id),
            False,
            "CANDIDATE_MISSING_REQUIRED_VIEWS",
            math.inf,
            math.nan,
            0.0,
            False,
            (),
        )
    per_view = []
    for view_id in view_ids:
        observation = _highpass(
            _validate_signature(observations[view_id], name=f"observation[{view_id}]"),
            config.highpass_sigma_px,
        )
        candidate = _highpass(
            _validate_signature(signatures[view_id], name=f"candidate[{view_id}]"),
            config.highpass_sigma_px,
        )
        correlation, shift = _best_shift_correlation(
            observation,
            candidate,
            maximum_translation_px=config.maximum_translation_px,
            minimum_norm=config.minimum_signature_norm,
        )
        per_view.append(
            ViewEvidenceScore(
                view_id,
                correlation,
                1.0 - correlation,
                shift,
                correlation >= config.per_view_correlation_min,
            )
        )
    correlations = np.asarray([item.correlation for item in per_view], dtype=float)
    supported_fraction = float(np.mean([item.supported for item in per_view]))
    median = float(np.median(correlations))
    absolute_pass = (
        len(per_view) >= config.minimum_views
        and supported_fraction >= config.supported_view_fraction_min
        and median >= config.median_correlation_min
    )
    return CandidateEvidenceScore(
        str(candidate_id),
        True,
        "ABSOLUTE_EVIDENCE_PASS" if absolute_pass else "ABSOLUTE_EVIDENCE_FAIL",
        float(np.mean([item.loss for item in per_view])),
        median,
        supported_fraction,
        absolute_pass,
        tuple(per_view),
    )


def evaluate_forward_library(
    observations: Mapping[str, Any],
    candidates: Mapping[str, Mapping[str, Any]],
    *,
    config: ForwardEvidenceGateConfig = ForwardEvidenceGateConfig(),
) -> ForwardLibraryEvidenceDecision:
    """Return an absolute-evidence and margin-gated open-set decision."""

    if not candidates:
        raise ValueError("at least one candidate is required")
    n_views = len(observations)
    if n_views < config.minimum_views:
        return ForwardLibraryEvidenceDecision(
            "INSUFFICIENT_EVIDENCE",
            "TOO_FEW_OBSERVED_VIEWS",
            None,
            None,
            None,
            None,
            n_views,
            (),
        )
    scores = tuple(
        score_forward_candidate(
            observations,
            candidate_id,
            signatures,
            config=config,
        )
        for candidate_id, signatures in sorted(candidates.items())
    )
    eligible = sorted(
        (item for item in scores if item.eligible),
        key=lambda item: (item.aggregate_loss, item.candidate_id),
    )
    if not eligible:
        return ForwardLibraryEvidenceDecision(
            "NO_MATCH",
            "NO_CANDIDATE_COVERS_OBSERVED_VIEWS",
            None,
            None,
            None,
            None,
            n_views,
            scores,
        )
    best = eligible[0]
    second = eligible[1] if len(eligible) > 1 else None
    margin = (
        None if second is None else float(second.aggregate_loss - best.aggregate_loss)
    )
    if not best.absolute_evidence_pass:
        return ForwardLibraryEvidenceDecision(
            "NO_MATCH",
            "BEST_CANDIDATE_FAILS_ABSOLUTE_EVIDENCE",
            None,
            best.candidate_id,
            None if second is None else second.candidate_id,
            margin,
            n_views,
            scores,
        )
    absolute = [item for item in eligible if item.absolute_evidence_pass]
    second_absolute = absolute[1] if len(absolute) > 1 else None
    absolute_margin = (
        None
        if second_absolute is None
        else float(second_absolute.aggregate_loss - best.aggregate_loss)
    )
    if (
        second_absolute is not None
        and absolute_margin < config.best_second_loss_margin_min
    ):
        return ForwardLibraryEvidenceDecision(
            "AMBIGUOUS",
            "BEST_SECOND_ABSOLUTE_CANDIDATE_MARGIN_TOO_SMALL",
            None,
            best.candidate_id,
            second_absolute.candidate_id,
            absolute_margin,
            n_views,
            scores,
        )
    return ForwardLibraryEvidenceDecision(
        "MATCH",
        "UNIQUE_ABSOLUTE_EVIDENCE_CANDIDATE",
        best.candidate_id,
        best.candidate_id,
        None if second is None else second.candidate_id,
        margin,
        n_views,
        scores,
    )


__all__ = [
    "CandidateEvidenceScore",
    "ForwardEvidenceGateConfig",
    "ForwardLibraryEvidenceDecision",
    "ViewEvidenceScore",
    "evaluate_forward_library",
    "score_forward_candidate",
]
