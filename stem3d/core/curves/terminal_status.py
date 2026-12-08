"""One conservative terminal status for every reconstruction object."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_GEOMETRY_SUCCESS = frozenset(("ok", "SUCCESS"))
_TOPOLOGY_ACCEPTED = frozenset(
    (
        "CONFIRMED_SHARED",
        "SPLIT_SUPPORTED",
        "NO_CANDIDATE",
        "NOT_APPLICABLE",
    )
)


def _resample_by_normalized_arclength(
    points: np.ndarray, n_samples: int = 420
) -> np.ndarray:
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    if cumulative[-1] <= 1.0e-12:
        return np.repeat(points[:1], n_samples, axis=0)
    parameter = cumulative / cumulative[-1]
    target = np.linspace(0.0, 1.0, n_samples)
    return np.column_stack(
        [
            np.interp(target, parameter, points[:, axis])
            for axis in range(points.shape[1])
        ]
    )


def _corresponding_trace_displacement(
    initial: np.ndarray, repeat: np.ndarray
) -> tuple[float, float]:
    left = _resample_by_normalized_arclength(initial)
    right = _resample_by_normalized_arclength(repeat)
    forward = np.linalg.norm(left - right, axis=1)
    reverse = np.linalg.norm(left - right[::-1], axis=1)
    displacement = (
        forward if float(np.mean(forward**2)) <= float(np.mean(reverse**2)) else reverse
    )
    return (
        float(np.sqrt(np.mean(displacement**2))),
        float(np.percentile(displacement, 95.0)),
    )


@dataclass(frozen=True)
class AcquisitionStabilityResult:
    status: str
    rmse_px: float
    hd95_px: float
    threshold_px: float
    sigma_px: float
    threshold_sigma: float
    n_initial_points: int
    n_repeat_points: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "rmse_px": self.rmse_px,
            "hd95_px": self.hd95_px,
            "threshold_px": self.threshold_px,
            "sigma_px": self.sigma_px,
            "threshold_sigma": self.threshold_sigma,
            "n_initial_points": self.n_initial_points,
            "n_repeat_points": self.n_repeat_points,
        }


def assess_acquisition_stability(
    initial_reference_trace: Sequence[Sequence[float]] | None,
    repeat_reference_trace: Sequence[Sequence[float]] | None,
    *,
    sigma_px: float,
    threshold_sigma: float = 3.0,
    absolute_floor_px: float = 0.5,
) -> AcquisitionStabilityResult:
    """Compare registered first/last reference traces before reconstruction.

    The threshold is ``max(absolute_floor_px, threshold_sigma*sigma_px)``.
    A missing repeated reference is reported as unverified and cannot be
    converted to ``STABLE`` by the reconstruction fit.
    """

    sigma = float(sigma_px)
    multiplier = float(threshold_sigma)
    floor = float(absolute_floor_px)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma_px must be positive and finite")
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("threshold_sigma must be positive and finite")
    if not math.isfinite(floor) or floor < 0.0:
        raise ValueError("absolute_floor_px must be nonnegative and finite")
    threshold = max(floor, multiplier * sigma)
    if initial_reference_trace is None or repeat_reference_trace is None:
        return AcquisitionStabilityResult(
            "ACQUISITION_STABILITY_UNVERIFIED",
            math.nan,
            math.nan,
            threshold,
            sigma,
            multiplier,
            0 if initial_reference_trace is None else len(initial_reference_trace),
            0 if repeat_reference_trace is None else len(repeat_reference_trace),
        )
    initial = np.asarray(initial_reference_trace, dtype=float)
    repeat = np.asarray(repeat_reference_trace, dtype=float)
    if (
        initial.ndim != 2
        or repeat.ndim != 2
        or initial.shape[1:] != (2,)
        or repeat.shape[1:] != (2,)
        or len(initial) < 2
        or len(repeat) < 2
        or not np.all(np.isfinite(initial))
        or not np.all(np.isfinite(repeat))
    ):
        raise ValueError("reference traces must be finite arrays of shape (N>=2,2)")
    rmse, hd95 = _corresponding_trace_displacement(initial, repeat)
    status = "STABLE" if rmse <= threshold else "STRUCTURE_CHANGED_DURING_ACQUISITION"
    return AcquisitionStabilityResult(
        status,
        rmse,
        hd95,
        threshold,
        sigma,
        multiplier,
        len(initial),
        len(repeat),
    )


@dataclass(frozen=True)
class TerminalStatusInput:
    acquisition_status: str = "STABLE"
    physical_status: str = "PHYSICALLY_ADMISSIBLE"
    input_status: str = "VALID"
    geometry_status: str = "ok"
    capacity_status: str = "SUCCESS"
    path_pool_status: str = "SUCCESS"
    topology_statuses: tuple[str, ...] = field(default_factory=tuple)
    alternating_status: str = "SUCCESS"
    forward_evidence_status: str = "NOT_APPLICABLE"
    required_topology_review_complete: bool = True


@dataclass(frozen=True)
class TerminalStatusDecision:
    status: str
    headline_eligible: bool
    reason_code: str
    component_statuses: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "headline_eligible": self.headline_eligible,
            "reason_code": self.reason_code,
            "component_statuses": dict(self.component_statuses),
        }


def resolve_terminal_status(value: TerminalStatusInput) -> TerminalStatusDecision:
    """Resolve exactly one status using a fixed failure-conservative precedence."""

    topology = tuple(value.topology_statuses)
    components = {
        "acquisition_status": value.acquisition_status,
        "physical_status": value.physical_status,
        "input_status": value.input_status,
        "geometry_status": value.geometry_status,
        "capacity_status": value.capacity_status,
        "path_pool_status": value.path_pool_status,
        "topology_statuses": list(topology),
        "alternating_status": value.alternating_status,
        "forward_evidence_status": value.forward_evidence_status,
        "required_topology_review_complete": value.required_topology_review_complete,
    }

    def decision(status: str, reason: str) -> TerminalStatusDecision:
        return TerminalStatusDecision(status, status == "SUCCESS", reason, components)

    if value.acquisition_status == "STRUCTURE_CHANGED_DURING_ACQUISITION":
        return decision(value.acquisition_status, "ACQUISITION_CHANGE_PRECEDENCE")
    if value.acquisition_status not in {"STABLE", "NOT_APPLICABLE"}:
        return decision(
            "ACQUISITION_STABILITY_UNVERIFIED",
            "MISSING_OR_INVALID_REPEAT_REFERENCE",
        )
    if value.physical_status != "PHYSICALLY_ADMISSIBLE":
        return decision("PHYSICALLY_INADMISSIBLE", "PHYSICAL_CONTRACT_FAILED")
    if value.input_status != "VALID":
        return decision("INVALID_INPUT", "INPUT_OR_PROVENANCE_CONTRACT_FAILED")
    if value.geometry_status in {
        "near_degenerate",
        "INSUFFICIENT_UNIQUE_VIEWS",
        "INSUFFICIENT_GEOMETRY",
    }:
        return decision(
            "INSUFFICIENT_GEOMETRIC_DIVERSITY",
            "GEOMETRY_RANK_OR_VIEW_SUPPORT_FAILED",
        )
    if value.geometry_status not in _GEOMETRY_SUCCESS:
        return decision("SOLVER_FAILURE", "CONTINUOUS_GEOMETRY_FAILED")
    if value.capacity_status == "OVERLAP_CAPACITY_INFEASIBLE":
        return decision("SOLVER_FAILURE", "GLOBAL_CAPACITY_INFEASIBLE")
    if any(item == "LOVO_LEAKAGE_RISK" for item in topology):
        return decision(
            "INVALID_CONFIRMATORY_ANALYSIS", "HELD_OUT_VIEW_LEAKAGE_DETECTED"
        )
    if any(item == "TOPOLOGY_UNIDENTIFIABLE" for item in topology):
        return decision(
            "INSUFFICIENT_GEOMETRIC_DIVERSITY",
            "TOPOLOGY_TRAINING_GEOMETRY_UNIDENTIFIABLE",
        )
    if not value.required_topology_review_complete or any(
        item in {"AMBIGUOUS_REVIEW", "AMBIGUOUS_TOPOLOGY"} for item in topology
    ):
        return decision("AMBIGUOUS_TOPOLOGY", "REQUIRED_TOPOLOGY_UNRESOLVED")
    if any(item == "INSUFFICIENT_TOPOLOGY_FIT" for item in topology):
        return decision("AMBIGUOUS_TOPOLOGY", "TOPOLOGY_EVIDENCE_FIT_INSUFFICIENT")
    unknown_topology = set(topology) - _TOPOLOGY_ACCEPTED
    if unknown_topology:
        return decision("SOLVER_FAILURE", "UNKNOWN_TOPOLOGY_COMPONENT_STATUS")
    if value.capacity_status == "AMBIGUOUS_ASSOCIATION":
        return decision("AMBIGUOUS_ASSOCIATION", "BEST_SECOND_MARGIN_TOO_SMALL")
    if value.capacity_status != "SUCCESS":
        return decision("SOLVER_FAILURE", "GLOBAL_CAPACITY_SOLVER_FAILED")
    if value.path_pool_status in {"PATH_POOL_NOT_CLOSED", "SUCCESS_BOUNDED_PATH_POOL"}:
        return decision("PATH_POOL_NOT_CLOSED", "CANDIDATE_POOL_NOT_CLOSED")
    if value.path_pool_status == "AMBIGUOUS_ASSOCIATION":
        return decision("AMBIGUOUS_ASSOCIATION", "PATH_POOL_MARGIN_TOO_SMALL")
    if value.path_pool_status != "SUCCESS":
        return decision("SOLVER_FAILURE", "UNKNOWN_PATH_POOL_STATUS")
    if value.alternating_status != "SUCCESS":
        return decision("NOT_CONVERGED", "DISCRETE_CONTINUOUS_FIXED_POINT_NOT_REACHED")
    if value.forward_evidence_status == "NO_MATCH":
        return decision("NO_MATCH", "FORWARD_LIBRARY_ABSOLUTE_EVIDENCE_FAILED")
    if value.forward_evidence_status == "AMBIGUOUS":
        return decision(
            "AMBIGUOUS_FORWARD_EVIDENCE",
            "FORWARD_LIBRARY_BEST_SECOND_MARGIN_TOO_SMALL",
        )
    if value.forward_evidence_status == "INSUFFICIENT_EVIDENCE":
        return decision(
            "INSUFFICIENT_FORWARD_EVIDENCE",
            "FORWARD_LIBRARY_VIEW_SUPPORT_INSUFFICIENT",
        )
    if value.forward_evidence_status not in {"MATCH", "NOT_APPLICABLE"}:
        return decision("SOLVER_FAILURE", "UNKNOWN_FORWARD_EVIDENCE_STATUS")
    return decision("SUCCESS", "ALL_REQUIRED_MC_V1_GATES_PASSED")


__all__ = [
    "AcquisitionStabilityResult",
    "TerminalStatusDecision",
    "TerminalStatusInput",
    "assess_acquisition_stability",
    "resolve_terminal_status",
]
