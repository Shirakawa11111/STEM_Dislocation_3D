"""GCV-selected periodic B-spline refinement of synchronized 3-D loop points."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .continuous_curve_graph import (
    GraphSpec,
    evaluate_edge,
    projection_matrix,
    spline_basis,
)


@dataclass(frozen=True)
class PeriodicGCVConfig:
    control_candidates: tuple[int, ...] = (8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 72)
    smoothness_candidates: tuple[float, ...] = (
        1.0e-5,
        1.0e-4,
        1.0e-3,
        1.0e-2,
        1.0e-1,
        1.0,
    )
    relative_gcv_tolerance: float = 1.5

    def __post_init__(self) -> None:
        controls = tuple(sorted(set(int(item) for item in self.control_candidates)))
        smoothness = tuple(
            sorted(set(float(item) for item in self.smoothness_candidates))
        )
        if not controls or controls[0] < 4:
            raise ValueError("periodic GCV control candidates must be >=4")
        if not smoothness or smoothness[0] <= 0.0:
            raise ValueError("periodic GCV smoothness candidates must be positive")
        if self.relative_gcv_tolerance < 1.0:
            raise ValueError("relative GCV tolerance must be at least one")
        object.__setattr__(self, "control_candidates", controls)
        object.__setattr__(self, "smoothness_candidates", smoothness)


@dataclass(frozen=True)
class PeriodicGCVCandidate:
    n_controls: int
    smoothness: float
    gcv: float
    residual_sum_squares: float
    effective_degrees_of_freedom: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class PeriodicGCVResult:
    status: str
    control_points: np.ndarray
    fitted_points: np.ndarray
    selected: PeriodicGCVCandidate
    global_minimum_gcv: float
    eligibility_threshold: float
    candidates: tuple[PeriodicGCVCandidate, ...]
    config: PeriodicGCVConfig

    def to_dict(self, *, include_controls: bool = True) -> dict[str, Any]:
        return {
            "method": "periodic-b-spline-gcv-v1",
            "status": self.status,
            "selected": self.selected.to_dict(),
            "global_minimum_gcv": self.global_minimum_gcv,
            "eligibility_threshold": self.eligibility_threshold,
            "candidates": [item.to_dict() for item in self.candidates],
            "control_points": (
                self.control_points.tolist() if include_controls else None
            ),
        }


def _cyclic_second_difference(n_controls: int) -> np.ndarray:
    matrix = np.zeros((n_controls, n_controls), dtype=np.float64)
    for index in range(n_controls):
        matrix[index, index] = 1.0
        matrix[index, (index - 1) % n_controls] = -2.0
        matrix[index, (index - 2) % n_controls] = 1.0
    return matrix


def fit_periodic_spline_gcv(
    points3d: Sequence[Sequence[float]],
    *,
    parameter: Sequence[float] | None = None,
    config: PeriodicGCVConfig = PeriodicGCVConfig(),
) -> PeriodicGCVResult:
    points = np.asarray(points3d, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 8:
        raise ValueError("periodic GCV points must have shape (N>=8,3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("periodic GCV points must be finite")
    # A repeated closing point is a rendering convention, not an independent
    # fitting sample.
    if np.linalg.norm(points[0] - points[-1]) <= 1.0e-10:
        points = points[:-1]
        if parameter is not None:
            parameter = np.asarray(parameter, dtype=np.float64)[:-1]
    if parameter is None:
        parameter_array = np.linspace(0.0, 1.0, len(points), endpoint=False)
    else:
        parameter_array = np.asarray(parameter, dtype=np.float64)
        if parameter_array.shape != (len(points),):
            raise ValueError("periodic GCV parameter must match the point count")
        if (
            not np.all(np.isfinite(parameter_array))
            or np.any(parameter_array < 0.0)
            or np.any(parameter_array >= 1.0)
            or np.any(np.diff(parameter_array) <= 0.0)
        ):
            raise ValueError(
                "periodic GCV parameter must be finite, increasing, and in [0,1)"
            )
    records = []
    controls_by_key = {}
    for n_controls in config.control_candidates:
        if n_controls >= len(points):
            continue
        basis = spline_basis(parameter_array, n_controls, periodic=True)
        difference = _cyclic_second_difference(n_controls)
        penalty = difference.T @ difference
        for smoothness in config.smoothness_candidates:
            inverse = np.linalg.pinv(basis.T @ basis + smoothness * penalty)
            controls = inverse @ basis.T @ points
            fitted = basis @ controls
            residual = float(np.sum((points - fitted) ** 2))
            degrees = float(np.trace(basis @ inverse @ basis.T))
            denominator = max((1.0 - degrees / len(points)) ** 2, 1.0e-12)
            gcv = float((residual / len(points)) / denominator)
            if not all(math.isfinite(value) for value in (residual, degrees, gcv)):
                continue
            record = PeriodicGCVCandidate(
                n_controls, smoothness, gcv, residual, degrees
            )
            records.append(record)
            controls_by_key[(n_controls, smoothness)] = controls
    if not records:
        raise ValueError("periodic GCV has no valid candidate")
    global_minimum = min(item.gcv for item in records)
    threshold = config.relative_gcv_tolerance * global_minimum
    eligible = [item for item in records if item.gcv <= threshold]
    selected = min(
        eligible,
        key=lambda item: (item.n_controls, item.gcv, item.smoothness),
    )
    controls = controls_by_key[(selected.n_controls, selected.smoothness)]
    fitted = evaluate_edge(controls, parameter_array, periodic=True)
    return PeriodicGCVResult(
        status="ok",
        control_points=controls,
        fitted_points=fitted,
        selected=selected,
        global_minimum_gcv=global_minimum,
        eligibility_threshold=threshold,
        candidates=tuple(
            sorted(records, key=lambda item: (item.n_controls, item.smoothness))
        ),
        config=config,
    )


def triangulate_periodic_assignment_points(
    graph: GraphSpec,
    selected_paths: Mapping[tuple[Hashable, Hashable], Any],
    edge_id: Hashable,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate selected periodic evidence at its frozen model parameters.

    Returns increasing ``model_s``, 3-D points and per-parameter view support.
    Missing model locations remain absent rather than being compressed into a
    uniformly reparameterized visible arc.
    """

    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    by_model: dict[int, list[tuple[Hashable, Any]]] = {}
    for (candidate_edge_id, view_id), path in selected_paths.items():
        if candidate_edge_id != edge_id:
            continue
        for step in path.evidence_steps:
            if step.xy is None:
                continue
            by_model.setdefault(int(step.model_index), []).append((view_id, step))
    parameters = []
    points = []
    support = []
    for model_index in sorted(by_model):
        observations = by_model[model_index]
        if len(observations) < 2:
            continue
        rows = []
        targets = []
        model_s = []
        for view_id, step in observations:
            view = graph.views[view_id]
            matrix = projection_matrix(view, reference_tilt)
            sigma = max(float(step.sigma_normal_px), 1.0e-6)
            weight = 1.0 / sigma
            rows.extend(weight * matrix)
            targets.extend(weight * (np.asarray(step.xy) - view.offset))
            model_s.append(float(step.model_s))
        design = np.asarray(rows, dtype=np.float64)
        target = np.asarray(targets, dtype=np.float64)
        singular = np.linalg.svd(design, compute_uv=False)
        if singular[-1] <= 1.0e-10:
            continue
        parameters.append(float(np.mean(model_s)))
        points.append(np.linalg.lstsq(design, target, rcond=None)[0])
        support.append(len(observations))
    parameter_array = np.asarray(parameters, dtype=np.float64)
    point_array = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    support_array = np.asarray(support, dtype=int)
    if len(parameter_array) < 8:
        raise ValueError(
            "periodic selected assignment has fewer than eight triangulated "
            "model locations"
        )
    order = np.argsort(parameter_array, kind="stable")
    parameter_array = parameter_array[order]
    point_array = point_array[order]
    support_array = support_array[order]
    if np.any(np.diff(parameter_array) <= 1.0e-12):
        raise ValueError("periodic selected assignment has duplicate model_s")
    return parameter_array, point_array, support_array


def project_points_to_plane(
    points3d: Sequence[Sequence[float]],
    normal: Sequence[float],
    *,
    offset: float | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Project 3-D points to a known-orientation, fitted-position plane."""

    points = np.asarray(points3d, dtype=np.float64)
    normal_array = np.asarray(normal, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("plane projection points must have shape (N>=3,3)")
    if normal_array.shape != (3,) or not np.all(np.isfinite(normal_array)):
        raise ValueError("plane normal must be a finite 3-vector")
    norm = float(np.linalg.norm(normal_array))
    if norm <= 1.0e-12:
        raise ValueError("plane normal must be non-zero")
    normal_hat = normal_array / norm
    signed = points @ normal_hat
    plane_offset = float(np.median(signed)) if offset is None else float(offset)
    if not math.isfinite(plane_offset):
        raise ValueError("plane offset must be finite")
    residual = signed - plane_offset
    projected = points - residual[:, None] * normal_hat[None, :]
    return projected, plane_offset, residual


__all__ = [
    "PeriodicGCVCandidate",
    "PeriodicGCVConfig",
    "PeriodicGCVResult",
    "fit_periodic_spline_gcv",
    "triangulate_periodic_assignment_points",
    "project_points_to_plane",
]
