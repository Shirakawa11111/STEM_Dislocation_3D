"""GCV-selected open 3-D B-spline refinement with fixed endpoints."""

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
class OpenSplineGCVConfig:
    control_candidates: tuple[int, ...] = (
        4,
        6,
        8,
        10,
        12,
        16,
        20,
        24,
        32,
        40,
        48,
        56,
        64,
    )
    smoothness_candidates: tuple[float, ...] = (
        1.0e-5,
        1.0e-4,
        1.0e-3,
        1.0e-2,
        1.0e-1,
        1.0,
        10.0,
    )
    relative_gcv_tolerance: float = 5.0

    def __post_init__(self) -> None:
        controls = tuple(sorted(set(int(item) for item in self.control_candidates)))
        smoothness = tuple(
            sorted(set(float(item) for item in self.smoothness_candidates))
        )
        if not controls or controls[0] < 4:
            raise ValueError("open-spline GCV control candidates must be >=4")
        if not smoothness or any(item <= 0.0 for item in smoothness):
            raise ValueError("open-spline GCV smoothness candidates must be positive")
        if self.relative_gcv_tolerance < 1.0:
            raise ValueError("relative GCV tolerance must be at least one")
        object.__setattr__(self, "control_candidates", controls)
        object.__setattr__(self, "smoothness_candidates", smoothness)


@dataclass(frozen=True)
class OpenSplineGCVCandidate:
    n_controls: int
    smoothness: float
    gcv: float
    residual_sum_squares: float
    effective_degrees_of_freedom: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n_controls": self.n_controls,
            "smoothness": self.smoothness,
            "gcv": self.gcv,
            "residual_sum_squares": self.residual_sum_squares,
            "effective_degrees_of_freedom": self.effective_degrees_of_freedom,
        }


@dataclass(frozen=True)
class OpenSplineGCVResult:
    status: str
    control_points: np.ndarray
    fitted_points: np.ndarray
    selected: OpenSplineGCVCandidate
    global_minimum_gcv: float
    eligibility_threshold: float
    candidates: tuple[OpenSplineGCVCandidate, ...]
    config: OpenSplineGCVConfig

    def to_dict(self, *, include_controls: bool = True) -> dict[str, Any]:
        return {
            "method": "endpoint-constrained-open-b-spline-gcv-v1",
            "status": self.status,
            "selected": self.selected.to_dict(),
            "global_minimum_gcv": self.global_minimum_gcv,
            "eligibility_threshold": self.eligibility_threshold,
            "candidates": [item.to_dict() for item in self.candidates],
            "control_points": (
                self.control_points.tolist() if include_controls else None
            ),
        }


@dataclass(frozen=True)
class OpenGraphGCVResult:
    status: str
    curves: Mapping[Hashable, np.ndarray]
    control_points: Mapping[Hashable, np.ndarray]
    nodes: Mapping[Hashable, np.ndarray]
    edge_selections: Mapping[Hashable, OpenSplineGCVResult]

    def to_dict(self, *, include_controls: bool = True) -> dict[str, Any]:
        return {
            "method": "selected-ordered-polylines-open-graph-gcv-v1",
            "status": self.status,
            "edge_selections": {
                str(key): value.to_dict(include_controls=include_controls)
                for key, value in self.edge_selections.items()
            },
            "nodes": {str(key): value.tolist() for key, value in self.nodes.items()},
        }


def _second_difference(n_controls: int) -> np.ndarray:
    matrix = np.zeros((n_controls - 2, n_controls), dtype=np.float64)
    for index in range(n_controls - 2):
        matrix[index, index : index + 3] = (1.0, -2.0, 1.0)
    return matrix


def _fit_candidate(
    points: np.ndarray,
    basis: np.ndarray,
    n_controls: int,
    smoothness: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    difference = _second_difference(n_controls)
    penalty = difference.T @ difference
    normal = basis.T @ basis + smoothness * penalty
    endpoint_constraint = np.zeros((2, n_controls), dtype=np.float64)
    endpoint_constraint[0, 0] = 1.0
    endpoint_constraint[1, -1] = 1.0
    kkt = np.block(
        [
            [normal, endpoint_constraint.T],
            [endpoint_constraint, np.zeros((2, 2), dtype=np.float64)],
        ]
    )
    endpoint_selector = np.zeros((2, len(points)), dtype=np.float64)
    endpoint_selector[0, 0] = 1.0
    endpoint_selector[1, -1] = 1.0
    rhs_operator = np.vstack((basis.T, endpoint_selector))
    inverse = np.linalg.pinv(kkt)
    control_operator = inverse[:n_controls] @ rhs_operator
    controls = control_operator @ points
    fitted = basis @ controls
    smoother = basis @ control_operator
    degrees = float(np.trace(smoother))
    return controls, fitted, degrees


def fit_open_spline_gcv(
    points3d: Sequence[Sequence[float]],
    *,
    config: OpenSplineGCVConfig = OpenSplineGCVConfig(),
) -> OpenSplineGCVResult:
    """Select open-curve complexity without reading reconstruction truth."""

    points = np.asarray(points3d, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 6:
        raise ValueError("open-spline GCV points must have shape (N>=6,3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("open-spline GCV points must be finite")
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    if cumulative[-1] <= 1.0e-10:
        raise ValueError("open-spline GCV points must span a non-zero arc length")
    parameter = cumulative / cumulative[-1]
    records: list[OpenSplineGCVCandidate] = []
    controls_by_key: dict[tuple[int, float], np.ndarray] = {}
    for n_controls in config.control_candidates:
        if n_controls >= len(points):
            continue
        basis = spline_basis(parameter, n_controls, periodic=False)
        for smoothness in config.smoothness_candidates:
            controls, fitted, degrees = _fit_candidate(
                points,
                basis,
                n_controls,
                smoothness,
            )
            residual = float(np.sum((points - fitted) ** 2))
            denominator = max((1.0 - degrees / len(points)) ** 2, 1.0e-12)
            gcv = float((residual / len(points)) / denominator)
            if not all(math.isfinite(value) for value in (residual, degrees, gcv)):
                continue
            record = OpenSplineGCVCandidate(
                n_controls,
                smoothness,
                gcv,
                residual,
                degrees,
            )
            records.append(record)
            controls_by_key[(n_controls, smoothness)] = controls
    if not records:
        raise ValueError("open-spline GCV has no valid candidate")
    global_minimum = min(item.gcv for item in records)
    threshold = config.relative_gcv_tolerance * global_minimum
    eligible = [item for item in records if item.gcv <= threshold]
    selected = min(
        eligible,
        key=lambda item: (item.n_controls, item.gcv, item.smoothness),
    )
    controls = controls_by_key[(selected.n_controls, selected.smoothness)]
    fitted = evaluate_edge(controls, parameter, periodic=False)
    if not (
        np.allclose(fitted[0], points[0], atol=1.0e-8)
        and np.allclose(fitted[-1], points[-1], atol=1.0e-8)
    ):
        raise RuntimeError("endpoint-constrained spline fit lost an endpoint")
    return OpenSplineGCVResult(
        status="ok",
        control_points=controls,
        fitted_points=fitted,
        selected=selected,
        global_minimum_gcv=global_minimum,
        eligibility_threshold=threshold,
        candidates=tuple(
            sorted(
                records,
                key=lambda item: (item.n_controls, item.smoothness),
            )
        ),
        config=config,
    )


def _resample_polyline(points: np.ndarray, n_samples: int) -> np.ndarray:
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    keep = np.concatenate(([True], np.diff(cumulative) > 1.0e-12))
    points = points[keep]
    cumulative = cumulative[keep]
    if len(points) < 2 or cumulative[-1] <= 1.0e-10:
        raise ValueError("selected ordered polyline has zero arc length")
    target = np.linspace(0.0, cumulative[-1], n_samples)
    return np.column_stack(
        [np.interp(target, cumulative, points[:, axis]) for axis in range(2)]
    )


def refine_open_graph_gcv(
    graph: GraphSpec,
    *,
    node_positions: Mapping[Hashable, Sequence[float]] | None = None,
    pointwise_samples: int = 81,
    curve_samples: int = 301,
    config: OpenSplineGCVConfig = OpenSplineGCVConfig(),
) -> OpenGraphGCVResult:
    """Refine selected ordered polylines and preserve shared 3-D nodes.

    ``graph`` must already contain the globally selected per-view ordered
    polylines.  The function does not alter association or topology.  Optional
    ``node_positions`` should be the physical-node estimates from the joint
    continuous graph; otherwise incident pointwise-WLS endpoints are averaged.
    """

    if pointwise_samples < 6 or curve_samples < 32:
        raise ValueError("open-graph GCV sample counts are too small")
    if any(edge.periodic for edge in graph.edges):
        raise ValueError("open-graph GCV does not accept periodic edges")
    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    pointwise: dict[Hashable, np.ndarray] = {}
    for edge in graph.edges:
        view_ids = [view_id for view_id in graph.views if view_id in edge.observations]
        if len(view_ids) < 2:
            raise ValueError(f"edge {edge.edge_id!r} has fewer than two views")
        tracks = {
            view_id: _resample_polyline(
                np.asarray(edge.observations[view_id].polyline, dtype=float),
                pointwise_samples,
            )
            for view_id in view_ids
        }
        matrices = {
            view_id: projection_matrix(graph.views[view_id], reference_tilt)
            for view_id in view_ids
        }
        points = []
        for sample in range(pointwise_samples):
            rows = []
            targets = []
            for view_id in view_ids:
                view = graph.views[view_id]
                rows.extend(matrices[view_id])
                targets.extend(tracks[view_id][sample] - view.offset)
            design = np.asarray(rows, dtype=np.float64)
            target = np.asarray(targets, dtype=np.float64)
            singular = np.linalg.svd(design, compute_uv=False)
            if singular[-1] <= 1.0e-10:
                raise ValueError(
                    f"edge {edge.edge_id!r} has insufficient geometric diversity"
                )
            points.append(np.linalg.lstsq(design, target, rcond=None)[0])
        pointwise[edge.edge_id] = np.asarray(points, dtype=np.float64)

    supplied_nodes = {
        key: np.asarray(value, dtype=np.float64)
        for key, value in (node_positions or {}).items()
    }
    uses: dict[Hashable, list[np.ndarray]] = {node_id: [] for node_id in graph.nodes}
    for edge in graph.edges:
        curve = pointwise[edge.edge_id]
        uses[edge.start_node_id].append(curve[0])
        uses[edge.end_node_id].append(curve[-1])
    nodes = {}
    for node_id, candidates in uses.items():
        if node_id in supplied_nodes:
            node = supplied_nodes[node_id]
            if node.shape != (3,) or not np.all(np.isfinite(node)):
                raise ValueError(f"node {node_id!r} must be a finite 3-vector")
        elif candidates:
            node = np.mean(candidates, axis=0)
        else:
            continue
        nodes[node_id] = np.asarray(node, dtype=np.float64)

    curves = {}
    controls = {}
    selections = {}
    parameter = np.linspace(0.0, 1.0, curve_samples)
    for edge in graph.edges:
        points = pointwise[edge.edge_id].copy()
        points[0] = nodes[edge.start_node_id]
        points[-1] = nodes[edge.end_node_id]
        result = fit_open_spline_gcv(points, config=config)
        curve = evaluate_edge(result.control_points, parameter, periodic=False)
        curve[0] = nodes[edge.start_node_id]
        curve[-1] = nodes[edge.end_node_id]
        curves[edge.edge_id] = curve
        controls[edge.edge_id] = result.control_points
        selections[edge.edge_id] = result
    return OpenGraphGCVResult(
        status="ok",
        curves=curves,
        control_points=controls,
        nodes=nodes,
        edge_selections=selections,
    )


__all__ = [
    "OpenSplineGCVCandidate",
    "OpenSplineGCVConfig",
    "OpenSplineGCVResult",
    "fit_open_spline_gcv",
    "OpenGraphGCVResult",
    "refine_open_graph_gcv",
]
