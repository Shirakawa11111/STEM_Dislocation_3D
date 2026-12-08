"""Adaptive control-point selection for fixed-topology curve graphs.

The selector treats image polylines as evidence and changes only the number of
3-D cubic B-spline control points.  Candidate complexity is chosen from strict
leave-one-view-out (LOVO) reprojection error rather than training loss.

For a branched graph, each edge is selected independently and the final graph
is fitted jointly by :func:`fit_continuous_curve_graph`, preserving shared
physical nodes.  This keeps the search tractable for dendritic networks while
retaining the topology constraints in the confirmatory fit.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .continuous_curve_graph import (
    EdgeSpec,
    GraphResult,
    GraphSpec,
    evaluate_edge,
    fit_continuous_curve_graph,
    project_points,
    projection_matrix,
)

EdgeId = Hashable
ViewId = Hashable
ProgressCallback = Callable[[int, int, str], None]
_SUCCESS_STATUSES = {"ok", "ok_calibration_rollback"}


@dataclass(frozen=True)
class ControlPointSearchConfig:
    """Configuration for per-edge strict-LOVO model selection."""

    candidates: tuple[int, ...] = (6, 8, 10, 12, 16, 20, 24, 28)
    correspondence_samples: int = 32
    curve_samples: int = 241
    smoothness: float = 1.0e-4
    edge_observation_weight: float = 1.0
    node_observation_weight: float = 0.0
    normalize_data_terms: bool = False
    huber_delta: float = 2.5
    max_outer_iterations: int = 8
    max_irls_iterations: int = 24
    condition_threshold: float = 1.0e8
    infer_visibility: bool = False
    minimum_folds: int = 3
    adaptive_expand_boundary: bool = False
    maximum_control_points: int = 32
    expansion_step: int = 4

    def __post_init__(self) -> None:
        candidates = tuple(sorted({int(value) for value in self.candidates}))
        if not candidates or candidates[0] < 4:
            raise ValueError("candidate control-point counts must be >= 4")
        if self.correspondence_samples < 4:
            raise ValueError("correspondence_samples must be >= 4")
        if self.curve_samples < 16:
            raise ValueError("curve_samples must be >= 16")
        if self.smoothness < 0.0:
            raise ValueError("smoothness must be nonnegative")
        if self.edge_observation_weight < 0.0:
            raise ValueError("edge_observation_weight must be nonnegative")
        if self.node_observation_weight < 0.0:
            raise ValueError("node_observation_weight must be nonnegative")
        if self.edge_observation_weight == 0.0 and self.node_observation_weight == 0.0:
            raise ValueError("at least one observation weight must be positive")
        if self.minimum_folds < 3:
            raise ValueError("minimum_folds must be at least three")
        if self.maximum_control_points < 4:
            raise ValueError("maximum_control_points must be at least four")
        if self.expansion_step < 1:
            raise ValueError("expansion_step must be positive")
        object.__setattr__(self, "candidates", candidates)


@dataclass(frozen=True)
class FoldScore:
    view_id: ViewId
    status: str
    rmse_px: float
    hd95_px: float
    solver_condition: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "status": self.status,
            "rmse_px": _finite_or_none(self.rmse_px),
            "hd95_px": _finite_or_none(self.hd95_px),
            "solver_condition": _finite_or_none(self.solver_condition),
        }


@dataclass(frozen=True)
class CandidateScore:
    n_control_points: int
    status: str
    weighted_objective: float
    train_rmse_mean_px: float
    lovo_rmse_mean_px: float
    lovo_rmse_se_px: float
    lovo_rmse_max_px: float
    lovo_hd95_mean_px: float
    solver_condition: float
    curve_roughness: float
    folds: tuple[FoldScore, ...] = field(default_factory=tuple)

    @property
    def valid(self) -> bool:
        return (
            self.status in _SUCCESS_STATUSES
            and math.isfinite(self.lovo_rmse_mean_px)
            and len(self.folds) >= 3
            and all(fold.status in _SUCCESS_STATUSES for fold in self.folds)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_control_points": int(self.n_control_points),
            "status": self.status,
            "valid": bool(self.valid),
            "weighted_objective": _finite_or_none(self.weighted_objective),
            "train_rmse_mean_px": _finite_or_none(self.train_rmse_mean_px),
            "lovo_rmse_mean_px": _finite_or_none(self.lovo_rmse_mean_px),
            "lovo_rmse_se_px": _finite_or_none(self.lovo_rmse_se_px),
            "lovo_rmse_max_px": _finite_or_none(self.lovo_rmse_max_px),
            "lovo_hd95_mean_px": _finite_or_none(self.lovo_hd95_mean_px),
            "solver_condition": _finite_or_none(self.solver_condition),
            "curve_roughness": _finite_or_none(self.curve_roughness),
            "folds": [fold.to_dict() for fold in self.folds],
        }


@dataclass(frozen=True)
class EdgeSelection:
    edge_id: EdgeId
    selected_n_control_points: int
    selection_status: str
    selection_rule: str
    one_se_threshold_px: float
    search_boundary_reached: bool
    candidates: tuple[CandidateScore, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "selected_n_control_points": int(self.selected_n_control_points),
            "selection_status": self.selection_status,
            "selection_rule": self.selection_rule,
            "one_se_threshold_px": _finite_or_none(self.one_se_threshold_px),
            "search_boundary_reached": bool(self.search_boundary_reached),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


@dataclass(frozen=True)
class ControlPointSelectionResult:
    graph: GraphSpec
    edge_selections: Mapping[EdgeId, EdgeSelection]
    multiview_support: Mapping[str, Any]
    config: ControlPointSearchConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "per-edge-strict-lovo-one-standard-error-v1",
            "config": {
                "candidates": list(self.config.candidates),
                "correspondence_samples": self.config.correspondence_samples,
                "curve_samples": self.config.curve_samples,
                "smoothness": self.config.smoothness,
                "edge_observation_weight": self.config.edge_observation_weight,
                "node_observation_weight": self.config.node_observation_weight,
                "normalize_data_terms": self.config.normalize_data_terms,
                "huber_delta": self.config.huber_delta,
                "max_outer_iterations": self.config.max_outer_iterations,
                "max_irls_iterations": self.config.max_irls_iterations,
                "condition_threshold": self.config.condition_threshold,
                "infer_visibility": self.config.infer_visibility,
                "minimum_folds": self.config.minimum_folds,
                "adaptive_expand_boundary": self.config.adaptive_expand_boundary,
                "maximum_control_points": self.config.maximum_control_points,
                "expansion_step": self.config.expansion_step,
            },
            "edge_selections": {
                str(edge_id): selection.to_dict()
                for edge_id, selection in self.edge_selections.items()
            },
            "multiview_support": _json_safe(self.multiview_support),
        }


def _finite_or_none(value: float) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _json_safe(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _finite_or_none(float(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    return str(value)


def _resample_polyline(points: np.ndarray, n_samples: int = 420) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in (2, 3) or len(points) < 2:
        raise ValueError("polyline must have shape (N>=2, 2|3)")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    if cumulative[-1] <= 1.0e-12:
        return np.repeat(points[:1], n_samples, axis=0)
    target = np.linspace(0.0, cumulative[-1], n_samples)
    return np.column_stack(
        [
            np.interp(target, cumulative, points[:, axis])
            for axis in range(points.shape[1])
        ]
    )


def _closed_if_periodic(points: np.ndarray, periodic: bool) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if periodic and not np.allclose(points[0], points[-1]):
        return np.vstack([points, points[0]])
    return points


def symmetric_curve_distance(
    predicted: np.ndarray,
    observed: np.ndarray,
    *,
    n_samples: int = 420,
) -> tuple[float, float]:
    """Return symmetric curve RMSE and HD95 in image pixels."""

    pred = _resample_polyline(predicted, n_samples)
    obs = _resample_polyline(observed, n_samples)
    distance2 = ((pred[:, None, :] - obs[None, :, :]) ** 2).sum(axis=2)
    pooled = np.concatenate(
        [np.sqrt(distance2.min(axis=1)), np.sqrt(distance2.min(axis=0))]
    )
    return (
        float(np.sqrt(np.mean(pooled**2))),
        float(np.percentile(pooled, 95.0)),
    )


def _curve_points(
    result: GraphResult,
    edge: EdgeSpec,
    n_samples: int,
) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n_samples, endpoint=not edge.periodic)
    points = evaluate_edge(
        result.edge_control_points[edge.edge_id],
        s,
        periodic=edge.periodic,
    )
    return _closed_if_periodic(points, edge.periodic)


def _project_curve(
    points3d: np.ndarray,
    graph: GraphSpec,
    view_id: ViewId,
) -> np.ndarray:
    view = graph.views[view_id]
    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    return np.asarray(project_points(points3d, view, reference_tilt), dtype=float)


def _curve_roughness(points3d: np.ndarray) -> float:
    arc_points = _resample_polyline(points3d, 400)
    tangent = np.gradient(arc_points, axis=0)
    speed = np.linalg.norm(tangent, axis=1)
    unit_tangent = tangent / np.maximum(speed[:, None], 1.0e-12)
    return float(np.mean(np.sum(np.gradient(unit_tangent, axis=0) ** 2, axis=1)))


def _edge_subgraph(
    graph: GraphSpec,
    edge_id: EdgeId,
    n_control_points: int,
) -> GraphSpec:
    source_edge = next(edge for edge in graph.edges if edge.edge_id == edge_id)
    edge = copy.deepcopy(source_edge)
    edge.n_control_points = int(n_control_points)
    node_ids = {edge.start_node_id, edge.end_node_id}
    nodes = {node_id: copy.deepcopy(graph.nodes[node_id]) for node_id in node_ids}
    return GraphSpec(
        views=copy.deepcopy(graph.views),
        nodes=nodes,
        edges=[edge],
        reference_view_id=graph.reference_view_id,
        topology_version=f"{graph.topology_version}:edge-selection",
    )


def _without_view(graph: GraphSpec, held_out_view_id: ViewId) -> GraphSpec:
    fold = copy.deepcopy(graph)
    for edge in fold.edges:
        edge.observations = {
            view_id: observation
            for view_id, observation in edge.observations.items()
            if view_id != held_out_view_id
        }
    for node in fold.nodes.values():
        node.observations = {
            view_id: observation
            for view_id, observation in node.observations.items()
            if view_id != held_out_view_id
        }
    held_view = fold.views[held_out_view_id]
    held_view.refine_translation = False
    held_view.refine_tilt = False
    held_view.calibration_observations = tuple()
    return fold


def _fit_candidate(graph: GraphSpec, config: ControlPointSearchConfig) -> GraphResult:
    return fit_continuous_curve_graph(
        graph,
        max_outer_iterations=config.max_outer_iterations,
        max_irls_iterations=config.max_irls_iterations,
        huber_delta=config.huber_delta,
        smoothness=config.smoothness,
        edge_observation_weight=config.edge_observation_weight,
        node_observation_weight=config.node_observation_weight,
        normalize_data_terms=config.normalize_data_terms,
        condition_threshold=config.condition_threshold,
        correspondence_samples=config.correspondence_samples,
        share_nodes=True,
        infer_visibility=config.infer_visibility,
        calibrate=False,
    )


def _failed_candidate(
    n_control_points: int,
    status: str,
    *,
    weighted_objective: float = math.inf,
    solver_condition: float = math.inf,
    folds: Sequence[FoldScore] = (),
) -> CandidateScore:
    return CandidateScore(
        n_control_points=n_control_points,
        status=status,
        weighted_objective=weighted_objective,
        train_rmse_mean_px=math.inf,
        lovo_rmse_mean_px=math.inf,
        lovo_rmse_se_px=math.inf,
        lovo_rmse_max_px=math.inf,
        lovo_hd95_mean_px=math.inf,
        solver_condition=solver_condition,
        curve_roughness=math.inf,
        folds=tuple(folds),
    )


def _score_candidate(
    graph: GraphSpec,
    edge_id: EdgeId,
    n_control_points: int,
    config: ControlPointSearchConfig,
    progress: ProgressCallback | None,
    progress_state: list[int],
    total_work: int,
) -> CandidateScore:
    candidate_graph = _edge_subgraph(graph, edge_id, n_control_points)
    edge = candidate_graph.edges[0]
    full = _fit_candidate(candidate_graph, config)
    progress_state[0] += 1
    if progress is not None:
        progress(
            progress_state[0],
            total_work,
            f"edge {edge_id!s}: {n_control_points} controls, full fit",
        )
    objective = float(full.diagnostics.get("weighted_objective", math.inf))
    solver_condition = float(full.diagnostics.get("solver_condition", math.inf))
    if full.status not in _SUCCESS_STATUSES:
        progress_state[0] += len(edge.observations)
        if progress is not None:
            progress(
                progress_state[0],
                total_work,
                (
                    f"edge {edge_id!s}: {n_control_points} controls, "
                    f"LOVO folds skipped ({full.status})"
                ),
            )
        return _failed_candidate(
            n_control_points,
            full.status,
            weighted_objective=objective,
            solver_condition=solver_condition,
        )

    full_curve = _curve_points(full, edge, config.curve_samples)
    train_rmse = []
    for view_id, observation in edge.observations.items():
        projected = _project_curve(full_curve, candidate_graph, view_id)
        observed = _closed_if_periodic(observation.polyline, edge.periodic)
        train_rmse.append(symmetric_curve_distance(projected, observed)[0])

    folds = []
    for view_id, observation in edge.observations.items():
        fold_graph = _without_view(candidate_graph, view_id)
        fold = _fit_candidate(fold_graph, config)
        progress_state[0] += 1
        if progress is not None:
            progress(
                progress_state[0],
                total_work,
                f"edge {edge_id!s}: {n_control_points} controls, hold out {view_id!s}",
            )
        fold_condition = float(fold.diagnostics.get("solver_condition", math.inf))
        if fold.status not in _SUCCESS_STATUSES:
            folds.append(
                FoldScore(view_id, fold.status, math.inf, math.inf, fold_condition)
            )
            continue
        fold_curve = _curve_points(fold, edge, config.curve_samples)
        projected = _project_curve(fold_curve, candidate_graph, view_id)
        observed = _closed_if_periodic(observation.polyline, edge.periodic)
        rmse, hd95 = symmetric_curve_distance(projected, observed)
        folds.append(FoldScore(view_id, fold.status, rmse, hd95, fold_condition))

    valid_folds = [fold for fold in folds if math.isfinite(fold.rmse_px)]
    if len(valid_folds) < config.minimum_folds:
        return _failed_candidate(
            n_control_points,
            "insufficient_valid_lovo_folds",
            weighted_objective=objective,
            solver_condition=solver_condition,
            folds=folds,
        )
    rmse_values = np.asarray([fold.rmse_px for fold in valid_folds], dtype=float)
    hd95_values = np.asarray([fold.hd95_px for fold in valid_folds], dtype=float)
    se = (
        float(np.std(rmse_values, ddof=1) / math.sqrt(len(rmse_values)))
        if len(rmse_values) > 1
        else 0.0
    )
    return CandidateScore(
        n_control_points=n_control_points,
        status=full.status,
        weighted_objective=objective,
        train_rmse_mean_px=float(np.mean(train_rmse)),
        lovo_rmse_mean_px=float(np.mean(rmse_values)),
        lovo_rmse_se_px=se,
        lovo_rmse_max_px=float(np.max(rmse_values)),
        lovo_hd95_mean_px=float(np.mean(hd95_values)),
        solver_condition=solver_condition,
        curve_roughness=_curve_roughness(full_curve),
        folds=tuple(folds),
    )


def choose_one_standard_error(
    candidates: Sequence[CandidateScore],
) -> tuple[CandidateScore, float]:
    """Choose the simplest valid candidate within one SE of the minimum."""

    valid = [candidate for candidate in candidates if candidate.valid]
    if not valid:
        raise ValueError("no valid control-point candidate")
    best = min(valid, key=lambda item: item.lovo_rmse_mean_px)
    threshold = best.lovo_rmse_mean_px + best.lovo_rmse_se_px
    eligible = [
        candidate for candidate in valid if candidate.lovo_rmse_mean_px <= threshold
    ]
    return min(eligible, key=lambda item: item.n_control_points), threshold


def _candidate_counts(
    config: ControlPointSearchConfig,
    effective_samples: int,
) -> tuple[int, ...]:
    counts = [value for value in config.candidates if value <= effective_samples]
    if config.adaptive_expand_boundary and counts:
        limit = min(config.maximum_control_points, effective_samples)
        value = max(counts) + config.expansion_step
        while value <= limit:
            counts.append(value)
            value += config.expansion_step
    return tuple(sorted(set(counts)))


def select_control_points(
    graph: GraphSpec,
    *,
    config: ControlPointSearchConfig = ControlPointSearchConfig(),
    edge_ids: Sequence[EdgeId] | None = None,
    progress: ProgressCallback | None = None,
) -> ControlPointSelectionResult:
    """Select a control-point count independently for every requested edge.

    The returned graph is a deep copy.  Its edges carry the selected control
    counts and should be passed to the normal joint graph fit so shared nodes,
    branches and loops remain exact in the final reconstruction.
    """

    selected_graph = copy.deepcopy(graph)
    available = {edge.edge_id for edge in graph.edges}
    requested = list(available if edge_ids is None else edge_ids)
    unknown = set(requested) - available
    if unknown:
        raise KeyError(f"unknown edge ids: {sorted(unknown, key=repr)}")
    ordered = [edge.edge_id for edge in graph.edges if edge.edge_id in requested]
    total_work = sum(
        len(
            [
                count
                for count in _candidate_counts(
                    config,
                    config.correspondence_samples,
                )
                if count <= min(len(obs.polyline) for obs in edge.observations.values())
            ]
        )
        * (1 + len(edge.observations))
        for edge in graph.edges
        if edge.edge_id in requested and len(edge.observations) >= config.minimum_folds
    )
    progress_state = [0]
    selections: dict[EdgeId, EdgeSelection] = {}

    for edge_id in ordered:
        source_edge = next(edge for edge in graph.edges if edge.edge_id == edge_id)
        if len(source_edge.observations) < config.minimum_folds:
            selections[edge_id] = EdgeSelection(
                edge_id=edge_id,
                selected_n_control_points=source_edge.n_control_points,
                selection_status="insufficient_views",
                selection_rule="retain supplied count; strict LOVO unavailable",
                one_se_threshold_px=math.inf,
                search_boundary_reached=False,
                candidates=tuple(),
            )
            continue
        effective_samples = max(
            4,
            min(
                config.correspondence_samples,
                min(
                    len(observation.polyline)
                    for observation in source_edge.observations.values()
                ),
            ),
        )
        edge_config = replace(config, correspondence_samples=effective_samples)
        candidate_scores = tuple(
            _score_candidate(
                graph,
                edge_id,
                count,
                edge_config,
                progress,
                progress_state,
                total_work,
            )
            for count in _candidate_counts(
                edge_config, edge_config.correspondence_samples
            )
        )
        try:
            chosen, threshold = choose_one_standard_error(candidate_scores)
            valid_counts = [
                item.n_control_points for item in candidate_scores if item.valid
            ]
            boundary = bool(valid_counts) and chosen.n_control_points == max(
                valid_counts
            )
            selection_status = "ok_boundary" if boundary else "ok"
            selected_count = chosen.n_control_points
        except ValueError:
            threshold = math.inf
            boundary = False
            selection_status = "no_valid_candidate"
            selected_count = source_edge.n_control_points
        selections[edge_id] = EdgeSelection(
            edge_id=edge_id,
            selected_n_control_points=selected_count,
            selection_status=selection_status,
            selection_rule="smallest candidate within one SE of minimum strict-LOVO RMSE",
            one_se_threshold_px=threshold,
            search_boundary_reached=boundary,
            candidates=candidate_scores,
        )
        for edge in selected_graph.edges:
            if edge.edge_id == edge_id:
                edge.n_control_points = selected_count
                break

    return ControlPointSelectionResult(
        graph=selected_graph,
        edge_selections=selections,
        multiview_support=analyze_multiview_support(selected_graph),
        config=config,
    )


def _overlap_fraction(
    first: np.ndarray,
    second: np.ndarray,
    distance_threshold_px: float,
) -> float:
    left = _resample_polyline(first, 160)
    right = _resample_polyline(second, 160)
    distance2 = ((left[:, None, :] - right[None, :, :]) ** 2).sum(axis=2)
    threshold2 = float(distance_threshold_px) ** 2
    pooled = np.concatenate(
        [distance2.min(axis=1) <= threshold2, distance2.min(axis=0) <= threshold2]
    )
    return float(np.mean(pooled))


def analyze_multiview_support(
    graph: GraphSpec,
    *,
    distance_threshold_px: float = 3.0,
    overlap_fraction_threshold: float = 0.20,
) -> dict[str, Any]:
    """Report depth observability and whether other views separate overlaps.

    ``resolved_by_multiview`` means at least one shared view is substantially
    overlapped while another separates the two annotated edges.  Edge identity
    comes from the supplied fixed graph.
    """

    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    matrices = np.vstack(
        [projection_matrix(view, reference_tilt) for view in graph.views.values()]
    )
    singular = np.linalg.svd(matrices, compute_uv=False)
    tol = np.finfo(float).eps * max(matrices.shape) * singular[0]
    rank = int(np.count_nonzero(singular > tol))
    condition = float(singular[0] / singular[-1]) if singular[-1] > tol else math.inf
    tilts = [float(view.tilt_deg) for view in graph.views.values()]
    pairs = []
    for index, first in enumerate(graph.edges):
        for second in graph.edges[index + 1 :]:
            shared_views = sorted(
                set(first.observations) & set(second.observations), key=repr
            )
            fractions = {
                view_id: _overlap_fraction(
                    first.observations[view_id].polyline,
                    second.observations[view_id].polyline,
                    distance_threshold_px,
                )
                for view_id in shared_views
            }
            overlapping = [
                view_id
                for view_id, fraction in fractions.items()
                if fraction >= overlap_fraction_threshold
            ]
            separating = [
                view_id
                for view_id, fraction in fractions.items()
                if fraction < overlap_fraction_threshold
            ]
            if overlapping and separating and rank == 3:
                status = "resolved_by_multiview"
            elif overlapping and not separating:
                status = "unresolved_overlap"
            elif not overlapping:
                status = "separated"
            else:
                status = "partially_ambiguous"
            first_nodes = {first.start_node_id, first.end_node_id}
            second_nodes = {second.start_node_id, second.end_node_id}
            pairs.append(
                {
                    "edge_a": first.edge_id,
                    "edge_b": second.edge_id,
                    "shared_physical_node": bool(first_nodes & second_nodes),
                    "shared_view_count": len(shared_views),
                    "overlap_fraction_by_view": fractions,
                    "overlapping_views": overlapping,
                    "separating_views": separating,
                    "status": status,
                }
            )
    return {
        "n_views": len(graph.views),
        "tilt_span_deg": float(max(tilts) - min(tilts)) if tilts else 0.0,
        "projection_rank": rank,
        "projection_condition": condition,
        "depth_observable": rank == 3,
        "fixed_topology_required": True,
        "overlap_pairs": pairs,
    }


__all__ = [
    "CandidateScore",
    "ControlPointSearchConfig",
    "ControlPointSelectionResult",
    "EdgeSelection",
    "FoldScore",
    "analyze_multiview_support",
    "choose_one_standard_error",
    "select_control_points",
    "symmetric_curve_distance",
]
