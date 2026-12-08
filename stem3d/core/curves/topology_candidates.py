"""Conservative multi-view proposals for curve-graph topology edits.

The continuous reconstruction solver fits a supplied topology.  This module is
the review layer in front of that solver: it finds repeatable 2-D contacts
across views and uses the independently reconstructed 3-D curves to
distinguish a physical junction from a projection-only crossing.  It does not
modify a :class:`GraphSpec`; every proposal must be accepted by the user.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .continuous_curve_graph import (
    EdgeSpec,
    GraphResult,
    GraphSpec,
    evaluate_edge,
    project_points,
    projection_matrix,
)


@dataclass(frozen=True)
class TopologyCandidateConfig:
    """Thresholds for deterministic, review-only topology proposals."""

    proximity_threshold_px: float = 6.0
    min_support_views: int = 3
    parameter_tolerance: float = 0.12
    endpoint_margin: float = 0.10
    junction_3d_threshold_px: float = 6.0
    samples_per_curve: int = 161

    def __post_init__(self) -> None:
        if self.proximity_threshold_px <= 0.0:
            raise ValueError("proximity_threshold_px must be positive")
        if self.min_support_views < 2:
            raise ValueError("min_support_views must be at least two")
        if not 0.0 < self.parameter_tolerance <= 0.5:
            raise ValueError("parameter_tolerance must lie in (0, 0.5]")
        if not 0.0 < self.endpoint_margin < 0.5:
            raise ValueError("endpoint_margin must lie in (0, 0.5)")
        if self.junction_3d_threshold_px <= 0.0:
            raise ValueError("junction_3d_threshold_px must be positive")
        if self.samples_per_curve < 21:
            raise ValueError("samples_per_curve must be at least 21")


@dataclass(frozen=True)
class TopologyCandidate:
    """One auditable topology proposal assembled from multiple views."""

    candidate_id: str
    kind: str
    edge_ids: tuple[Hashable, ...]
    confidence: float
    support_view_ids: tuple[Hashable, ...]
    edge_parameters: Mapping[Hashable, Any]
    recommended_action: str
    position_3d: Sequence[float] | None = None
    positions_3d: Mapping[Hashable, Sequence[float]] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "kind": self.kind,
            "edge_ids": list(self.edge_ids),
            "confidence": float(self.confidence),
            "support_view_ids": list(self.support_view_ids),
            "edge_parameters": {
                str(key): _json_value(value)
                for key, value in self.edge_parameters.items()
            },
            "recommended_action": self.recommended_action,
            "position_3d": _json_value(self.position_3d),
            "positions_3d": {
                str(key): _json_value(value) for key, value in self.positions_3d.items()
            },
            "evidence": _json_value(self.evidence),
        }


def propose_topology_candidates(
    graph: GraphSpec,
    *,
    result: GraphResult | None = None,
    config: TopologyCandidateConfig = TopologyCandidateConfig(),
) -> list[TopologyCandidate]:
    """Return stable loop, junction and projection-crossing proposals.

    A proposal must repeat in ``min_support_views``.  Normalized curve
    parameters must also agree between views, which rejects coincidental
    contacts that move along a trace as the specimen tilts.
    """

    candidates: list[TopologyCandidate] = []
    edges = sorted(graph.edges, key=lambda item: repr(item.edge_id))
    for edge in edges:
        loop = _loop_candidate(graph, edge, result, config)
        if loop is not None:
            candidates.append(loop)

    for left, right in combinations(edges, 2):
        candidates.extend(
            _endpoint_interior_candidates(graph, left, right, result, config)
        )
        crossing = _interior_contact_candidate(graph, left, right, result, config)
        if crossing is not None:
            candidates.append(crossing)

    candidates = _deduplicate_contact_candidates(candidates, config)
    kind_order = {"junction": 0, "loop": 1, "crossing": 2}
    candidates.sort(
        key=lambda item: (
            kind_order.get(item.kind, 9),
            -item.confidence,
            item.candidate_id,
        )
    )
    return candidates


def topology_diagnostics(
    graph: GraphSpec,
    *,
    result: GraphResult | None = None,
    config: TopologyCandidateConfig = TopologyCandidateConfig(),
) -> dict:
    """Return the JSON-ready diagnostics block stored with a fit result."""

    candidates = propose_topology_candidates(graph, result=result, config=config)
    return {
        "mode": "review_only",
        "decision_policy": "never_auto_apply",
        "config": {
            "proximity_threshold_px": config.proximity_threshold_px,
            "min_support_views": config.min_support_views,
            "parameter_tolerance": config.parameter_tolerance,
            "endpoint_margin": config.endpoint_margin,
            "junction_3d_threshold_px": config.junction_3d_threshold_px,
            "samples_per_curve": config.samples_per_curve,
        },
        "candidates": [item.to_dict() for item in candidates],
    }


def _loop_candidate(
    graph: GraphSpec,
    edge: EdgeSpec,
    result: GraphResult | None,
    config: TopologyCandidateConfig,
) -> TopologyCandidate | None:
    if edge.periodic or edge.start_node_id == edge.end_node_id:
        return None
    evidence = []
    for view_id, observation in edge.observations.items():
        distance = float(
            np.linalg.norm(observation.polyline[0] - observation.polyline[-1])
        )
        if distance <= config.proximity_threshold_px:
            evidence.append((view_id, distance))
    if len(evidence) < config.min_support_views:
        return None

    supported_views = [item[0] for item in evidence]
    start = _edge_position(
        graph,
        edge,
        0.0,
        result,
        parameters_by_view={view_id: 0.0 for view_id in supported_views},
    )
    end = _edge_position(
        graph,
        edge,
        1.0,
        result,
        parameters_by_view={view_id: 1.0 for view_id in supported_views},
    )
    gap_3d = _finite_distance(start, end)
    if gap_3d is not None and gap_3d > config.junction_3d_threshold_px:
        return None
    positions = _positions_mapping(edge, start, end)
    position = _mean_finite_points(start, end)
    confidence = _confidence(
        len(evidence),
        len(edge.observations),
        [item[1] for item in evidence],
        config,
        0.0,
    )
    return TopologyCandidate(
        candidate_id=f"loop:{edge.edge_id}",
        kind="loop",
        edge_ids=(edge.edge_id,),
        confidence=confidence,
        support_view_ids=tuple(item[0] for item in evidence),
        edge_parameters={edge.edge_id: [0.0, 1.0]},
        recommended_action="close_edge_as_periodic",
        position_3d=position,
        positions_3d=positions,
        evidence={
            "median_2d_gap_px": float(np.median([x[1] for x in evidence])),
            "gap_3d_px": gap_3d,
            "view_distances_px": {
                str(view_id): distance for view_id, distance in evidence
            },
            "interpretation": "endpoints close consistently across views",
        },
    )


def _endpoint_interior_candidates(
    graph: GraphSpec,
    left: EdgeSpec,
    right: EdgeSpec,
    result: GraphResult | None,
    config: TopologyCandidateConfig,
) -> list[TopologyCandidate]:
    proposals = []
    for source, target in ((left, right), (right, left)):
        common = sorted(set(source.observations) & set(target.observations), key=repr)
        for endpoint_s in (0.0, 1.0):
            evidence = []
            for view_id in common:
                source_poly = source.observations[view_id].polyline
                endpoint = source_poly[0 if endpoint_s == 0.0 else -1]
                target_xy, target_s = _resample_polyline(
                    target.observations[view_id].polyline,
                    config.samples_per_curve,
                )
                mask = (target_s >= config.endpoint_margin) & (
                    target_s <= 1.0 - config.endpoint_margin
                )
                if not np.any(mask):
                    continue
                distances = np.linalg.norm(target_xy[mask] - endpoint, axis=1)
                local_index = int(np.argmin(distances))
                distance = float(distances[local_index])
                parameter = float(target_s[mask][local_index])
                if distance <= config.proximity_threshold_px:
                    evidence.append((view_id, distance, parameter))
            if len(evidence) < config.min_support_views:
                continue
            parameters = np.asarray([item[2] for item in evidence])
            parameter_spread = float(np.max(np.abs(parameters - np.median(parameters))))
            if parameter_spread > config.parameter_tolerance:
                continue
            target_s = float(np.median(parameters))
            source_point = _edge_position(
                graph,
                source,
                endpoint_s,
                result,
                parameters_by_view={item[0]: endpoint_s for item in evidence},
            )
            target_point = _edge_position(
                graph,
                target,
                target_s,
                result,
                parameters_by_view={item[0]: item[2] for item in evidence},
            )
            gap_3d = _finite_distance(source_point, target_point)
            position = _mean_finite_points(source_point, target_point)
            is_junction = gap_3d is None or (gap_3d <= config.junction_3d_threshold_px)
            kind = "junction" if is_junction else "crossing"
            confidence = _confidence(
                len(evidence),
                len(common),
                [item[1] for item in evidence],
                config,
                parameter_spread,
            )
            endpoint_name = "start" if endpoint_s == 0.0 else "end"
            proposals.append(
                TopologyCandidate(
                    candidate_id=(
                        f"{kind}:{source.edge_id}:{endpoint_name}"
                        f"->{target.edge_id}:{target_s:.3f}"
                    ),
                    kind=kind,
                    edge_ids=(source.edge_id, target.edge_id),
                    confidence=confidence,
                    support_view_ids=tuple(item[0] for item in evidence),
                    edge_parameters={
                        source.edge_id: endpoint_s,
                        target.edge_id: target_s,
                    },
                    recommended_action=(
                        "split_and_merge_nodes"
                        if is_junction
                        else "keep_edges_separate"
                    ),
                    position_3d=position,
                    positions_3d={
                        str(source.edge_id): _json_value(source_point),
                        str(target.edge_id): _json_value(target_point),
                    },
                    evidence={
                        "median_2d_gap_px": float(
                            np.median([item[1] for item in evidence])
                        ),
                        "gap_3d_px": gap_3d,
                        "parameter_spread": parameter_spread,
                        "view_distances_px": {
                            str(item[0]): item[1] for item in evidence
                        },
                        "interpretation": (
                            "one traced endpoint meets another edge interior"
                            if is_junction
                            else "endpoint overlap but separated reconstructed depths"
                        ),
                    },
                )
            )
    return _deduplicate_endpoint_candidates(proposals, config)


def _interior_contact_candidate(
    graph: GraphSpec,
    left: EdgeSpec,
    right: EdgeSpec,
    result: GraphResult | None,
    config: TopologyCandidateConfig,
) -> TopologyCandidate | None:
    common = sorted(set(left.observations) & set(right.observations), key=repr)
    evidence = []
    for view_id in common:
        left_xy, left_s = _resample_polyline(
            left.observations[view_id].polyline, config.samples_per_curve
        )
        right_xy, right_s = _resample_polyline(
            right.observations[view_id].polyline, config.samples_per_curve
        )
        left_mask = (left_s >= config.endpoint_margin) & (
            left_s <= 1.0 - config.endpoint_margin
        )
        right_mask = (right_s >= config.endpoint_margin) & (
            right_s <= 1.0 - config.endpoint_margin
        )
        left_interior = left_xy[left_mask]
        right_interior = right_xy[right_mask]
        nearest_distances, nearest_indices = cKDTree(right_interior).query(
            left_interior, k=1
        )
        i = int(np.argmin(nearest_distances))
        j = int(nearest_indices[i])
        distance = float(nearest_distances[i])
        if distance <= config.proximity_threshold_px:
            evidence.append(
                (
                    view_id,
                    distance,
                    float(left_s[left_mask][i]),
                    float(right_s[right_mask][j]),
                )
            )
    if len(evidence) < config.min_support_views:
        return None

    left_parameters = np.asarray([item[2] for item in evidence])
    right_parameters = np.asarray([item[3] for item in evidence])
    left_s = float(np.median(left_parameters))
    right_s = float(np.median(right_parameters))
    parameter_spread = max(
        float(np.max(np.abs(left_parameters - left_s))),
        float(np.max(np.abs(right_parameters - right_s))),
    )
    if parameter_spread > config.parameter_tolerance:
        return None

    left_point = _edge_position(
        graph,
        left,
        left_s,
        result,
        parameters_by_view={item[0]: item[2] for item in evidence},
    )
    right_point = _edge_position(
        graph,
        right,
        right_s,
        result,
        parameters_by_view={item[0]: item[3] for item in evidence},
    )
    gap_3d = _finite_distance(left_point, right_point)
    is_junction = gap_3d is not None and (gap_3d <= config.junction_3d_threshold_px)
    kind = "junction" if is_junction else "crossing"
    confidence = _confidence(
        len(evidence),
        len(common),
        [item[1] for item in evidence],
        config,
        parameter_spread,
    )
    if gap_3d is not None and not is_junction:
        confidence = min(
            1.0,
            confidence
            + 0.10 * min(gap_3d / config.junction_3d_threshold_px - 1.0, 1.0),
        )
    return TopologyCandidate(
        candidate_id=(
            f"{kind}:{left.edge_id}:{left_s:.3f}~{right.edge_id}:{right_s:.3f}"
        ),
        kind=kind,
        edge_ids=(left.edge_id, right.edge_id),
        confidence=confidence,
        support_view_ids=tuple(item[0] for item in evidence),
        edge_parameters={left.edge_id: left_s, right.edge_id: right_s},
        recommended_action=(
            "split_and_merge_nodes" if is_junction else "keep_edges_separate"
        ),
        position_3d=_mean_finite_points(left_point, right_point),
        positions_3d={
            str(left.edge_id): _json_value(left_point),
            str(right.edge_id): _json_value(right_point),
        },
        evidence={
            "median_2d_gap_px": float(np.median([item[1] for item in evidence])),
            "gap_3d_px": gap_3d,
            "parameter_spread": parameter_spread,
            "view_distances_px": {str(item[0]): item[1] for item in evidence},
            "interpretation": (
                "same 3D location"
                if is_junction
                else "2D overlap but separated reconstructed depths"
            ),
        },
    )


def _resample_polyline(
    polyline: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(polyline, dtype=float)
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total = float(cumulative[-1])
    if total <= 1e-12:
        parameter = np.linspace(0.0, 1.0, len(points))
    else:
        parameter = cumulative / total
    unique, indices = np.unique(parameter, return_index=True)
    points = points[indices]
    if len(unique) == 1:
        unique = np.asarray([0.0, 1.0])
        points = np.vstack([points[0], points[0]])
    sample_s = np.linspace(0.0, 1.0, count)
    sample_xy = np.column_stack(
        [np.interp(sample_s, unique, points[:, dim]) for dim in range(2)]
    )
    return sample_xy, sample_s


def _edge_position(
    graph: GraphSpec,
    edge: EdgeSpec,
    parameter: float,
    result: GraphResult | None,
    *,
    parameters_by_view: Mapping[Hashable, float] | None = None,
) -> np.ndarray | None:
    view_parameters = (
        parameters_by_view
        if parameters_by_view is not None
        else {view_id: parameter for view_id in edge.observations}
    )
    if result is not None:
        fitted = _fitted_edge_location(graph, edge, view_parameters, result)
        if fitted is not None:
            return fitted
    return _triangulate_edge_location(
        graph, edge, parameters_by_view=view_parameters, result=result
    )


def _fitted_edge_location(
    graph: GraphSpec,
    edge: EdgeSpec,
    parameters_by_view: Mapping[Hashable, float],
    result: GraphResult,
) -> np.ndarray | None:
    controls = result.edge_control_points.get(edge.edge_id)
    if controls is None:
        controls = next(
            (
                value
                for key, value in result.edge_control_points.items()
                if str(key) == str(edge.edge_id)
            ),
            None,
        )
    if controls is None:
        return None
    sample_s = np.linspace(0.0, 1.0, 801, endpoint=not edge.periodic)
    points_3d = evaluate_edge(controls, sample_s, periodic=edge.periodic)
    cost = np.zeros(len(points_3d), dtype=float)
    used_views = 0
    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    for view_id, observed_parameter in parameters_by_view.items():
        observation = edge.observations.get(view_id)
        if observation is None:
            continue
        observed_xy, observed_s = _resample_polyline(observation.polyline, 401)
        contact_xy = np.asarray(
            [
                np.interp(observed_parameter, observed_s, observed_xy[:, dim])
                for dim in range(2)
            ]
        )
        calibration = result.calibration.get(view_id, {})
        predicted_xy = project_points(
            points_3d,
            graph.views[view_id],
            reference_tilt,
            calibration,
        )
        cost += np.sum((predicted_xy - contact_xy) ** 2, axis=1)
        used_views += 1
    if used_views < 2:
        return None
    return np.asarray(points_3d[int(np.argmin(cost))], dtype=float)


def _triangulate_edge_location(
    graph: GraphSpec,
    edge: EdgeSpec,
    *,
    parameters_by_view: Mapping[Hashable, float],
    result: GraphResult | None,
) -> np.ndarray | None:
    matrices = []
    coordinates = []
    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    for view_id, parameter in parameters_by_view.items():
        observation = edge.observations.get(view_id)
        if observation is None:
            continue
        calibration = result.calibration.get(view_id, {}) if result is not None else {}
        xy, sample_s = _resample_polyline(observation.polyline, 201)
        point_xy = np.asarray(
            [np.interp(parameter, sample_s, xy[:, dim]) for dim in range(2)]
        )
        view = graph.views[view_id]
        translation = np.asarray(
            calibration.get("translation_px", [0.0, 0.0]), dtype=float
        )
        matrices.append(projection_matrix(view, reference_tilt, calibration))
        coordinates.append(point_xy - view.offset - translation)
    if len(matrices) < 2:
        return None
    matrix = np.vstack(matrices)
    coordinate = np.concatenate(coordinates)
    if np.linalg.matrix_rank(matrix) < 3:
        return None
    point, *_ = np.linalg.lstsq(matrix, coordinate, rcond=None)
    return point


def _confidence(
    support_count: int,
    available_count: int,
    distances: Sequence[float],
    config: TopologyCandidateConfig,
    parameter_spread: float,
) -> float:
    support = support_count / max(available_count, 1)
    proximity = 1.0 - min(
        float(np.median(distances)) / config.proximity_threshold_px, 1.0
    )
    consistency = 1.0 - min(parameter_spread / config.parameter_tolerance, 1.0)
    return float(
        np.clip(
            0.50 * support + 0.30 * proximity + 0.20 * consistency,
            0.0,
            1.0,
        )
    )


def _deduplicate_endpoint_candidates(
    candidates: list[TopologyCandidate],
    config: TopologyCandidateConfig,
) -> list[TopologyCandidate]:
    kept: list[TopologyCandidate] = []
    for candidate in sorted(candidates, key=lambda item: -item.confidence):
        duplicate = False
        for prior in kept:
            if set(map(str, candidate.edge_ids)) != set(map(str, prior.edge_ids)):
                continue
            close = True
            for edge_id, parameter in candidate.edge_parameters.items():
                prior_parameter = prior.edge_parameters.get(edge_id)
                if prior_parameter is None:
                    prior_parameter = prior.edge_parameters.get(str(edge_id))
                if (
                    prior_parameter is None
                    or abs(float(parameter) - float(prior_parameter))
                    > config.parameter_tolerance
                ):
                    close = False
                    break
            if close:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def _deduplicate_contact_candidates(
    candidates: list[TopologyCandidate],
    config: TopologyCandidateConfig,
) -> list[TopologyCandidate]:
    """Keep the strongest proposal for one local contact between two edges."""
    kept: list[TopologyCandidate] = []
    ordered = sorted(candidates, key=lambda item: -item.confidence)
    for candidate in ordered:
        if len(candidate.edge_ids) != 2:
            kept.append(candidate)
            continue
        duplicate = False
        for prior in kept:
            if len(prior.edge_ids) != 2:
                continue
            if set(map(str, candidate.edge_ids)) != set(map(str, prior.edge_ids)):
                continue
            close = True
            for edge_id in candidate.edge_ids:
                value = candidate.edge_parameters.get(edge_id)
                if value is None:
                    value = candidate.edge_parameters.get(str(edge_id))
                prior_value = prior.edge_parameters.get(edge_id)
                if prior_value is None:
                    prior_value = prior.edge_parameters.get(str(edge_id))
                if (
                    value is None
                    or prior_value is None
                    or isinstance(value, (list, tuple))
                    or isinstance(prior_value, (list, tuple))
                    or abs(float(value) - float(prior_value))
                    > config.parameter_tolerance
                ):
                    close = False
                    break
            if close:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def _positions_mapping(
    edge: EdgeSpec,
    start: np.ndarray | None,
    end: np.ndarray | None,
) -> dict[str, Sequence[float]]:
    mapping = {}
    if start is not None:
        mapping[f"{edge.edge_id}:start"] = start.tolist()
    if end is not None:
        mapping[f"{edge.edge_id}:end"] = end.tolist()
    return mapping


def _finite_distance(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None or right is None:
        return None
    return float(np.linalg.norm(left - right))


def _mean_finite_points(*points: np.ndarray | None) -> list[float] | None:
    finite = [point for point in points if point is not None]
    if not finite:
        return None
    return np.mean(np.vstack(finite), axis=0).tolist()


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_json_value(item) for item in value]
    return value


__all__ = [
    "TopologyCandidate",
    "TopologyCandidateConfig",
    "propose_topology_candidates",
    "topology_diagnostics",
]
