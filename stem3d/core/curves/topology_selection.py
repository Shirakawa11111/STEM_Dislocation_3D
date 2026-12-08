"""Finite local topology selection around a supplied curve graph.

A small, auditable set of local edits around the supplied graph is compared.
Every hypothesis is fit without one view and scored only on that held-out view
(strict LOVO geometry score); an edit is auto-applied only when the
best/second-best margin clears the configured threshold.

At a two-line apparent crossing the hypotheses are ``keep separated`` and
``four half-edges share one physical node``.  The three possible four-arm
pairings are handled as K-best path hypotheses by the overlap assignment
(:func:`fit_osm_cgi_v1`), where fragment identity and capacity are represented
directly instead of being hard-coded as topology.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .continuous_curve_graph import (
    EdgeObservation,
    EdgeSpec,
    GraphResult,
    GraphSpec,
    NodeSpec,
    _fixed_observation_indices,
    evaluate_edge,
    fit_continuous_curve_graph,
    project_points,
)
from .model_selection import symmetric_curve_distance
from .topology_candidates import (
    TopologyCandidate,
    TopologyCandidateConfig,
    propose_topology_candidates,
)

_GEOMETRY_SUCCESS = frozenset(("ok", "ok_calibration_rollback"))


def _finite_or_none(value: float) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _finite_or_none(float(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    return str(value)


@dataclass(frozen=True)
class TopologySelectionConfig:
    """Controls finite hypothesis breadth and acceptance conservatism."""

    candidate: TopologyCandidateConfig = field(default_factory=TopologyCandidateConfig)
    beam_width: int = 8
    max_candidates: int = 6
    minimum_lovo_folds: int = 3
    curve_samples: int = 181
    minimum_margin_px: float = 0.25
    complexity_penalty_px: float = 0.05
    failed_fold_penalty_px: float = 50.0
    fold_max_irls_iterations: int = 96
    allow_merge_crossing_hypothesis: bool = True
    strict_lovo: bool = False
    require_prefrozen_hypotheses: bool = False
    hyperparameters_frozen: bool = False
    held_out_node_weight_px: float = 0.0
    source_sample_scoring: bool = False

    def __post_init__(self) -> None:
        if self.beam_width < 2:
            raise ValueError("beam_width must be at least two")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        if self.minimum_lovo_folds < 3:
            raise ValueError("minimum_lovo_folds must be at least three")
        if self.curve_samples < 32:
            raise ValueError("curve_samples must be at least 32")
        if self.minimum_margin_px < 0.0:
            raise ValueError("minimum_margin_px must be nonnegative")
        if self.complexity_penalty_px < 0.0:
            raise ValueError("complexity penalty must be nonnegative")
        if self.fold_max_irls_iterations < 8:
            raise ValueError("fold_max_irls_iterations must be at least eight")
        if self.held_out_node_weight_px < 0.0:
            raise ValueError("held-out node weight must be nonnegative")


@dataclass(frozen=True)
class HeldOutNodeValidation:
    """Independent node target and hypothesis-specific predicted node IDs."""

    validation_id: str
    observations: Mapping[Hashable, Sequence[float]]
    sigma_px_by_view: Mapping[Hashable, float]
    predicted_node_ids: tuple[Hashable, ...]

    def __post_init__(self) -> None:
        cleaned = {
            view_id: np.asarray(xy, dtype=np.float64)
            for view_id, xy in self.observations.items()
        }
        if any(
            xy.shape != (2,) or not np.all(np.isfinite(xy)) for xy in cleaned.values()
        ):
            raise ValueError("held-out node observations must be finite 2-vectors")
        sigma = {
            view_id: float(value) for view_id, value in self.sigma_px_by_view.items()
        }
        if set(sigma) != set(cleaned):
            raise ValueError("held-out node sigma views must match observation views")
        if any(not math.isfinite(value) or value <= 0.0 for value in sigma.values()):
            raise ValueError("held-out node sigmas must be positive and finite")
        if not self.predicted_node_ids:
            raise ValueError("held-out node validation needs predicted node IDs")
        object.__setattr__(self, "observations", cleaned)
        object.__setattr__(self, "sigma_px_by_view", sigma)


@dataclass(frozen=True)
class TopologyHypothesis:
    hypothesis_id: str
    candidate_ids: tuple[str, ...]
    graph: GraphSpec
    proposal_score: float
    description: str
    provenance: str = "exploratory_full_data"
    held_out_node_validations: tuple[HeldOutNodeValidation, ...] = ()

    @property
    def complexity(self) -> int:
        return len(self.candidate_ids)


@dataclass(frozen=True)
class TopologyFoldScore:
    view_id: Hashable
    status: str
    rmse_px: float
    hd95_px: float
    n_scored_edges: int
    training_view_ids: tuple[Hashable, ...] = ()
    held_view_excluded_from_edges: bool = False
    held_view_excluded_from_nodes: bool = False
    hypothesis_provenance: str = "exploratory_full_data"
    hyperparameters_frozen: bool = False
    node_rmse_sigma: float = math.nan
    n_scored_node_groups: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "status": self.status,
            "rmse_px": _finite_or_none(self.rmse_px),
            "hd95_px": _finite_or_none(self.hd95_px),
            "n_scored_edges": self.n_scored_edges,
            "training_view_ids": list(self.training_view_ids),
            "held_view_excluded_from_edges": self.held_view_excluded_from_edges,
            "held_view_excluded_from_nodes": self.held_view_excluded_from_nodes,
            "hypothesis_provenance": self.hypothesis_provenance,
            "hyperparameters_frozen": self.hyperparameters_frozen,
            "node_rmse_sigma": _finite_or_none(self.node_rmse_sigma),
            "n_scored_node_groups": self.n_scored_node_groups,
        }


@dataclass(frozen=True)
class TopologyHypothesisScore:
    hypothesis_id: str
    candidate_ids: tuple[str, ...]
    status: str
    objective_px: float
    lovo_rmse_mean_px: float
    lovo_rmse_max_px: float
    lovo_hd95_mean_px: float
    complexity_penalty_px: float
    full_fit_status: str
    folds: tuple[TopologyFoldScore, ...]
    lovo_node_rmse_mean_sigma: float = math.nan
    n_node_validation_folds: int = 0

    @property
    def valid(self) -> bool:
        return self.status == "VALID" and math.isfinite(self.objective_px)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "candidate_ids": list(self.candidate_ids),
            "status": self.status,
            "valid": self.valid,
            "objective_px": _finite_or_none(self.objective_px),
            "lovo_rmse_mean_px": _finite_or_none(self.lovo_rmse_mean_px),
            "lovo_rmse_max_px": _finite_or_none(self.lovo_rmse_max_px),
            "lovo_hd95_mean_px": _finite_or_none(self.lovo_hd95_mean_px),
            "complexity_penalty_px": self.complexity_penalty_px,
            "full_fit_status": self.full_fit_status,
            "folds": [fold.to_dict() for fold in self.folds],
            "lovo_node_rmse_mean_sigma": _finite_or_none(
                self.lovo_node_rmse_mean_sigma
            ),
            "n_node_validation_folds": self.n_node_validation_folds,
        }


@dataclass
class TopologySelectionResult:
    graph: GraphSpec
    geometry: GraphResult
    status: str
    selected_hypothesis_id: str
    best_hypothesis_id: str
    baseline_hypothesis_id: str
    topology_margin_px: float
    candidates: tuple[TopologyCandidate, ...]
    hypotheses: tuple[TopologyHypothesis, ...]
    scores: tuple[TopologyHypothesisScore, ...]
    config: TopologySelectionConfig
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "finite-local-topology-strict-lovo-v2",
            "status": self.status,
            "message": self.message,
            "selected_hypothesis_id": self.selected_hypothesis_id,
            "best_hypothesis_id": self.best_hypothesis_id,
            "baseline_hypothesis_id": self.baseline_hypothesis_id,
            "topology_margin_px": _finite_or_none(self.topology_margin_px),
            "auto_applied": self.selected_hypothesis_id != self.baseline_hypothesis_id,
            "candidate_scope": "finite_local_only",
            "pairing_scope": "four_arm_pairings_are_v1_kbest_paths",
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "hypotheses": [
                {
                    "hypothesis_id": item.hypothesis_id,
                    "candidate_ids": list(item.candidate_ids),
                    "complexity": item.complexity,
                    "proposal_score": item.proposal_score,
                    "description": item.description,
                    "provenance": item.provenance,
                }
                for item in self.hypotheses
            ],
            "scores": [score.to_dict() for score in self.scores],
            "config": {
                "beam_width": self.config.beam_width,
                "max_candidates": self.config.max_candidates,
                "minimum_lovo_folds": self.config.minimum_lovo_folds,
                "curve_samples": self.config.curve_samples,
                "minimum_margin_px": self.config.minimum_margin_px,
                "complexity_penalty_px": self.config.complexity_penalty_px,
                "failed_fold_penalty_px": self.config.failed_fold_penalty_px,
                "fold_max_irls_iterations": self.config.fold_max_irls_iterations,
                "allow_merge_crossing_hypothesis": self.config.allow_merge_crossing_hypothesis,
                "strict_lovo": self.config.strict_lovo,
                "source_sample_scoring": self.config.source_sample_scoring,
                "require_prefrozen_hypotheses": (
                    self.config.require_prefrozen_hypotheses
                ),
                "hyperparameters_frozen": self.config.hyperparameters_frozen,
                "held_out_node_weight_px": self.config.held_out_node_weight_px,
            },
        }


def _edge_lookup(graph: GraphSpec, edge_id: Hashable) -> EdgeSpec:
    exact = [edge for edge in graph.edges if edge.edge_id == edge_id]
    if not exact:
        exact = [edge for edge in graph.edges if str(edge.edge_id) == str(edge_id)]
    if len(exact) != 1:
        raise KeyError(f"edge {edge_id!r} is not uniquely present")
    return exact[0]


def _point_attribute(value: Any, size: int) -> np.ndarray | None:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return None
    if array.shape != (size,):
        raise ValueError("point attribute shape does not match polyline")
    return array


def _polyline_parameter(points: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] <= 1.0e-12:
        return np.linspace(0.0, 1.0, len(points))
    return cumulative / cumulative[-1]


def _sample_polyline(points: np.ndarray, parameter: float) -> np.ndarray:
    source = _polyline_parameter(points)
    unique, indices = np.unique(source, return_index=True)
    values = points[indices]
    if len(unique) == 1:
        return values[0].copy()
    return np.asarray(
        [np.interp(parameter, unique, values[:, axis]) for axis in range(2)]
    )


def _split_array(
    points: np.ndarray, parameter: float
) -> tuple[np.ndarray, np.ndarray, int]:
    source = _polyline_parameter(points)
    split = _sample_polyline(points, parameter)
    insertion = int(np.searchsorted(source, parameter, side="left"))
    before = np.vstack((points[:insertion], split))
    after = np.vstack((split, points[insertion:]))
    if len(before) < 2:
        before = np.vstack((points[0], split))
    if len(after) < 2:
        after = np.vstack((split, points[-1]))
    return before, after, insertion


def _split_attribute(
    value: Any, points: np.ndarray, parameter: float
) -> tuple[Any, Any]:
    array = _point_attribute(value, len(points))
    if array is None:
        return copy.deepcopy(value), copy.deepcopy(value)
    source = _polyline_parameter(points)
    unique, indices = np.unique(source, return_index=True)
    split = float(np.interp(parameter, unique, array[indices]))
    insertion = int(np.searchsorted(source, parameter, side="left"))
    return (
        np.concatenate((array[:insertion], [split])),
        np.concatenate(([split], array[insertion:])),
    )


def _split_intervals(
    intervals: Sequence[tuple[float, float]] | None, parameter: float
) -> tuple[
    tuple[tuple[float, float], ...] | None, tuple[tuple[float, float], ...] | None
]:
    if intervals is None:
        return None, None
    left, right = [], []
    for lo, hi in intervals:
        left_lo, left_hi = max(0.0, lo), min(parameter, hi)
        if left_hi > left_lo + 1.0e-12:
            left.append((left_lo / parameter, left_hi / parameter))
        right_lo, right_hi = max(parameter, lo), min(1.0, hi)
        if right_hi > right_lo + 1.0e-12:
            scale = 1.0 - parameter
            right.append(
                ((right_lo - parameter) / scale, (right_hi - parameter) / scale)
            )
    return tuple(left), tuple(right)


def _split_observation(
    observation: EdgeObservation, parameter: float
) -> tuple[EdgeObservation, EdgeObservation]:
    if observation.fixed_curve_parameters is not None:
        if not 0 < parameter < 1:
            raise ValueError(
                "partial-source split must lie strictly inside the curve domain"
            )
        s = observation.fixed_curve_parameters
        visible = _split_intervals(observation.visible_intervals, parameter)
        prior = _split_intervals(observation.visibility_prior_intervals, parameter)
        pieces = []
        for side, mask in enumerate((s < parameter, s >= parameter)):
            indices = np.flatnonzero(mask)
            if len(indices) < 2:
                raise ValueError(
                    "partial-source split lacks two source samples on each side"
                )

            # Called only within this loop iteration.
            def attribute(name):
                a = np.asarray(getattr(observation, name))
                return float(a) if a.ndim == 0 else a[indices]  # noqa: B023

            lo, scale = (0.0, parameter) if side == 0 else (parameter, 1 - parameter)
            pieces.append(
                EdgeObservation(
                    observation.polyline[indices],
                    confidence=attribute("confidence"),
                    sigma_px=attribute("sigma_px"),
                    presence_score=attribute("presence_score"),
                    visible_intervals=visible[side] or (),
                    visibility_prior_intervals=prior[side],
                    fixed_curve_parameters=(s[indices] - lo) / scale,
                    fit_mask=None
                    if observation.fit_mask is None
                    else observation.fit_mask[indices],
                )
            )
        return tuple(pieces)
    points = observation.polyline
    before, after, _ = _split_array(points, parameter)
    confidence = _split_attribute(observation.confidence, points, parameter)
    sigma = _split_attribute(observation.sigma_px, points, parameter)
    presence = _split_attribute(observation.presence_score, points, parameter)
    visible = _split_intervals(observation.visible_intervals, parameter)
    prior = _split_intervals(observation.visibility_prior_intervals, parameter)
    return (
        EdgeObservation(
            before,
            confidence=confidence[0],
            sigma_px=sigma[0],
            presence_score=presence[0],
            visible_intervals=visible[0] or (),
            visibility_prior_intervals=prior[0],
        ),
        EdgeObservation(
            after,
            confidence=confidence[1],
            sigma_px=sigma[1],
            presence_score=presence[1],
            visible_intervals=visible[1] or (),
            visibility_prior_intervals=prior[1],
        ),
    )


def _junction_observations(
    graph: GraphSpec, candidate: TopologyCandidate
) -> dict[Hashable, np.ndarray]:
    output = {}
    for view_id in graph.views:
        samples = []
        for edge_id in candidate.edge_ids:
            edge = _edge_lookup(graph, edge_id)
            observation = edge.observations.get(view_id)
            if observation is None:
                continue
            raw = candidate.edge_parameters[edge_id]
            parameter = float(raw[0] if isinstance(raw, (tuple, list)) else raw)
            samples.append(_sample_polyline(observation.polyline, parameter))
        if samples:
            output[view_id] = np.mean(samples, axis=0)
    return output


def _unique_id(existing: set[Hashable], base: str) -> str:
    candidate = base
    index = 1
    while candidate in existing or any(str(item) == candidate for item in existing):
        candidate = f"{base}_{index}"
        index += 1
    return candidate


def apply_topology_candidate(
    graph: GraphSpec,
    candidate: TopologyCandidate,
    *,
    merge_crossing: bool = False,
) -> GraphSpec:
    """Return a transformed copy for one explicit finite hypothesis."""

    if candidate.kind == "crossing" and not merge_crossing:
        return copy.deepcopy(graph)
    if candidate.kind not in {"loop", "junction", "crossing"}:
        raise ValueError(f"unsupported topology candidate kind {candidate.kind!r}")

    working = copy.deepcopy(graph)
    if candidate.kind == "loop":
        edge = _edge_lookup(working, candidate.edge_ids[0])
        if edge.periodic:
            return working
        nodes = dict(working.nodes)
        seam_id = edge.start_node_id
        start = nodes[edge.start_node_id]
        end = nodes[edge.end_node_id]
        observations = {}
        for view_id in (
            set(edge.observations) | set(start.observations) | set(end.observations)
        ):
            samples = []
            if view_id in edge.observations:
                polyline = edge.observations[view_id].polyline
                samples.extend((polyline[0], polyline[-1]))
            if view_id in start.observations:
                samples.append(start.observations[view_id])
            if view_id in end.observations:
                samples.append(end.observations[view_id])
            if samples:
                observations[view_id] = np.mean(samples, axis=0)
        nodes[seam_id] = NodeSpec(
            seam_id, kind="virtual_seam", observations=observations
        )
        edges = [
            replace(item, end_node_id=seam_id, periodic=True)
            if item.edge_id == edge.edge_id
            else item
            for item in working.edges
        ]
        if edge.end_node_id != seam_id and not any(
            item.start_node_id == edge.end_node_id
            or item.end_node_id == edge.end_node_id
            for item in edges
        ):
            nodes.pop(edge.end_node_id, None)
        return GraphSpec(
            working.views,
            nodes,
            edges,
            working.reference_view_id,
            topology_version=f"{working.topology_version}+{candidate.candidate_id}",
        )

    junction_id = _unique_id(
        set(working.nodes),
        "v2_node_"
        + "".join(
            character if character.isalnum() else "_"
            for character in candidate.candidate_id
        ),
    )
    nodes = dict(working.nodes)
    nodes[junction_id] = NodeSpec(
        junction_id,
        kind="junction",
        observations=_junction_observations(working, candidate),
    )
    target_ids = set(candidate.edge_ids)
    output_edges: list[EdgeSpec] = []
    for edge in working.edges:
        if edge.edge_id not in target_ids and str(edge.edge_id) not in {
            str(x) for x in target_ids
        }:
            output_edges.append(edge)
            continue
        raw_parameter = candidate.edge_parameters.get(edge.edge_id)
        if raw_parameter is None:
            raw_parameter = next(
                value
                for key, value in candidate.edge_parameters.items()
                if str(key) == str(edge.edge_id)
            )
        parameter = float(raw_parameter)
        if parameter <= 0.08:
            output_edges.append(replace(edge, start_node_id=junction_id))
        elif parameter >= 0.92:
            output_edges.append(replace(edge, end_node_id=junction_id))
        else:
            left_observations, right_observations = {}, {}
            for view_id, observation in edge.observations.items():
                left_observations[view_id], right_observations[view_id] = (
                    _split_observation(observation, parameter)
                )
            left_controls = max(4, int(round(edge.n_control_points * parameter)) + 1)
            right_controls = max(
                4, int(round(edge.n_control_points * (1.0 - parameter))) + 1
            )
            left_id = _unique_id(
                {item.edge_id for item in output_edges}
                | {item.edge_id for item in working.edges},
                f"{edge.edge_id}::v2a",
            )
            right_id = _unique_id(
                {item.edge_id for item in output_edges}
                | {item.edge_id for item in working.edges}
                | {left_id},
                f"{edge.edge_id}::v2b",
            )
            output_edges.extend(
                (
                    EdgeSpec(
                        left_id,
                        edge.start_node_id,
                        junction_id,
                        left_observations,
                        periodic=False,
                        n_control_points=left_controls,
                    ),
                    EdgeSpec(
                        right_id,
                        junction_id,
                        edge.end_node_id,
                        right_observations,
                        periodic=False,
                        n_control_points=right_controls,
                    ),
                )
            )
    incident = {node_id: 0 for node_id in nodes}
    for edge in output_edges:
        incident[edge.start_node_id] = incident.get(edge.start_node_id, 0) + 1
        incident[edge.end_node_id] = incident.get(edge.end_node_id, 0) + 1
    nodes = {
        node_id: node
        for node_id, node in nodes.items()
        if incident.get(node_id, 0) > 0 or node.observations
    }
    return GraphSpec(
        working.views,
        nodes,
        output_edges,
        working.reference_view_id,
        topology_version=f"{working.topology_version}+{candidate.candidate_id}",
    )


def generate_topology_hypotheses(
    graph: GraphSpec,
    candidates: Sequence[TopologyCandidate],
    *,
    config: TopologySelectionConfig = TopologySelectionConfig(),
    hypothesis_provenance: str = "exploratory_full_data",
) -> tuple[TopologyHypothesis, ...]:
    """Build a small deterministic beam of non-conflicting local edits."""

    eligible = [
        candidate
        for candidate in candidates
        if candidate.kind != "crossing" or config.allow_merge_crossing_hypothesis
    ]
    eligible = sorted(eligible, key=lambda item: (-item.confidence, item.candidate_id))[
        : config.max_candidates
    ]
    states: set[tuple[int, ...]] = {()}
    frontier = {()}
    for index, candidate in enumerate(eligible):
        additions = set()
        for state in frontier | states:
            used = {
                edge_id for selected in state for edge_id in eligible[selected].edge_ids
            }
            if not used.intersection(candidate.edge_ids):
                additions.add(tuple(sorted(state + (index,))))
        states.update(additions)
        frontier = additions
        ranked = sorted(
            states,
            key=lambda state: (
                -sum(eligible[item].confidence for item in state),
                len(state),
                state,
            ),
        )
        # Keep baseline regardless of proposal score.
        states = set(
            [()] + [state for state in ranked if state][: config.beam_width - 1]
        )

    hypotheses = []
    for state in sorted(
        states,
        key=lambda item: (
            len(item),
            tuple(eligible[index].candidate_id for index in item),
        ),
    ):
        transformed = copy.deepcopy(graph)
        selected = [eligible[index] for index in state]
        for candidate in selected:
            transformed = apply_topology_candidate(
                transformed,
                candidate,
                merge_crossing=candidate.kind == "crossing",
            )
        candidate_ids = tuple(candidate.candidate_id for candidate in selected)
        hypothesis_id = (
            "baseline" if not candidate_ids else "apply:" + "+".join(candidate_ids)
        )
        description = (
            "keep supplied topology"
            if not selected
            else "apply finite local edits: " + ", ".join(candidate_ids)
        )
        hypotheses.append(
            TopologyHypothesis(
                hypothesis_id,
                candidate_ids,
                transformed,
                proposal_score=sum(candidate.confidence for candidate in selected),
                description=description,
                provenance=hypothesis_provenance,
            )
        )
    return tuple(hypotheses)


def _held_in_graph(graph: GraphSpec, held_view_id: Hashable) -> GraphSpec | None:
    edges = []
    for edge in graph.edges:
        observations = {
            view_id: copy.deepcopy(observation)
            for view_id, observation in edge.observations.items()
            if view_id != held_view_id
        }
        if len(observations) < 2:
            return None
        edges.append(replace(edge, observations=observations))
    nodes = {
        node_id: replace(
            node,
            observations={
                view_id: xy.copy()
                for view_id, xy in node.observations.items()
                if view_id != held_view_id
            },
        )
        for node_id, node in graph.nodes.items()
    }
    return GraphSpec(
        copy.deepcopy(graph.views),
        nodes,
        edges,
        graph.reference_view_id,
        topology_version=graph.topology_version,
    )


def _score_held_view(
    graph: GraphSpec,
    result: GraphResult,
    view_id: Hashable,
    curve_samples: int,
    source_sample_scoring: bool = False,
) -> tuple[float, float, int]:
    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    rmses, hd95s = [], []
    source_residuals = {}
    for edge in graph.edges:
        observation = edge.observations.get(view_id)
        controls = result.edge_control_points.get(edge.edge_id)
        if observation is None or controls is None:
            continue
        if source_sample_scoring:
            if observation.fixed_curve_parameters is not None:
                indices = _fixed_observation_indices(observation)
                parameter = observation.fixed_curve_parameters[indices]
            else:
                count = len(observation.polyline)
                confidence = np.broadcast_to(observation.confidence, (count,))
                presence = np.broadcast_to(observation.presence_score, (count,))
                indices = np.flatnonzero((confidence > 0) & (presence > 0))
                parameter = np.linspace(0, 1, curve_samples, endpoint=not edge.periodic)
            if not len(indices):
                continue
            predicted = project_points(
                evaluate_edge(controls, parameter, edge.periodic),
                graph.views[view_id],
                reference_tilt,
                result.calibration.get(view_id, {}),
            )
            source = observation.polyline[indices]
            distance = (
                np.linalg.norm(predicted - source, axis=1)
                if observation.fixed_curve_parameters is not None
                else cKDTree(predicted).query(source)[0]
            )
            for xy, residual in zip(source, distance):
                # A split boundary can occur in two incident edges. It owns one
                # target; retain the worst residual and count its pixel once.
                key = tuple(xy)
                source_residuals[key] = max(
                    source_residuals.get(key, 0.0), float(residual)
                )
            rmses.append(float(np.sqrt(np.mean(distance**2))))
            continue
        if observation.fixed_curve_parameters is not None:
            indices = _fixed_observation_indices(observation)
            if not len(indices):
                continue
            predicted = project_points(
                evaluate_edge(
                    controls, observation.fixed_curve_parameters[indices], edge.periodic
                ),
                graph.views[view_id],
                reference_tilt,
                result.calibration.get(view_id, {}),
            )
            distance = np.linalg.norm(predicted - observation.polyline[indices], axis=1)
            rmses.append(float(np.sqrt(np.mean(distance**2))))
            hd95s.append(float(np.percentile(distance, 95)))
            continue
        parameter = np.linspace(0.0, 1.0, curve_samples, endpoint=not edge.periodic)
        points3d = evaluate_edge(controls, parameter, periodic=edge.periodic)
        predicted = project_points(
            points3d,
            graph.views[view_id],
            reference_tilt,
            result.calibration.get(view_id, {}),
        )
        rmse, hd95 = symmetric_curve_distance(
            predicted, observation.polyline, n_samples=curve_samples
        )
        rmses.append(rmse)
        hd95s.append(hd95)
    if source_sample_scoring and source_residuals:
        values = np.asarray(list(source_residuals.values()))
        return (
            float(np.sqrt(np.mean(values**2))),
            float(np.percentile(values, 95)),
            len(rmses),
        )
    if not rmses:
        return math.inf, math.inf, 0
    return float(np.mean(rmses)), float(np.mean(hd95s)), len(rmses)


def _score_held_nodes(
    hypothesis: TopologyHypothesis,
    result: GraphResult,
    view_id: Hashable,
) -> tuple[float, int, bool]:
    """Score independent physical-node targets excluded from fold training.

    ``required`` is true when this held-out view has at least one declared
    target. A shared hypothesis usually predicts one node; its split
    counterfactual predicts every independent incident endpoint against the
    same target. The score is used for validation only and does not enter the
    held-in fit.
    """

    values = []
    required = False
    reference_tilt = hypothesis.graph.views[hypothesis.graph.reference_view_id].tilt_deg
    for validation in hypothesis.held_out_node_validations:
        target = validation.observations.get(view_id)
        if target is None:
            continue
        required = True
        predictions = []
        for node_id in validation.predicted_node_ids:
            point = result.nodes3d.get(node_id)
            if point is None or not np.all(np.isfinite(point)):
                continue
            predictions.append(
                project_points(
                    np.asarray(point, dtype=np.float64)[None, :],
                    hypothesis.graph.views[view_id],
                    reference_tilt,
                    result.calibration.get(view_id, {}),
                )[0]
            )
        if len(predictions) != len(validation.predicted_node_ids):
            continue
        sigma = validation.sigma_px_by_view[view_id]
        residual = (
            np.linalg.norm(
                np.asarray(predictions) - np.asarray(target)[None, :], axis=1
            )
            / sigma
        )
        values.append(float(np.sqrt(np.mean(residual**2))))
    if not values:
        return math.inf if required else math.nan, 0, required
    return float(np.mean(values)), len(values), required


def score_topology_hypothesis(
    hypothesis: TopologyHypothesis,
    *,
    config: TopologySelectionConfig = TopologySelectionConfig(),
    solver_options: Mapping[str, Any] | None = None,
) -> tuple[TopologyHypothesisScore, GraphResult]:
    """Strict LOVO fit/score for one already frozen local hypothesis."""

    options = dict(solver_options or {})
    options.setdefault("calibrate", False)
    full = fit_continuous_curve_graph(hypothesis.graph, **options)
    allowed_prefrozen_provenance = {
        "prefrozen_external",
        "prefrozen_graph_topology",
        "training_only_per_fold",
    }
    strict_provenance_ok = (
        not config.require_prefrozen_hypotheses
        or hypothesis.provenance in allowed_prefrozen_provenance
    )
    strict_hyperparameters_ok = not config.strict_lovo or config.hyperparameters_frozen
    # Visibility and calibration are frozen for the LOVO comparison so that a
    # fold-specific nuisance state cannot absorb the held-out topology error.
    # They may be re-enabled in the final selected fit.
    fold_options = dict(options)
    fold_options["calibrate"] = False
    fold_options["infer_visibility"] = False
    fold_options["max_irls_iterations"] = max(
        int(fold_options.get("max_irls_iterations", 8)),
        config.fold_max_irls_iterations,
    )
    folds = []
    observed_view_ids = tuple(
        view_id
        for view_id in sorted(hypothesis.graph.views, key=repr)
        if any(view_id in edge.observations for edge in hypothesis.graph.edges)
    )
    for view_id in sorted(hypothesis.graph.views, key=repr):
        if not any(view_id in edge.observations for edge in hypothesis.graph.edges):
            continue
        held_graph = _held_in_graph(hypothesis.graph, view_id)
        if held_graph is None:
            folds.append(
                TopologyFoldScore(
                    view_id,
                    "INSUFFICIENT_HELD_IN_VIEWS",
                    math.inf,
                    math.inf,
                    0,
                    training_view_ids=tuple(
                        item for item in observed_view_ids if item != view_id
                    ),
                    held_view_excluded_from_edges=True,
                    held_view_excluded_from_nodes=True,
                    hypothesis_provenance=hypothesis.provenance,
                    hyperparameters_frozen=config.hyperparameters_frozen,
                )
            )
            continue
        training_view_ids = tuple(
            item
            for item in held_graph.views
            if any(item in edge.observations for edge in held_graph.edges)
        )
        held_edges_excluded = all(
            view_id not in edge.observations for edge in held_graph.edges
        )
        held_nodes_excluded = all(
            view_id not in node.observations for node in held_graph.nodes.values()
        )
        fit = fit_continuous_curve_graph(held_graph, **fold_options)
        if fit.status not in _GEOMETRY_SUCCESS:
            folds.append(
                TopologyFoldScore(
                    view_id,
                    fit.status,
                    math.inf,
                    math.inf,
                    0,
                    training_view_ids=training_view_ids,
                    held_view_excluded_from_edges=held_edges_excluded,
                    held_view_excluded_from_nodes=held_nodes_excluded,
                    hypothesis_provenance=hypothesis.provenance,
                    hyperparameters_frozen=config.hyperparameters_frozen,
                )
            )
            continue
        rmse, hd95, count = _score_held_view(
            hypothesis.graph,
            fit,
            view_id,
            config.curve_samples,
            config.source_sample_scoring,
        )
        node_rmse, node_count, node_required = _score_held_nodes(
            hypothesis, fit, view_id
        )
        folds.append(
            TopologyFoldScore(
                view_id,
                (
                    "NODE_VALIDATION_UNAVAILABLE"
                    if node_required and node_count == 0
                    else "ok"
                ),
                rmse,
                hd95,
                count,
                training_view_ids=training_view_ids,
                held_view_excluded_from_edges=held_edges_excluded,
                held_view_excluded_from_nodes=held_nodes_excluded,
                hypothesis_provenance=hypothesis.provenance,
                hyperparameters_frozen=config.hyperparameters_frozen,
                node_rmse_sigma=node_rmse,
                n_scored_node_groups=node_count,
            )
        )
    valid_folds = [
        fold for fold in folds if fold.status == "ok" and math.isfinite(fold.rmse_px)
    ]
    complexity = config.complexity_penalty_px * hypothesis.complexity
    leakage_safe = all(
        fold.held_view_excluded_from_edges and fold.held_view_excluded_from_nodes
        for fold in folds
    )
    unidentifiable = len(observed_view_ids) < 3 or any(
        fold.status
        in {
            "INSUFFICIENT_HELD_IN_VIEWS",
            "near_degenerate",
        }
        for fold in folds
    )
    valid = (
        full.status in _GEOMETRY_SUCCESS
        and len(valid_folds) >= config.minimum_lovo_folds
        and len(valid_folds) == len(folds)
        and leakage_safe
        and strict_provenance_ok
        and strict_hyperparameters_ok
    )
    if valid:
        mean_rmse = float(np.mean([fold.rmse_px for fold in valid_folds]))
        max_rmse = float(np.max([fold.rmse_px for fold in valid_folds]))
        mean_hd95 = float(np.mean([fold.hd95_px for fold in valid_folds]))
        node_folds = [
            fold.node_rmse_sigma
            for fold in valid_folds
            if fold.n_scored_node_groups > 0 and math.isfinite(fold.node_rmse_sigma)
        ]
        mean_node_rmse = float(np.mean(node_folds)) if node_folds else math.nan
        objective = (
            mean_rmse
            + complexity
            + (
                config.held_out_node_weight_px * mean_node_rmse
                if math.isfinite(mean_node_rmse)
                else 0.0
            )
        )
        status = "VALID"
    else:
        finite = [fold.rmse_px for fold in valid_folds]
        mean_rmse = float(np.mean(finite)) if finite else math.inf
        max_rmse = float(np.max(finite)) if finite else math.inf
        mean_hd95 = (
            float(np.mean([fold.hd95_px for fold in valid_folds]))
            if valid_folds
            else math.inf
        )
        failed = max(1, len(folds) - len(valid_folds))
        node_folds = [
            fold.node_rmse_sigma
            for fold in valid_folds
            if fold.n_scored_node_groups > 0 and math.isfinite(fold.node_rmse_sigma)
        ]
        mean_node_rmse = float(np.mean(node_folds)) if node_folds else math.nan
        objective = (
            config.failed_fold_penalty_px * failed
            + (mean_rmse if math.isfinite(mean_rmse) else config.failed_fold_penalty_px)
            + complexity
            + (
                config.held_out_node_weight_px * mean_node_rmse
                if math.isfinite(mean_node_rmse)
                else 0.0
            )
        )
        if (
            not strict_provenance_ok
            or not strict_hyperparameters_ok
            or not leakage_safe
        ):
            status = "LOVO_LEAKAGE_RISK"
        elif unidentifiable:
            status = "TOPOLOGY_UNIDENTIFIABLE"
        else:
            status = "INVALID"
    return TopologyHypothesisScore(
        hypothesis.hypothesis_id,
        hypothesis.candidate_ids,
        status,
        objective,
        mean_rmse,
        max_rmse,
        mean_hd95,
        complexity,
        full.status,
        tuple(folds),
        lovo_node_rmse_mean_sigma=mean_node_rmse,
        n_node_validation_folds=len(node_folds),
    ), full


def select_local_topology(
    graph: GraphSpec,
    *,
    candidates: Sequence[TopologyCandidate] | None = None,
    config: TopologySelectionConfig = TopologySelectionConfig(),
    solver_options: Mapping[str, Any] | None = None,
) -> TopologySelectionResult:
    """Run candidate generation, beam scoring and margin-gated selection."""

    initial = fit_continuous_curve_graph(graph, **dict(solver_options or {}))
    candidates_were_prefrozen = candidates is not None
    if candidates is None:
        candidates = propose_topology_candidates(
            graph,
            result=initial if initial.status in _GEOMETRY_SUCCESS else None,
            config=config.candidate,
        )
    candidate_tuple = tuple(candidates)
    hypotheses = generate_topology_hypotheses(
        graph,
        candidate_tuple,
        config=config,
        hypothesis_provenance=(
            "prefrozen_external"
            if candidates_were_prefrozen and config.require_prefrozen_hypotheses
            else "exploratory_full_data"
        ),
    )
    scored = []
    full_results = {}
    for hypothesis in hypotheses:
        score, full = score_topology_hypothesis(
            hypothesis, config=config, solver_options=solver_options
        )
        scored.append(score)
        full_results[hypothesis.hypothesis_id] = full
    ranked = sorted(scored, key=lambda item: (item.objective_px, item.hypothesis_id))
    best = ranked[0]
    margin = ranked[1].objective_px - best.objective_px if len(ranked) > 1 else math.inf
    baseline_id = "baseline"
    accepted = best.valid and (len(ranked) == 1 or margin >= config.minimum_margin_px)
    if accepted:
        selected_id = best.hypothesis_id
        status = "SUCCESS"
        message = "best finite topology hypothesis passed strict LOVO margin"
    else:
        selected_id = baseline_id
        if best.valid:
            status = "AMBIGUOUS_TOPOLOGY"
            message = "topology margin below threshold; supplied topology retained"
        elif any(item.status == "LOVO_LEAKAGE_RISK" for item in ranked):
            status = "LOVO_LEAKAGE_RISK"
            message = "strict LOVO provenance/hyperparameter exclusion gate failed"
        elif any(item.status == "TOPOLOGY_UNIDENTIFIABLE" for item in ranked):
            status = "TOPOLOGY_UNIDENTIFIABLE"
            message = "held-in viewing geometry cannot identify the topology"
        else:
            status = "TOPOLOGY_SCORING_FAILED"
            message = "no finite topology hypothesis passed all strict LOVO folds"
    selected_hypothesis = next(
        item for item in hypotheses if item.hypothesis_id == selected_id
    )
    geometry = full_results[selected_id]
    geometry.diagnostics["topology_selection"] = {
        "status": status,
        "best_hypothesis_id": best.hypothesis_id,
        "selected_hypothesis_id": selected_id,
        "topology_margin_px": margin,
    }
    return TopologySelectionResult(
        graph=selected_hypothesis.graph,
        geometry=geometry,
        status=status,
        selected_hypothesis_id=selected_id,
        best_hypothesis_id=best.hypothesis_id,
        baseline_hypothesis_id=baseline_id,
        topology_margin_px=margin,
        candidates=candidate_tuple,
        hypotheses=hypotheses,
        scores=tuple(ranked),
        config=config,
        message=message,
    )
