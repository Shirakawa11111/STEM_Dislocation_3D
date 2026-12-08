"""Counterfactual 3-D validation of provisional shared junctions.

Multi-view persistence is a useful screen, but two independent dislocations
can remain close over a narrow tilt range.  This module removes each shared
junction constraint, triangulates every incident half-edge independently from
the already selected image evidence, and measures whether the independent 3-D
endpoints still meet.  It therefore tests the junction instead of merely
checking that the constrained fit closes by construction.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .continuous_curve_graph import (
    EdgeSpec,
    GraphResult,
    GraphSpec,
    NodeSpec,
    fit_continuous_curve_graph_componentwise,
)
from .topology_candidates import TopologyCandidateConfig
from .topology_selection import (
    HeldOutNodeValidation,
    TopologyHypothesis,
    TopologyHypothesisScore,
    TopologySelectionConfig,
    score_topology_hypothesis,
)


@dataclass(frozen=True)
class JunctionSplitConfig:
    min_incident_edges: int = 3
    maximum_independent_gap_px: float = 12.0

    def __post_init__(self) -> None:
        if self.min_incident_edges < 2:
            raise ValueError("min_incident_edges must be at least two")
        if self.maximum_independent_gap_px <= 0.0:
            raise ValueError("maximum_independent_gap_px must be positive")


@dataclass(frozen=True)
class SplitIncidence:
    original_node_id: Hashable
    edge_id: Hashable
    endpoint: str
    split_node_id: Hashable

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_node_id": str(self.original_node_id),
            "edge_id": str(self.edge_id),
            "endpoint": self.endpoint,
            "split_node_id": str(self.split_node_id),
        }


@dataclass(frozen=True)
class JunctionSplitScore:
    node_id: Hashable
    incident_edge_ids: tuple[Hashable, ...]
    independent_positions_3d: Mapping[str, Sequence[float]]
    centroid_3d: Sequence[float]
    maximum_pairwise_gap_px: float
    rms_centroid_gap_px: float
    keep_shared: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": str(self.node_id),
            "incident_edge_ids": [str(item) for item in self.incident_edge_ids],
            "independent_positions_3d": {
                key: list(value) for key, value in self.independent_positions_3d.items()
            },
            "centroid_3d": list(self.centroid_3d),
            "maximum_pairwise_gap_px": float(self.maximum_pairwise_gap_px),
            "rms_centroid_gap_px": float(self.rms_centroid_gap_px),
            "keep_shared": bool(self.keep_shared),
        }


@dataclass(frozen=True)
class JunctionSplitAudit:
    status: str
    split_graph: GraphSpec
    split_geometry: GraphResult
    scores: tuple[JunctionSplitScore, ...]
    incidences: tuple[SplitIncidence, ...]
    config: JunctionSplitConfig

    @property
    def rejected_node_ids(self) -> tuple[Hashable, ...]:
        return tuple(item.node_id for item in self.scores if not item.keep_shared)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "counterfactual-independent-endpoint-triangulation",
            "status": self.status,
            "config": {
                "min_incident_edges": self.config.min_incident_edges,
                "maximum_independent_gap_px": (self.config.maximum_independent_gap_px),
            },
            "scores": [item.to_dict() for item in self.scores],
            "rejected_node_ids": [str(item) for item in self.rejected_node_ids],
            "split_geometry_status": self.split_geometry.status,
        }


@dataclass(frozen=True)
class JunctionLovoConfig:
    minimum_margin_px: float = 0.25
    minimum_margin_sigma: float = 0.5
    minimum_shared_margin_sigma: float | None = None
    minimum_split_margin_sigma: float | None = None
    use_noise_normalized_margin: bool = True
    frozen_noise_sigma_px: float | None = None
    maximum_shared_lovo_mean_px: float = 12.0
    maximum_shared_lovo_max_px: float = 30.0
    maximum_split_lovo_mean_px: float = 12.0
    maximum_split_lovo_max_px: float = 30.0
    minimum_lovo_folds: int = 5
    curve_samples: int = 121
    fold_max_irls_iterations: int = 128
    held_out_node_weight_px: float = 0.0

    def __post_init__(self) -> None:
        if self.minimum_margin_px < 0.0 or self.minimum_margin_sigma < 0.0:
            raise ValueError("LOVO margins must be nonnegative")
        if (
            self.minimum_shared_margin_sigma is not None
            and self.minimum_shared_margin_sigma < 0.0
        ):
            raise ValueError("shared LOVO margin must be nonnegative")
        if (
            self.minimum_split_margin_sigma is not None
            and self.minimum_split_margin_sigma < 0.0
        ):
            raise ValueError("split LOVO margin must be nonnegative")
        if self.frozen_noise_sigma_px is not None and self.frozen_noise_sigma_px <= 0.0:
            raise ValueError("frozen noise sigma must be positive")
        if self.minimum_lovo_folds < 3:
            raise ValueError("strict topology LOVO requires at least three folds")
        if self.held_out_node_weight_px < 0.0:
            raise ValueError("held-out node weight must be nonnegative")
        if (
            min(
                self.maximum_shared_lovo_mean_px,
                self.maximum_shared_lovo_max_px,
                self.maximum_split_lovo_mean_px,
                self.maximum_split_lovo_max_px,
            )
            <= 0.0
        ):
            raise ValueError("absolute topology fit gates must be positive")


@dataclass(frozen=True)
class PhysicalNodeTargetGroup:
    """One held-out physical target shared by selected incident half-edges.

    A true junction declares one group containing all incident edges. A false
    shared node declares one group per independent physical line. The target
    observations are validation-only and never enter a held-in fold fit.
    """

    validation_id: str
    observations: Mapping[Hashable, Sequence[float]]
    sigma_px_by_view: Mapping[Hashable, float]
    incident_edge_ids: tuple[Hashable, ...]

    def __post_init__(self) -> None:
        if not self.validation_id:
            raise ValueError("physical-node target validation_id is required")
        if not self.incident_edge_ids:
            raise ValueError("physical-node target needs incident edge IDs")
        cleaned = {
            view_id: np.asarray(xy, dtype=np.float64)
            for view_id, xy in self.observations.items()
        }
        if not cleaned or any(
            xy.shape != (2,) or not np.all(np.isfinite(xy)) for xy in cleaned.values()
        ):
            raise ValueError(
                "physical-node target observations must be finite 2-vectors"
            )
        sigma = {
            view_id: float(value) for view_id, value in self.sigma_px_by_view.items()
        }
        if set(sigma) != set(cleaned):
            raise ValueError("physical-node target sigma views must match observations")
        if any(not np.isfinite(value) or value <= 0.0 for value in sigma.values()):
            raise ValueError("physical-node target sigmas must be positive and finite")
        object.__setattr__(self, "observations", cleaned)
        object.__setattr__(self, "sigma_px_by_view", sigma)


@dataclass(frozen=True)
class JunctionLovoScore:
    node_id: Hashable
    incident_edge_ids: tuple[Hashable, ...]
    decision: str
    split_minus_shared_objective_px: float
    noise_sigma_px: float
    split_minus_shared_objective_sigma: float
    shared: TopologyHypothesisScore
    split: TopologyHypothesisScore

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": str(self.node_id),
            "incident_edge_ids": [str(item) for item in self.incident_edge_ids],
            "decision": self.decision,
            "split_minus_shared_objective_px": float(
                self.split_minus_shared_objective_px
            ),
            "noise_sigma_px": float(self.noise_sigma_px),
            "split_minus_shared_objective_sigma": float(
                self.split_minus_shared_objective_sigma
            ),
            "shared": self.shared.to_dict(),
            "split": self.split.to_dict(),
        }


def _classify_lovo(
    shared: TopologyHypothesisScore,
    split: TopologyHypothesisScore,
    config: JunctionLovoConfig,
    noise_sigma_px: float = 1.0,
) -> str:
    if shared.status == "LOVO_LEAKAGE_RISK" or split.status == "LOVO_LEAKAGE_RISK":
        return "LOVO_LEAKAGE_RISK"
    if (
        shared.status == "TOPOLOGY_UNIDENTIFIABLE"
        or split.status == "TOPOLOGY_UNIDENTIFIABLE"
    ):
        return "TOPOLOGY_UNIDENTIFIABLE"
    delta = split.objective_px - shared.objective_px
    score = delta / max(float(noise_sigma_px), 1.0e-12)
    if config.use_noise_normalized_margin:
        value = score
        shared_threshold = (
            config.minimum_margin_sigma
            if config.minimum_shared_margin_sigma is None
            else config.minimum_shared_margin_sigma
        )
        split_threshold = (
            config.minimum_margin_sigma
            if config.minimum_split_margin_sigma is None
            else config.minimum_split_margin_sigma
        )
    else:
        value = delta
        shared_threshold = split_threshold = config.minimum_margin_px
    shared_acceptable = bool(
        shared.valid
        and shared.lovo_rmse_mean_px <= config.maximum_shared_lovo_mean_px
        and shared.lovo_rmse_max_px <= config.maximum_shared_lovo_max_px
    )
    split_acceptable = bool(
        split.valid
        and split.lovo_rmse_mean_px <= config.maximum_split_lovo_mean_px
        and split.lovo_rmse_max_px <= config.maximum_split_lovo_max_px
    )
    if not shared_acceptable:
        if split_acceptable and value <= -split_threshold:
            return "SPLIT_SUPPORTED"
        return "INSUFFICIENT_TOPOLOGY_FIT"
    if not split.valid:
        return "TOPOLOGY_UNIDENTIFIABLE"
    if value >= shared_threshold:
        return "CONFIRMED_SHARED"
    if value <= -split_threshold:
        return "SPLIT_SUPPORTED"
    return "AMBIGUOUS_REVIEW"


def _junction_noise_sigma(
    incident_edges: Sequence[tuple[EdgeSpec, str]],
    config: JunctionLovoConfig,
) -> float:
    if config.frozen_noise_sigma_px is not None:
        return float(config.frozen_noise_sigma_px)
    values = []
    for edge, endpoint in incident_edges:
        for observation in edge.observations.values():
            raw = np.asarray(observation.sigma_px, dtype=np.float64)
            value = (
                float(raw)
                if raw.ndim == 0
                else float(raw[0 if endpoint == "start" else -1])
            )
            if np.isfinite(value) and value > 0.0:
                values.append(value)
    return float(np.median(values)) if values else 1.0


def _node_sigma_by_view(node: NodeSpec) -> dict[Hashable, float]:
    raw = node.observation_sigma_px
    if isinstance(raw, Mapping):
        return {view_id: float(raw.get(view_id, 1.0)) for view_id in node.observations}
    return {view_id: float(raw) for view_id in node.observations}


def _incident_edges(graph: GraphSpec) -> dict[Hashable, list[tuple[EdgeSpec, str]]]:
    output: dict[Hashable, list[tuple[EdgeSpec, str]]] = {}
    for edge in graph.edges:
        if edge.periodic:
            continue
        output.setdefault(edge.start_node_id, []).append((edge, "start"))
        output.setdefault(edge.end_node_id, []).append((edge, "end"))
    return output


def split_shared_junctions(
    graph: GraphSpec,
    *,
    node_ids: Sequence[Hashable] | None = None,
    min_incident_edges: int = 3,
) -> tuple[GraphSpec, tuple[SplitIncidence, ...]]:
    """Return a graph where selected shared junctions have independent ends."""

    if min_incident_edges < 2:
        raise ValueError("min_incident_edges must be at least two")
    incident = _incident_edges(graph)
    requested = None if node_ids is None else set(node_ids)
    selected = {
        node_id
        for node_id, uses in incident.items()
        if len(uses) >= min_incident_edges
        and graph.nodes[node_id].kind == "junction"
        and (requested is None or node_id in requested)
    }
    nodes = dict(graph.nodes)
    replacements: dict[tuple[Hashable, str], Hashable] = {}
    incidences: list[SplitIncidence] = []
    for node_id in sorted(selected, key=repr):
        for serial, (edge, endpoint) in enumerate(incident[node_id]):
            split_id = f"split:{node_id}:{edge.edge_id}:{endpoint}:{serial}"
            observations = {
                view_id: observation.polyline[0 if endpoint == "start" else -1].copy()
                for view_id, observation in edge.observations.items()
            }
            nodes[split_id] = NodeSpec(
                split_id, kind="endpoint", observations=observations
            )
            replacements[(edge.edge_id, endpoint)] = split_id
            incidences.append(SplitIncidence(node_id, edge.edge_id, endpoint, split_id))
        nodes.pop(node_id, None)

    edges = []
    for edge in graph.edges:
        edges.append(
            EdgeSpec(
                edge_id=edge.edge_id,
                start_node_id=replacements.get(
                    (edge.edge_id, "start"), edge.start_node_id
                ),
                end_node_id=replacements.get((edge.edge_id, "end"), edge.end_node_id),
                observations=edge.observations,
                periodic=edge.periodic,
                n_control_points=edge.n_control_points,
            )
        )
    return GraphSpec(
        views=graph.views,
        nodes=nodes,
        edges=edges,
        reference_view_id=graph.reference_view_id,
        topology_version=graph.topology_version + "+split-junction-audit",
    ), tuple(incidences)


def score_split_junctions(
    incidences: Sequence[SplitIncidence],
    split_geometry: GraphResult,
    *,
    maximum_independent_gap_px: float,
) -> tuple[JunctionSplitScore, ...]:
    """Measure independent endpoint separation for every original junction."""

    grouped: dict[Hashable, list[SplitIncidence]] = {}
    for item in incidences:
        grouped.setdefault(item.original_node_id, []).append(item)
    scores = []
    for node_id, items in sorted(grouped.items(), key=lambda item: repr(item[0])):
        positions = []
        keyed = {}
        for item in items:
            controls = split_geometry.edge_control_points.get(item.edge_id)
            if controls is None:
                continue
            point = controls[0 if item.endpoint == "start" else -1]
            positions.append(point)
            keyed[f"{item.edge_id}:{item.endpoint}"] = point.tolist()
        if len(positions) < 2:
            maximum = rms = float("inf")
            centroid = np.full(3, np.nan)
        else:
            array = np.asarray(positions, dtype=np.float64)
            centroid = np.mean(array, axis=0)
            difference = array[:, None, :] - array[None, :, :]
            maximum = float(np.linalg.norm(difference, axis=2).max())
            rms = float(np.sqrt(np.mean(np.sum((array - centroid) ** 2, axis=1))))
        scores.append(
            JunctionSplitScore(
                node_id=node_id,
                incident_edge_ids=tuple(item.edge_id for item in items),
                independent_positions_3d=keyed,
                centroid_3d=centroid.tolist(),
                maximum_pairwise_gap_px=maximum,
                rms_centroid_gap_px=rms,
                keep_shared=bool(maximum <= maximum_independent_gap_px),
            )
        )
    return tuple(scores)


def audit_shared_junctions(
    graph: GraphSpec,
    *,
    config: JunctionSplitConfig = JunctionSplitConfig(),
    solver_options: Mapping[str, Any] | None = None,
) -> JunctionSplitAudit:
    """Fit the all-split counterfactual and score every shared junction."""

    split_graph, incidences = split_shared_junctions(
        graph, min_incident_edges=config.min_incident_edges
    )
    options = dict(solver_options or {})
    options.pop("componentwise", None)
    geometry = fit_continuous_curve_graph_componentwise(split_graph, **options)
    if geometry.status not in {"ok", "ok_calibration_rollback"}:
        return JunctionSplitAudit(
            "SPLIT_GEOMETRY_FAILED",
            split_graph,
            geometry,
            (),
            incidences,
            config,
        )
    scores = score_split_junctions(
        incidences,
        geometry,
        maximum_independent_gap_px=config.maximum_independent_gap_px,
    )
    return JunctionSplitAudit(
        "SUCCESS", split_graph, geometry, scores, incidences, config
    )


def audit_shared_junctions_lovo(
    graph: GraphSpec,
    *,
    config: JunctionLovoConfig = JunctionLovoConfig(),
    solver_options: Mapping[str, Any] | None = None,
    validation_groups_by_node: Mapping[Hashable, Sequence[PhysicalNodeTargetGroup]]
    | None = None,
) -> tuple[JunctionLovoScore, ...]:
    """Compare shared versus split local topology with strict held-out views."""

    incident = _incident_edges(graph)
    selection = TopologySelectionConfig(
        candidate=TopologyCandidateConfig(),
        beam_width=2,
        max_candidates=1,
        minimum_lovo_folds=config.minimum_lovo_folds,
        curve_samples=config.curve_samples,
        minimum_margin_px=config.minimum_margin_px,
        complexity_penalty_px=0.0,
        fold_max_irls_iterations=config.fold_max_irls_iterations,
        strict_lovo=True,
        require_prefrozen_hypotheses=True,
        hyperparameters_frozen=True,
        held_out_node_weight_px=config.held_out_node_weight_px,
    )
    output = []
    for node_id, edges in sorted(incident.items(), key=lambda item: repr(item[0])):
        if graph.nodes[node_id].kind != "junction" or len(edges) < 3:
            continue
        edge_specs = [item[0] for item in edges]
        node_ids = {
            endpoint
            for edge in edge_specs
            for endpoint in (edge.start_node_id, edge.end_node_id)
        }
        local = GraphSpec(
            graph.views,
            {item: graph.nodes[item] for item in node_ids},
            edge_specs,
            graph.reference_view_id,
            topology_version=graph.topology_version + ":junction-lovo",
        )
        split_graph, split_incidences = split_shared_junctions(
            local, node_ids=(node_id,), min_incident_edges=3
        )
        target_node = local.nodes[node_id]
        groups = tuple((validation_groups_by_node or {}).get(node_id, ()))
        if not groups and target_node.observations:
            groups = (
                PhysicalNodeTargetGroup(
                    validation_id=f"physical-node:{node_id}",
                    observations={
                        view_id: xy.copy()
                        for view_id, xy in target_node.observations.items()
                    },
                    sigma_px_by_view=_node_sigma_by_view(target_node),
                    incident_edge_ids=tuple(edge.edge_id for edge in edge_specs),
                ),
            )
        incident_ids = {edge.edge_id for edge in edge_specs}
        shared_validations = []
        split_validations = []
        for group in groups:
            unknown = {
                edge_id
                for edge_id in group.incident_edge_ids
                if edge_id not in incident_ids
            }
            if unknown:
                raise ValueError(
                    f"physical-node target {group.validation_id!r} references "
                    f"nonincident edges {sorted(unknown, key=repr)!r}"
                )
            split_node_ids = tuple(
                item.split_node_id
                for item in split_incidences
                if item.edge_id in set(group.incident_edge_ids)
            )
            if not split_node_ids:
                raise ValueError(
                    f"physical-node target {group.validation_id!r} has no "
                    "split endpoint prediction"
                )
            shared_validations.append(
                HeldOutNodeValidation(
                    validation_id=group.validation_id,
                    observations=group.observations,
                    sigma_px_by_view=group.sigma_px_by_view,
                    predicted_node_ids=(node_id,),
                )
            )
            split_validations.append(
                HeldOutNodeValidation(
                    validation_id=group.validation_id,
                    observations=group.observations,
                    sigma_px_by_view=group.sigma_px_by_view,
                    predicted_node_ids=split_node_ids,
                )
            )
        shared_hypothesis = TopologyHypothesis(
            f"shared:{node_id}",
            (),
            local,
            0.0,
            "shared physical junction",
            provenance="prefrozen_graph_topology",
            held_out_node_validations=tuple(shared_validations),
        )
        split_hypothesis = TopologyHypothesis(
            f"split:{node_id}",
            (f"split:{node_id}",),
            split_graph,
            0.0,
            "independently triangulated endpoints",
            provenance="prefrozen_graph_topology",
            held_out_node_validations=tuple(split_validations),
        )
        shared_score, _ = score_topology_hypothesis(
            shared_hypothesis,
            config=selection,
            solver_options=solver_options,
        )
        split_score, _ = score_topology_hypothesis(
            split_hypothesis,
            config=selection,
            solver_options=solver_options,
        )
        noise_sigma = _junction_noise_sigma(edges, config)
        delta_px = split_score.objective_px - shared_score.objective_px
        output.append(
            JunctionLovoScore(
                node_id=node_id,
                incident_edge_ids=tuple(edge.edge_id for edge in edge_specs),
                decision=_classify_lovo(shared_score, split_score, config, noise_sigma),
                split_minus_shared_objective_px=delta_px,
                noise_sigma_px=noise_sigma,
                split_minus_shared_objective_sigma=(
                    delta_px / max(noise_sigma, 1.0e-12)
                ),
                shared=shared_score,
                split=split_score,
            )
        )
    return tuple(output)
