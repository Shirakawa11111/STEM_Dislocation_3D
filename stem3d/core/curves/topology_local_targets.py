"""Prefrozen false-junction graphs with symmetric held-out line targets."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import replace

import numpy as np

from .continuous_curve_graph import EdgeSpec, GraphSpec, NodeSpec
from .junction_validation import PhysicalNodeTargetGroup
from .topology_selection import _split_observation


def _endpoint_sigma(observation, endpoint: str) -> float:
    raw = np.asarray(observation.sigma_px, dtype=np.float64)
    if raw.ndim == 0:
        return float(raw)
    return float(raw[0 if endpoint == "start" else -1])


def build_prefrozen_false_junction_targets(
    graph: GraphSpec,
    *,
    node_id: Hashable,
    edge_parameters: Mapping[Hashable, float],
    endpoint_tolerance: float = 0.08,
) -> tuple[GraphSpec, Mapping[Hashable, tuple[PhysicalNodeTargetGroup, ...]]]:
    """Bind independent lines to one false node at prefrozen parameters.

    Interior parameters split a line into two half-edges. Parameters within
    ``endpoint_tolerance`` of zero or one bind the existing physical endpoint
    without inventing a fourth arm. One held-out target group is returned per
    original line, and target pixels never enter a fold fit.
    """

    if not 0.0 <= endpoint_tolerance < 0.5:
        raise ValueError("endpoint_tolerance must lie in [0, 0.5)")
    normalized = {
        str(edge_id): float(value) for edge_id, value in edge_parameters.items()
    }
    edge_ids = {str(edge.edge_id) for edge in graph.edges}
    if set(normalized) != edge_ids:
        raise ValueError("prefrozen false-junction edge IDs differ from graph")
    if any(
        not np.isfinite(value) or not 0.0 <= value <= 1.0
        for value in normalized.values()
    ):
        raise ValueError("prefrozen false-junction parameters must lie in [0, 1]")

    nodes = {node_id_: replace(node) for node_id_, node in graph.nodes.items()}
    nodes[node_id] = NodeSpec(node_id, kind="junction")
    output_edges = []
    groups = []
    for edge in graph.edges:
        edge_id = str(edge.edge_id)
        parameter = normalized[edge_id]
        incident_ids = []
        target_observations = {}
        target_sigmas = {}
        if parameter <= endpoint_tolerance:
            transformed = replace(edge, start_node_id=node_id)
            output_edges.append(transformed)
            incident_ids.append(transformed.edge_id)
            for view_id, observation in edge.observations.items():
                target_observations[view_id] = observation.polyline[0].copy()
                target_sigmas[view_id] = _endpoint_sigma(observation, "start")
        elif parameter >= 1.0 - endpoint_tolerance:
            transformed = replace(edge, end_node_id=node_id)
            output_edges.append(transformed)
            incident_ids.append(transformed.edge_id)
            for view_id, observation in edge.observations.items():
                target_observations[view_id] = observation.polyline[-1].copy()
                target_sigmas[view_id] = _endpoint_sigma(observation, "end")
        else:
            left_observations = {}
            right_observations = {}
            for view_id, observation in edge.observations.items():
                left_observations[view_id], right_observations[view_id] = (
                    _split_observation(observation, parameter)
                )
                target_observations[view_id] = 0.5 * (
                    left_observations[view_id].polyline[-1]
                    + right_observations[view_id].polyline[0]
                )
                target_sigmas[view_id] = float(
                    np.mean(
                        (
                            _endpoint_sigma(left_observations[view_id], "end"),
                            _endpoint_sigma(right_observations[view_id], "start"),
                        )
                    )
                )
            left_id = f"{edge_id}::false-left"
            right_id = f"{edge_id}::false-right"
            output_edges.extend(
                (
                    EdgeSpec(
                        left_id,
                        edge.start_node_id,
                        node_id,
                        left_observations,
                        periodic=False,
                        n_control_points=max(4, edge.n_control_points),
                    ),
                    EdgeSpec(
                        right_id,
                        node_id,
                        edge.end_node_id,
                        right_observations,
                        periodic=False,
                        n_control_points=max(4, edge.n_control_points),
                    ),
                )
            )
            incident_ids.extend((left_id, right_id))
        groups.append(
            PhysicalNodeTargetGroup(
                validation_id=f"independent-line:{edge_id}",
                observations=target_observations,
                sigma_px_by_view=target_sigmas,
                incident_edge_ids=tuple(incident_ids),
            )
        )

    incident_counts = {node_id_: 0 for node_id_ in nodes}
    for edge in output_edges:
        incident_counts[edge.start_node_id] = (
            incident_counts.get(edge.start_node_id, 0) + 1
        )
        incident_counts[edge.end_node_id] = incident_counts.get(edge.end_node_id, 0) + 1
    nodes = {
        node_id_: node
        for node_id_, node in nodes.items()
        if incident_counts.get(node_id_, 0) > 0 or node.observations
    }
    if incident_counts.get(node_id, 0) < 3:
        raise ValueError("false junction must have at least three incident arms")
    transformed_graph = GraphSpec(
        graph.views,
        nodes,
        output_edges,
        graph.reference_view_id,
        topology_version=graph.topology_version + ":prefrozen-false-junction-targets",
    )
    return transformed_graph, {node_id: tuple(groups)}


__all__ = ["build_prefrozen_false_junction_targets"]
