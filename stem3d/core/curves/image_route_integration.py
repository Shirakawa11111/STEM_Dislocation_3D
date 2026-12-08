"""Complete-route K-best, global native-pixel capacity and segment diagnostics.

This adapter reuses the capacity MILP and the continuous graph solver.
The finite proposal domain consists of full image routes, not arbitrary unseen
fragment combinations. Operator seeds initialize geometry, not pixel ownership.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import block_diag
from scipy.spatial import cKDTree

from stem3d.parallel import parallel_map

from .continuous_curve_graph import (
    EdgeObservation,
    GraphResult,
    GraphSpec,
    evaluate_edge,
    fit_continuous_curve_graph,
    project_points,
)
from .image_routes import (
    ImageRouteEvidence,
    arc_length,
    resample_route,
)
from .overlap_assignment import (
    EvidenceState,
    GlobalAssignmentConfig,
    GlobalAssignmentResult,
    KBestPathConfig,
    PathCandidate,
    PathFamily,
    PathStep,
    _direct_fragment_path_candidates,
    _fragment_cells,
    _unit_tangents,
    apply_assignment_to_graph,
    collect_overlap_cell_probabilities,
    solve_global_capacity_assignment,
)


@dataclass(frozen=True)
class RouteIntegrationConfig:
    k_schedule: tuple[int, ...] = (4, 8)
    n_model_samples: int = 24
    maximum_match_distance_px: float = 20.0
    max_outer_iterations: int = 4
    minimum_margin_per_group: float = 0.1
    coverage_tolerance_px: float = 5.0
    minimum_coverage: float = 0.8
    minimum_source_extent: float = 0.9
    minimum_length_ratio: float = 0.8
    maximum_length_ratio: float = 1.25
    weak_response_threshold: float = 0.28
    minimum_diagnostic_segment_px: float = 2.0
    maximum_geometry_shift_px: float = 0.1
    periodic_observation_samples: int = 64
    allow_overlap: bool = False
    overlap_capacity: int = 2
    solver_options: Mapping[str, Any] = field(
        default_factory=lambda: {
            "max_outer_iterations": 16,
            "max_irls_iterations": 32,
            "correspondence_samples": 24,
            "infer_visibility": False,
            "calibrate": False,
        }
    )

    def __post_init__(self):
        if len(self.k_schedule) < 2 or tuple(sorted(set(self.k_schedule))) != tuple(
            self.k_schedule
        ):
            raise ValueError("k_schedule must contain at least two increasing values")
        if (
            self.k_schedule[0] < 2
            or self.n_model_samples < 4
            or self.max_outer_iterations < 2
        ):
            raise ValueError("invalid K-best or iteration budget")
        if min(self.coverage_tolerance_px, self.maximum_match_distance_px) <= 0:
            raise ValueError("distance tolerances must be positive")
        if not (0 < self.minimum_coverage <= 1 and 0 < self.minimum_source_extent <= 1):
            raise ValueError("coverage limits must lie in (0,1]")
        if not 0 < self.minimum_length_ratio <= 1 <= self.maximum_length_ratio:
            raise ValueError("length-ratio limits must bracket one")
        if self.periodic_observation_samples < 16:
            raise ValueError("periodic sampling budget must be at least 16")
        if self.solver_options.get("calibrate", False):
            raise ValueError("component integration requires fixed calibration")


@dataclass(frozen=True)
class SourceCapacityPath(PathCandidate):
    """Original path order plus full refit-footprint capacity resources."""

    source_unique: frozenset = frozenset()
    source_overlap: frozenset = frozenset()

    @property
    def unique_cells(self):
        return self.source_unique

    @property
    def overlap_cells(self):
        return self.source_overlap


def attach_source_capacity(path, evidence: ImageRouteEvidence):
    unique, overlap = set(), set()
    by_fragment = {}
    for step in path.evidence_steps:
        by_fragment.setdefault(step.fragment_id, set()).add(step.state)
    width = evidence.source_shapes[path.view_id][1]
    for fid, states in by_fragment.items():
        # Full source fragments are consumed during refit. A mixed U/O fragment
        # is treated as UNIQUE unless all its uses are O.
        target = unique if EvidenceState.UNIQUE in states else overlap
        target.update(
            (path.view_id, "native-pixel", y * width + x)
            for x, y in evidence.proposals[path.view_id][fid].pixels
        )
    return SourceCapacityPath(
        path.edge_id,
        path.view_id,
        path.path_id,
        path.total_cost,
        path.steps,
        path.is_null,
        frozenset(unique),
        frozenset(overlap),
    )


def solve_source_capacity(families, config):
    """Add shared native pixels to the existing MILP's fixed resource domain."""
    domain = collect_overlap_cell_probabilities(families)
    consumers = {}
    for family in families:
        for path in family.candidates:
            for cell in path.unique_cells | path.overlap_cells:
                consumers.setdefault(cell, set()).add(path.edge_id)
    # A pixel available to only one physical edge cannot be multiply assigned.
    # The full footprint is still retained in the output occupancy audit.
    for cell, edges in consumers.items():
        if len(edges) > 1:
            domain[cell] = 0.05
    return solve_global_capacity_assignment(
        families, config=config, fixed_overlap_cell_probabilities=domain
    )


def capacity_audit(assignment, *, capacity=2):
    violations, sharing = [], []
    for cell, uses in assignment.occupancy.items():
        edges = {use["edge_id"] for use in uses}
        if len(edges) <= 1:
            continue
        row = {
            "view_id": cell[0],
            "source_cell": list(cell),
            "edge_ids": sorted(edges, key=str),
            "states": [use["state"] for use in uses],
        }
        if any(use["state"] == "U" for use in uses) or len(edges) > capacity:
            violations.append(row)
        else:
            sharing.append(row)
    return {
        "n_source_pixels_consumed": len(assignment.occupancy),
        "n_illegal_duplicate_pixels": len(violations),
        "violations": violations,
        "n_explicit_overlap_pixels": len(sharing),
        "explicit_overlap": sharing,
    }


def subgraph(graph, edges):
    ids = {nid for edge in edges for nid in (edge.start_node_id, edge.end_node_id)}
    return GraphSpec(
        graph.views,
        {nid: graph.nodes[nid] for nid in sorted(ids, key=str)},
        edges,
        graph.reference_view_id,
        graph.topology_version,
    )


def _components(graph):
    groups = []
    for edge in graph.edges:
        nodes = {edge.start_node_id, edge.end_node_id}
        adjacent = [i for i, (known, _) in enumerate(groups) if nodes & known]
        edges = [edge]
        for i in reversed(adjacent):
            n, e = groups.pop(i)
            nodes |= n
            edges.extend(e)
        groups.append((nodes, edges))
    return [edges for _, edges in groups]


def _component_graph(graph, edges, config):
    """Copy one connected component, resampling periodic observations."""
    fitted_graph = copy.deepcopy(subgraph(graph, edges))
    for edge in fitted_graph.edges:
        if not edge.periodic:
            continue
        for view_id, obs in list(edge.observations.items()):
            if obs.fixed_curve_parameters is not None:
                # Resampling across a released source interval would restore
                # pixels that the capacity assignment no longer owns.
                continue
            p = resample_route(
                obs.polyline,
                arc_length(obs.polyline) / config.periodic_observation_samples,
            )
            old_s = np.r_[
                0.0,
                np.cumsum(np.linalg.norm(np.diff(obs.polyline, axis=0), axis=1)),
            ]
            new_s = np.linspace(0, old_s[-1], len(p))

            # Called only within this loop iteration.
            def attribute(value):
                a = np.asarray(value)
                return float(a) if a.ndim == 0 else np.interp(new_s, old_s, a)  # noqa: B023

            edge.observations[view_id] = EdgeObservation(
                p,
                confidence=attribute(obs.confidence),
                sigma_px=attribute(obs.sigma_px),
                presence_score=attribute(obs.presence_score),
                visible_intervals=obs.visible_intervals,
                visibility_prior_intervals=obs.visibility_prior_intervals,
            )
    return fitted_graph


def _fit_component(task):
    """Fit one component; runs in a worker process when fitting in parallel."""
    fitted_graph, solver_options = task
    try:
        fit = fit_continuous_curve_graph(fitted_graph, **solver_options)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return None, {"status": "solver_error", "message": str(exc)}
    return fit, {
        "status": fit.status,
        "failure_stage": fit.diagnostics.get("failure_stage"),
        "message": fit.message,
    }


def fit_components(graph, config):
    """Retain failures without letting one unrelated edge erase all geometry.

    Connected components share no variables, so they are fitted independently
    (in parallel worker processes when available) and merged in a fixed order.
    """
    components = _components(graph)
    fits = parallel_map(
        _fit_component,
        [
            (_component_graph(graph, edges, config), dict(config.solver_options))
            for edges in components
        ],
    )
    records, successful, covariances, nodes, controls, slices = [], [], [], {}, {}, {}
    calibration, offset = {}, 0
    for edges, (fit, outcome) in zip(components, fits):
        record = {"edge_ids": [e.edge_id for e in edges], **outcome}
        records.append(record)
        if fit is None or fit.status not in {"ok", "ok_calibration_rollback"}:
            continue
        successful.extend(edges)
        nodes.update(fit.nodes3d)
        controls.update(fit.edge_control_points)
        calibration.update(fit.calibration)
        for key, bounds in fit.diagnostics.get("variable_slices", {}).items():
            slices[key] = [bounds[0] + offset, bounds[1] + offset]
        covariances.append(fit.covariance)
        offset += fit.covariance.shape[0]
    if not successful:
        return None, None, records
    active = subgraph(graph, successful)
    geometry = GraphResult(
        nodes,
        controls,
        block_diag(*covariances),
        status="ok",
        diagnostics={
            "component_summaries": records,
            "variable_slices": slices,
            "covariance_definition": "component conditional objective curvature",
            "componentwise_exact_under_fixed_calibration": True,
        },
        calibration=calibration,
        reference_view_id=graph.reference_view_id,
        message="Fixed-topology image-route component fit; failures retained separately",
    )
    return active, geometry, records


def _null_path(edge_id, view_id, samples, cost):
    return PathCandidate(
        edge_id,
        view_id,
        "null",
        cost,
        tuple(
            PathStep(i, i / max(samples - 1, 1), EvidenceState.MISSING, 0.0)
            for i in range(samples)
        ),
        is_null=True,
    )


def _extent_ok(points, reference, config, periodic):
    dense = resample_route(reference, 1.0)
    distance = cKDTree(resample_route(points, 1.0)).query(dense)[0]
    ratio = arc_length(points) / max(arc_length(reference), 1e-9)
    if not (config.minimum_length_ratio <= ratio <= config.maximum_length_ratio):
        return False
    if np.mean(distance <= config.coverage_tolerance_px) < config.minimum_source_extent:
        return False
    if not periodic:
        direct = max(
            np.linalg.norm(points[0] - reference[0]),
            np.linalg.norm(points[-1] - reference[-1]),
        )
        reverse = max(
            np.linalg.norm(points[-1] - reference[0]),
            np.linalg.norm(points[0] - reference[-1]),
        )
        if min(direct, reverse) > config.maximum_match_distance_px:
            return False
    return True


def complete_route_families(graph, geometry, evidence, config):
    """K-best strict monotone alignments over complete anonymous route proposals.

    Each view is searched independently (in parallel worker processes when
    available); families are returned edge by edge, view by view.
    """
    path_config = KBestPathConfig(
        k_best=config.k_schedule[-1],
        n_model_samples=config.n_model_samples,
        max_match_distance_px=config.maximum_match_distance_px,
        cell_spacing_px=2.0,
        allow_overlap_state=config.allow_overlap,
        canonicalize_complete_periodic_fragment=True,
        minimum_complete_periodic_cell_coverage_fraction=0.85,
    )
    by_view = parallel_map(
        _view_route_families,
        [
            (
                graph,
                geometry,
                _single_view_evidence(evidence, view_id),
                config,
                path_config,
                view_id,
            )
            for view_id in graph.views
        ],
    )
    families, diagnostic = [], []
    for e in range(len(graph.edges)):
        for rows in by_view:
            family, row = rows[e]
            families.append(family)
            diagnostic.append(row)
    return tuple(families), diagnostic


def _single_view_evidence(evidence, view_id):
    """The part of ``evidence`` that a search in ``view_id`` reads."""
    return ImageRouteEvidence(
        {v: g for v, g in evidence.graphs.items() if v == view_id},
        {v: p for v, p in evidence.proposals.items() if v == view_id},
        {k: f for k, f in evidence.primary_ids.items() if k[1] == view_id},
        {v: s for v, s in evidence.source_shapes.items() if v == view_id},
    )


def _view_route_families(task):
    graph, geometry, evidence, config, path_config, view_id = task
    return [
        _route_family(edge, view_id, graph, geometry, evidence, config, path_config)
        for edge in graph.edges
    ]


def _route_family(edge, view_id, graph, geometry, evidence, config, path_config):
    null = attach_source_capacity(
        _null_path(
            edge.edge_id,
            view_id,
            config.n_model_samples,
            40.0 + 5.0 * config.n_model_samples,
        ),
        evidence,
    )
    candidates, rejected = [], []
    fid = evidence.primary_ids.get((edge.edge_id, view_id))
    if (
        edge.edge_id in geometry.edge_control_points
        and view_id in evidence.graphs
        and fid
    ):
        reference = evidence.proposals[view_id][fid].points
        model_s = np.linspace(0, 1, config.n_model_samples, endpoint=not edge.periodic)
        curve = evaluate_edge(
            geometry.edge_control_points[edge.edge_id], model_s, edge.periodic
        )
        predicted = project_points(
            curve,
            graph.views[view_id],
            graph.views[graph.reference_view_id].tilt_deg,
            geometry.calibration.get(view_id),
        )
        nearby = {}
        for candidate_id, proposal in evidence.proposals[view_id].items():
            if proposal.closed != edge.periodic:
                continue
            if not _extent_ok(proposal.points, reference, config, edge.periodic):
                rejected.append(
                    {
                        "fragment_id": candidate_id,
                        "reason": "INCOMPLETE_OR_DIFFERENT_EXTENT",
                    }
                )
                continue
            if (
                np.max(cKDTree(proposal.points).query(predicted)[0])
                > 1.25 * config.maximum_match_distance_px
            ):
                rejected.append(
                    {
                        "fragment_id": candidate_id,
                        "reason": "PROJECTION_TOO_FAR",
                    }
                )
                continue
            nearby[candidate_id] = _fragment_cells(
                evidence.graphs[view_id].fragments[candidate_id], 2.0
            )
        raw = _direct_fragment_path_candidates(
            edge.edge_id,
            predicted,
            model_s,
            _unit_tangents(predicted, periodic=edge.periodic),
            evidence.graphs[view_id],
            nearby,
            path_config,
            periodic=edge.periodic,
        )
        # Different alignments of the same whole source route consume the
        # same evidence. Keep the cheapest alignment for each U/O route.
        best = {}
        for path in raw:
            key = (
                path.fragment_sequence,
                tuple(sorted({s.state.value for s in path.evidence_steps})),
            )
            if key not in best or path.total_cost < best[key].total_cost:
                best[key] = path
        candidates = [attach_source_capacity(path, evidence) for path in best.values()]
    candidates.sort(key=lambda p: (p.total_cost, p.path_id))
    family = PathFamily(edge.edge_id, view_id, tuple([*candidates, null]))
    return family, {
        "edge_id": edge.edge_id,
        "view_id": view_id,
        "n_complete_candidates": len(candidates),
        "rejected": rejected,
    }


def apply_complete_route_assignment(graph, assignment, evidence):
    """Apply selected full routes with reproducible source parameterization.

    In this route-level adapter the continuous solver recomputes its own
    monotone correspondence. A sampled K-best seam is therefore a scoring
    choice, not a reason to reorder the entire source on every outer iteration.
    """
    assigned = apply_assignment_to_graph(
        graph, assignment, fragment_graphs=evidence.graphs
    )
    original = {e.edge_id: e for e in graph.edges}
    for edge in assigned.edges:
        for view_id, observation in edge.observations.items():
            path = assignment.selected_paths.get((edge.edge_id, view_id))
            if path is None or path.is_null or len(path.fragment_sequence) != 1:
                continue
            fid = path.fragment_sequence[0]
            source = evidence.graphs[view_id].fragments[fid]
            points = source.polyline.copy()
            confidence = source.confidence.copy()
            sigma = source.sigma_normal_px.copy()
            if not edge.periodic and view_id in original[edge.edge_id].observations:
                reference = original[edge.edge_id].observations[view_id].polyline
                direct = np.linalg.norm(points[0] - reference[0]) + np.linalg.norm(
                    points[-1] - reference[-1]
                )
                reverse = np.linalg.norm(points[-1] - reference[0]) + np.linalg.norm(
                    points[0] - reference[-1]
                )
                if reverse < direct:
                    points, confidence, sigma = (
                        points[::-1],
                        confidence[::-1],
                        sigma[::-1],
                    )
            edge.observations[view_id] = EdgeObservation(
                points,
                confidence=confidence,
                sigma_px=sigma,
                presence_score=np.ones(len(points)),
                visible_intervals=observation.visible_intervals,
                visibility_prior_intervals=observation.visibility_prior_intervals,
            )
    return assigned


def _signature(assignment):
    return tuple(
        sorted(
            (
                str(e),
                str(v),
                path.fragment_sequence,
                tuple(sorted({s.state.value for s in path.evidence_steps})),
                path.is_null,
            )
            for (e, v), path in assignment.selected_paths.items()
        )
    )


def _curve_shift(old, new, graph):
    distances = []
    for edge in graph.edges:
        if (
            edge.edge_id not in old.edge_control_points
            or edge.edge_id not in new.edge_control_points
        ):
            return math.inf
        s = np.linspace(0, 1, 300)
        a = evaluate_edge(old.edge_control_points[edge.edge_id], s, edge.periodic)
        b = evaluate_edge(new.edge_control_points[edge.edge_id], s, edge.periodic)
        distances.append(
            max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max())
        )
    return max(distances, default=0.0)


def segment_records(
    mask, points, *, edge_id, view_id, reason, severity="warning", minimum_length=2.0
):
    """Localize failed intervals in source arclength and native image coordinates."""
    q = np.asarray(points, float)
    mask = np.asarray(mask, bool)
    if mask.shape != (len(q),):
        raise ValueError("segment mask must match source points")
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    output = []
    for indices in np.split(
        np.flatnonzero(mask), np.flatnonzero(np.diff(np.flatnonzero(mask)) > 1) + 1
    ):
        if not len(indices):
            continue
        left, right = max(int(indices[0]) - 1, 0), min(int(indices[-1]) + 1, len(q) - 1)
        length = float(s[right] - s[left])
        if length < minimum_length:
            continue
        piece = q[left : right + 1]
        output.append(
            {
                "edge_id": edge_id,
                "view_id": view_id,
                "reason": reason,
                "severity": severity,
                "s_interval": [float(s[left] / s[-1]), float(s[right] / s[-1])],
                "arc_length_interval_px": [float(s[left]), float(s[right])],
                "length_px": length,
                "bbox_xyxy": [*piece.min(axis=0).tolist(), *piece.max(axis=0).tolist()],
                "points_xy": piece.tolist(),
            }
        )
    return output


def _choice_segments(path, alternative, points, evidence, *, reason, **kwargs):
    if path is None or alternative is None:
        return []
    if (
        path.is_null == alternative.is_null
        and path.fragment_sequence == alternative.fragment_sequence
    ):
        return []
    if path.is_null or alternative.is_null:
        changed = np.ones(len(points), dtype=bool)
    else:
        first = np.vstack(
            [
                evidence.proposals[path.view_id][fid].points
                for fid in path.fragment_sequence
            ]
        )
        second = np.vstack(
            [
                evidence.proposals[path.view_id][fid].points
                for fid in alternative.fragment_sequence
            ]
        )
        a = first[cKDTree(first).query(points)[1]]
        b = second[cKDTree(second).query(points)[1]]
        changed = np.linalg.norm(a - b, axis=1) > 0.5
    records = segment_records(changed, points, reason=reason, **kwargs)
    for row in records:
        row["selected_fragment_ids"] = list(path.fragment_sequence)
        row["alternative_fragment_ids"] = list(alternative.fragment_sequence)
    return records


def audit_routes(
    declared,
    active_graph,
    geometry,
    assignment,
    evidence,
    config,
    failures,
    comparison_assignment=None,
    converged=False,
):
    rows, segments = [], list(evidence.extraction_failures)
    failed_by_edge = {
        eid: row
        for row in failures
        if row["status"] not in {"ok", "ok_calibration_rollback"}
        for eid in row["edge_ids"]
        if geometry is None or eid not in geometry.edge_control_points
    }
    for edge in declared.edges:
        for view_id in declared.views:
            fid = evidence.primary_ids.get((edge.edge_id, view_id))
            if not fid:
                rows.append(
                    {
                        "edge_id": edge.edge_id,
                        "view_id": view_id,
                        "status": "NO_IMAGE_ROUTE",
                    }
                )
                continue
            source = evidence.proposals[view_id][fid]
            q = resample_route(source.points, 0.5)
            strength = np.interp(
                np.linspace(0, 1, len(q)),
                np.linspace(0, 1, len(source.response)),
                source.response,
            )
            kwargs = dict(
                edge_id=edge.edge_id,
                view_id=view_id,
                minimum_length=config.minimum_diagnostic_segment_px,
            )
            image_support = float(np.mean(strength >= config.weak_response_threshold))
            segments.extend(
                segment_records(
                    strength < config.weak_response_threshold,
                    q,
                    reason="WEAK_IMAGE_SUPPORT",
                    severity=(
                        "failure"
                        if image_support < config.minimum_coverage
                        else "warning"
                    ),
                    **kwargs,
                )
            )
            height, width = evidence.source_shapes[view_id]
            border = (
                (q[:, 0] <= 1)
                | (q[:, 1] <= 1)
                | (q[:, 0] >= width - 2)
                | (q[:, 1] >= height - 2)
            )
            segments.extend(
                segment_records(
                    border,
                    q,
                    reason="FIELD_OF_VIEW_BOUNDARY",
                    severity="failure",
                    **kwargs,
                )
            )
            path = (
                None
                if assignment is None
                else assignment.selected_paths.get((edge.edge_id, view_id))
            )
            if assignment is not None and assignment.status == "AMBIGUOUS_ASSOCIATION":
                alternative = assignment.second_best_selected_paths.get(
                    (edge.edge_id, view_id)
                )
                segments.extend(
                    _choice_segments(
                        path,
                        alternative,
                        q,
                        evidence,
                        reason="AMBIGUOUS_SOURCE_OWNERSHIP",
                        severity="warning",
                        **kwargs,
                    )
                )
            if comparison_assignment is not None and not converged:
                previous = comparison_assignment.selected_paths.get(
                    (edge.edge_id, view_id)
                )
                segments.extend(
                    _choice_segments(
                        path,
                        previous,
                        q,
                        evidence,
                        reason="ASSIGNMENT_NOT_CONVERGED",
                        severity="failure",
                        **kwargs,
                    )
                )
            reason = None
            if edge.edge_id in failed_by_edge:
                reason = "GEOMETRY_FAILURE:" + failed_by_edge[edge.edge_id]["status"]
            elif path is None or path.is_null:
                reason = "NO_ASSIGNED_ROUTE"
            elif geometry is None or edge.edge_id not in geometry.edge_control_points:
                reason = "NO_RECONSTRUCTED_GEOMETRY"
            if reason:
                segments.extend(
                    segment_records(
                        np.ones(len(q), bool),
                        q,
                        reason=reason,
                        severity="failure",
                        **kwargs,
                    )
                )
                rows.append(
                    {"edge_id": edge.edge_id, "view_id": view_id, "status": reason}
                )
                continue
            prediction = project_points(
                evaluate_edge(
                    geometry.edge_control_points[edge.edge_id],
                    np.linspace(0, 1, 800),
                    edge.periodic,
                ),
                declared.views[view_id],
                declared.views[declared.reference_view_id].tilt_deg,
                geometry.calibration.get(view_id),
            )
            distance = cKDTree(prediction).query(q)[0]
            selected_points = np.vstack(
                [evidence.proposals[view_id][f].points for f in path.fragment_sequence]
            )
            source_distance = cKDTree(resample_route(selected_points, 0.5)).query(q)[0]
            coverage = float(np.mean(distance <= config.coverage_tolerance_px))
            source_coverage = float(
                np.mean(source_distance <= config.coverage_tolerance_px)
            )
            length_ratio = arc_length(prediction) / arc_length(q)
            extent_ok = (
                source_coverage >= config.minimum_source_extent
                and coverage >= config.minimum_coverage
                and config.minimum_length_ratio
                <= length_ratio
                <= config.maximum_length_ratio
            )
            segments.extend(
                segment_records(
                    source_distance > config.coverage_tolerance_px,
                    q,
                    reason="UNASSIGNED_SOURCE_SEGMENT",
                    severity="failure",
                    **kwargs,
                )
            )
            segments.extend(
                segment_records(
                    distance > config.coverage_tolerance_px,
                    q,
                    reason="REPROJECTION_MISMATCH",
                    severity="warning" if extent_ok else "failure",
                    **kwargs,
                )
            )
            row = {
                "edge_id": edge.edge_id,
                "view_id": view_id,
                "status": (
                    "PARTIAL_FIELD_OF_VIEW"
                    if np.any(border)
                    else (
                        "INSUFFICIENT_IMAGE_SUPPORT"
                        if image_support < config.minimum_coverage
                        else "COMPLETE_ROUTE"
                        if extent_ok
                        else "INCOMPLETE_ROUTE"
                    )
                ),
                "image_support_fraction": image_support,
                "selected_fragments": list(path.fragment_sequence),
                "source_length_px": arc_length(q),
                "projected_length_px": arc_length(prediction),
                "length_ratio": length_ratio,
                "source_coverage": source_coverage,
                "reprojection_coverage": coverage,
                "source_to_projection_rmse_px": float(np.sqrt(np.mean(distance**2))),
            }
            rows.append(row)
    return {"edge_views": rows, "segments": segments}


@dataclass
class ImageRouteIntegrationResult:
    input_graph: GraphSpec
    graph: GraphSpec | None
    geometry: GraphResult | None
    evidence: ImageRouteEvidence
    assignment: GlobalAssignmentResult | None
    report: dict


def integrate_image_routes(
    graph, evidence, config=RouteIntegrationConfig(), progress=None
):
    callback = progress or (lambda text: None)
    ready = [
        e
        for e in graph.edges
        if sum((e.edge_id, v) in evidence.primary_ids for v in graph.views) >= 2
    ]
    if ready:
        active, geometry, failures = fit_components(subgraph(graph, ready), config)
    else:
        active, geometry, failures = None, None, []
    ready_ids = {e.edge_id for e in ready}
    failures.extend(
        {
            "edge_ids": [e.edge_id],
            "status": "insufficient_image_routes",
            "message": "Fewer than two extracted image routes",
        }
        for e in graph.edges
        if e.edge_id not in ready_ids
    )
    callback(
        "Initial geometry: "
        + ", ".join(str(r["edge_ids"]) + ":" + r["status"] for r in failures)
    )
    assignment, history, previous_signature = None, [], None
    comparison_assignment = None
    converged = False
    if active is not None:
        hypothesis_geometry = copy.deepcopy(geometry)
        for outer in range(config.max_outer_iterations):
            comparison_assignment = assignment
            # A null assignment should not erase a competing, geometrically valid
            # hypothesis, which would inflate the best/second-best margin.
            hypothesis_geometry.edge_control_points.update(geometry.edge_control_points)
            hypothesis_geometry.calibration.update(geometry.calibration)
            families, candidate_diagnostic = complete_route_families(
                graph, hypothesis_geometry, evidence, config
            )
            k_runs = []
            for k in config.k_schedule:
                subset = []
                for family in families:
                    nonnull = [p for p in family.candidates if not p.is_null]
                    null = [p for p in family.candidates if p.is_null]
                    subset.append(
                        PathFamily(
                            family.edge_id,
                            family.view_id,
                            tuple([*nonnull[: k - 1], *null]),
                            truncated=len(nonnull) > k - 1,
                        )
                    )
                assignment = solve_source_capacity(
                    subset,
                    GlobalAssignmentConfig(
                        minimum_margin_per_group=config.minimum_margin_per_group,
                        time_limit_seconds=30.0,
                        overlap_capacity=config.overlap_capacity,
                        overlap_tv_penalty=0.0,
                        deduplicate_equivalent_paths=False,
                    ),
                )
                k_runs.append(
                    {
                        "k": k,
                        "status": assignment.status,
                        "objective": assignment.objective,
                        "margin": assignment.normalized_margin,
                        "signature": _signature(assignment),
                        "truncated": any(f.truncated for f in subset),
                        "mip_gap": assignment.mip_gap,
                        "second_mip_gap": assignment.second_best_mip_gap,
                    }
                )
            if assignment.status == "OVERLAP_CAPACITY_INFEASIBLE":
                break
            supported = [
                e
                for e in graph.edges
                if sum(
                    (e.edge_id, v) in assignment.selected_paths
                    and not assignment.selected_paths[(e.edge_id, v)].is_null
                    for v in graph.views
                )
                >= 2
            ]
            supported_ids = {e.edge_id for e in supported}
            rejected = [
                e
                for e in graph.edges
                if e.edge_id not in supported_ids
                and e.edge_id in hypothesis_geometry.edge_control_points
            ]
            failures.extend(
                {
                    "edge_ids": [e.edge_id],
                    "status": "insufficient_assigned_views",
                    "message": "Fewer than two capacity-compatible view routes",
                }
                for e in rejected
            )
            if not supported:
                active, geometry = None, None
                break
            assigned = apply_complete_route_assignment(
                subgraph(graph, supported),
                assignment,
                evidence,
            )
            updated_graph, updated_geometry, fit_records = fit_components(
                assigned, config
            )
            failures.extend(
                r
                for r in fit_records
                if r["status"] not in {"ok", "ok_calibration_rollback"}
            )
            if updated_geometry is None:
                active, geometry = None, None
                break
            signature = _signature(assignment)
            shift = _curve_shift(geometry, updated_geometry, updated_graph)
            pool_stable = (
                k_runs[-1]["signature"] == k_runs[-2]["signature"]
                and not k_runs[-1]["truncated"]
            )
            history.append(
                {
                    "outer": outer + 1,
                    "k_runs": k_runs,
                    "geometry_shift_px": shift,
                    "pool_stable": pool_stable,
                    "candidates": candidate_diagnostic,
                }
            )
            callback(
                f"Assignment {outer + 1}: {assignment.status}, shift={shift:.4g} px, pool_stable={pool_stable}"
            )
            active, geometry = updated_graph, updated_geometry
            if (
                signature == previous_signature
                and shift <= config.maximum_geometry_shift_px
                and pool_stable
            ):
                converged = True
                break
            previous_signature = signature
    audit = audit_routes(
        graph,
        active,
        geometry,
        assignment,
        evidence,
        config,
        failures,
        comparison_assignment=comparison_assignment,
        converged=converged,
    )
    capacity = (
        capacity_audit(assignment, capacity=config.overlap_capacity)
        if assignment
        else {"n_illegal_duplicate_pixels": 0, "not_executed": True}
    )
    status = (
        "CAPACITY_VIOLATION"
        if capacity["n_illegal_duplicate_pixels"]
        else (
            "PARTIAL_RECONSTRUCTION"
            if any(row["status"] != "COMPLETE_ROUTE" for row in audit["edge_views"])
            else (
                "NOT_CONVERGED"
                if not converged
                else (
                    "AMBIGUOUS_ASSOCIATION"
                    if assignment and assignment.status != "SUCCESS"
                    else "SUCCESS"
                )
            )
        )
    )
    report = {
        "schema": "complete-image-route-integration-v1",
        "status": status,
        "declared_edge_ids": [e.edge_id for e in graph.edges],
        "reconstructed_edge_ids": (
            [] if active is None else [e.edge_id for e in active.edges]
        ),
        "converged": converged,
        "history": history,
        "component_failures": failures,
        "capacity_audit": capacity,
        "route_audit": audit,
        "path_domain": "finite complete image-route proposals with strict monotone alignment",
        "scope": "fixed-hypothesis integration; topology and absolute experimental accuracy are not validated",
    }
    return ImageRouteIntegrationResult(
        graph, active, geometry, evidence, assignment, report
    )
