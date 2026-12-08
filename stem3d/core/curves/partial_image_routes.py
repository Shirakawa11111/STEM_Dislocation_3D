"""Explicit source support and frozen correspondence hypotheses for partial routes."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np

from .continuous_curve_graph import (
    EdgeObservation,
    GraphSpec,
    _fixed_observation_indices,
    _visible_mask,
    evaluate_edge,
    project_points,
    projection_matrix,
)
from .image_route_integration import SourceCapacityPath
from .image_routes import source_pixels
from .overlap_assignment import EvidenceState, PathStep


def mask_runs(mask):
    indices = np.flatnonzero(mask)
    return [
        part
        for part in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        if len(part)
    ]


def supported_pixels(points, mask, shape):
    """Rasterize each admitted run independently, never the bridge across a gap."""
    pixels = set()
    for indices in mask_runs(mask):
        if (
            len(indices) > 1
            and np.linalg.norm(np.diff(points[indices], axis=0), axis=1).sum() > 1e-9
        ):
            pixels.update(source_pixels(points[indices], shape))
        else:
            x, y = np.rint(points[indices[0]]).astype(int)
            if 0 <= x < shape[1] and 0 <= y < shape[0]:
                pixels.add((int(x), int(y)))
    return frozenset(pixels)


@dataclass(frozen=True)
class PartialRoutePath(SourceCapacityPath):
    observation: EdgeObservation | None = field(default=None, compare=False)
    support: dict = field(default_factory=dict, compare=False)

    def to_dict(self, *, include_steps=True):
        return {
            **super().to_dict(include_steps=include_steps),
            "source_support": self.support,
        }


def partial_route_path(
    edge_id,
    view_id,
    proposal,
    parameters,
    shape,
    *,
    threshold=0.28,
    released_mask=None,
    reverse=False,
    mapping_id="external",
    total_cost=0.0,
):
    """Bind parameter locations, admitted observations and native pixels once.

    The full ordered source array is retained for provenance. Only fit_mask
    samples enter the solver; a later fit cannot re-enable released evidence.
    """
    points = np.asarray(proposal.points, float).copy()
    strength = np.asarray(proposal.response, float).copy()
    source_indices = np.arange(len(points))
    parameters = np.asarray(parameters, float).copy()
    released = (
        np.zeros(len(points), bool)
        if released_mask is None
        else np.asarray(released_mask, bool).copy()
    )
    if reverse:
        points, strength, source_indices, parameters, released = (
            a[::-1].copy()
            for a in (points, strength, source_indices, parameters, released)
        )
    if parameters.shape != (len(points),) or released.shape != (len(points),):
        raise ValueError(
            "source parameters and release mask must match the full source"
        )
    if not np.isfinite(parameters).all() or np.any((parameters < 0) | (parameters > 1)):
        raise ValueError(
            "source parameters must lie in the original [0,1] curve domain"
        )
    height, width = shape
    in_frame = (
        (points[:, 0] >= 0)
        & (points[:, 0] < width)
        & (points[:, 1] >= 0)
        & (points[:, 1] < height)
    )
    border = in_frame & (
        (points[:, 0] <= 1)
        | (points[:, 0] >= width - 2)
        | (points[:, 1] <= 1)
        | (points[:, 1] >= height - 2)
    )
    # Nonmonotone invariant-coordinate sections are not silently reordered.
    monotone = np.maximum.accumulate(parameters)
    order_conflict = parameters < monotone - 1e-8
    mask = in_frame & ~border & ~released & ~order_conflict & (strength >= threshold)
    states = np.full(len(points), "VISIBLE_SUPPORTED", dtype=object)
    states[strength < threshold] = "IN_FRAME_CONTRAST_MISSING"
    states[order_conflict] = "CORRESPONDENCE_ORDER_AMBIGUITY"
    states[released] = "UNASSIGNED_EVIDENCE"
    states[border] = "FOV_BOUNDARY_CENSORED"
    states[~in_frame] = "OUTSIDE_FIELD_OF_VIEW"
    intervals = tuple(
        (float(monotone[r[0]]), float(monotone[r[-1]]))
        for r in mask_runs(mask)
        if monotone[r[-1]] > monotone[r[0]]
    )
    # Zero-width runs cannot constrain an interval; omit them from both fitting
    # and ownership so the two consumers use the same source support.
    admitted = np.zeros(len(points), bool)
    for run in mask_runs(mask):
        if monotone[run[-1]] > monotone[run[0]]:
            admitted[run] = True
    states[mask & ~admitted] = "INSUFFICIENT_INTERVAL_SUPPORT"
    mask = admitted
    pixels = supported_pixels(points, mask, shape)
    cells = frozenset((view_id, "native-pixel", y * width + x) for x, y in pixels)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    rows = []
    for state in dict.fromkeys(states):
        for run in mask_runs(states == state):
            rows.append(
                {
                    "reason": state,
                    "source_index_interval": [int(run[0]), int(run[-1])],
                    "curve_s_interval": [
                        float(monotone[run[0]]),
                        float(monotone[run[-1]]),
                    ],
                    "source_arc_length_interval_px": [
                        float(arc[run[0]]),
                        float(arc[run[-1]]),
                    ],
                    "points_xy": points[run].tolist(),
                }
            )
    support = {
        "edge_id": edge_id,
        "view_id": view_id,
        "fragment_id": proposal.fragment_id,
        "mapping_id": mapping_id,
        "curve_domain": [0.0, 1.0],
        "mapping_status": "CONDITIONAL_CORRESPONDENCE_HYPOTHESIS",
        "source_points_xy": points.tolist(),
        "original_source_indices": source_indices.tolist(),
        "source_arc_length_px": arc.tolist(),
        "curve_parameters": monotone.tolist(),
        "raw_curve_parameters": parameters.tolist(),
        "fit_mask": mask.tolist(),
        "fit_source_indices": np.flatnonzero(mask).tolist(),
        "source_pixels_xy": sorted(pixels),
        "segments": rows,
        "n_order_conflicts": int(order_conflict.sum()),
    }
    obs = EdgeObservation(
        points,
        confidence=np.clip(strength, 0.05, 1),
        sigma_px=proposal.sigma_px,
        presence_score=strength,
        visible_intervals=intervals,
        visibility_prior_intervals=intervals,
        fixed_curve_parameters=monotone,
        fit_mask=mask,
    )
    steps = tuple(
        PathStep(
            int(i),
            float(monotone[i]),
            EvidenceState.UNIQUE,
            0.0,
            fragment_id=proposal.fragment_id,
            cell_index=int(source_indices[i]),
            direction=-1 if reverse else 1,
            xy=points[i],
            confidence=float(strength[i]),
        )
        for i in np.flatnonzero(mask)
    )
    return PartialRoutePath(
        edge_id,
        view_id,
        f"{proposal.fragment_id}:{mapping_id}",
        total_cost,
        steps,
        not bool(steps),
        cells,
        frozenset(),
        obs,
        support,
    )


def apply_partial_route_assignment(graph, assignment):
    edges = []
    for edge in graph.edges:
        observations = {}
        for view_id in graph.views:
            path = assignment.selected_paths.get((edge.edge_id, view_id))
            if path is None or path.is_null:
                continue
            if not isinstance(path, PartialRoutePath):
                raise ValueError(
                    "partial refitting requires a source-bound partial path"
                )
            if not (
                np.array_equal(path.observation.fit_mask, path.support["fit_mask"])
                and np.array_equal(
                    path.observation.fixed_curve_parameters,
                    path.support["curve_parameters"],
                )
                and np.array_equal(
                    path.observation.polyline, path.support["source_points_xy"]
                )
            ):
                raise ValueError(
                    "partial observation differs from its allocated source support"
                )
            observations[view_id] = copy.deepcopy(path.observation)
        edges.append(replace(edge, observations=observations))
    return GraphSpec(
        graph.views,
        copy.deepcopy(graph.nodes),
        edges,
        graph.reference_view_id,
        graph.topology_version,
    )


def common_axis_parameters(graph, proposals):
    """An image-coordinate correspondence hypothesis for a common tilt axis.

    Extent is the union of supplied source coordinates, not a physical endpoint
    assertion. Hypotheses made from all views are exploratory for LOVO.
    """
    reference = graph.views[graph.reference_view_id]
    phi = np.deg2rad(reference.phi_deg)
    axis = np.array([np.cos(phi), np.sin(phi)])
    target = np.r_[axis, 0.0]
    coordinates = {}
    for view_id, proposal in proposals.items():
        view = graph.views[view_id]
        detector_axis = axis @ np.linalg.inv(view.affine)
        if not np.allclose(
            detector_axis @ projection_matrix(view, reference.tilt_deg),
            target,
            atol=1e-8,
        ):
            raise ValueError(
                "common tilt-axis correspondence is unavailable for this calibration"
            )
        coordinates[view_id] = (proposal.points - view.offset) @ detector_axis
    lower = min(q.min() for q in coordinates.values())
    upper = max(q.max() for q in coordinates.values())
    if upper - lower <= 1e-6:
        raise ValueError("the routes have no resolvable tilt-axis extent")
    return {v: (q - lower) / (upper - lower) for v, q in coordinates.items()}, (
        float(lower),
        float(upper),
    )


def audit_partial_occupancy(assignment, shapes):
    occupancy, mismatches = {}, []
    for (edge_id, view_id), path in assignment.selected_paths.items():
        if path.is_null:
            continue
        record = path.support
        actual = supported_pixels(
            np.asarray(record["source_points_xy"]),
            np.asarray(record["fit_mask"], bool),
            shapes[view_id],
        )
        expected = {
            (int(cell[2] % shapes[view_id][1]), int(cell[2] // shapes[view_id][1]))
            for cell in path.unique_cells | path.overlap_cells
        }
        if (
            actual != expected
            or actual != set(map(tuple, record["source_pixels_xy"]))
            or not np.array_equal(path.observation.fit_mask, record["fit_mask"])
            or not np.array_equal(
                path.observation.fixed_curve_parameters, record["curve_parameters"]
            )
            or not np.array_equal(path.observation.polyline, record["source_points_xy"])
        ):
            mismatches.append([edge_id, view_id])
        for x, y in actual:
            occupancy.setdefault((view_id, x, y), set()).add(edge_id)
    duplicates = [key for key, users in occupancy.items() if len(users) > 1]
    return {
        "status": "PASS" if not duplicates and not mismatches else "FAIL",
        "n_source_pixels_consumed": len(occupancy),
        "n_illegal_duplicate_pixels": len(duplicates),
        "support_footprint_mismatches": mismatches,
    }


def assess_partial_geometry(
    graph, fit, shapes, *, samples=201, maximum_residual_px=5.0
):
    """Local support rank, projection residuals and censoring on the full domain."""
    if fit is None or fit.status not in {"ok", "ok_calibration_rollback"}:
        return {"state": "NO_ACCEPTED_GEOMETRY", "edges": []}
    output = []
    reference = graph.views[graph.reference_view_id].tilt_deg
    for edge in graph.edges:
        s = np.linspace(0, 1, samples, endpoint=not edge.periodic)
        xyz = evaluate_edge(fit.edge_control_points[edge.edge_id], s, edge.periodic)
        by_view = []
        projections = []
        for v, obs in edge.observations.items():
            predicted = project_points(xyz, graph.views[v], reference)
            h, w = shapes[v]
            in_frame = (
                (predicted[:, 0] >= 0)
                & (predicted[:, 0] < w)
                & (predicted[:, 1] >= 0)
                & (predicted[:, 1] < h)
            )
            source_mask = np.zeros(len(obs.polyline), bool)
            source_mask[_fixed_observation_indices(obs)] = True
            source_intervals = [
                (obs.fixed_curve_parameters[r[0]], obs.fixed_curve_parameters[r[-1]])
                for r in mask_runs(source_mask)
            ]
            admissible = _visible_mask(s, source_intervals)
            observed = np.column_stack(
                [
                    np.interp(s, obs.fixed_curve_parameters, obs.polyline[:, axis])
                    for axis in range(2)
                ]
            )
            residual = np.linalg.norm(predicted - observed, axis=1)
            supported = admissible & in_frame & (residual <= maximum_residual_px)
            by_view.append(
                {
                    "view_id": v,
                    "in_frame": in_frame.tolist(),
                    "admitted_observation": admissible.tolist(),
                    "supported": supported.tolist(),
                    "projection_residual_px": residual.tolist(),
                    "outside_field_of_view_intervals": [
                        [float(s[r[0]]), float(s[r[-1]])] for r in mask_runs(~in_frame)
                    ],
                }
            )
            projections.append(projection_matrix(graph.views[v], reference))
        supported = np.asarray([r["supported"] for r in by_view])
        ranks = []
        conditions = []
        resolved = []
        for i in range(samples):
            matrices = [p for p, mask in zip(projections, supported[:, i]) if mask]
            singular = (
                np.linalg.svd(np.vstack(matrices), compute_uv=False)
                if matrices
                else np.array([])
            )
            rank = int(np.sum(singular > 1e-8))
            condition = float(singular[0] / singular[-1]) if rank == 3 else None
            ranks.append(rank)
            conditions.append(condition)
            resolved.append(len(matrices) >= 2 and rank == 3 and condition <= 100)
        resolved = np.asarray(resolved)
        output.append(
            {
                "edge_id": edge.edge_id,
                "curve_domain": [0, 1],
                "parameter_s": s.tolist(),
                "curve3d": xyz.tolist(),
                "view_support": by_view,
                "supported_view_count": supported.sum(axis=0).tolist(),
                "projection_rank": ranks,
                "projection_condition": conditions,
                "resolved_mask": resolved.tolist(),
                "supported_parameter_intervals": [
                    [float(s[r[0]]), float(s[r[-1]])] for r in mask_runs(resolved)
                ],
                "undetermined_parameter_intervals": [
                    [float(s[r[0]]), float(s[r[-1]])] for r in mask_runs(~resolved)
                ],
                "scope": "conditional local projection support, not endpoint or topology identification",
            }
        )
    return {"state": "PARTIAL_SUPPORTED_GEOMETRY", "edges": output}
