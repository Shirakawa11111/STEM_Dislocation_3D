"""Final curve-geometry dispatch on globally selected ordered evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .continuous_curve_graph import (
    GraphSpec,
    evaluate_edge,
    projection_matrix,
    spline_basis,
)
from .periodic_refinement import (
    PeriodicGCVConfig,
    fit_periodic_spline_gcv,
    project_points_to_plane,
    triangulate_periodic_assignment_points,
)
from .spline_refinement import (
    OpenSplineGCVCandidate,
    OpenSplineGCVConfig,
    OpenSplineGCVResult,
    _fit_candidate,
)


@dataclass(frozen=True)
class V4GeometryResult:
    status: str
    method: str
    curves: Mapping[Any, np.ndarray]
    control_points: Mapping[Any, np.ndarray]
    nodes: Mapping[Any, np.ndarray]
    diagnostic: Mapping[str, Any]

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def fit_open_spline_gcv_parameterized(
    points3d: np.ndarray,
    parameter: np.ndarray,
    *,
    config: OpenSplineGCVConfig = OpenSplineGCVConfig(),
) -> OpenSplineGCVResult:
    """Fit endpoint-constrained open GCV on frozen model parameters."""

    points = np.asarray(points3d, dtype=np.float64)
    parameter_array = np.asarray(parameter, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 6:
        raise ValueError("parameterized open GCV points must have shape (N>=6,3)")
    if parameter_array.shape != (len(points),):
        raise ValueError("parameterized open GCV parameter must match points")
    if (
        not np.all(np.isfinite(points))
        or not np.all(np.isfinite(parameter_array))
        or np.any(np.diff(parameter_array) <= 0.0)
        or abs(float(parameter_array[0])) > 1.0e-10
        or abs(float(parameter_array[-1]) - 1.0) > 1.0e-10
    ):
        raise ValueError(
            "parameterized open GCV requires finite increasing parameters "
            "spanning exactly [0,1]"
        )
    records = []
    controls_by_key = {}
    for n_controls in config.control_candidates:
        if n_controls >= len(points):
            continue
        basis = spline_basis(parameter_array, n_controls, periodic=False)
        for smoothness in config.smoothness_candidates:
            controls, fitted, degrees = _fit_candidate(
                points,
                basis,
                n_controls,
                smoothness,
            )
            residual = float(np.sum((points - fitted) ** 2))
            denominator = max(
                (1.0 - degrees / len(points)) ** 2,
                1.0e-12,
            )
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
        raise ValueError("parameterized open GCV has no valid candidate")
    global_minimum = min(item.gcv for item in records)
    threshold = config.relative_gcv_tolerance * global_minimum
    eligible = [item for item in records if item.gcv <= threshold]
    selected = min(
        eligible,
        key=lambda item: (item.n_controls, item.gcv, item.smoothness),
    )
    controls = controls_by_key[(selected.n_controls, selected.smoothness)]
    fitted = evaluate_edge(controls, parameter_array, periodic=False)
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


def _triangulate_open_assignment_edge(
    graph: GraphSpec,
    selected_paths: Mapping[tuple[Any, Any], Any],
    edge_id: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    by_model: dict[int, list[tuple[Any, Any]]] = {}
    for (candidate_edge_id, view_id), path in selected_paths.items():
        if candidate_edge_id != edge_id:
            continue
        for step in path.evidence_steps:
            if step.xy is not None:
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
    if len(parameter_array) < 6:
        raise ValueError(
            f"edge {edge_id!r} has fewer than six triangulated model locations"
        )
    order = np.argsort(parameter_array, kind="stable")
    parameter_array = parameter_array[order]
    point_array = point_array[order]
    support_array = support_array[order]
    if np.any(np.diff(parameter_array) <= 1.0e-12):
        raise ValueError(f"edge {edge_id!r} has duplicate model_s")
    if (
        abs(float(parameter_array[0])) > 1.0e-10
        or abs(float(parameter_array[-1]) - 1.0) > 1.0e-10
    ):
        raise ValueError(f"edge {edge_id!r} lacks triangulated endpoint support")
    return parameter_array, point_array, support_array


def _slip_plane_consistency(
    payload: Mapping[str, Any],
    edge_id: Any,
    points3d: np.ndarray,
) -> dict[str, Any] | None:
    raw_edges = {str(edge["id"]): edge for edge in payload.get("edges", [])}
    edge = raw_edges.get(str(edge_id))
    orientation = payload.get("material", {}).get("orientation_crystal_to_sample")
    normal = None if edge is None else edge.get("slip_plane_normal_miller")
    if orientation is None or normal is None:
        return None
    orientation_array = np.asarray(orientation, dtype=np.float64)
    normal_sample = orientation_array @ np.asarray(normal, dtype=np.float64)
    norm = float(np.linalg.norm(normal_sample))
    if orientation_array.shape != (3, 3) or norm <= 1.0e-12:
        return None
    normal_sample /= norm
    signed = points3d @ normal_sample
    offset = float(np.median(signed))
    residual = signed - offset
    return {
        "role": "diagnostic_only_no_projection",
        "normal_sample": normal_sample.tolist(),
        "fitted_offset_px": offset,
        "residual_rms_px": float(np.sqrt(np.mean(residual**2))),
        "residual_max_abs_px": float(np.max(np.abs(residual))),
    }


def _declared_plane_normal(
    payload: Mapping[str, Any],
    edge_id: Any,
) -> np.ndarray | None:
    raw_edges = {str(edge["id"]): edge for edge in payload.get("edges", [])}
    edge = raw_edges.get(str(edge_id))
    orientation = payload.get("material", {}).get("orientation_crystal_to_sample")
    normal = None if edge is None else edge.get("slip_plane_normal_miller")
    if orientation is None or normal is None:
        return None
    orientation_array = np.asarray(orientation, dtype=np.float64)
    if orientation_array.shape != (3, 3):
        return None
    normal_sample = orientation_array @ np.asarray(normal, dtype=np.float64)
    norm = float(np.linalg.norm(normal_sample))
    return None if norm <= 1.0e-12 else normal_sample / norm


def refine_selected_geometry_v4(
    payload: Mapping[str, Any],
    graph: GraphSpec,
    assignment: Any | None,
    *,
    physical_nodes: Mapping[Any, np.ndarray] | None = None,
    periodic_config: PeriodicGCVConfig = PeriodicGCVConfig(),
    curve_samples: int = 301,
    enforce_declared_slip_plane: bool = False,
) -> V4GeometryResult:
    """Fit the final geometry without changing selected paths or topology."""

    if curve_samples < 16:
        raise ValueError("V4 curve_samples must be at least sixteen")
    periodic_edges = [edge for edge in graph.edges if edge.periodic]
    if periodic_edges:
        if len(graph.edges) != 1 or len(periodic_edges) != 1:
            return V4GeometryResult(
                "UNSUPPORTED_MIXED_PERIODIC_NETWORK",
                "periodic_assignment_model_parameter_gcv_v4",
                {},
                {},
                {},
                {"reason": "V4 periodic dispatch requires exactly one edge"},
            )
        if assignment is None or not hasattr(assignment, "selected_paths"):
            return V4GeometryResult(
                "MISSING_PERIODIC_ASSIGNMENT",
                "periodic_assignment_model_parameter_gcv_v4",
                {},
                {},
                {},
                {"reason": "selected periodic paths are unavailable"},
            )
        edge_id = periodic_edges[0].edge_id
        try:
            model_s, points3d, support = triangulate_periodic_assignment_points(
                graph,
                assignment.selected_paths,
                edge_id,
            )
            plane_projection = None
            normal = _declared_plane_normal(payload, edge_id)
            if enforce_declared_slip_plane:
                if normal is None:
                    raise ValueError("declared periodic slip plane is unavailable")
                points3d, offset, residual = project_points_to_plane(
                    points3d,
                    normal,
                )
                plane_projection = {
                    "role": "enforced_declared_orientation_fitted_offset",
                    "normal_sample": normal.tolist(),
                    "fitted_offset_px": offset,
                    "preprojection_residual_rms_px": float(
                        np.sqrt(np.mean(residual**2))
                    ),
                    "preprojection_residual_max_abs_px": float(
                        np.max(np.abs(residual))
                    ),
                }
            refinement = fit_periodic_spline_gcv(
                points3d,
                parameter=model_s,
                config=periodic_config,
            )
        except ValueError as exc:
            return V4GeometryResult(
                "INSUFFICIENT_PERIODIC_TRIANGULATION",
                "periodic_assignment_model_parameter_gcv_v4",
                {},
                {},
                {},
                {"reason": str(exc)},
            )
        curve = evaluate_edge(
            refinement.control_points,
            np.linspace(0.0, 1.0, curve_samples, endpoint=False),
            periodic=True,
        )
        diagnostic = {
            "model_s": model_s.tolist(),
            "view_support": support.tolist(),
            "n_triangulated_points": int(len(points3d)),
            "gcv": refinement.to_dict(include_controls=False),
            "slip_plane_consistency": _slip_plane_consistency(
                payload,
                edge_id,
                points3d,
            ),
            "slip_plane_projection": plane_projection,
        }
        return V4GeometryResult(
            "ok",
            (
                "periodic_assignment_model_parameter_plane_gcv_v4"
                if enforce_declared_slip_plane
                else "periodic_assignment_model_parameter_gcv_v4"
            ),
            {edge_id: curve},
            {edge_id: refinement.control_points},
            {},
            diagnostic,
        )

    incidence = {node_id: 0 for node_id in graph.nodes}
    for edge in graph.edges:
        incidence[edge.start_node_id] += 1
        incidence[edge.end_node_id] += 1
    supplied_nodes = dict(physical_nodes or {})
    anchored_nodes = {
        node_id: value
        for node_id, value in supplied_nodes.items()
        if node_id in graph.nodes
        and (incidence.get(node_id, 0) > 1 or bool(graph.nodes[node_id].observations))
    }
    released_terminal_nodes = sorted(
        str(node_id) for node_id in supplied_nodes if node_id not in anchored_nodes
    )
    if assignment is None or not hasattr(assignment, "selected_paths"):
        return V4GeometryResult(
            "MISSING_OPEN_ASSIGNMENT",
            "open_assignment_model_parameter_gcv_v4",
            {},
            {},
            {},
            {"reason": "selected open paths are unavailable"},
        )
    curves = {}
    controls = {}
    selections = {}
    supports = {}
    endpoint_uses: dict[Any, list[np.ndarray]] = {
        node_id: [] for node_id in graph.nodes
    }
    try:
        for edge in graph.edges:
            model_s, points3d, support = _triangulate_open_assignment_edge(
                graph,
                assignment.selected_paths,
                edge.edge_id,
            )
            plane_projection = None
            normal = _declared_plane_normal(payload, edge.edge_id)
            if enforce_declared_slip_plane:
                if normal is None:
                    raise ValueError(
                        f"edge {edge.edge_id!r} declared slip plane is unavailable"
                    )
                points3d, offset, residual = project_points_to_plane(
                    points3d,
                    normal,
                )
                plane_projection = {
                    "role": "enforced_declared_orientation_fitted_offset",
                    "normal_sample": normal.tolist(),
                    "fitted_offset_px": offset,
                    "preprojection_residual_rms_px": float(
                        np.sqrt(np.mean(residual**2))
                    ),
                    "preprojection_residual_max_abs_px": float(
                        np.max(np.abs(residual))
                    ),
                }
            if edge.start_node_id in anchored_nodes:
                points3d[0] = anchored_nodes[edge.start_node_id]
            if edge.end_node_id in anchored_nodes:
                points3d[-1] = anchored_nodes[edge.end_node_id]
            refinement = fit_open_spline_gcv_parameterized(
                points3d,
                model_s,
            )
            controls[edge.edge_id] = refinement.control_points
            curves[edge.edge_id] = evaluate_edge(
                refinement.control_points,
                np.linspace(0.0, 1.0, curve_samples),
                periodic=False,
            )
            selections[str(edge.edge_id)] = refinement.to_dict(include_controls=False)
            supports[str(edge.edge_id)] = {
                "model_s": model_s.tolist(),
                "view_support": support.tolist(),
                "n_triangulated_points": int(len(points3d)),
                "slip_plane_projection": plane_projection,
            }
            endpoint_uses[edge.start_node_id].append(curves[edge.edge_id][0])
            endpoint_uses[edge.end_node_id].append(curves[edge.edge_id][-1])
    except ValueError as exc:
        return V4GeometryResult(
            "OPEN_GCV_FAILED",
            (
                "open_assignment_model_parameter_plane_gcv_v4"
                if enforce_declared_slip_plane
                else "open_assignment_model_parameter_gcv_v4"
            ),
            {},
            {},
            {},
            {"reason": str(exc)},
        )
    nodes = {
        node_id: (
            anchored_nodes[node_id]
            if node_id in anchored_nodes
            else np.mean(uses, axis=0)
        )
        for node_id, uses in endpoint_uses.items()
        if uses or node_id in anchored_nodes
    }
    if not all(
        np.all(np.isfinite(value)) for value in (*curves.values(), *nodes.values())
    ):
        return V4GeometryResult(
            "OPEN_GCV_NONFINITE",
            "open_assignment_model_parameter_gcv_v4",
            {},
            {},
            {},
            {"reason": "open GCV produced non-finite geometry"},
        )
    diagnostic = {
        "edge_selections": selections,
        "assignment_triangulation": supports,
        "physical_node_policy": {
            "anchored_node_ids": sorted(str(item) for item in anchored_nodes),
            "released_unobserved_terminal_node_ids": released_terminal_nodes,
            "rule": "anchor_shared_or_independently_observed_nodes_only",
        },
    }
    return V4GeometryResult(
        "ok",
        (
            "open_assignment_model_parameter_plane_gcv_v4"
            if enforce_declared_slip_plane
            else "open_assignment_model_parameter_gcv_v4"
        ),
        curves,
        controls,
        nodes,
        diagnostic,
    )


__all__ = [
    "V4GeometryResult",
    "fit_open_spline_gcv_parameterized",
    "refine_selected_geometry_v4",
]
