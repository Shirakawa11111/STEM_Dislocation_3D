"""Terminal observability gate for open endpoints and periodic curve gauge."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .continuous_curve_graph import make_rotation_matrix

PASS = "ENDPOINT_OBSERVABILITY_PASS"
FAILED_OPEN = "FAILED_UNANCHORED_OPEN_ENDPOINTS"
AMBIGUOUS_PERIODIC = "AMBIGUOUS_PERIODIC_GAUGE"


def _view_projection(view, reference_tilt_deg):
    relative_tilt = float(view.get("tilt_deg", 0.0)) - float(reference_tilt_deg)
    rotation = make_rotation_matrix(relative_tilt, float(view.get("phi_deg", 0.0)))
    affine = np.asarray(view.get("affine_2x2", np.eye(2)), dtype=np.float64)
    if affine.shape != (2, 2) or abs(float(np.linalg.det(affine))) < 1.0e-12:
        raise ValueError("view affine must be a nonsingular 2x2 matrix")
    return affine @ rotation[:2, :]


def _endpoint_support(node, views, reference_tilt, config):
    observations = node.get("observations", {})
    supported = sorted(view_id for view_id in observations if view_id in views)
    boundary = node.get("physical_boundary_constraint")
    allowed_types = set(config["allowed_verified_boundary_constraint_types"])
    boundary_residual = (
        boundary.get("result_constraint_residual_px")
        if isinstance(boundary, Mapping)
        else None
    )
    boundary_residual = (
        float(boundary_residual)
        if boundary_residual is not None and math.isfinite(float(boundary_residual))
        else None
    )
    boundary_pass = bool(
        isinstance(boundary, Mapping)
        and boundary.get("verified") is True
        and boundary.get("type") in allowed_types
        and boundary.get("enforced_in_solver") is True
        and boundary_residual is not None
        and boundary_residual
        <= float(config["maximum_boundary_constraint_residual_px"])
    )
    if supported:
        matrices = np.vstack(
            [_view_projection(views[view_id], reference_tilt) for view_id in supported]
        )
        singular = np.linalg.svd(matrices, compute_uv=False)
        tolerance = max(matrices.shape) * np.finfo(float).eps * singular[0]
        rank = int(np.sum(singular > tolerance))
        condition = (
            float(singular[0] / singular[-1])
            if rank == 3 and singular[-1] > 0.0
            else float("inf")
        )
        tilts = [float(views[view_id].get("tilt_deg", 0.0)) for view_id in supported]
        tilt_span = float(max(tilts) - min(tilts))
    else:
        rank = 0
        condition = float("inf")
        tilt_span = 0.0
        singular = np.asarray([], dtype=np.float64)
    observed_pass = (
        len(supported) >= int(config["minimum_observed_views"])
        and tilt_span >= float(config["minimum_tilt_span_deg"])
        and rank >= int(config["required_projection_rank"])
        and condition <= float(config["maximum_projection_condition"])
    )
    return {
        "node_id": str(node.get("node_id")),
        "supported_views": supported,
        "n_supported_views": len(supported),
        "tilt_span_deg": tilt_span,
        "projection_rank": rank,
        "projection_condition": condition if math.isfinite(condition) else None,
        "projection_singular_values": singular.tolist(),
        "observed_endpoint_pass": bool(observed_pass),
        "verified_boundary_constraint_pass": boundary_pass,
        "boundary_constraint_residual_px": boundary_residual,
        "pass": bool(observed_pass or boundary_pass),
    }


def _periodic_support(edge, config):
    evidence = edge.get("periodic_gauge_evidence")
    if not isinstance(evidence, Mapping):
        return {
            "edge_id": str(edge.get("edge_id")),
            "evidence_present": False,
            "pass": False,
            "reason": "periodic gauge evidence is missing",
        }
    supported = list(evidence.get("supported_views", []))
    status = evidence.get("status")
    gap = evidence.get("ambiguity_gap")
    gap = float(gap) if gap is not None and math.isfinite(float(gap)) else None
    passed = (
        status == config["required_status"]
        and len(set(supported)) >= int(config["minimum_supported_views"])
        and gap is not None
        and gap >= float(config["minimum_ambiguity_gap"])
    )
    return {
        "edge_id": str(edge.get("edge_id")),
        "evidence_present": True,
        "status": status,
        "supported_views": sorted(set(str(value) for value in supported)),
        "n_supported_views": len(set(supported)),
        "ambiguity_gap": gap,
        "pass": bool(passed),
    }


def assess_endpoint_observability(session, policy):
    """Assess whether curve endpoints/gauge justify a successful terminal."""

    if policy.get("schema") != "osm-cgi-endpoint-observability-policy-v1":
        raise ValueError("unsupported endpoint observability policy")
    views = {str(view["id"]): view for view in session.get("views", [])}
    reference_id = str(session.get("reference_view_id", ""))
    if reference_id not in views:
        raise ValueError("reference view is unavailable")
    reference_tilt = float(views[reference_id].get("tilt_deg", 0.0))
    nodes = {str(node["node_id"]): node for node in session.get("nodes", [])}
    degrees = {node_id: 0 for node_id in nodes}
    periodic = []
    for edge in session.get("edges", []):
        if bool(edge.get("periodic", False)):
            periodic.append(_periodic_support(edge, policy["periodic_gauge"]))
            continue
        for key in ("start_node_id", "end_node_id"):
            node_id = str(edge[key])
            if node_id not in nodes:
                raise ValueError(f"edge references unavailable node: {node_id}")
            degrees[node_id] += 1
    endpoints = [
        _endpoint_support(
            nodes[node_id], views, reference_tilt, policy["open_endpoint"]
        )
        for node_id, degree in sorted(degrees.items())
        if degree == 1
    ]
    failed_endpoints = [item["node_id"] for item in endpoints if not item["pass"]]
    failed_periodic = [item["edge_id"] for item in periodic if not item["pass"]]
    if failed_endpoints:
        status = FAILED_OPEN
    elif failed_periodic:
        status = AMBIGUOUS_PERIODIC
    else:
        status = PASS
    recommended = policy["terminal_mapping"][status]
    return {
        "schema": "osm-cgi-endpoint-observability-result-v1",
        "status": status,
        "recommended_terminal_status": recommended,
        "open_endpoints": endpoints,
        "periodic_edges": periodic,
        "failed_open_endpoint_ids": failed_endpoints,
        "failed_periodic_edge_ids": failed_periodic,
        "n_open_endpoints": len(endpoints),
        "n_periodic_edges": len(periodic),
        "claim_boundary": policy["claim_boundary"],
    }


__all__ = [
    "AMBIGUOUS_PERIODIC",
    "FAILED_OPEN",
    "PASS",
    "assess_endpoint_observability",
]
