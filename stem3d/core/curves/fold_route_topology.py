"""Fold-local source allocation, parameter mapping and finite topology LOVO.

Training receives only view-local evidence from held-in views. Held-out image
evidence is requested after all training graphs and fits have been locked.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .continuous_curve_graph import (
    EdgeSpec,
    GraphSpec,
    NodeSpec,
    _fixed_observation_indices,
    evaluate_edge,
    fit_continuous_curve_graph,
    project_points,
    projection_matrix,
)
from .image_route_integration import (
    RouteIntegrationConfig,
    SourceCapacityPath,
    _extent_ok,
    capacity_audit,
    solve_source_capacity,
)
from .overlap_assignment import (
    GlobalAssignmentConfig,
    PathCandidate,
    PathFamily,
    _build_assignment_milp,
    _overlap_domain_sha256,
    _solve_milp,
    collect_overlap_cell_probabilities,
)
from .partial_image_routes import (
    PartialRoutePath,
    audit_partial_occupancy,
    partial_route_path,
)
from .route_decision import graph_evidence_budget
from .topology_selection import _split_observation


def json_value(value):
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return json_value(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class FoldRouteConfig:
    partial_edge_ids: tuple = ("C03_upper", "C03_lower", "C05_right")
    weak_response_threshold: float = 0.28
    minimum_assignment_margin: float = 0.1
    minimum_held_coverage: float = 0.8
    minimum_held_points: int = 4
    minimum_training_points: int = 4
    split_parameter: float = 0.5
    closed_observed_fraction: float = 0.75
    minimum_topology_margin_px: float = 0.25
    maximum_lovo_rmse_px: float = 5.0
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
        if (
            not 0 < self.weak_response_threshold <= 1
            or not 0 < self.minimum_held_coverage <= 1
        ):
            raise ValueError("support thresholds must lie in (0,1]")
        if self.minimum_held_points < 2 or self.minimum_training_points < 2:
            raise ValueError("support needs at least two source points")
        if (
            not 0 < self.split_parameter < 1
            or not 0 < self.closed_observed_fraction < 1
        ):
            raise ValueError(
                "split and observed closed fraction must lie strictly inside (0,1)"
            )
        if (
            min(self.minimum_assignment_margin, self.minimum_topology_margin_px) < 0
            or self.maximum_lovo_rmse_px <= 0
        ):
            raise ValueError("invalid decision thresholds")
        if (
            self.solver_options.get("calibrate") is not False
            or self.solver_options.get("infer_visibility") is not False
        ):
            raise ValueError(
                "fold fitting requires explicitly frozen calibration and visibility"
            )


@dataclass(frozen=True)
class TopologyComparison:
    comparison_id: str
    edge_ids: tuple
    hypotheses: tuple[str, ...]

    def __post_init__(self):
        allowed = {
            "open",
            "closed",
            "continuation",
            "independent_segments",
            "independent_crossing",
            "shared_node",
        }
        if (
            len(set(self.hypotheses)) < 2
            or len(set(self.hypotheses)) != len(self.hypotheses)
            or set(self.hypotheses) - allowed
        ):
            raise ValueError(
                "comparison requires distinct, supported finite hypotheses"
            )
        if not self.edge_ids or len(set(self.edge_ids)) != len(self.edge_ids):
            raise ValueError("comparison requires distinct physical source edge IDs")


def view_evidence_record(evidence):
    """Content identity of primitive evidence, before physical source assignment."""
    return {
        "source_shapes": evidence.source_shapes,
        "primary": sorted(
            [[e, v, fid] for (e, v), fid in evidence.primary_ids.items()], key=repr
        ),
        "proposals": [
            {
                "view_id": v,
                "fragment_id": fid,
                "points": p.points,
                "response": p.response,
                "closed": p.closed,
                "sigma_px": p.sigma_px,
                "pixels": sorted(p.pixels),
            }
            for v, rows in sorted(evidence.proposals.items(), key=lambda x: repr(x[0]))
            for fid, p in sorted(rows.items())
        ],
        "extraction_failures": evidence.extraction_failures,
    }


def axis_coordinate(view, reference, points):
    phi = math.radians(reference.phi_deg)
    axis = np.array([math.cos(phi), math.sin(phi)])
    detector_axis = axis @ np.linalg.inv(view.affine)
    if not np.allclose(
        detector_axis @ projection_matrix(view, reference.tilt_deg),
        np.r_[axis, 0.0],
        atol=1e-8,
    ):
        raise ValueError("common tilt-axis mapping is unavailable for this calibration")
    if np.any(view.initial_translation_px) or view.initial_tilt_correction_deg:
        raise ValueError("fold axis mapping requires zero initial nuisance corrections")
    return (np.asarray(points) - view.offset) @ detector_axis


def _path_cost(proposal, primary, support_fraction):
    localization = float(np.mean(cKDTree(primary.points).query(proposal.points)[0]))
    strength = float(np.mean(-np.log(np.clip(proposal.response, 0.05, 1))))
    return 10.0 * strength + 20.0 * (1.0 - support_fraction) + localization


def certify_source_alternatives(families, assignment, edge_ids, threshold):
    """Require the alternative to change the target, leaving all competitors free."""
    domain = collect_overlap_cell_probabilities(families)
    consumers = {}
    for family in families:
        for path in family.candidates:
            for cell in path.unique_cells | path.overlap_cells:
                consumers.setdefault(cell, set()).add(path.edge_id)
    for cell, users in consumers.items():
        if len(users) > 1:
            domain[cell] = 0.05
    if _overlap_domain_sha256(domain) != assignment.overlap_domain_sha256:
        raise ValueError(
            "local association certificate changed the global capacity domain"
        )
    options = GlobalAssignmentConfig(
        minimum_margin_per_group=threshold,
        overlap_tv_penalty=0.0,
        deduplicate_equivalent_paths=False,
    )
    model = _build_assignment_milp(
        families, options, fixed_overlap_cell_probabilities=domain
    )
    output = {}
    for eid in edge_ids:
        indices = [
            index
            for index, path in model.path_variables
            if path.edge_id == eid
            and assignment.selected_paths.get((path.edge_id, path.view_id)) is path
        ]
        if not indices or assignment.mip_gap != 0.0:
            output[str(eid)] = {
                "state": "ASSIGNMENT_NOT_CERTIFIED",
                "n_groups": len(indices),
            }
            continue
        alternative = _solve_milp(model, options, exclude_path_indices=indices)
        certified = bool(
            alternative.success
            and alternative.x is not None
            and float(getattr(alternative, "mip_gap", math.inf)) == 0.0
        )
        alternative_objective = float(alternative.fun) if certified else None
        margin = alternative_objective - assignment.objective if certified else None
        changed = []
        if certified:
            for index, path in model.path_variables:
                if alternative.x[index] < 0.5:
                    continue
                current = assignment.selected_paths[path.edge_id, path.view_id]
                if current.path_id != path.path_id:
                    changed.append(
                        {
                            "edge_id": path.edge_id,
                            "view_id": path.view_id,
                            "selected_path_id": current.path_id,
                            "alternative_path_id": path.path_id,
                        }
                    )
        if certified and not any(row["edge_id"] == eid for row in changed):
            raise ValueError("target-conditioned alternative did not change its target")
        output[str(eid)] = {
            "state": (
                "PASS"
                if certified and margin / len(indices) >= threshold
                else (
                    "AMBIGUOUS_ASSOCIATION" if certified else "ASSIGNMENT_NOT_CERTIFIED"
                )
            ),
            "n_groups": len(indices),
            "best_objective": assignment.objective,
            "alternative_objective": alternative_objective,
            "margin": margin,
            "normalized_margin": margin / len(indices) if certified else None,
            "mip_gap": float(alternative.mip_gap) if certified else None,
            "changed_groups": changed,
            "solver_message": str(alternative.message),
            "all_other_source_edges_free": True,
        }
    return output


def comparison_association(training, edge_ids, threshold):
    certificates = [
        training["association_certificates"].get(str(eid), {}) for eid in edge_ids
    ]
    if any(
        row.get("margin") is None or row.get("mip_gap") != 0.0 for row in certificates
    ):
        return {"state": "ASSIGNMENT_NOT_CERTIFIED", "normalized_margin": None}
    count = sum(row["n_groups"] for row in certificates)
    # The union of target-change events has minimum objective equal to the
    # minimum of the individually constrained optima.
    margin = min(row["margin"] for row in certificates) / max(count, 1)
    return {
        "state": "PASS" if margin >= threshold else "AMBIGUOUS_ASSOCIATION",
        "normalized_margin": margin,
        "source_edge_ids": list(edge_ids),
        "n_groups": count,
    }


def prepare_training_fold(
    design, held_view_id, evidence_by_view, config=FoldRouteConfig()
):
    """Construct all data-dependent training state without accepting held evidence."""
    training_ids = tuple(v for v in design.views if v != held_view_id)
    if held_view_id not in design.views or len(training_ids) < 2:
        raise ValueError("strict LOVO needs at least three declared views")
    if set(evidence_by_view) != set(training_ids):
        raise ValueError("training evidence must contain exactly the held-in views")
    for v, evidence in evidence_by_view.items():
        if (
            set(evidence.proposals) != {v}
            or set(evidence.source_shapes) != {v}
            or any(vid != v for _, vid in evidence.primary_ids)
        ):
            raise ValueError("primitive evidence must be local to its declared view")
    extent = RouteIntegrationConfig()
    reference = design.views[design.reference_view_id]
    pools, bounds, coordinate = {}, {}, {}
    for edge in design.edges:
        if edge.edge_id in config.partial_edge_ids and edge.periodic:
            raise ValueError(
                "axis-mapped source templates must be open; closure is a later hypothesis"
            )
        values = []
        for v, evidence in evidence_by_view.items():
            primary_id = evidence.primary_ids.get((edge.edge_id, v))
            if primary_id is None:
                pools[edge.edge_id, v] = []
                continue
            primary = evidence.proposals[v][primary_id]
            pool = [
                p
                for p in evidence.proposals[v].values()
                if p.closed == edge.periodic
                and _extent_ok(p.points, primary.points, extent, edge.periodic)
            ]
            pools[edge.edge_id, v] = sorted(pool, key=lambda p: p.fragment_id)
            if edge.edge_id in config.partial_edge_ids:
                for p in pool:
                    q = axis_coordinate(design.views[v], reference, p.points)
                    coordinate[edge.edge_id, v, p.fragment_id] = q
                    values.extend([float(q.min()), float(q.max())])
        if edge.edge_id in config.partial_edge_ids and values:
            lo, hi = min(values), max(values)
            if hi - lo <= 1e-6:
                raise ValueError(
                    "training candidates have no resolvable parameter extent"
                )
            bounds[edge.edge_id] = (lo, hi)
    families = []
    for edge in design.edges:
        for v, evidence in evidence_by_view.items():
            candidates = []
            fid = evidence.primary_ids.get((edge.edge_id, v))
            primary = None if fid is None else evidence.proposals[v][fid]
            for p in pools[edge.edge_id, v]:
                if edge.edge_id in config.partial_edge_ids:
                    lo, hi = bounds[edge.edge_id]
                    s = (coordinate[edge.edge_id, v, p.fragment_id] - lo) / (hi - lo)
                    path = partial_route_path(
                        edge.edge_id,
                        v,
                        p,
                        s,
                        evidence.source_shapes[v],
                        threshold=config.weak_response_threshold,
                        reverse=s[-1] < s[0],
                        mapping_id="training_axis_union",
                    )
                    if path.is_null:
                        continue
                    cost = _path_cost(
                        p, primary, float(np.mean(path.observation.fit_mask))
                    )
                    path = replace(path, total_cost=cost)
                    path.support["training_axis_bounds_px"] = [lo, hi]
                else:
                    width = evidence.source_shapes[v][1]
                    cells = frozenset(
                        (v, "native-pixel", y * width + x) for x, y in p.pixels
                    )
                    cost = _path_cost(
                        p,
                        primary,
                        float(np.mean(p.response >= config.weak_response_threshold)),
                    )
                    path = SourceCapacityPath(
                        edge.edge_id,
                        v,
                        p.fragment_id,
                        cost,
                        (),
                        False,
                        cells,
                        frozenset(),
                    )
                candidates.append(path)
            candidates.append(PathCandidate(edge.edge_id, v, "null", 100.0, (), True))
            families.append(PathFamily(edge.edge_id, v, tuple(candidates)))
    assignment = solve_source_capacity(
        families,
        GlobalAssignmentConfig(
            minimum_margin_per_group=config.minimum_assignment_margin,
            overlap_tv_penalty=0.0,
            deduplicate_equivalent_paths=False,
        ),
    )
    capacity = capacity_audit(assignment)
    partial = replace(
        assignment,
        selected_paths={
            key: p
            for key, p in assignment.selected_paths.items()
            if key[0] in config.partial_edge_ids
        },
    )
    independent = audit_partial_occupancy(
        partial, {v: e.source_shapes[v] for v, e in evidence_by_view.items()}
    )
    input_hashes = {
        str(v): fingerprint(view_evidence_record(e))
        for v, e in evidence_by_view.items()
    }
    report = {
        "held_view_id": held_view_id,
        "training_view_ids": list(training_ids),
        "training_evidence_sha256": input_hashes,
        "parameter_bounds_px": bounds,
        "parameter_bound_source_views": list(training_ids),
        "candidate_pools": [
            {"edge_id": e, "view_id": v, "fragment_ids": [p.fragment_id for p in pool]}
            for (e, v), pool in pools.items()
        ],
        "assignment": assignment.to_dict(),
        "association_certificates": certify_source_alternatives(
            families,
            assignment,
            config.partial_edge_ids,
            config.minimum_assignment_margin,
        ),
        "capacity_audit": capacity,
        "independent_partial_audit": independent,
        "source_assignment_method": "image-only costs; simultaneous native-pixel MILP on held-in views",
        "source_cost_definition": "10*mean(-log(clipped_response))+20*(1-supported_fraction)+mean_distance_to_view_local_primary_px",
        "assignment_feedback": "none; topology-neutral source pool and costs are frozen before topology fitting",
        "all_declared_source_edges": [e.edge_id for e in design.edges],
        "baseline_selected_paths_used": False,
        "full_data_geometry_used": False,
    }
    report["training_state_sha256"] = fingerprint(report)
    return {
        "assignment": assignment,
        "bounds": bounds,
        "training_view_ids": training_ids,
        "report": report,
    }


def _training_base_graph(design, prepared, edge_ids, config):
    edges = []
    source_edges = {e.edge_id: e for e in design.edges}
    nodes = {}
    for eid in edge_ids:
        edge = source_edges[eid]
        observations = {}
        for v in prepared["training_view_ids"]:
            path = prepared["assignment"].selected_paths.get((eid, v))
            if isinstance(path, PartialRoutePath) and not path.is_null:
                obs = copy.deepcopy(path.observation)
                if (
                    len(_fixed_observation_indices(obs))
                    >= config.minimum_training_points
                ):
                    observations[v] = obs
        if len(observations) < 2:
            raise ValueError(f"{eid}: fewer than two assigned training views")
        # Source waypoints remain initialization hints. No inherited full-data
        # node positions or endpoint observations enter these topology fits.
        for nid in (edge.start_node_id, edge.end_node_id):
            nodes[nid] = NodeSpec(nid, design.nodes[nid].kind)
        edges.append(replace(edge, observations=observations))
    return GraphSpec(
        copy.deepcopy(design.views), nodes, edges, design.reference_view_id
    )


def build_fold_hypothesis(base, kind, config):
    """Return a graph plus explicit source-domain to model-domain transforms."""
    if kind in {"open", "continuation"}:
        graph = copy.deepcopy(base)
        transforms = [
            {
                "edge_id": e.edge_id,
                "source_edge_id": e.edge_id,
                "source_interval": [0.0, 1.0],
                "model_scale": 1.0,
                "right_inclusive": True,
            }
            for e in graph.edges
        ]
        return graph, transforms
    if kind == "closed":
        edges = []
        nodes = {}
        transforms = []
        fraction = config.closed_observed_fraction
        for edge in base.edges:
            observations = {}
            for v, obs in edge.observations.items():
                observations[v] = replace(
                    obs,
                    fixed_curve_parameters=obs.fixed_curve_parameters * fraction,
                    visible_intervals=tuple(
                        (a * fraction, b * fraction) for a, b in obs.visible_intervals
                    ),
                    visibility_prior_intervals=(
                        None
                        if obs.visibility_prior_intervals is None
                        else tuple(
                            (a * fraction, b * fraction)
                            for a, b in obs.visibility_prior_intervals
                        )
                    ),
                )
            nodes[edge.start_node_id] = NodeSpec(edge.start_node_id, "virtual_seam")
            edges.append(
                replace(
                    edge,
                    periodic=True,
                    end_node_id=edge.start_node_id,
                    observations=observations,
                )
            )
            transforms.append(
                {
                    "edge_id": edge.edge_id,
                    "source_edge_id": edge.edge_id,
                    "source_interval": [0.0, 1.0],
                    "model_scale": fraction,
                    "right_inclusive": True,
                }
            )
        return GraphSpec(base.views, nodes, edges, base.reference_view_id), transforms
    nodes, edges, transforms = {}, [], []
    cut = config.split_parameter
    for edge in base.edges:
        split = {
            v: _split_observation(obs, cut) for v, obs in edge.observations.items()
        }
        for side, (lo, hi) in enumerate(((0.0, cut), (cut, 1.0))):
            observations = {
                v: pair[side]
                for v, pair in split.items()
                if len(_fixed_observation_indices(pair[side]))
                >= config.minimum_training_points
            }
            if len(observations) < 2:
                raise ValueError(
                    f"{edge.edge_id}: split side {side} lacks training support"
                )
            start = f"{edge.edge_id}:{side}:start"
            end = f"{edge.edge_id}:{side}:end"
            if kind == "shared_node":
                if side == 0:
                    end = "fold-shared-node"
                else:
                    start = "fold-shared-node"
            nodes[start] = NodeSpec(
                start, "junction" if start == "fold-shared-node" else "endpoint"
            )
            nodes[end] = NodeSpec(
                end, "junction" if end == "fold-shared-node" else "endpoint"
            )
            eid = f"{edge.edge_id}:{side}"
            edges.append(
                EdgeSpec(
                    eid,
                    start,
                    end,
                    observations,
                    False,
                    max(4, edge.n_control_points // 2 + 1),
                )
            )
            transforms.append(
                {
                    "edge_id": eid,
                    "source_edge_id": edge.edge_id,
                    "source_interval": [lo, hi],
                    "model_scale": 1.0,
                    "right_inclusive": side == 1,
                }
            )
    return GraphSpec(base.views, nodes, edges, base.reference_view_id), transforms


def _fit_hypothesis(graph, options):
    try:
        fit = fit_continuous_curve_graph(graph, **dict(options))
    except (ValueError, np.linalg.LinAlgError) as exc:
        return None, {"status": "solver_error", "message": str(exc)}
    record = {
        "status": fit.status,
        "failure_stage": fit.diagnostics.get("failure_stage"),
        "diagnostics": json_value(fit.diagnostics),
        "nodes3d": json_value(fit.nodes3d),
        "edge_control_points": json_value(fit.edge_control_points),
    }
    return fit, record


def fit_training_comparisons(design, prepared, comparisons, config):
    from ...io.session import graph_spec_to_dict

    trained = {}
    for comparison in comparisons:
        records = []
        try:
            base = _training_base_graph(design, prepared, comparison.edge_ids, config)
        except ValueError as exc:
            trained[comparison.comparison_id] = {
                "comparison": comparison,
                "hypotheses": [],
                "state": "INSUFFICIENT_TRAINING_EVIDENCE",
                "message": str(exc),
            }
            continue
        for kind in comparison.hypotheses:
            try:
                graph, transforms = build_fold_hypothesis(base, kind, config)
                # This payload is also a deterministic initialization manifest:
                # the solver constructs its initial geometry from it.
                graph_payload = graph_spec_to_dict(graph)
                if any(
                    prepared["report"]["held_view_id"] in e.observations
                    for e in graph.edges
                ):
                    raise ValueError("held-out edge observation entered training")
                if any(n.observations for n in graph.nodes.values()):
                    raise ValueError(
                        "topology fitting unexpectedly received node targets"
                    )
                fit, record = _fit_hypothesis(graph, config.solver_options)
                row = {
                    "hypothesis_id": kind,
                    "graph": graph,
                    "fit": fit,
                    "transforms": transforms,
                    "report": {
                        "hypothesis_id": kind,
                        "training_graph": graph_payload,
                        "training_graph_sha256": fingerprint(graph_payload),
                        "transforms": transforms,
                        "training_evidence_budget": graph_evidence_budget(graph),
                        "fit": record,
                        "held_view_excluded_from_edges": True,
                        "held_view_excluded_from_nodes": True,
                        "solver_options": dict(config.solver_options),
                    },
                }
            except (ValueError, np.linalg.LinAlgError) as exc:
                row = {
                    "hypothesis_id": kind,
                    "graph": None,
                    "fit": None,
                    "transforms": [],
                    "report": {
                        "hypothesis_id": kind,
                        "fit": {
                            "status": "insufficient_training_support",
                            "message": str(exc),
                        },
                    },
                }
            row["report"]["training_fit_sha256"] = fingerprint(row["report"])
            records.append(row)
        budgets = [
            r["report"].get("training_evidence_budget", {}).get("sha256")
            for r in records
        ]
        state = (
            "PASS"
            if None not in budgets and len(set(budgets)) == 1
            else "EVIDENCE_BUDGET_MISMATCH"
        )
        if any(
            r["report"]
            .get("training_evidence_budget", {})
            .get("multiply_owned_source_samples", 0)
            for r in records
        ):
            state = "EVIDENCE_CAPACITY_CONFLICT"
        trained[comparison.comparison_id] = {
            "comparison": comparison,
            "hypotheses": records,
            "state": state,
        }
    return trained


def prepare_held_validation(design, prepared, evidence, config):
    held = prepared["report"]["held_view_id"]
    if set(evidence.proposals) != {held} or set(evidence.source_shapes) != {held}:
        raise ValueError("held-out validation must contain only the scoring view")
    reference = design.views[design.reference_view_id]
    rows = {}
    for eid in config.partial_edge_ids:
        fid = evidence.primary_ids.get((eid, held))
        if fid is None or eid not in prepared["bounds"]:
            rows[eid] = {"state": "INSUFFICIENT_HELD_EVIDENCE"}
            continue
        p = evidence.proposals[held][fid]
        lo, hi = prepared["bounds"][eid]
        raw = (axis_coordinate(design.views[held], reference, p.points) - lo) / (
            hi - lo
        )
        outside = (raw < 0) | (raw > 1)
        reverse = raw[-1] < raw[0]
        path = partial_route_path(
            eid,
            held,
            p,
            np.clip(raw, 0, 1),
            evidence.source_shapes[held],
            threshold=config.weak_response_threshold,
            released_mask=outside,
            reverse=reverse,
            mapping_id="apply_training_bounds_for_scoring_only",
        )
        raw_ordered = raw[::-1] if reverse else raw
        h, w = evidence.source_shapes[held]
        q = path.observation.polyline
        strength = np.asarray(path.observation.presence_score)
        eligible = (
            (strength >= config.weak_response_threshold)
            & (q[:, 0] > 1)
            & (q[:, 0] < w - 2)
            & (q[:, 1] > 1)
            & (q[:, 1] < h - 2)
        )
        eligible &= raw_ordered >= np.maximum.accumulate(raw_ordered) - 1e-8
        mask = path.observation.fit_mask
        coverage = float(mask.sum() / max(eligible.sum(), 1))
        state = (
            "PASS"
            if mask.sum() >= config.minimum_held_points
            and coverage >= config.minimum_held_coverage
            else "INSUFFICIENT_HELD_EVIDENCE"
        )
        payload = {
            "state": state,
            "edge_id": eid,
            "view_id": held,
            "fragment_id": fid,
            "training_parameter_bounds_px": [lo, hi],
            "raw_training_parameters": raw_ordered.tolist(),
            "outside_training_domain": ((raw_ordered < 0) | (raw_ordered > 1)).tolist(),
            "eligible_source_points": int(eligible.sum()),
            "scored_source_points": int(mask.sum()),
            "held_domain_coverage": coverage,
            "support": path.support,
            "scoring_selection": "view-local primary proposal; independent of topology fit and score",
        }
        payload["validation_budget_sha256"] = fingerprint(payload)
        rows[eid] = payload
    occupancy = {}
    for edge in design.edges:
        eid = edge.edge_id
        if eid in rows and "support" in rows[eid]:
            pixels = rows[eid]["support"]["source_pixels_xy"]
        elif eid not in config.partial_edge_ids:
            fid = evidence.primary_ids.get((eid, held))
            pixels = () if fid is None else evidence.proposals[held][fid].pixels
        else:
            pixels = ()
        for pixel in pixels:
            occupancy.setdefault(tuple(pixel), set()).add(eid)
    for eid, row in rows.items():
        conflicts = [
            list(pixel)
            for pixel, owners in occupancy.items()
            if eid in owners and len(owners) > 1
        ]
        row["conflicting_source_pixels"] = conflicts
        if conflicts:
            row["state"] = "HELD_EVIDENCE_CAPACITY_CONFLICT"
        row["validation_budget_sha256"] = fingerprint(
            {k: v for k, v in row.items() if k != "validation_budget_sha256"}
        )
    return rows


def score_held_hypothesis(design, trained, validation, edge_ids, held):
    if trained["fit"] is None or trained["fit"].status not in {
        "ok",
        "ok_calibration_rollback",
    }:
        return {
            "state": "TRAINING_SOLVER_FAILURE",
            "rmse_px": None,
            "source_residuals": [],
        }
    residuals = []
    budget = []
    for eid in edge_ids:
        row = validation[eid]
        if row["state"] != "PASS":
            return {"state": row["state"], "rmse_px": None, "source_residuals": []}
        support = row["support"]
        s = np.asarray(support["curve_parameters"])
        xy = np.asarray(support["source_points_xy"])
        indices = np.flatnonzero(support["fit_mask"])
        used = set()
        for transform in trained["transforms"]:
            if transform["source_edge_id"] != eid:
                continue
            lo, hi = transform["source_interval"]
            selected = indices[
                (s[indices] >= lo)
                & (
                    (s[indices] <= hi)
                    if transform["right_inclusive"]
                    else (s[indices] < hi)
                )
            ]
            if not len(selected):
                continue
            model_s = (s[selected] - lo) / (hi - lo) * transform["model_scale"]
            edge = next(
                e for e in trained["graph"].edges if e.edge_id == transform["edge_id"]
            )
            projected = project_points(
                evaluate_edge(
                    trained["fit"].edge_control_points[edge.edge_id],
                    model_s,
                    edge.periodic,
                ),
                design.views[held],
                design.views[design.reference_view_id].tilt_deg,
            )
            errors = np.linalg.norm(projected - xy[selected], axis=1)
            for index, error, point in zip(selected, errors, projected):
                if int(index) in used:
                    raise ValueError("held source sample scored twice")
                used.add(int(index))
                residuals.append(
                    {
                        "source_edge_id": eid,
                        "source_index": int(index),
                        "view_id": held,
                        "curve_parameter": float(s[index]),
                        "model_parameter": float(
                            (s[index] - lo) / (hi - lo) * transform["model_scale"]
                        ),
                        "source_xy": xy[index].tolist(),
                        "predicted_xy": point.tolist(),
                        "residual_px": float(error),
                    }
                )
            budget.extend((eid, int(i)) for i in selected)
        if used != set(map(int, indices)):
            return {
                "state": "HELD_SCORE_BUDGET_MISMATCH",
                "rmse_px": None,
                "source_residuals": residuals,
            }
    values = np.asarray([r["residual_px"] for r in residuals])
    return {
        "state": "PASS",
        "rmse_px": float(np.sqrt(np.mean(values**2))),
        "hd95_px": float(np.percentile(values, 95)),
        "n_source_points": len(values),
        "scored_source_budget_sha256": fingerprint(sorted(budget)),
        "source_residuals": residuals,
    }


def execute_fold(
    design,
    held_view_id,
    provider,
    comparisons,
    config=FoldRouteConfig(),
    training_locked=None,
):
    """Provider(view_id, purpose) is called for scoring only after training locks."""
    training = {v: provider(v, "training") for v in design.views if v != held_view_id}
    prepared = prepare_training_fold(design, held_view_id, training, config)
    trained = fit_training_comparisons(design, prepared, comparisons, config)
    from ...io.session import graph_spec_to_dict

    def training_digest():
        return fingerprint(
            {
                "assignment": prepared["assignment"].to_dict(),
                "bounds": prepared["bounds"],
                "comparisons": {
                    key: [
                        {
                            "graph": (
                                None
                                if r["graph"] is None
                                else graph_spec_to_dict(r["graph"])
                            ),
                            "report": r["report"],
                            "controls": (
                                None
                                if r["fit"] is None
                                else r["fit"].edge_control_points
                            ),
                        }
                        for r in value["hypotheses"]
                    ]
                    for key, value in trained.items()
                },
            }
        )

    lock = training_digest()
    if training_locked is not None:
        training_locked(
            {
                "prepared": prepared["report"],
                "training_lock_sha256": lock,
                "comparisons": {
                    k: [r["report"] for r in value["hypotheses"]]
                    for k, value in trained.items()
                },
            }
        )
    held_evidence = provider(held_view_id, "scoring")
    validation = prepare_held_validation(design, prepared, held_evidence, config)
    output = []
    for case in comparisons:
        row = trained[case.comparison_id]
        hypotheses = []
        for hypothesis in row["hypotheses"]:
            score = score_held_hypothesis(
                design, hypothesis, validation, case.edge_ids, held_view_id
            )
            hypotheses.append({**hypothesis["report"], "held_score": score})
        score_budgets = [
            h["held_score"].get("scored_source_budget_sha256") for h in hypotheses
        ]
        same_score_budget = (
            len(set(score_budgets)) == 1
            if score_budgets and None not in score_budgets
            else None
        )
        output.append(
            {
                "comparison_id": case.comparison_id,
                "training_comparability": row["state"],
                "source_edge_ids": list(case.edge_ids),
                "hypotheses": hypotheses,
                "held_score_budget_equal": same_score_budget,
            }
        )
    unchanged = lock == training_digest()
    return {
        "schema": "fold-local-route-topology-v1",
        "held_view_id": held_view_id,
        "training": prepared["report"],
        "training_lock_sha256": lock,
        "held_evidence_sha256": fingerprint(view_evidence_record(held_evidence)),
        "held_validation": validation,
        "comparisons": output,
        "leakage_checks": {
            "held_view_absent_from_source_allocation": held_view_id
            not in prepared["training_view_ids"],
            "held_view_absent_from_parameter_mapping": held_view_id
            not in prepared["training_view_ids"],
            "held_evidence_requested_after_training_lock": True,
            "training_unchanged_by_scoring": unchanged,
        },
    }


def aggregate_fold_topologies(folds, comparisons, config, *, freeze_evidence_ref):
    output = []
    for case in comparisons:
        reasons = []
        scores = {kind: [] for kind in case.hypotheses}
        declared = (
            (
                set(folds[0]["training"]["training_view_ids"])
                | {folds[0]["held_view_id"]}
            )
            if folds
            else set()
        )
        complete = (
            len(folds) >= 3
            and len({f["held_view_id"] for f in folds}) == len(folds)
            and {f["held_view_id"] for f in folds} == declared
        )
        if not complete:
            reasons.append("INSUFFICIENT_LOVO_FOLDS")
        required_checks = (
            "held_view_absent_from_source_allocation",
            "held_view_absent_from_parameter_mapping",
            "held_evidence_requested_after_training_lock",
            "training_unchanged_by_scoring",
        )
        if not freeze_evidence_ref or any(
            any(f["leakage_checks"].get(k) is not True for k in required_checks)
            or set(f["training"]["training_view_ids"]) != declared - {f["held_view_id"]}
            for f in folds
        ):
            reasons.append("LOVO_LEAKAGE_RISK")
        for fold in folds:
            row = next(
                r
                for r in fold["comparisons"]
                if r["comparison_id"] == case.comparison_id
            )
            if row["training_comparability"] != "PASS":
                reasons.append(row["training_comparability"])
            training = fold["training"]
            if (
                training["capacity_audit"]["n_illegal_duplicate_pixels"]
                or training["independent_partial_audit"]["status"] != "PASS"
            ):
                reasons.append("EVIDENCE_CAPACITY_CONFLICT")
            association = comparison_association(
                training, case.edge_ids, config.minimum_assignment_margin
            )
            if association["state"] != "PASS":
                reasons.append(association["state"])
            if len(row["hypotheses"]) != len(case.hypotheses):
                reasons.append("INSUFFICIENT_TRAINING_EVIDENCE")
            for h in row["hypotheses"]:
                if h["held_score"]["state"] != "PASS":
                    reasons.append(h["held_score"]["state"])
                else:
                    scores[h["hypothesis_id"]].append(h["held_score"]["rmse_px"])
            if row["held_score_budget_equal"] is False:
                reasons.append("HELD_SCORE_BUDGET_MISMATCH")
        summary = [
            {
                "hypothesis_id": kind,
                "valid_folds": len(values),
                "mean_rmse_px": float(np.mean(values)) if values else None,
                "max_rmse_px": max(values) if values else None,
            }
            for kind, values in scores.items()
        ]
        if any(len(values) != len(folds) for values in scores.values()):
            reasons.append("TOPOLOGY_UNIDENTIFIABLE")
        if any(
            values and max(values) > config.maximum_lovo_rmse_px
            for values in scores.values()
        ):
            reasons.append("INSUFFICIENT_TOPOLOGY_FIT")
        selected = None
        margin = None
        if not reasons:
            ranked = sorted(summary, key=lambda r: r["mean_rmse_px"])
            margin = ranked[1]["mean_rmse_px"] - ranked[0]["mean_rmse_px"]
            state = (
                "FINITE_HYPOTHESIS_SUPPORTED"
                if margin > config.minimum_topology_margin_px
                else "AMBIGUOUS"
            )
            if state == "FINITE_HYPOTHESIS_SUPPORTED":
                selected = ranked[0]["hypothesis_id"]
        else:
            priority = [
                "LOVO_LEAKAGE_RISK",
                "EVIDENCE_CAPACITY_CONFLICT",
                "HELD_EVIDENCE_CAPACITY_CONFLICT",
                "EVIDENCE_BUDGET_MISMATCH",
                "HELD_SCORE_BUDGET_MISMATCH",
                "ASSIGNMENT_NOT_CERTIFIED",
                "AMBIGUOUS_ASSOCIATION",
                "INSUFFICIENT_TRAINING_EVIDENCE",
                "INSUFFICIENT_HELD_EVIDENCE",
                "TRAINING_SOLVER_FAILURE",
                "TOPOLOGY_UNIDENTIFIABLE",
                "INSUFFICIENT_TOPOLOGY_FIT",
                "INSUFFICIENT_LOVO_FOLDS",
            ]
            state = next((s for s in priority if s in reasons), reasons[0])
        output.append(
            {
                "comparison_id": case.comparison_id,
                "state": state,
                "selected_hypothesis_id": selected,
                "blocking_reasons": sorted(set(reasons)),
                "summary": summary,
                "margin_px": margin,
            }
        )
    return {
        "schema": "fold-local-topology-comparison-v1",
        "freeze_evidence_ref": freeze_evidence_ref,
        "config": asdict(config),
        "comparisons": output,
        "claim_boundary": "leakage-free finite-hypothesis methodology; confirmation requires all validity and association gates, independent evidence provenance and calibrated thresholds",
    }
