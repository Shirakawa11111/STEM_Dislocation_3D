"""Evidence-traceable route decisions; unassessed layers do not count as success."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree

from .continuous_curve_graph import (
    _fixed_observation_indices,
    _mapping_value,
    projection_matrix,
)
from .endpoint_observability import _endpoint_support
from .topology_selection import TopologySelectionConfig, score_topology_hypothesis

LAYERS = (
    "image_support",
    "association",
    "visibility",
    "identifiability",
    "topology",
    "geometry",
)


def association_layer(report, edge_id):
    """Localize source switching instead of inheriting the global terminal."""
    audit = report.get("route_audit", {})
    segments = [r for r in audit.get("segments", []) if r.get("edge_id") == edge_id]
    changed = sorted(
        {
            r["view_id"]
            for r in segments
            if r.get("reason") == "ASSIGNMENT_NOT_CONVERGED"
        }
    )
    ambiguous = sorted(
        {
            r["view_id"]
            for r in segments
            if r.get("reason") == "AMBIGUOUS_SOURCE_OWNERSHIP"
        }
    )
    unassigned = [
        r["view_id"]
        for r in audit.get("edge_views", [])
        if r.get("edge_id") == edge_id
        and r.get("status") in {"NO_ASSIGNED_ROUTE", "NO_IMAGE_ROUTE"}
    ]
    history = report.get("history", [])
    if edge_id not in report.get("reconstructed_edge_ids", []) or not history:
        state = "NOT_ASSESSED"
    elif changed:
        state = "UNSTABLE"
    elif ambiguous:
        state = "AMBIGUOUS"
    elif unassigned:
        state = "PARTIAL"
    else:
        state = "PASS"
    return {
        "state": state,
        "changed_views": changed,
        "ambiguous_views": ambiguous,
        "unassigned_views": unassigned,
        "evidence_refs": [
            "L230/integration_report.json#/route_audit/segments",
            "L230/integration_report.json#/history",
        ],
    }


def layered_decision(edge_id, layers):
    unknown = set(layers) - set(LAYERS)
    if unknown:
        raise ValueError(f"unknown decision layers: {sorted(unknown)}")
    result = {}
    for name in LAYERS:
        row = dict(layers.get(name, {}))
        row.setdefault("state", "NOT_ASSESSED")
        row.setdefault("evidence_refs", [])
        if row["state"] == "PASS" and not row["evidence_refs"]:
            row.update(state="NOT_ASSESSED", reason="passing evidence is absent")
        result[name] = row
    states = {r["state"] for r in result.values()}
    geometry = result["geometry"]["state"]
    if geometry in {"NUMERICAL_FAILURE", "FAILED"}:
        overall = "NUMERICAL_FAILURE"
    elif result["image_support"]["state"] == "INSUFFICIENT_EVIDENCE":
        overall = "INSUFFICIENT_EVIDENCE"
    elif "UNIDENTIFIABLE" in states:
        overall = "UNIDENTIFIABLE"
    elif states & {"AMBIGUOUS", "UNSTABLE"}:
        overall = "AMBIGUOUS_RECONSTRUCTION"
    elif "NOT_ASSESSED" in states or "UNKNOWN" in states:
        overall = "INCOMPLETE_ASSESSMENT"
    elif states == {"PASS"}:
        overall = "SUCCESS"
    else:
        overall = "PARTIAL_RECONSTRUCTION"
    return {"edge_id": edge_id, "overall": overall, "layers": result}


def assess_typed_endpoints(session, policy, endpoint_records):
    """Admit only independently supported physical endpoints to the rank gate.

    Missing interface records remain NOT_ASSESSED. A documented crop or contrast
    end is censored, and an operator initialization is not an endpoint target.
    """
    views = {str(v["id"]): v for v in session["views"]}
    reference = views[str(session["reference_view_id"])]["tilt_deg"]
    nodes = {str(n["node_id"]): n for n in session["nodes"]}
    output = []
    for edge in session["edges"]:
        if edge.get("periodic", False):
            continue
        for side, key in (("start", "start_node_id"), ("end", "end_node_id")):
            node_id = str(edge[key])
            records = list(endpoint_records.get((str(edge["edge_id"]), side), []))
            accepted = {}
            for row in records:
                view_id = str(row["view_id"])
                xy = np.asarray(row.get("xy", []), float)
                if (
                    row.get("kind") == "physical_endpoint"
                    and row.get("verified") is True
                    and row.get("evidence_ref")
                    and view_id in views
                    and xy.shape == (2,)
                    and np.isfinite(xy).all()
                ):
                    accepted[view_id] = xy.tolist()
            node = {**nodes[node_id], "observations": accepted}
            support = _endpoint_support(node, views, reference, policy["open_endpoint"])
            censored = any(
                r.get("kind") in {"fov_crop", "contrast_end"} for r in records
            )
            if support["pass"]:
                state = "PASS"
            elif not records:
                state = "NOT_ASSESSED"
            elif censored:
                state = "CENSORED_ENDPOINT"
            elif accepted:
                state = "UNIDENTIFIABLE"
            else:
                state = "INSUFFICIENT_EVIDENCE"
            output.append(
                {
                    "edge_id": edge["edge_id"],
                    "side": side,
                    "state": state,
                    "support": support,
                    "observations": records,
                }
            )
    return output


def assess_periodic_alternatives(
    candidates, *, image_equivalence_px=0.25, shape_difference_px=1.0
):
    valid = [
        r
        for r in candidates
        if r.get("solver_status") in {"ok", "ok_calibration_rollback"}
        and r.get("image_rmse_px") is not None
        and np.isfinite(r["image_rmse_px"])
    ]
    if len(valid) < 2:
        return {
            "state": "NOT_ASSESSED",
            "reason": "fewer than two solved correspondence hypotheses",
            "candidates": candidates,
            "equivalent_pairs": [],
        }
    best = min(r["image_rmse_px"] for r in valid)
    retained = [r for r in valid if r["image_rmse_px"] <= best + image_equivalence_px]
    pairs = []
    for i, left in enumerate(retained):
        for right in retained[i + 1 :]:
            a, b = np.asarray(left["curve3d"]), np.asarray(right["curve3d"])
            spread = float(
                max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max())
            )
            pairs.append(
                {
                    "hypothesis_ids": [left["hypothesis_id"], right["hypothesis_id"]],
                    "image_rmse_gap_px": abs(
                        left["image_rmse_px"] - right["image_rmse_px"]
                    ),
                    "shape_hausdorff_px": spread,
                    "different_3d_shapes": spread > shape_difference_px,
                    "gauge_control": left.get(
                        "correspondence_class", left["hypothesis_id"]
                    )
                    == right.get("correspondence_class", right["hypothesis_id"]),
                }
            )
    ambiguous = any(p["different_3d_shapes"] and not p["gauge_control"] for p in pairs)
    gauge_failure = any(p["different_3d_shapes"] and p["gauge_control"] for p in pairs)
    distinct_correspondences = {
        r.get("correspondence_class", r["hypothesis_id"]) for r in valid
    }
    return {
        "state": (
            "NUMERICAL_GAUGE_SENSITIVITY"
            if gauge_failure
            else (
                "AMBIGUOUS"
                if ambiguous
                else (
                    "NOT_ASSESSED"
                    if len(distinct_correspondences) < 2
                    else "FINITE_SET_ONLY"
                )
            )
        ),
        "candidates": candidates,
        "equivalent_pairs": pairs,
        "retained_hypothesis_ids": [r["hypothesis_id"] for r in retained],
        "image_equivalence_px": image_equivalence_px,
        "shape_difference_px": shape_difference_px,
        "n_solved_correspondence_classes": len(distinct_correspondences),
        "scope": "finite correspondence sensitivity; image agreement does not validate absolute 3-D shape",
    }


def graph_evidence_budget(graph):
    """Canonical image samples and manual targets, independent of edge partition."""
    image, manual, owners = {}, {}, {}
    for edge in graph.edges:
        for view_id, obs in edge.observations.items():
            indices = (
                np.arange(len(obs.polyline))
                if obs.fixed_curve_parameters is None
                else _fixed_observation_indices(obs)
            )

            # Called only within this loop iteration.
            def values(name):
                a = np.asarray(getattr(obs, name))  # noqa: B023
                return np.full(len(obs.polyline), float(a)) if a.ndim == 0 else a  # noqa: B023

            confidence, sigma, presence = (
                values(n) for n in ("confidence", "sigma_px", "presence_score")
            )
            samples = image.setdefault(str(view_id), set())
            for i in indices:
                if confidence[i] > 0 and presence[i] > 0:
                    owners.setdefault((str(view_id), *obs.polyline[i]), set()).add(
                        edge.edge_id
                    )
                    samples.add(
                        tuple(
                            float(x)
                            for x in (
                                *obs.polyline[i],
                                confidence[i],
                                sigma[i],
                                presence[i],
                            )
                        )
                    )
    for node in graph.nodes.values():
        for view_id, xy in node.observations.items():
            sigma = _mapping_value(node.observation_sigma_px, view_id, 1.0)
            confidence = _mapping_value(node.observation_confidence, view_id, 1.0)
            manual.setdefault(str(view_id), set()).add(
                tuple(float(x) for x in (*xy, sigma, confidence))
            )
    payload = {
        "image": {v: sorted(rows) for v, rows in sorted(image.items())},
        "manual": {v: sorted(rows) for v, rows in sorted(manual.items())},
        "calibration": {
            str(v): {
                "projection": projection_matrix(
                    view,
                    graph.views[graph.reference_view_id].tilt_deg,
                    {"tilt_correction_deg": view.initial_tilt_correction_deg},
                ).tolist(),
                "offset": view.offset.tolist(),
                "translation": view.initial_translation_px.tolist(),
            }
            for v, view in graph.views.items()
        },
    }
    return {
        "sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest(),
        "image_samples_by_view": {v: len(rows) for v, rows in image.items()},
        "manual_targets_by_view": {v: len(rows) for v, rows in manual.items()},
        "multiply_owned_source_samples": sum(
            len(users) > 1 for users in owners.values()
        ),
    }


def compare_finite_topologies(
    hypotheses,
    *,
    association_states,
    solver_options,
    minimum_margin_px=0.25,
    maximum_rmse_px=5.0,
    evaluate_diagnostics=True,
    freeze_evidence_ref=None,
):
    """Strict paired LOVO with equal observed evidence and compute options.

    Invalid fits and unstable allocations block a physical selection. Exploratory
    inputs may be scored for diagnosis but cannot acquire prefrozen provenance.
    """
    if len(hypotheses) < 2 or len({h.hypothesis_id for h in hypotheses}) != len(
        hypotheses
    ):
        raise ValueError("at least two uniquely named finite hypotheses are required")
    if solver_options.get("calibrate", False) or solver_options.get(
        "infer_visibility", False
    ):
        raise ValueError(
            "topology comparison requires frozen calibration and visibility"
        )
    budgets = {h.hypothesis_id: graph_evidence_budget(h.graph) for h in hypotheses}
    comparable = len({b["sha256"] for b in budgets.values()}) == 1
    association = {
        h.hypothesis_id: association_states.get(h.hypothesis_id, "NOT_ASSESSED")
        for h in hypotheses
    }
    scores, geometries = [], {}
    config = TopologySelectionConfig(
        strict_lovo=True,
        require_prefrozen_hypotheses=True,
        hyperparameters_frozen=bool(freeze_evidence_ref),
        complexity_penalty_px=0.0,
        fold_max_irls_iterations=int(solver_options.get("max_irls_iterations", 32)),
        source_sample_scoring=True,
    )
    capacity_ok = all(b["multiply_owned_source_samples"] == 0 for b in budgets.values())
    if comparable and capacity_ok and evaluate_diagnostics:
        for hypothesis in hypotheses:
            score, fit = score_topology_hypothesis(
                hypothesis, config=config, solver_options=solver_options
            )
            scores.append(score.to_dict())
            geometries[hypothesis.hypothesis_id] = fit
    selected, margin = None, None
    if not capacity_ok:
        state = "EVIDENCE_CAPACITY_CONFLICT"
    elif not comparable:
        state = "EVIDENCE_BUDGET_MISMATCH"
    elif not freeze_evidence_ref or any(
        h.provenance not in {"prefrozen_external", "prefrozen_graph_topology"}
        for h in hypotheses
    ):
        state = "LOVO_LEAKAGE_RISK"
    elif any(s != "PASS" for s in association.values()):
        state = "AMBIGUOUS_ASSOCIATION"
    elif len(scores) != len(hypotheses):
        state = "NOT_ASSESSED"
    elif not all(s["valid"] for s in scores):
        state = "TOPOLOGY_UNIDENTIFIABLE"
    elif max(s["lovo_rmse_max_px"] for s in scores) > maximum_rmse_px:
        state = "INSUFFICIENT_TOPOLOGY_FIT"
    else:
        ranked = sorted(scores, key=lambda r: r["objective_px"])
        margin = ranked[1]["objective_px"] - ranked[0]["objective_px"]
        state = (
            "FINITE_HYPOTHESIS_SUPPORTED" if margin > minimum_margin_px else "AMBIGUOUS"
        )
        if state == "FINITE_HYPOTHESIS_SUPPORTED":
            selected = ranked[0]["hypothesis_id"]
    return {
        "state": state,
        "selected_hypothesis_id": selected,
        "margin_px": margin,
        "evidence_budgets": budgets,
        "association_states": association,
        "solver_options": dict(solver_options),
        "freeze_evidence_ref": freeze_evidence_ref,
        "minimum_margin_px": minimum_margin_px,
        "maximum_rmse_px": maximum_rmse_px,
        "scores": scores,
        "score_definition": "one residual per admitted source coordinate per held view; shared split boundaries use their maximum residual",
        "hypotheses": [
            {
                "hypothesis_id": h.hypothesis_id,
                "description": h.description,
                "provenance": h.provenance,
            }
            for h in hypotheses
        ],
        "scope": "finite hypotheses only; solver failure never supports a competing physical topology",
    }, geometries
