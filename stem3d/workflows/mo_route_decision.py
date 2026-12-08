"""Layered route states, partial sources and finite route decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from stem3d.core.curves.continuous_curve_graph import (
    EdgeObservation,
    EdgeSpec,
    GraphSpec,
    NodeSpec,
    evaluate_edge,
    fit_continuous_curve_graph,
    project_points,
)
from stem3d.core.curves.image_route_integration import (
    SourceCapacityPath,
    capacity_audit,
    solve_source_capacity,
    subgraph,
)
from stem3d.core.curves.image_routes import ImageRouteProposal, resample_route
from stem3d.core.curves.overlap_assignment import (
    GlobalAssignmentConfig,
    PathCandidate,
    PathFamily,
    load_fragment_graphs,
)
from stem3d.core.curves.partial_image_routes import (
    apply_partial_route_assignment,
    assess_partial_geometry,
    audit_partial_occupancy,
    common_axis_parameters,
    partial_route_path,
)
from stem3d.core.curves.route_decision import (
    assess_periodic_alternatives,
    assess_typed_endpoints,
    association_layer,
    compare_finite_topologies,
    layered_decision,
)
from stem3d.core.curves.topology_selection import TopologyHypothesis, _split_observation
from stem3d.io.image_route_session import json_safe, write_json
from stem3d.io.images import read_display_image
from stem3d.io.session import (
    graph_result_to_dict,
    graph_spec_to_dict,
    load_graph_session,
)
from stem3d.resources import PROTOCOLS
from stem3d.workflows.mo_integration_acceptance import check as check_baseline

ROOT = Path(__file__).resolve().parents[2]


TARGETS = ("C03_upper", "C03_lower", "C05_right")
OPTIONS = {
    "max_outer_iterations": 16,
    "max_irls_iterations": 32,
    "correspondence_samples": 24,
    "infer_visibility": False,
    "calibrate": False,
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fit_record(graph, options):
    try:
        fit = fit_continuous_curve_graph(graph, **options)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {
            "status": "solver_error",
            "message": str(exc),
            "solver_options": options,
        }, None
    return {
        "status": fit.status,
        "failure_stage": fit.diagnostics.get("failure_stage"),
        "message": fit.message,
        "solver_options": options,
        "diagnostics": json_safe(fit.diagnostics),
    }, fit


def image_score(graph, fit):
    if fit is None or fit.status not in {"ok", "ok_calibration_rollback"}:
        return None
    residuals = []
    for edge in graph.edges:
        curve = evaluate_edge(
            fit.edge_control_points[edge.edge_id],
            np.linspace(0, 1, 400, endpoint=not edge.periodic),
            edge.periodic,
        )
        for v, obs in edge.observations.items():
            projection = project_points(
                curve, graph.views[v], graph.views[graph.reference_view_id].tilt_deg
            )
            mask = (
                np.ones(len(obs.polyline), bool)
                if obs.fit_mask is None
                else obs.fit_mask
            )
            if np.any(mask):
                residuals.extend(
                    cKDTree(projection).query(obs.polyline[mask])[0].tolist()
                )
    return float(np.sqrt(np.mean(np.square(residuals)))) if residuals else None


def periodic_candidates(graph, edge, output):
    rows = []
    # A global phase change is a gauge control. Relative view phases/directions
    # test different cross-view explanations under the same image evidence.
    specs = [
        ("canonical", 0, 1, "all"),
        ("global_phase", 0.25, 1, "all"),
        ("relative_phase_plus", 0.0625, 1, "alternate"),
        ("relative_phase_minus", -0.0625, 1, "alternate"),
        ("relative_reverse", 0, -1, "alternate"),
    ]
    for name, phase, direction, scope in specs:
        observations = {}
        phase_records = []
        for i, (v, obs) in enumerate(edge.observations.items()):
            q = resample_route(
                obs.polyline,
                max(
                    np.linalg.norm(np.diff(obs.polyline, axis=0), axis=1).sum() / 64,
                    1e-6,
                ),
            )[:-1]
            s = np.linspace(0, 1, len(q), endpoint=False)
            p, d = (phase, direction) if scope == "all" or i % 2 else (0, 1)
            params = np.mod(d * s + p, 1)
            order = np.argsort(params, kind="stable")
            # Use a fixed localization weight for every candidate; the same raw
            # contour samples, including the reverse case, enter every fit.
            observations[v] = EdgeObservation(
                q[order], fixed_curve_parameters=params[order]
            )
            phase_records.append({"view_id": v, "phase": p, "direction": d})
        hypothesis = subgraph(graph, [replace(edge, observations=observations)])
        record, fit = fit_record(hypothesis, OPTIONS)
        write_json(output / f"{edge.edge_id}_{name}_fit.json", record)
        rows.append(
            {
                "hypothesis_id": name,
                "solver_status": record["status"],
                "correspondence_class": (
                    "canonical" if name in {"canonical", "global_phase"} else name
                ),
                "image_rmse_px": image_score(hypothesis, fit),
                "correspondence": phase_records,
                "curve3d": (
                    evaluate_edge(
                        fit.edge_control_points[edge.edge_id],
                        np.linspace(0, 1, 300, endpoint=False),
                        True,
                    ).tolist()
                    if fit is not None
                    and fit.status in {"ok", "ok_calibration_rollback"}
                    else None
                ),
                "evidence_ref": f"periodic/{edge.edge_id}_{name}_fit.json",
            }
        )
    return assess_periodic_alternatives(rows)


def split_partial_graph(graph, cut=0.5, shared=False):
    """Finite continuation alternative; split parameters keep the source mask."""
    nodes = {}
    edges = []
    for edge in graph.edges:
        split = {
            v: _split_observation(obs, cut) for v, obs in edge.observations.items()
        }
        for side in (0, 1):
            observations = {v: pair[side] for v, pair in split.items()}
            start = f"{edge.edge_id}:{side}:start"
            end = f"{edge.edge_id}:{side}:end"
            if shared:
                if side == 0:
                    end = "shared-junction"
                else:
                    start = "shared-junction"
            nodes[start] = NodeSpec(start, "endpoint")
            nodes[end] = NodeSpec(end, "endpoint")
            edges.append(
                EdgeSpec(
                    f"{edge.edge_id}:{side}",
                    start,
                    end,
                    observations,
                    False,
                    max(4, edge.n_control_points // 2 + 1),
                )
            )
    return GraphSpec(graph.views, nodes, edges, graph.reference_view_id)


def render_support(baseline, output, raw, graph, partial_graphs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from stem3d.core.curves.partial_image_routes import mask_runs

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    by_view = {v["id"]: v for v in raw["views"]}
    colors = {"source": "#bf7624", "supported": "#087f8c", "unknown": "#b04455"}
    for col, eid in enumerate(TARGETS):
        support = read(output / f"{eid}_supported_geometry.json")
        for row, v in enumerate((0, 6)):
            ax = axes[row, col]
            path = Path(by_view[v]["img"])
            if not path.is_absolute():
                path = baseline / path
            image = read_display_image(path)
            if image is None:
                raise FileNotFoundError(path)
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            g = partial_graphs[eid]
            obs = g.edges[0].observations.get(v)
            if obs is not None:
                for i, run in enumerate(mask_runs(obs.fit_mask)):
                    ax.plot(
                        *obs.polyline[run].T,
                        color=colors["source"],
                        lw=2.5,
                        alpha=0.7,
                        label="Admitted source" if i == 0 else None,
                    )
            if support["edges"]:
                record = support["edges"][0]
                xyz = np.asarray(record["curve3d"])
                points = project_points(
                    xyz, graph.views[v], graph.views[graph.reference_view_id].tilt_deg
                )
                resolved = np.asarray(record["resolved_mask"], bool)
                for mask, color, label, style in (
                    (resolved, colors["supported"], "Supported 3-D", "-"),
                    (~resolved, colors["unknown"], "Undetermined continuation", "--"),
                ):
                    for i, run in enumerate(mask_runs(mask)):
                        ax.plot(
                            *points[run].T,
                            color=color,
                            lw=1.5,
                            ls=style,
                            label=label if i == 0 else None,
                        )
            roi = (0, 145, 0, 135) if eid.startswith("C03") else (385, 440, 300, 385)
            ax.set_xlim(roi[:2])
            ax.set_ylim(roi[3], roi[2])
            ax.set_aspect("equal")
            ax.set_title(f"{eid} / view {v}, tilt {graph.views[v].tilt_deg:g} deg")
            ax.set_xlabel("Detector x (px)")
            ax.set_ylabel("Detector y (px)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Partial evidence and conditional 3-D support", fontsize=14)
    fig.savefig(output / "partial_support.png", dpi=180)
    plt.close(fig)


def run(baseline, output, rerun_baseline=False, *, current_baseline_directory=None):
    baseline, output = Path(baseline).resolve(), Path(output).resolve()
    if rerun_baseline and current_baseline_directory is not None:
        raise ValueError(
            "supply an existing current baseline or request a rerun, not both"
        )
    baseline_ref = (
        os.path.relpath(baseline, output)
        if current_baseline_directory is not None
        else "L230"
    )
    output.mkdir(parents=True, exist_ok=True)
    acceptance = read(baseline / "acceptance.json")
    before = {
        name: hashlib.sha256((baseline / name).read_bytes()).hexdigest()
        for name in acceptance["artifact_sha256"]
    }
    if before != acceptance["artifact_sha256"]:
        raise ValueError("L230 artifact hashes differ from its accepted baseline")
    loaded = load_graph_session(str(baseline / "input_session.json"))
    graph, raw = loaded["graph_spec"], loaded["raw"]
    old = read(baseline / "integration_report.json")
    metadata = read(baseline / "anonymous_evidence.json")
    old_paths = read(baseline / "selected_paths.json")["selected_paths"]
    fragments = load_fragment_graphs(baseline / "fragment_graphs.json")
    shapes = {int(v): tuple(s) for v, s in metadata["source_shapes"].items()}
    primary = {
        (r["edge_id"], r["view_id"]): r["fragment_id"]
        for r in metadata["initialization_provenance"]
    }
    footprints = {
        (r["view_id"], r["fragment_id"]): frozenset(map(tuple, r["source_pixels_xy"]))
        for r in metadata["fragments"]
    }
    proposals = {}
    for edge in graph.edges:
        for v in graph.views:
            fid = primary[edge.edge_id, v]
            f = fragments[v].fragments[fid]
            proposals[edge.edge_id, v] = ImageRouteProposal(
                fid,
                f.polyline,
                f.confidence,
                edge.periodic,
                footprints[v, fid],
                float(np.median(f.sigma_normal_px)),
            )
    write_json(
        output / "development_protocol.json",
        {
            "schema": "route-decision-development-v1",
            "baseline_hashes": before,
            "baseline_directory": str(baseline),
            "solver_options": OPTIONS,
            "partial_targets": TARGETS,
            "visibility_threshold": 0.28,
            "topology_cut_s": 0.5,
            "implementation_sha256": {
                str(path.relative_to(ROOT)): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in [
                    Path(__file__).resolve(),
                    ROOT / "stem3d/core/curves/partial_image_routes.py",
                    ROOT / "stem3d/core/curves/route_decision.py",
                    ROOT / "stem3d/core/curves/continuous_curve_graph.py",
                    ROOT / "stem3d/core/curves/topology_selection.py",
                    ROOT / "stem3d/core/curves/image_route_integration.py",
                    ROOT / "stem3d/io/session.py",
                ]
            },
            "partial_mapping": "common tilt-axis coordinate; observed-union extent; conditional hypothesis",
            "periodic_hypotheses": [
                "canonical",
                "global_phase",
                "relative_phase_plus",
                "relative_phase_minus",
                "relative_reverse",
            ],
            "topology_hypotheses": [
                "open",
                "closed",
                "gap_continuation",
                "independent_segments",
                "independent_crossing",
                "shared_node",
            ],
            "claim_boundary": "development only; L230-derived source selection is exploratory_full_data for LOVO",
        },
    )
    print("source hashes verified; partial support and global capacity", flush=True)
    families = []
    locked = []
    for row in old_paths:
        if row["edge_id"] in TARGETS:
            continue
        path = SourceCapacityPath(
            row["edge_id"],
            row["view_id"],
            row["path_id"],
            0,
            (),
            row["is_null"],
            frozenset(map(tuple, row["unique_cells"])),
            frozenset(map(tuple, row["overlap_cells"])),
        )
        # The assignment API requires a null option. Its cost exceeds the total
        # possible improvement of all partial groups, preserving this reservation.
        candidates = (
            (path,)
            if path.is_null
            else (
                path,
                PathCandidate(
                    path.edge_id, path.view_id, "reserved-null", 1e6, (), True
                ),
            )
        )
        families.append(PathFamily(path.edge_id, path.view_id, candidates))
        locked.append(path)
    support = []
    for edge in graph.edges:
        if edge.edge_id not in TARGETS:
            continue
        by_view = {v: proposals[edge.edge_id, v] for v in graph.views}
        mappings, bounds = common_axis_parameters(graph, by_view)
        for v, proposal in by_view.items():
            parameters = mappings[v]
            path = partial_route_path(
                edge.edge_id,
                v,
                proposal,
                parameters,
                shapes[v],
                reverse=parameters[-1] < parameters[0],
                mapping_id="tilt_axis_union",
            )
            path.support["tilt_axis_domain_px"] = bounds
            support.append(path.support)
            candidates = (
                (path, PathCandidate(edge.edge_id, v, "null", 100, (), True))
                if not path.is_null
                else (PathCandidate(edge.edge_id, v, "null", 100, (), True),)
            )
            families.append(PathFamily(edge.edge_id, v, candidates))
    assignment = solve_source_capacity(
        families,
        GlobalAssignmentConfig(
            minimum_margin_per_group=0.1,
            overlap_tv_penalty=0,
            deduplicate_equivalent_paths=False,
        ),
    )
    write_json(output / "partial_candidates.json", support)
    write_json(output / "partial_assignment.json", assignment.to_dict())
    capacity = capacity_audit(assignment)
    partial_assignment = replace(
        assignment,
        selected_paths={
            key: p for key, p in assignment.selected_paths.items() if key[0] in TARGETS
        },
    )
    independent = audit_partial_occupancy(partial_assignment, shapes)
    write_json(
        output / "capacity_audit.json",
        {"global": capacity, "partial_independent": independent},
    )
    partial_graphs, partial_fits, fit_records = {}, {}, {}
    for edge in graph.edges:
        if edge.edge_id not in TARGETS:
            continue
        selected = [
            p
            for (e, v), p in assignment.selected_paths.items()
            if e == edge.edge_id and not p.is_null
        ]
        if len(selected) < 2:
            fit_records[edge.edge_id] = {"status": "insufficient_assigned_views"}
            continue
        g = apply_partial_route_assignment(subgraph(graph, [edge]), assignment)
        partial_graphs[edge.edge_id] = g
        record, fit = fit_record(g, OPTIONS)
        fit_records[edge.edge_id] = record
        partial_fits[edge.edge_id] = fit
        write_json(output / f"{edge.edge_id}_partial_fit.json", record)
        payload = graph_spec_to_dict(g)
        if fit is not None:
            payload["result"] = graph_result_to_dict(fit)
        write_json(output / f"{edge.edge_id}_partial_session.json", payload)
        write_json(
            output / f"{edge.edge_id}_supported_geometry.json",
            assess_partial_geometry(g, fit, shapes),
        )
        print(f"partial {edge.edge_id}: {record['status']}", flush=True)
    c05 = next(e for e in graph.edges if e.edge_id == "C05_right")
    numerical = []
    for budget in (32, 128):
        record, fit = fit_record(
            subgraph(graph, [c05]), {**OPTIONS, "max_irls_iterations": budget}
        )
        write_json(output / f"C05_budget_{budget}.json", record)
        numerical.append(
            {
                "irls_budget": budget,
                "status": record["status"],
                "failure_stage": record.get("failure_stage"),
                "image_rmse_px": image_score(subgraph(graph, [c05]), fit),
                "evidence_ref": f"C05_budget_{budget}.json",
            }
        )
        print(f"C05 IRLS {budget}: {record['status']}", flush=True)
    c05_support = [r for r in support if r["edge_id"] == "C05_right"]
    ranges = [
        (min(r["raw_curve_parameters"]), max(r["raw_curve_parameters"]))
        for r in c05_support
    ]
    diagnosis = {
        "baseline_failure": "final_irls_fixed_point_gate",
        "numerical_budget_comparison": numerical,
        "observed_parameter_ranges": [
            {"view_id": r["view_id"], "s_interval": bounds}
            for r, bounds in zip(c05_support, ranges)
        ],
        "common_interval_all_views": (
            [max(a for a, b in ranges), min(b for a, b in ranges)]
            if max(a for a, b in ranges) <= min(b for a, b in ranges)
            else None
        ),
        "views_with_nonmonotone_axis_correspondence": [
            r["view_id"] for r in c05_support if r["n_order_conflicts"]
        ],
        "partial_solver_status": fit_records["C05_right"]["status"],
        "partial_image_rmse_px": image_score(
            partial_graphs["C05_right"], partial_fits["C05_right"]
        ),
        "causal_conclusion": "range inconsistency and correspondence sensitivity are observed; endpoint support remains unverified; an IRLS terminal alone does not establish invisibility",
    }
    write_json(output / "C05_failure_attribution.json", diagnosis)
    endpoint_records = {}
    for edge in graph.edges:
        if edge.periodic:
            continue
        for side, index in (("start", 0), ("end", -1)):
            rows = []
            for v in graph.views:
                p = proposals[edge.edge_id, v]
                x, y = p.points[index]
                h, w = shapes[v]
                kind = (
                    "fov_crop"
                    if x <= 1 or y <= 1 or x >= w - 2 or y >= h - 2
                    else (
                        "contrast_end"
                        if p.response[index] < 0.28
                        else "initialization_hint"
                    )
                )
                rows.append(
                    {
                        "view_id": v,
                        "kind": kind,
                        "verified": False,
                        "xy": [float(x), float(y)],
                        "evidence_ref": f"{baseline_ref}/fragment_graphs.json#{v}/{p.fragment_id}/{index}",
                    }
                )
            endpoint_records[edge.edge_id, side] = rows
    endpoints = assess_typed_endpoints(
        raw,
        read(PROTOCOLS / "endpoint_observability_policy_v1.json"),
        endpoint_records,
    )
    write_json(output / "endpoint_evidence.json", endpoints)
    periodic = {}
    for edge in graph.edges:
        if edge.periodic:
            periodic[edge.edge_id] = periodic_candidates(
                graph, edge, output / "periodic"
            )
            print(
                f"periodic {edge.edge_id}: {periodic[edge.edge_id]['state']}",
                flush=True,
            )
    write_json(output / "periodic_identifiability.json", periodic)
    topology = {}

    def compare(name, graphs, descriptions):
        hypotheses = [
            TopologyHypothesis(hid, (), g, 0, description, "exploratory_full_data")
            for (hid, g), description in zip(graphs, descriptions)
        ]
        report, _ = compare_finite_topologies(
            hypotheses,
            association_states={h.hypothesis_id: "UNSTABLE" for h in hypotheses},
            solver_options=OPTIONS,
            freeze_evidence_ref="development_protocol.json",
        )
        topology[name] = report
        write_json(output / f"topology/{name}.json", report)
        print(f"topology {name}: {report['state']}", flush=True)

    if "C03_upper" in partial_graphs:
        g = partial_graphs["C03_upper"]
        edge = g.edges[0]
        closed = subgraph(
            g, [replace(edge, periodic=True, end_node_id=edge.start_node_id)]
        )
        compare(
            "open_closed",
            [("open", g), ("closed", closed)],
            [
                "open curve with censored extent",
                "closed curve on the same source evidence",
            ],
        )
    if "C03_lower" in partial_graphs:
        g = partial_graphs["C03_lower"]
        compare(
            "missing_continuation",
            [("gap_continuation", g), ("independent_segments", split_partial_graph(g))],
            [
                "one continuous curve across unsupported intervals",
                "independent segments at the declared s=0.5 cut",
            ],
        )
    if all(e in partial_graphs for e in ("C03_upper", "C03_lower")):
        gs = [partial_graphs[e] for e in ("C03_upper", "C03_lower")]
        combined = GraphSpec(
            graph.views,
            {k: v for g in gs for k, v in g.nodes.items()},
            [g.edges[0] for g in gs],
            graph.reference_view_id,
        )
        compare(
            "independent_shared",
            [
                ("independent_crossing", split_partial_graph(combined)),
                ("shared_node", split_partial_graph(combined, shared=True)),
            ],
            [
                "four independently terminated half-edges",
                "four half-edges share one unobserved node at declared s=0.5; diagnostic hypothesis",
            ],
        )
    write_json(output / "finite_topology_comparison.json", topology)
    decisions = []
    for edge in graph.edges:
        eid = edge.edge_id
        partial = fit_records.get(eid)
        geometry_state = (
            "PASS"
            if partial and partial["status"] in {"ok", "ok_calibration_rollback"}
            else (
                "INSUFFICIENT_EVIDENCE"
                if partial
                and partial["status"]
                in {"insufficient_assigned_views", "insufficient_visibility"}
                else (
                    "UNIDENTIFIABLE"
                    if partial and partial["status"] == "near_degenerate"
                    else (
                        "NUMERICAL_FAILURE"
                        if partial
                        else (
                            "PASS"
                            if eid in old["reconstructed_edge_ids"]
                            else "NOT_ASSESSED"
                        )
                    )
                )
            )
        )
        ident = periodic.get(eid, {}).get("state")
        if ident is None:
            states = {r["state"] for r in endpoints if r["edge_id"] == eid}
            ident = "PASS" if states == {"PASS"} else "INSUFFICIENT_EVIDENCE"
        rows = [r for r in support if r["edge_id"] == eid]
        image_by_view = [
            {
                "view_id": v,
                "supported_fraction": float(
                    np.mean(proposals[eid, v].response >= 0.28)
                ),
            }
            for v in graph.views
        ]
        image = (
            "PASS"
            if all(r["supported_fraction"] >= 0.8 for r in image_by_view)
            else "PARTIAL"
        )
        topology_state = "NOT_ASSESSED" if eid not in TARGETS else "AMBIGUOUS"
        layers = {
            "image_support": {
                "state": image,
                "views": image_by_view,
                "evidence_refs": [
                    (
                        "partial_candidates.json"
                        if rows
                        else f"{baseline_ref}/fragment_graphs.json"
                    )
                ],
            },
            "association": {
                **association_layer(old, eid),
                "partial_pool": "primary source fixed for this visibility ablation",
            },
            "visibility": {
                "state": "PARTIAL" if rows else "NOT_ASSESSED",
                "evidence_refs": ["partial_candidates.json"] if rows else [],
            },
            "identifiability": {
                "state": ident,
                "evidence_refs": [
                    (
                        "periodic_identifiability.json"
                        if edge.periodic
                        else "endpoint_evidence.json"
                    )
                ],
            },
            "topology": {
                "state": topology_state,
                "evidence_refs": ["finite_topology_comparison.json"],
            },
            "geometry": {
                "state": geometry_state,
                "evidence_refs": [
                    (
                        f"{eid}_partial_fit.json"
                        if partial
                        else f"{baseline_ref}/reconstruction_session.json"
                    )
                ],
                "conditional_on": "declared topology, selected source, correspondence, visibility and fixed calibration",
            },
        }
        decisions.append(layered_decision(eid, layers))
    write_json(
        output / "layered_decisions.json",
        {"schema": "route-layered-decisions-v1", "objects": decisions},
    )
    if current_baseline_directory is not None:
        current_baseline_directory = Path(current_baseline_directory).resolve()
        regression = check_baseline(baseline)
        actual_regression = check_baseline(current_baseline_directory)
        write_json(
            output / "baseline_regression_reference.json",
            {
                "baseline_directory": str(baseline),
                "current_baseline_directory": str(current_baseline_directory),
                "current_artifact_sha256": actual_regression["artifact_sha256"],
                "session_copied": False,
                "scope": "check existing current-code rerun in its original directory so image paths remain valid",
            },
        )
    else:
        baseline_dir = output / "baseline_regression"
        baseline_dir.mkdir(exist_ok=True)
        for name in before:
            shutil.copy2(baseline / name, baseline_dir / name)
        # Default: check a copy of the baseline files.  Pass
        # current_baseline_directory to check a baseline in place.
        regression = check_baseline(baseline_dir)
        actual_regression = None
    if rerun_baseline:
        from stem3d.io.image_route_session import run_image_route_session

        run_image_route_session(
            baseline / "input_session.json",
            output / "baseline_rerun",
            progress=lambda s: print(s, flush=True),
            make_plots=False,
        )
    if (
        current_baseline_directory is None
        and (output / "baseline_rerun/integration_report.json").exists()
    ):
        actual_regression = check_baseline(output / "baseline_rerun")
    render_support(baseline, output, raw, graph, partial_graphs)
    after = {
        name: hashlib.sha256((baseline / name).read_bytes()).hexdigest()
        for name in before
    }
    checks = {
        "l230_hashes_unchanged": before == after,
        "l230_integration_regression": regression["integration_acceptance"] == "PASS",
        "current_code_l230_rerun": actual_regression is not None
        and actual_regression["integration_acceptance"] == "PASS",
        "c01_pixels_locked": all(
            assignment.selected_paths[p.edge_id, p.view_id].unique_cells
            == p.unique_cells
            for p in locked
            if p.edge_id == "C01"
        ),
        "global_capacity": capacity["n_illegal_duplicate_pixels"] == 0,
        "partial_source_mask_pixel_consistency": independent["status"] == "PASS",
        "all_six_layers_explicit": all(len(d["layers"]) == 6 for d in decisions),
        "unknown_never_success": all(d["overall"] != "SUCCESS" for d in decisions),
        "c05_attribution_recorded": len(numerical) == 2 and len(ranges) == 8,
        "periodic_alternatives_for_all_loops": set(periodic) == {"C02", "C04", "C06"},
        "global_periodic_phase_is_only_a_gauge": all(
            any(
                p["gauge_control"] and p["shape_hausdorff_px"] < 1e-5
                for p in r["equivalent_pairs"]
            )
            for r in periodic.values()
        ),
        "finite_topology_comparisons_executed": set(topology)
        == {"open_closed", "missing_continuation", "independent_shared"}
        and all(len(r["scores"]) == 2 for r in topology.values()),
        "heldout_views_excluded_from_all_fits": all(
            f["held_view_excluded_from_edges"]
            and f["held_view_excluded_from_nodes"]
            and f["view_id"] not in f["training_view_ids"]
            for r in topology.values()
            for score in r["scores"]
            for f in score["folds"]
        ),
        "finite_topology_no_unjustified_selection": all(
            r["selected_hypothesis_id"] is None for r in topology.values()
        ),
    }
    result = {
        "schema": "route-decision-development-acceptance-v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "objects": [
            {"edge_id": d["edge_id"], "overall": d["overall"]} for d in decisions
        ],
        "scope": "engineering development acceptance, not experimental reconstruction or topology validation",
    }
    write_json(output / "acceptance.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--rerun-baseline",
        action="store_true",
        help="repeat raw extraction and image-route integration with current code",
    )
    parser.add_argument("--current-baseline-directory", type=Path)
    args = parser.parse_args()
    result = run(
        args.baseline.resolve(),
        args.output.resolve(),
        args.rerun_baseline,
        current_baseline_directory=args.current_baseline_directory,
    )
    raise SystemExit(0 if result["status"] == "PASS" else 2)
