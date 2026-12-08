"""Unified version-2 session entry for complete image-route integration."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from ..core.curves.continuous_curve_graph import (
    EdgeObservation,
    GraphSpec,
    NodeSpec,
    evaluate_edge,
    project_points,
)
from ..core.curves.image_route_integration import (
    RouteIntegrationConfig,
    integrate_image_routes,
)
from ..core.curves.image_routes import extract_complete_image_routes
from ..core.curves.overlap_assignment import save_fragment_graphs
from .session import graph_result_to_dict, graph_spec_to_dict, load_graph_session


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _seed_mapping(raw, graph):
    spec = raw.get("image_routes")
    if not isinstance(spec, dict) or spec.get("schema") != "image-route-seeds-v1":
        raise ValueError(
            "session needs an image_routes block with schema image-route-seeds-v1"
        )
    views = {str(v): v for v in graph.views}
    if len(views) != len(graph.views):
        raise ValueError("view IDs have ambiguous string encodings")
    edges = {str(e.edge_id): e.edge_id for e in graph.edges}
    seeds = {}
    for raw_id, by_view in spec.get("seeds", {}).items():
        if raw_id not in edges:
            raise ValueError(f"route seed references unknown edge {raw_id}")
        seeds[edges[raw_id]] = {}
        for raw_view, seed in by_view.items():
            if raw_view not in views:
                raise ValueError(f"route seed references unknown view {raw_view}")
            seeds[edges[raw_id]][views[raw_view]] = dict(seed)
    missing = set(edges.values()) - set(seeds)
    if missing:
        raise ValueError(f"missing route seeds for edges: {sorted(missing, key=str)}")
    return seeds, spec


def _initialize_graph(graph, evidence, spec):
    nodes = copy.deepcopy(graph.nodes)
    edges = []
    endpoint_policy = spec.get("endpoint_priors", {})
    for edge in graph.edges:
        observations = {}
        for view_id in graph.views:
            fid = evidence.primary_ids.get((edge.edge_id, view_id))
            if fid is None:
                continue
            p = evidence.proposals[view_id][fid]
            observations[view_id] = EdgeObservation(
                p.points.copy(),
                confidence=np.clip(p.response, 0.05, 1.0),
                sigma_px=p.sigma_px,
            )
        if len(observations) < 2:
            # Retain the declared edge; integration excludes it from fitting
            # and records all missing image routes.
            edges.append(copy.deepcopy(edge))
            continue
        edges.append(replace(edge, observations=observations))
        if endpoint_policy.get(str(edge.edge_id)) == "image_seed":
            for node_id, index in [(edge.start_node_id, 0), (edge.end_node_id, -1)]:
                if edge.periodic:
                    raise ValueError("a periodic seam is not a physical endpoint prior")
                original = nodes[node_id]
                if original.observations:
                    continue
                nodes[node_id] = NodeSpec(
                    node_id,
                    original.kind,
                    {v: obs.polyline[index] for v, obs in observations.items()},
                    observation_sigma_px=3.0,
                )
    return GraphSpec(
        graph.views, nodes, edges, graph.reference_view_id, graph.topology_version
    )


def integrated_session_payload(source, graph, source_path, output_path):
    """Keep image paths and route configuration alongside the public graph schema."""
    source_path, output_path = Path(source_path), Path(output_path)
    payload = copy.deepcopy(source)
    payload.update(graph_spec_to_dict(graph))
    by_id = {str(row["id"]): row for row in source["views"]}
    for row in payload["views"]:
        original = by_id[str(row["id"])]
        for key, value in original.items():
            if key not in row:
                row[key] = copy.deepcopy(value)
        if original.get("img"):
            image_path = Path(original["img"])
            if not image_path.is_absolute():
                image_path = source_path.parent / image_path
            row["img"] = os.path.relpath(
                image_path.resolve(), output_path.parent.resolve()
            )
    # Final sessions only contain fitted edges in the graph. Other declared
    # edges are kept unchanged in the report/input session.
    edge_ids = {str(e.edge_id) for e in graph.edges}
    payload["image_routes"]["seeds"] = {
        eid: seeds
        for eid, seeds in payload["image_routes"]["seeds"].items()
        if eid in edge_ids
    }
    return payload


def render_integration(result, images, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    reference = result.input_graph.reference_view_id
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
    for ax in axes:
        ax.imshow(images[reference], cmap="gray")
        ax.set_axis_off()
    for edge in result.input_graph.edges:
        fid = result.evidence.primary_ids.get((edge.edge_id, reference))
        if not fid:
            continue
        q = result.evidence.proposals[reference][fid].points
        axes[0].plot(q[:, 0], q[:, 1], lw=1.5, label=str(edge.edge_id))
        if result.geometry and edge.edge_id in result.geometry.edge_control_points:
            prediction = project_points(
                evaluate_edge(
                    result.geometry.edge_control_points[edge.edge_id],
                    np.linspace(0, 1, 600),
                    edge.periodic,
                ),
                result.input_graph.views[reference],
                result.input_graph.views[reference].tilt_deg,
                result.geometry.calibration.get(reference),
            )
            axes[1].plot(
                prediction[:, 0], prediction[:, 1], lw=1.5, label=str(edge.edge_id)
            )
    axes[0].set_title("Complete image routes before assignment")
    axes[1].set_title("After K-best, global capacity and 3-D refit")
    for ax in axes:
        ax.set_xlim(0, images[reference].shape[1])
        ax.set_ylim(images[reference].shape[0], 0)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Image-route integration / " + result.report["status"])
    fig.savefig(output_dir / "integration_overview.png", dpi=170)
    plt.close(fig)
    segments = result.report["route_audit"]["segments"]
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    ax.imshow(images[reference], cmap="gray")
    for row in segments:
        if row.get("view_id") != reference or not row.get("points_xy"):
            continue
        q = np.asarray(row["points_xy"])
        color = "#df5555" if row.get("severity") == "failure" else "#e5a224"
        ax.plot(*q.T, color=color, lw=2.0)
    ax.set_title("Localized failures (red) and uncertain segments (amber)")
    ax.set_axis_off()
    fig.savefig(output_dir / "segment_diagnostics.png", dpi=170)
    plt.close(fig)


def run_image_route_session(
    session_path,
    output_dir,
    *,
    progress=None,
    make_plots=True,
    route_method: str | None = None,
    damped: bool = False,
    max_outer_iterations: int | None = None,
):
    session_path, output_dir = Path(session_path).resolve(), Path(output_dir).resolve()
    loaded = load_graph_session(str(session_path))
    graph, raw = loaded["graph_spec"], loaded["raw"]
    seeds, spec = _seed_mapping(raw, graph)
    images, hashes = {}, {}
    for row in raw["views"]:
        view_id = next(v for v in graph.views if str(v) == str(row["id"]))
        path = Path(row["img"])
        if not path.is_absolute():
            path = session_path.parent / path
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path)
        images[view_id] = image
        hashes[str(view_id)] = hashlib.sha256(path.read_bytes()).hexdigest()
    evidence_cfg = dict(spec["image_evidence_config"])
    if route_method is not None:
        evidence_cfg["route_method"] = str(route_method)
    evidence = extract_complete_image_routes(
        images,
        seeds,
        evidence_cfg,
        jitters=tuple(
            tuple(p) for p in spec.get("candidate_jitters", [[0, 0], [-1, 0], [1, 0]])
        ),
    )
    observed = _initialize_graph(graph, evidence, spec)
    config_raw = dict(spec.get("integration_config", {}))
    if "k_schedule" in config_raw:
        config_raw["k_schedule"] = tuple(config_raw["k_schedule"])
    if max_outer_iterations is not None:
        config_raw["max_outer_iterations"] = int(max_outer_iterations)
    config = RouteIntegrationConfig(**config_raw)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = output_dir / "input_session.json"
    input_payload = integrated_session_payload(raw, observed, session_path, input_path)
    input_payload.pop("result", None)
    input_payload.pop("integration", None)
    write_json(input_path, input_payload)
    if evidence.graphs:
        save_fragment_graphs(output_dir / "fragment_graphs.json", evidence.graphs)
    write_json(output_dir / "anonymous_evidence.json", evidence.metadata())
    if damped:
        from ..core.curves.orientation_routes import (
            DampedFeedbackConfig,
            integrate_image_routes_damped,
        )

        d_cfg = DampedFeedbackConfig(
            max_outer_iterations=max(
                int(config.max_outer_iterations),
                int(max_outer_iterations) if max_outer_iterations is not None else 12,
            )
        )
        result = integrate_image_routes_damped(
            observed, evidence, config, damping=d_cfg, progress=progress
        )
    else:
        result = integrate_image_routes(observed, evidence, config, progress)
    result.report["input_image_sha256"] = hashes
    result.report["config"] = asdict(config)
    result.report["input_session_sha256"] = hashlib.sha256(
        input_path.read_bytes()
    ).hexdigest()
    final_path = output_dir / "reconstruction_session.json"
    # A partial result remains a lossless description of the full problem:
    # failed edges are kept as image observations without 3-D control points.
    fitted_edges = (
        {} if result.graph is None else {e.edge_id: e for e in result.graph.edges}
    )
    final_graph = GraphSpec(
        observed.views,
        observed.nodes,
        [fitted_edges.get(e.edge_id, e) for e in observed.edges],
        observed.reference_view_id,
        observed.topology_version,
    )
    payload = integrated_session_payload(raw, final_graph, session_path, final_path)
    fitted_ids = set(fitted_edges)
    for edge in payload["edges"]:
        edge["reconstruction_status"] = (
            "fitted" if edge["edge_id"] in fitted_ids else "failed_or_unassigned"
        )
    payload["integration"] = result.report
    payload["integration"]["declared_input_session"] = "input_session.json"
    payload["integration"]["anonymous_evidence"] = "anonymous_evidence.json"
    if result.geometry is not None:
        payload["result"] = graph_result_to_dict(result.geometry)
        payload["result"]["geometry_status"] = payload["result"]["status"]
        if result.report["status"] != "SUCCESS":
            payload["result"]["status"] = "partial"
    else:
        payload["result"] = {
            "status": "failed",
            "nodes3d": {},
            "edge_control_points": {},
        }
    write_json(final_path, payload)
    write_json(output_dir / "integration_report.json", result.report)
    write_json(
        output_dir / "selected_paths.json",
        (
            None
            if result.assignment is None
            else result.assignment.to_dict(include_steps=True)
        ),
    )
    if make_plots:
        render_integration(result, images, output_dir)
    return result
