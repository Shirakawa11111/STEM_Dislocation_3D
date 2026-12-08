"""Generalized Leave-One-View-Out (LOVO) topology hypothesis testing.

Extends the manuscript's conservative topology comparison (connected physical
junction vs independent crossing dislocations) to ANY arbitrary N >= 3 view
version-2 session (single-axis or dual-axis alpha/beta).

For each competing topology hypothesis, the solver fits the multi-curve 3-D
graph *without* the held-out view's curve and node observations, projects the
reconstructed curves into the held-out view, and measures held-out reprojection
RMSE. Verdicts remain strictly conservative: if paired held-out improvements do
not exceed ``margin_px`` consistently across views, the verdict is ``AMBIGUOUS``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

from stem3d.core.curves.continuous_curve_graph import (
    EdgeSpec,
    GraphSpec,
    NodeSpec,
    evaluate_edge,
    project_points,
)
from stem3d.core.curves.image_route_integration import (
    RouteIntegrationConfig,
    fit_components,
)
from stem3d.io.session import load_graph_session


def _polyline_distances(src_xy: np.ndarray, ref_xy: np.ndarray) -> np.ndarray:
    if len(src_xy) == 0 or len(ref_xy) == 0:
        return np.empty(0, dtype=np.float64)
    return cdist(src_xy, ref_xy).min(axis=1)


def _as_graph_spec(source: GraphSpec | str | Path) -> GraphSpec:
    if isinstance(source, GraphSpec):
        return source
    loaded = load_graph_session(str(source))
    return loaded["graph_spec"]


def split_junction_hypothesis(
    graph_spec: GraphSpec, junction_id: Hashable
) -> tuple[GraphSpec, list[Hashable]]:
    """Construct the unconstrained-endpoints alternative hypothesis by splitting ``junction_id``.

    Returns ``(split_graph, incident_edge_ids)``.
    """
    if junction_id not in graph_spec.nodes:
        raise KeyError(f"junction node {junction_id!r} not found in graph")

    new_nodes: dict[Hashable, NodeSpec] = {
        nid: copy.deepcopy(node)
        for nid, node in graph_spec.nodes.items()
        if nid != junction_id
    }
    new_edges: list[EdgeSpec] = []
    incident_edges: list[Hashable] = []

    for edge in graph_spec.edges:
        start_id = edge.start_node_id
        end_id = edge.end_node_id
        touched = False

        if start_id == junction_id:
            touched = True
            new_start = f"{junction_id}__split_{edge.edge_id}_start"
            start_obs = {
                vid: np.asarray(obs.polyline[0], dtype=np.float64)
                for vid, obs in edge.observations.items()
                if len(obs.polyline) >= 2
            }
            new_nodes[new_start] = NodeSpec(
                node_id=new_start, kind="free_endpoint", observations=start_obs
            )
            start_id = new_start

        if end_id == junction_id:
            touched = True
            new_end = f"{junction_id}__split_{edge.edge_id}_end"
            end_obs = {
                vid: np.asarray(obs.polyline[-1], dtype=np.float64)
                for vid, obs in edge.observations.items()
                if len(obs.polyline) >= 2
            }
            new_nodes[new_end] = NodeSpec(
                node_id=new_end, kind="free_endpoint", observations=end_obs
            )
            end_id = new_end

        if touched:
            incident_edges.append(edge.edge_id)
        new_edges.append(
            replace(
                copy.deepcopy(edge),
                start_node_id=start_id,
                end_node_id=end_id,
            )
        )

    if len(incident_edges) < 2:
        raise ValueError(
            f"node {junction_id!r} has fewer than 2 incident edges ({incident_edges})"
        )

    split_graph = GraphSpec(
        views=copy.deepcopy(graph_spec.views),
        nodes=new_nodes,
        edges=new_edges,
        reference_view_id=graph_spec.reference_view_id,
        topology_version=f"{graph_spec.topology_version}:split-{junction_id}",
    )
    return split_graph, incident_edges


def evaluate_graph_lovo(
    graph_spec: GraphSpec,
    *,
    target_edge_ids: Sequence[Hashable] | None = None,
    n_samples: int = 161,
    fit_cfg: RouteIntegrationConfig | None = None,
) -> dict[str, Any]:
    """Run Leave-One-View-Out reprojection RMSE evaluation on one fixed-topology graph."""
    cfg = fit_cfg or RouteIntegrationConfig()
    all_views = list(graph_spec.views)
    target_set = (
        set(target_edge_ids)
        if target_edge_ids is not None
        else {e.edge_id for e in graph_spec.edges}
    )
    target_edges = [e for e in graph_spec.edges if e.edge_id in target_set]
    if not target_edges:
        raise ValueError("no matching target edges found in graph_spec")

    # Restrict the fitted graph to target edges and their incident nodes so
    # competing hypotheses are scored cleanly on the exact same curves.
    needed_node_ids = {
        nid
        for e in target_edges
        for nid in (e.start_node_id, e.end_node_id)
        if nid is not None and nid in graph_spec.nodes
    }

    s_grid = np.linspace(0.0, 1.0, int(n_samples))
    folds: dict[str, dict[str, Any]] = {}
    rmses: list[float] = []

    for held_out in all_views:
        # Check which target edges have ground-truth observations in held_out
        eval_edges = [e for e in target_edges if held_out in e.observations]
        if not eval_edges:
            continue

        keep_views = {v: graph_spec.views[v] for v in all_views if v != held_out}
        if len(keep_views) < 2:
            continue

        ref_vid = (
            graph_spec.reference_view_id
            if graph_spec.reference_view_id in keep_views
            else min(
                keep_views,
                key=lambda v: (
                    abs(float(keep_views[v].tilt_deg))
                    + abs(float(keep_views[v].beta_deg))
                ),
            )
        )
        sub_nodes = {
            nid: replace(
                copy.deepcopy(graph_spec.nodes[nid]),
                observations={
                    v: o
                    for v, o in graph_spec.nodes[nid].observations.items()
                    if v in keep_views
                },
            )
            for nid in needed_node_ids
        }
        sub_edges = [
            replace(
                copy.deepcopy(e),
                observations={
                    v: copy.deepcopy(o)
                    for v, o in e.observations.items()
                    if v in keep_views
                },
            )
            for e in target_edges
        ]
        sub_graph = GraphSpec(
            views=keep_views,
            nodes=sub_nodes,
            edges=sub_edges,
            reference_view_id=ref_vid,
            topology_version=graph_spec.topology_version,
        )

        _, geom, diag = fit_components(sub_graph, cfg)
        if geom is None:
            folds[str(held_out)] = {
                "status": "SOLVER_FAILED",
                "rmse_px": None,
                "detail": diag,
            }
            continue

        target_view = graph_spec.views[held_out]
        ref_vspec = sub_graph.views[ref_vid]
        all_dists: list[np.ndarray] = []
        per_edge_rmse: dict[str, float] = {}
        for edge in eval_edges:
            cp = geom.edge_control_points.get(edge.edge_id)
            if cp is None:
                continue
            curve3d = np.asarray(
                evaluate_edge(cp, s_grid, edge.periodic), dtype=np.float64
            )
            pred_xy = np.asarray(
                project_points(
                    curve3d,
                    target_view,
                    ref_vspec.tilt_deg,
                    None,
                    reference_view=ref_vspec,
                ),
                dtype=np.float64,
            )
            obs_xy = np.asarray(edge.observations[held_out].polyline, dtype=np.float64)
            d_obs = _polyline_distances(obs_xy, pred_xy)
            if len(d_obs):
                all_dists.append(d_obs)
                per_edge_rmse[str(edge.edge_id)] = round(
                    float(np.sqrt(np.mean(d_obs**2))), 4
                )

        if not all_dists:
            folds[str(held_out)] = {
                "status": "NO_PREDICTED_EDGES",
                "rmse_px": None,
            }
            continue

        cat = np.concatenate(all_dists)
        fold_rmse = float(np.sqrt(np.mean(cat**2)))
        rmses.append(fold_rmse)
        folds[str(held_out)] = {
            "status": "OK",
            "tilt_deg": float(target_view.tilt_deg),
            "beta_deg": float(target_view.beta_deg),
            "rmse_px": round(fold_rmse, 4),
            "p95_px": round(float(np.percentile(cat, 95.0)), 4),
            "per_edge_rmse_px": per_edge_rmse,
        }

    return {
        "n_valid_folds": len(rmses),
        "mean_heldout_rmse_px": round(float(np.mean(rmses)), 4) if rmses else None,
        "median_heldout_rmse_px": round(float(np.median(rmses)), 4) if rmses else None,
        "max_heldout_rmse_px": round(float(np.max(rmses)), 4) if rmses else None,
        "folds": folds,
    }


def compare_topology_hypotheses_lovo(
    hypotheses: Mapping[str, GraphSpec | str | Path],
    *,
    margin_px: float = 0.5,
    min_win_fraction: float = 0.65,
    target_edge_ids: Sequence[Hashable] | None = None,
    n_samples: int = 161,
    fit_cfg: RouteIntegrationConfig | None = None,
) -> dict[str, Any]:
    """Compare >= 2 competing topology hypotheses via matched LOVO cross-validation."""
    if len(hypotheses) < 2:
        raise ValueError("compare_topology_hypotheses_lovo requires >= 2 hypotheses")

    per_hyp: dict[str, dict[str, Any]] = {}
    for name, src in hypotheses.items():
        gs = _as_graph_spec(src)
        per_hyp[str(name)] = evaluate_graph_lovo(
            gs,
            target_edge_ids=target_edge_ids,
            n_samples=n_samples,
            fit_cfg=fit_cfg,
        )

    names = list(per_hyp)
    pairwise: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            fa = per_hyp[na]["folds"]
            fb = per_hyp[nb]["folds"]
            common = sorted(
                v
                for v in set(fa) & set(fb)
                if fa[v].get("rmse_px") is not None and fb[v].get("rmse_px") is not None
            )
            deltas = [float(fb[v]["rmse_px"]) - float(fa[v]["rmse_px"]) for v in common]
            # Positive delta => hypothesis A has lower held-out RMSE than hypothesis B
            if len(deltas) < 3:
                verdict = "INSUFFICIENT_VIEWS"
                mean_d = float(np.mean(deltas)) if deltas else None
                med_d = float(np.median(deltas)) if deltas else None
                win_a = float(np.mean([d > 0.0 for d in deltas])) if deltas else 0.0
                win_b = float(np.mean([d < 0.0 for d in deltas])) if deltas else 0.0
            else:
                mean_d = float(np.mean(deltas))
                med_d = float(np.median(deltas))
                win_a = float(np.mean([d > 0.0 for d in deltas]))
                win_b = float(np.mean([d < 0.0 for d in deltas]))
                if (
                    mean_d >= float(margin_px)
                    and med_d >= float(margin_px)
                    and win_a >= float(min_win_fraction)
                ):
                    verdict = f"FAVORS_{na.upper()}"
                elif (
                    mean_d <= -float(margin_px)
                    and med_d <= -float(margin_px)
                    and win_b >= float(min_win_fraction)
                ):
                    verdict = f"FAVORS_{nb.upper()}"
                else:
                    verdict = "AMBIGUOUS"

            pairwise.append(
                {
                    "hypothesis_a": na,
                    "hypothesis_b": nb,
                    "n_paired_views": len(common),
                    "paired_views": common,
                    "delta_b_minus_a_px": [round(d, 4) for d in deltas],
                    "mean_delta_px": round(mean_d, 4) if mean_d is not None else None,
                    "median_delta_px": round(med_d, 4) if med_d is not None else None,
                    "a_win_fraction": round(win_a, 3),
                    "b_win_fraction": round(win_b, 3),
                    "margin_px": float(margin_px),
                    "verdict": verdict,
                }
            )

    return {
        "schema": "stem3d-topology-lovo-v1",
        "margin_px": float(margin_px),
        "min_win_fraction": float(min_win_fraction),
        "hypotheses": per_hyp,
        "pairwise_comparisons": pairwise,
    }


def format_topology_lovo_markdown(report: Mapping[str, Any]) -> str:
    """Format a generalized topology LOVO report as concise Markdown."""
    lines = [
        "# Generalized Topology Hypothesis LOVO Comparison",
        "",
        f"- **Decision margin**: `{report.get('margin_px', 0.5)} px` "
        f"(min win fraction `{report.get('min_win_fraction', 0.65):.0%}`)",
        "",
        "## Hypothesis Held-Out RMSE Summary",
        "",
        "| Hypothesis | Valid folds | Mean held-out RMSE (px) | Median RMSE (px) | Max RMSE (px) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in report.get("hypotheses", {}).items():
        m = stats.get("mean_heldout_rmse_px")
        med = stats.get("median_heldout_rmse_px")
        mx = stats.get("max_heldout_rmse_px")
        lines.append(
            f"| `{name}` | {stats.get('n_valid_folds', 0)} | "
            f"{'—' if m is None else f'{m:.3f}'} | "
            f"{'—' if med is None else f'{med:.3f}'} | "
            f"{'—' if mx is None else f'{mx:.3f}'} |"
        )

    lines += [
        "",
        "## Conservative Pairwise Verdicts",
        "",
        "| Hypothesis A | Hypothesis B | Paired views | Mean Δ (B − A, px) | Median Δ (px) | A win rate | Verdict |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for pw in report.get("pairwise_comparisons", []):
        md_v = pw.get("mean_delta_px")
        med_v = pw.get("median_delta_px")
        lines.append(
            f"| `{pw['hypothesis_a']}` | `{pw['hypothesis_b']}` | "
            f"{pw['n_paired_views']} | "
            f"{'—' if md_v is None else f'{md_v:+.3f}'} | "
            f"{'—' if med_v is None else f'{med_v:+.3f}'} | "
            f"{pw['a_win_fraction']:.0%} | **`{pw['verdict']}`** |"
        )
    lines.append("")
    return "\n".join(lines)


def compare_junction_vs_independent_lovo(
    session_or_graph: GraphSpec | str | Path,
    junction_id: Hashable | None = None,
    *,
    output_dir: str | Path | None = None,
    margin_px: float = 0.5,
    min_win_fraction: float = 0.65,
    n_samples: int = 161,
) -> dict[str, Any]:
    """Compare connected junction(s) vs unconstrained independent endpoints via LOVO."""
    graph = _as_graph_spec(session_or_graph)
    if junction_id is not None:
        j_ids: list[Hashable] = [junction_id]
    else:
        j_ids = [
            nid
            for nid, node in graph.nodes.items()
            if str(node.kind).lower() == "junction"
        ]
    if not j_ids:
        raise ValueError(
            "no junction nodes (kind='junction') found in session; "
            "author a junction in `stem3d seed` or pass `--alt-session`"
        )

    per_junction: dict[str, dict[str, Any]] = {}
    md_sections: list[str] = []
    for jid in j_ids:
        split_graph, incident_edges = split_junction_hypothesis(graph, jid)
        rep = compare_topology_hypotheses_lovo(
            {"connected": graph, "independent": split_graph},
            margin_px=margin_px,
            min_win_fraction=min_win_fraction,
            target_edge_ids=incident_edges,
            n_samples=n_samples,
        )
        rep["junction_id"] = str(jid)
        rep["incident_edges"] = [str(e) for e in incident_edges]
        per_junction[str(jid)] = rep
        md_sections.append(
            f"## Junction `{jid}` (incident edges: {', '.join(map(str, incident_edges))})\n\n"
            + format_topology_lovo_markdown(rep)
        )

    combined = {
        "schema": "stem3d-junction-lovo-suite-v1",
        "junctions_tested": [str(j) for j in j_ids],
        "results": per_junction,
    }
    md_full = "\n---\n\n".join(md_sections)

    if output_dir is not None:
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        (out / "topology_lovo_report.json").write_text(
            json.dumps(combined, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out / "topology_lovo_report.md").write_text(md_full, encoding="utf-8")
        combined["report_json_path"] = str(out / "topology_lovo_report.json")
        combined["report_md_path"] = str(out / "topology_lovo_report.md")

    combined["markdown"] = md_full
    return combined


__all__ = [
    "compare_junction_vs_independent_lovo",
    "compare_topology_hypotheses_lovo",
    "evaluate_graph_lovo",
    "format_topology_lovo_markdown",
    "split_junction_hypothesis",
]
