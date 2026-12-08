"""General-purpose arbitrary N-view 3-D dislocation reconstruction workflow.

Unlike the registered 8-view Mo manuscript workflow (``mo_full_workflow``),
which preserves exact paper parity for ``stem3d verify``, this module supports
any version-2 session with ``N >= 2`` tilt views and any user-declared curve
and junction topology:

1. ``01_integration/`` — line evidence extraction (isotropic or orientation-
   lifted ``R^2 x S^1``), joint global-capacity assignment, and spline fitting
   with optional per-group oscillation-aware proximal damping.
2. ``02_support_and_lovo/`` — per-curve multi-view support mask computation
   (marking segments observed in ``>= 2`` views as resolved) and leave-one-view-
   out (LOVO) held-out reprojection RMSE cross-validation (when ``N >= 3``).
3. ``03_metrics_and_exports/`` — 3-D differential geometry, planarity, slip
   matching (BCC/FCC/HCP), density with confidence intervals, PoreSpy void
   coupling, and optional scientific 3-D exports (VTP, OVITO CA, OpenDiS,
   GraphML, SWC).
4. ``workflow.html`` & ``workflow_run.json`` — self-contained offline report
   and portable manifest compatible with ``load_reconstructed_network`` and the
   desktop workstation window.
"""

from __future__ import annotations

import base64
import copy
import html
import io
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from stem3d.app.tasks import CancellationToken
from stem3d.core.curves.continuous_curve_graph import (
    GraphSpec,
    evaluate_edge,
    project_points,
)
from stem3d.core.curves.image_route_integration import (
    RouteIntegrationConfig,
    fit_components,
)
from stem3d.core.curves.network_metrics import (
    analyze_dislocation_network,
    format_network_metrics_markdown,
)
from stem3d.core.curves.orientation_routes import diagnose_feedback_history
from stem3d.io.export_3d import export_network, load_reconstructed_network
from stem3d.io.image_route_session import run_image_route_session, write_json
from stem3d.io.images import read_display_image
from stem3d.io.session import load_graph_session
from stem3d.parallel import WORKERS_ENV

GENERAL_WORKFLOW_SCHEMA = "stem3d-general-workflow-run-v1"
ProgressCallback = Callable[[float, str], None]

_PALETTE = (
    "#287fc0",
    "#cc7933",
    "#349b70",
    "#c85b8f",
    "#8b68bf",
    "#239c9c",
    "#cbb343",
    "#e05252",
)


@dataclass(frozen=True)
class GeneralWorkflowConfig:
    """Configuration for a general-purpose arbitrary-N-view STEM3D workflow."""

    session: Path
    output_dir: Path
    route_method: str = "orientation_lifted"
    damped: bool = True
    max_outer_iterations: int = 12
    run_lovo: bool = True
    support_radius_px: float = 12.0
    n_samples: int = 201
    pixel_size_nm: float | None = None
    pixel_size_sigma_nm: float = 0.0
    foil_thickness_nm: float | None = None
    thickness_sigma_nm: float = 0.0
    fov_area_nm2: float | None = None
    lattice: str | None = None
    c_over_a: float = 1.587
    crystal_context_path: Path | None = None
    export_formats: tuple[str, ...] = ("vtp", "ca", "opendis", "graphml", "swc")
    lattice_constant: float = 1.0
    void_mask_path: Path | None = None
    void_voxel_size: float = 1.0
    pinning_radius: float = 5.0
    workers: int | None = None

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        session = Path(self.session)
        if not session.is_file():
            return (f"Session file does not exist: {session}",)
        try:
            raw = json.loads(session.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return (f"Cannot parse session JSON: {exc}",)

        if raw.get("version") != 2 or "image_routes" not in raw:
            errors.append(
                "Session must be version 2 with an 'image_routes' seed block "
                "(create one with `stem3d seed`)"
            )
        views = raw.get("views", [])
        if not isinstance(views, list) or len(views) < 2:
            errors.append("Reconstruction requires at least 2 tilt views")
        edges = raw.get("edges", [])
        if not isinstance(edges, list) or len(edges) < 1:
            errors.append("Session declares no dislocation edges to reconstruct")
        for v in views:
            img_ref = v.get("img")
            if not img_ref:
                errors.append(f"View {v.get('id')} is missing an image path")
                continue
            p = Path(img_ref)
            if not p.is_absolute():
                p = session.parent / p
            if not p.is_file():
                errors.append(f"View {v.get('id')}: image not found at {p}")

        if self.route_method not in {"isotropic", "orientation_lifted"}:
            errors.append(f"Unsupported route_method: {self.route_method!r}")
        if self.max_outer_iterations < 1:
            errors.append("max_outer_iterations must be >= 1")
        if self.pixel_size_nm is not None and (
            not math.isfinite(self.pixel_size_nm) or self.pixel_size_nm <= 0
        ):
            errors.append("pixel_size_nm must be positive")
        if self.foil_thickness_nm is not None and (
            not math.isfinite(self.foil_thickness_nm) or self.foil_thickness_nm <= 0
        ):
            errors.append("foil_thickness_nm must be positive")
        if self.lattice is not None and self.lattice.lower() not in {
            "bcc",
            "fcc",
            "hcp",
        }:
            errors.append("lattice must be one of 'bcc', 'fcc', 'hcp'")
        if (
            self.crystal_context_path is not None
            and not Path(self.crystal_context_path).is_file()
        ):
            errors.append(
                f"Crystal context file not found: {self.crystal_context_path}"
            )
        if self.void_mask_path is not None and not Path(self.void_mask_path).is_file():
            errors.append(f"Void mask .npy file not found: {self.void_mask_path}")
        if self.workers is not None and self.workers < 1:
            errors.append("workers must be a positive integer")
        return tuple(errors)


@dataclass(frozen=True)
class GeneralWorkflowRun:
    """Finished general workflow handle, duck-type compatible with ``MoWorkflowRun``."""

    output_dir: Path
    manifest: dict[str, Any]
    report_path: Path | None

    @property
    def engineering_passed(self) -> bool:
        return self.manifest.get("engineering_result", {}).get("status") == "PASS"

    @property
    def available_components(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            row
            for row in self.manifest.get("geometry_components", [])
            if row.get("status") == "AVAILABLE_CONDITIONAL_GEOMETRY"
        )


def _check_cancel(token: CancellationToken | None) -> None:
    if token is not None:
        token.check()


def _emit(progress: ProgressCallback | None, value: float, message: str) -> None:
    if progress is not None:
        progress(float(value), str(message))


def _polyline_distances(query_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    if len(query_xy) == 0 or len(target_xy) == 0:
        return np.full(len(query_xy), np.inf, dtype=np.float64)
    tree = cKDTree(np.asarray(target_xy, dtype=np.float64))
    dist, _ = tree.query(np.asarray(query_xy, dtype=np.float64))
    return np.asarray(dist, dtype=np.float64)


def _compute_edge_support(
    graph: GraphSpec,
    geometry: Any,
    edge: Any,
    *,
    n_samples: int = 201,
    support_radius_px: float = 12.0,
) -> dict[str, Any]:
    """Evaluate per-sample multi-view support along one fitted 3-D curve."""
    cp = geometry.edge_control_points[edge.edge_id]
    s_grid = np.linspace(0.0, 1.0, int(n_samples))
    curve3d = np.asarray(evaluate_edge(cp, s_grid, edge.periodic), dtype=np.float64)
    view_hits = np.zeros(len(s_grid), dtype=int)
    per_view_rmse: dict[str, float] = {}

    for vid, obs in edge.observations.items():
        if len(obs.polyline) < 2:
            continue
        view = graph.views[vid]
        cal = geometry.calibration.get(vid)
        pred_xy = np.asarray(
            project_points(curve3d, view, view.tilt_deg, cal), dtype=np.float64
        )
        d_model_to_obs = _polyline_distances(pred_xy, obs.polyline)
        view_hits += (d_model_to_obs <= float(support_radius_px)).astype(int)
        d_obs_to_model = _polyline_distances(obs.polyline, pred_xy)
        per_view_rmse[str(vid)] = float(np.sqrt(np.mean(d_obs_to_model**2)))

    min_views = 2 if len(edge.observations) >= 2 else 1
    resolved_mask = view_hits >= min_views
    return {
        "edge_id": str(edge.edge_id),
        "periodic": bool(edge.periodic),
        "s_grid": s_grid.tolist(),
        "curve3d": curve3d.tolist(),
        "support_view_counts": view_hits.tolist(),
        "resolved_mask": resolved_mask.tolist(),
        "resolved_samples": int(np.sum(resolved_mask)),
        "total_samples": int(len(resolved_mask)),
        "full_sample_domain_resolved": bool(np.all(resolved_mask)),
        "observed_views": [str(v) for v in edge.observations],
        "per_view_fit_rmse_px": per_view_rmse,
    }


def _run_lovo_validation(
    fitted_graph: GraphSpec,
    *,
    n_samples: int = 201,
    token: CancellationToken | None = None,
) -> dict[str, Any]:
    """Leave-one-view-out held-out reprojection RMSE for arbitrary N >= 3 views."""
    all_views = list(fitted_graph.views)
    if len(all_views) < 3:
        return {
            "status": "SKIPPED_FEWER_THAN_3_VIEWS",
            "n_views": len(all_views),
            "per_edge": {},
            "summary": {"mean_heldout_rmse_px": None, "median_heldout_rmse_px": None},
        }

    fit_cfg = RouteIntegrationConfig()
    per_edge: dict[str, Any] = {}
    all_rmses: list[float] = []

    for edge in fitted_graph.edges:
        _check_cancel(token)
        eid = str(edge.edge_id)
        obs_views = [
            v for v in edge.observations if len(edge.observations[v].polyline) >= 2
        ]
        if len(obs_views) < 3:
            per_edge[eid] = {
                "status": "INSUFFICIENT_VIEWS",
                "n_observed_views": len(obs_views),
                "folds": [],
                "mean_heldout_rmse_px": None,
            }
            continue

        folds: list[dict[str, Any]] = []
        edge_rmses: list[float] = []
        s_grid = np.linspace(0.0, 1.0, int(n_samples))

        for held_out in obs_views:
            _check_cancel(token)
            keep_views = {v: fitted_graph.views[v] for v in all_views if v != held_out}
            keep_obs = {
                v: copy.deepcopy(o)
                for v, o in edge.observations.items()
                if v != held_out
            }
            ref_vid = (
                fitted_graph.reference_view_id
                if fitted_graph.reference_view_id in keep_views
                else next(iter(keep_views))
            )
            needed_nodes = {}
            for nid in (edge.start_node_id, edge.end_node_id):
                if nid is not None and nid in fitted_graph.nodes:
                    node_copy = copy.deepcopy(fitted_graph.nodes[nid])
                    node_copy = replace(
                        node_copy,
                        observations={
                            v: o
                            for v, o in node_copy.observations.items()
                            if v in keep_views
                        },
                    )
                    needed_nodes[nid] = node_copy
            sub_edge = replace(edge, observations=keep_obs)
            sub_graph = GraphSpec(
                views=keep_views,
                nodes=needed_nodes,
                edges=[sub_edge],
                reference_view_id=ref_vid,
                topology_version=fitted_graph.topology_version,
            )
            _, geom, comp_diag = fit_components(sub_graph, fit_cfg)
            if geom is None or edge.edge_id not in geom.edge_control_points:
                folds.append(
                    {
                        "held_out_view": str(held_out),
                        "status": "SOLVER_FAILED",
                        "rmse_px": None,
                        "detail": comp_diag,
                    }
                )
                continue

            cp = geom.edge_control_points[edge.edge_id]
            curve3d = np.asarray(
                evaluate_edge(cp, s_grid, edge.periodic), dtype=np.float64
            )
            target_view = fitted_graph.views[held_out]
            ref_vspec = sub_graph.views[ref_vid]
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
            rmse = float(np.sqrt(np.mean(d_obs**2)))
            p95 = float(np.percentile(d_obs, 95.0))
            edge_rmses.append(rmse)
            all_rmses.append(rmse)
            folds.append(
                {
                    "held_out_view": str(held_out),
                    "tilt_deg": float(target_view.tilt_deg),
                    "status": "OK",
                    "rmse_px": round(rmse, 4),
                    "p95_px": round(p95, 4),
                }
            )

        per_edge[eid] = {
            "status": "COMPLETED" if edge_rmses else "NO_VALID_FOLDS",
            "n_observed_views": len(obs_views),
            "n_valid_folds": len(edge_rmses),
            "mean_heldout_rmse_px": round(float(np.mean(edge_rmses)), 4)
            if edge_rmses
            else None,
            "max_heldout_rmse_px": round(float(np.max(edge_rmses)), 4)
            if edge_rmses
            else None,
            "folds": folds,
        }

    return {
        "status": "COMPLETED" if all_rmses else "NO_VALID_FOLDS",
        "n_views": len(all_views),
        "per_edge": per_edge,
        "summary": {
            "n_total_folds": len(all_rmses),
            "mean_heldout_rmse_px": round(float(np.mean(all_rmses)), 4)
            if all_rmses
            else None,
            "median_heldout_rmse_px": round(float(np.median(all_rmses)), 4)
            if all_rmses
            else None,
            "max_heldout_rmse_px": round(float(np.max(all_rmses)), 4)
            if all_rmses
            else None,
        },
    }


def _fig_to_data_uri(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_offline_html_report(
    run_dir: Path,
    manifest: dict[str, Any],
    raw_session: dict[str, Any],
    session_dir: Path,
    fitted_graph: GraphSpec | None,
    geometry: Any | None,
    support_by_edge: dict[str, dict[str, Any]],
    lovo_report: dict[str, Any],
    metrics_report: dict[str, Any] | None,
    feedback_diag: dict[str, Any],
    damping_audit: dict[str, Any] | None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Reprojection grid (up to 6 evenly spaced views)
    views = raw_session.get("views", [])
    pick = (
        views
        if len(views) <= 6
        else [views[int(round(i))] for i in np.linspace(0, len(views) - 1, 6)]
    )
    ncols = min(3, max(1, len(pick)))
    nrows = int(math.ceil(len(pick) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.2 * ncols, 3.8 * nrows),
        squeeze=False,
        layout="constrained",
    )
    s_grid = np.linspace(0.0, 1.0, 201)
    for idx, ax in enumerate(axes.ravel()):
        if idx >= len(pick):
            ax.axis("off")
            continue
        vrow = pick[idx]
        vid = vrow["id"]
        img_p = Path(vrow["img"])
        if not img_p.is_absolute():
            img_p = session_dir / img_p
        if img_p.is_file():
            ax.imshow(read_display_image(img_p), cmap="gray", vmin=0, vmax=255)
        if fitted_graph is not None and geometry is not None:
            view_key = next((k for k in fitted_graph.views if str(k) == str(vid)), None)
            if view_key is not None:
                vspec = fitted_graph.views[view_key]
                ref_vspec = fitted_graph.views[fitted_graph.reference_view_id]
                cal = geometry.calibration.get(view_key)
                for e_i, edge in enumerate(fitted_graph.edges):
                    col = _PALETTE[e_i % len(_PALETTE)]
                    obs = edge.observations.get(view_key)
                    if obs is not None and len(obs.polyline) >= 2:
                        ax.plot(
                            obs.polyline[:, 0],
                            obs.polyline[:, 1],
                            color="#ffffff",
                            lw=2.3,
                            alpha=0.55,
                        )
                    cp = geometry.edge_control_points.get(edge.edge_id)
                    if cp is not None:
                        c3 = evaluate_edge(cp, s_grid, edge.periodic)
                        proj = project_points(
                            c3,
                            vspec,
                            ref_vspec.tilt_deg,
                            cal,
                            reference_view=ref_vspec,
                        )
                        ax.plot(
                            proj[:, 0],
                            proj[:, 1],
                            color=col,
                            lw=1.6,
                            label=str(edge.edge_id),
                        )
        ax.set_title(
            f"View {vid} ({float(vrow.get('tilt_deg', 0.0)):+.1f}°)", fontsize=9.5
        )
        ax.set_xticks([])
        ax.set_yticks([])
    reproj_uri = _fig_to_data_uri(fig)
    plt.close(fig)

    # 2. 3-D network + convergence / LOVO overview
    fig2 = plt.figure(figsize=(11.2, 4.4), layout="constrained")
    ax3d = fig2.add_subplot(1, 2, 1, projection="3d")
    for e_i, (eid, sdata) in enumerate(support_by_edge.items()):
        col = _PALETTE[e_i % len(_PALETTE)]
        pts = np.asarray(sdata["curve3d"], dtype=np.float64)
        mask = np.asarray(sdata["resolved_mask"], dtype=bool)
        if sdata.get("periodic") and len(pts) >= 2:
            pts = np.vstack((pts, pts[0]))
            mask = np.r_[mask, mask[0]]
        changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for r_i, (a, b) in enumerate(zip(changes[::2], changes[1::2])):
            if b - a >= 2:
                ax3d.plot(
                    pts[a:b, 0],
                    pts[a:b, 1],
                    pts[a:b, 2],
                    color=col,
                    lw=2.2,
                    label=eid if r_i == 0 else None,
                )
        inv = np.flatnonzero(np.diff(np.r_[False, ~mask, False]))
        for a, b in zip(inv[::2], inv[1::2]):
            if b - a >= 2:
                ax3d.plot(
                    pts[a:b, 0],
                    pts[a:b, 1],
                    pts[a:b, 2],
                    color=col,
                    ls="--",
                    lw=1.2,
                    alpha=0.55,
                )
    ax3d.set_xlabel("X (px)")
    ax3d.set_ylabel("Y (px)")
    ax3d.set_zlabel("Z (px)")
    ax3d.set_title("Reconstructed 3-D Network (dashed = unresolved)")
    if support_by_edge:
        ax3d.legend(fontsize=7.5, loc="upper left")

    ax_r = fig2.add_subplot(1, 2, 2)
    lovo_edges = [
        (eid, rec["mean_heldout_rmse_px"])
        for eid, rec in lovo_report.get("per_edge", {}).items()
        if rec.get("mean_heldout_rmse_px") is not None
    ]
    if lovo_edges:
        names = [x[0] for x in lovo_edges]
        vals = [x[1] for x in lovo_edges]
        ax_r.bar(names, vals, color="#287fc0", alpha=0.88)
        ax_r.set_ylabel("Mean held-out RMSE (px)")
        ax_r.set_title("Leave-One-View-Out Cross-Validation RMSE")
        ax_r.tick_params(axis="x", rotation=20)
        ax_r.grid(axis="y", alpha=0.3)
    else:
        ax_r.text(
            0.5,
            0.5,
            "LOVO requires >= 3 observed views per curve",
            ha="center",
            va="center",
        )
        ax_r.set_axis_off()
    overview_uri = _fig_to_data_uri(fig2)
    plt.close(fig2)

    # Assemble clean offline HTML
    lovo_rows = []
    for eid, rec in lovo_report.get("per_edge", {}).items():
        mean_r = rec.get("mean_heldout_rmse_px")
        max_r = rec.get("max_heldout_rmse_px")
        lovo_rows.append(
            f"<tr><td><code>{html.escape(eid)}</code></td>"
            f"<td>{html.escape(str(rec.get('status', '')))}</td>"
            f"<td>{rec.get('n_observed_views', 0)}</td>"
            f"<td>{f'{mean_r:.3f}' if mean_r is not None else '—'}</td>"
            f"<td>{f'{max_r:.3f}' if max_r is not None else '—'}</td></tr>"
        )

    metrics_rows = []
    if metrics_report:
        for c in metrics_report.get("per_curve", []):
            metrics_rows.append(
                f"<tr><td><code>{html.escape(str(c['edge_id']))}</code></td>"
                f"<td>{'Loop' if c['periodic'] else 'Open'}</td>"
                f"<td>{c['resolved_fraction'] * 100:.1f}%</td>"
                f"<td>{c['supported_length']:.2f}</td>"
                f"<td>{c['mean_curvature']:.4g}</td>"
                f"<td>{c['mean_abs_torsion']:.4g}</td>"
                f"<td>{c['planarity_index']:.3f}</td></tr>"
            )

    cfg_meta = manifest.get("workflow_config", {})
    raw_margin = (
        damping_audit.get("undamped_final_margin")
        if damping_audit
        else feedback_diag.get("final_normalized_margin")
    )
    margin_str = f"{raw_margin:.3e}" if isinstance(raw_margin, (int, float)) else "—"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>STEM3D General Reconstruction Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px auto; max-width: 1120px; color: #1c2430; line-height: 1.5; background: #f8fafc; }}
  h1, h2 {{ color: #0f2942; }}
  .card {{ background: #ffffff; border: 1px solid #dce4ee; border-radius: 10px; padding: 18px 22px; margin-bottom: 18px; box-shadow: 0 1px 3px rgba(15,41,66,0.04); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
  .kpi {{ background: #f1f5f9; border-radius: 8px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 12px; color: #52637a; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; color: #0f2942; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  img {{ max-width: 100%; border-radius: 6px; border: 1px solid #e2e8f0; }}
  .note {{ font-size: 12.5px; color: #475569; background: #f8fafc; border-left: 3px solid #287fc0; padding: 10px 14px; }}
</style>
</head>
<body>
  <h1>STEM3D Dislocation 3-D Reconstruction Report</h1>
  <div class="card">
    <div class="grid">
      <div class="kpi"><div class="lbl">Views / Curves</div><div class="val">{len(views)} views / {len(support_by_edge)} fitted</div></div>
      <div class="kpi"><div class="lbl">Router / Damping</div><div class="val">{html.escape(str(cfg_meta.get("route_method")))} / {"ON" if cfg_meta.get("damped") else "OFF"}</div></div>
      <div class="kpi"><div class="lbl">Feedback Status</div><div class="val">{html.escape(str(feedback_diag.get("status", "UNKNOWN")))}</div></div>
      <div class="kpi"><div class="lbl">Unbiased MILP Margin</div><div class="val">{margin_str}</div></div>
      <div class="kpi"><div class="lbl">Mean LOVO RMSE</div><div class="val">{f"{lovo_report['summary']['mean_heldout_rmse_px']:.3f} px" if lovo_report["summary"].get("mean_heldout_rmse_px") is not None else "N/A"}</div></div>
    </div>
  </div>
  <div class="card">
    <h2>1. 2-D View Reprojections (White: Assigned Source, Color: 3-D Projection)</h2>
    <img src="{reproj_uri}" alt="View reprojections">
  </div>
  <div class="card">
    <h2>2. 3-D Network &amp; Leave-One-View-Out Cross-Validation</h2>
    <img src="{overview_uri}" alt="3D network and LOVO RMSE">
    <h3>Per-Curve LOVO Cross-Validation</h3>
    <table>
      <thead><tr><th>Edge</th><th>Status</th><th>Observed Views</th><th>Mean Held-Out RMSE (px)</th><th>Max Held-Out RMSE (px)</th></tr></thead>
      <tbody>{"".join(lovo_rows) if lovo_rows else "<tr><td colspan='5'>No LOVO folds evaluated.</td></tr>"}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>3. 3-D Dislocation Network Metrics ({html.escape(str(metrics_report.get("units", "px")) if metrics_report else "px")})</h2>
    <table>
      <thead><tr><th>Edge</th><th>Type</th><th>Resolved</th><th>Supported Length</th><th>Mean κ</th><th>Mean |τ|</th><th>Planarity</th></tr></thead>
      <tbody>{"".join(metrics_rows) if metrics_rows else "<tr><td colspan='7'>No fitted curves available.</td></tr>"}</tbody>
    </table>
    <p class="note"><strong>Claim boundary:</strong> Reconstructed coordinates are conditional on declared seeds, orthographic projection assumptions, and input calibrations. Unresolved segments (dashed) have fewer than two supporting views and are excluded from metric integrals.</p>
  </div>
</body>
</html>
"""
    report_path = run_dir / "workflow.html"
    report_path.write_text(doc, encoding="utf-8")
    return report_path


def run_general_workflow(
    config: GeneralWorkflowConfig,
    token: CancellationToken | None = None,
    progress: ProgressCallback | None = None,
) -> GeneralWorkflowRun:
    """Execute the complete arbitrary-N-view reconstruction workflow."""
    errors = config.validate()
    if errors:
        raise ValueError("; ".join(errors))

    prev_workers = os.environ.get(WORKERS_ENV)
    if config.workers is not None:
        os.environ[WORKERS_ENV] = str(int(config.workers))

    t_start = perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    try:
        session_path = Path(config.session).resolve()
        out_root = Path(config.output_dir).resolve()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = out_root / f"stem3d_run_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)

        loaded = load_graph_session(str(session_path))
        raw_session = loaded["raw"]
        _check_cancel(token)

        # Stage 1: Evidence extraction, assignment & spline fitting
        _emit(
            progress,
            0.05,
            f"Stage 1/4: Image routes ({config.route_method}, damped={config.damped})",
        )
        stage1_dir = run_dir / "01_integration"
        int_result = run_image_route_session(
            session_path,
            stage1_dir,
            progress=lambda msg: _emit(progress, 0.25, f"Stage 1/4: {msg}"),
            make_plots=True,
            route_method=config.route_method,
            damped=config.damped,
            max_outer_iterations=config.max_outer_iterations,
        )
        _check_cancel(token)
        feedback_diag = diagnose_feedback_history(
            int_result.report.get("history", [])
        ).to_dict()
        damping_audit = int_result.report.get("damping_audit")

        # Stage 2: Multi-view visibility support masks + LOVO cross-validation
        _emit(
            progress,
            0.48,
            "Stage 2/4: Computing multi-view support & LOVO cross-validation",
        )
        stage2_dir = run_dir / "02_support_and_lovo"
        stage2_dir.mkdir(parents=True, exist_ok=True)

        support_by_edge: dict[str, dict[str, Any]] = {}
        geometry_components: list[dict[str, Any]] = []
        recon_session_path = stage1_dir / "reconstruction_session.json"

        fitted_edges_by_id = (
            {str(e.edge_id): e for e in int_result.graph.edges}
            if int_result.graph is not None
            else {}
        )
        for edge_raw in raw_session.get("edges", []):
            eid = str(edge_raw["edge_id"])
            periodic = bool(edge_raw.get("periodic", False))
            edge_obj = fitted_edges_by_id.get(eid)
            has_cp = (
                edge_obj is not None
                and int_result.geometry is not None
                and edge_obj.edge_id in int_result.geometry.edge_control_points
            )
            if has_cp:
                sup = _compute_edge_support(
                    int_result.graph,
                    int_result.geometry,
                    edge_obj,
                    n_samples=config.n_samples,
                    support_radius_px=config.support_radius_px,
                )
                support_by_edge[eid] = sup
                sup_path = stage2_dir / f"{eid}_supported_geometry.json"
                write_json(
                    sup_path, {"schema": "stem3d-supported-geometry-v1", "edges": [sup]}
                )
                geometry_components.append(
                    {
                        "edge_id": eid,
                        "periodic": periodic,
                        "status": "AVAILABLE_CONDITIONAL_GEOMETRY",
                        "solver_status": "ok",
                        "geometry_source_session": str(recon_session_path),
                        "supported_geometry_source": str(sup_path),
                        "support_summary": {
                            "resolved_samples": sup["resolved_samples"],
                            "total_samples": sup["total_samples"],
                            "full_sample_domain_resolved": sup[
                                "full_sample_domain_resolved"
                            ],
                        },
                    }
                )
            else:
                geometry_components.append(
                    {
                        "edge_id": eid,
                        "periodic": periodic,
                        "status": "NO_GEOMETRY",
                        "solver_status": "unfitted_or_unassigned",
                        "geometry_source_session": str(recon_session_path),
                        "supported_geometry_source": None,
                        "support_summary": None,
                    }
                )

        if (
            config.run_lovo
            and int_result.graph is not None
            and int_result.geometry is not None
        ):
            lovo_report = _run_lovo_validation(
                int_result.graph, n_samples=config.n_samples, token=token
            )
        else:
            lovo_report = {
                "status": "DISABLED" if not config.run_lovo else "NO_FITTED_GRAPH",
                "n_views": len(raw_session.get("views", [])),
                "per_edge": {},
                "summary": {
                    "mean_heldout_rmse_px": None,
                    "median_heldout_rmse_px": None,
                },
            }
        write_json(stage2_dir / "lovo_validation.json", lovo_report)
        _check_cancel(token)

        # Write preliminary manifest so load_reconstructed_network can read this run cleanly
        manifest: dict[str, Any] = {
            "schema": GENERAL_WORKFLOW_SCHEMA,
            "status": "COMPLETED",
            "started_utc": started_utc,
            "input_session": str(session_path),
            "input_view_ids": [v["id"] for v in raw_session.get("views", [])],
            "declared_edge_ids": [
                str(e["edge_id"]) for e in raw_session.get("edges", [])
            ],
            "workflow_config": {
                "route_method": config.route_method,
                "damped": bool(config.damped),
                "max_outer_iterations": int(config.max_outer_iterations),
                "run_lovo": bool(config.run_lovo),
                "pixel_size_nm": config.pixel_size_nm,
                "foil_thickness_nm": config.foil_thickness_nm,
                "lattice": config.lattice,
            },
            "feedback_diagnostics": feedback_diag,
            "damping_audit": damping_audit,
            "lovo_summary": lovo_report.get("summary", {}),
            "geometry_components": geometry_components,
            "engineering_result": {
                "status": "PASS" if support_by_edge else "NO_CURVES_RECONSTRUCTED",
                "n_fitted_edges": len(support_by_edge),
                "n_declared_edges": len(raw_session.get("edges", [])),
            },
        }
        write_json(run_dir / "workflow_run.json", manifest)

        # Stage 3: Network metrics & scientific 3-D exports
        _emit(progress, 0.74, "Stage 3/4: Computing 3-D network metrics & exports")
        stage3_dir = run_dir / "03_metrics_and_exports"
        stage3_dir.mkdir(parents=True, exist_ok=True)
        metrics_report: dict[str, Any] | None = None
        exported_files: dict[str, str] = {}

        if support_by_edge:
            net = load_reconstructed_network(
                run_dir,
                pixel_size_nm=config.pixel_size_nm,
                crystal_context_path=config.crystal_context_path,
            )
            void_mask = None
            if config.void_mask_path is not None:
                void_mask = np.load(str(config.void_mask_path)).astype(bool)
            metrics_report = analyze_dislocation_network(
                net,
                lattice=config.lattice,
                c_over_a=config.c_over_a,
                foil_thickness_nm=config.foil_thickness_nm,
                fov_area_nm2=config.fov_area_nm2,
                pixel_size_sigma_nm=config.pixel_size_sigma_nm,
                thickness_sigma_nm=config.thickness_sigma_nm,
                void_mask_3d=void_mask,
                void_voxel_size=config.void_voxel_size,
                pinning_radius=config.pinning_radius,
            )
            write_json(stage3_dir / "network_metrics.json", metrics_report)
            (stage3_dir / "network_metrics_report.md").write_text(
                format_network_metrics_markdown(metrics_report), encoding="utf-8"
            )
            if config.export_formats:
                exp_paths = export_network(
                    net,
                    stage3_dir / "exports_3d",
                    formats=config.export_formats,
                    lattice=(config.lattice or "BCC").upper(),
                    lattice_constant=config.lattice_constant,
                )
                exported_files = {k: str(v) for k, v in exp_paths.items()}

        _check_cancel(token)

        # Stage 4: Offline HTML report & finalized manifest
        _emit(
            progress,
            0.90,
            "Stage 4/4: Generating standalone offline workflow.html report",
        )
        report_path = _build_offline_html_report(
            run_dir,
            manifest,
            raw_session,
            session_path.parent,
            int_result.graph,
            int_result.geometry,
            support_by_edge,
            lovo_report,
            metrics_report,
            feedback_diag,
            damping_audit,
        )
        manifest["exported_files"] = exported_files
        manifest["metrics_summary"] = (
            metrics_report.get("summary") if metrics_report else None
        )
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["elapsed_seconds"] = round(perf_counter() - t_start, 3)
        write_json(run_dir / "workflow_run.json", manifest)

        _emit(progress, 1.0, f"Reconstruction complete ({len(support_by_edge)} curves)")
        return GeneralWorkflowRun(run_dir, manifest, report_path)
    finally:
        if config.workers is not None:
            if prev_workers is None:
                os.environ.pop(WORKERS_ENV, None)
            else:
                os.environ[WORKERS_ENV] = prev_workers


def load_general_workflow(directory: str | Path) -> GeneralWorkflowRun:
    """Load a finished ``stem3d-general-workflow-run-v1`` output directory."""
    run_dir = Path(directory).resolve()
    manifest = json.loads((run_dir / "workflow_run.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != GENERAL_WORKFLOW_SCHEMA:
        raise ValueError(
            f"Expected schema {GENERAL_WORKFLOW_SCHEMA!r}, got {manifest.get('schema')!r}"
        )
    report = run_dir / "workflow.html"
    return GeneralWorkflowRun(run_dir, manifest, report if report.is_file() else None)


def load_any_workflow(directory: str | Path) -> Any:
    """Load either a registered Mo workflow or a general N-view workflow run."""
    run_dir = Path(directory).resolve()
    manifest_path = run_dir / "workflow_run.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"workflow_run.json not found in {run_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = manifest.get("schema")
    if schema == GENERAL_WORKFLOW_SCHEMA:
        return load_general_workflow(run_dir)
    if schema == "mo-full-workflow-run-v1":
        from stem3d.app.mo_workflow import load_mo_workflow

        return load_mo_workflow(run_dir)
    raise ValueError(f"Unrecognized workflow schema: {schema!r}")


__all__ = [
    "GENERAL_WORKFLOW_SCHEMA",
    "GeneralWorkflowConfig",
    "GeneralWorkflowRun",
    "load_any_workflow",
    "load_general_workflow",
    "run_general_workflow",
]
