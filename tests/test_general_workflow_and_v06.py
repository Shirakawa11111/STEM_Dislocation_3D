"""Tests for v0.6 industrial features: general N-view workflow, bend-contour tilt-axis
estimation with confidence guardrails, and SeedDraftSession undo/redo/propagation/autosave.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from stem3d.app.project_dialogs import WorkflowSettings
from stem3d.app.seed_editor import SeedDraftSession
from stem3d.core.geometry import project_ortho
from stem3d.core.tilt_alignment import estimate_tilt_axis
from stem3d.io.export_3d import load_reconstructed_network
from stem3d.workflows.general_workflow import (
    GENERAL_WORKFLOW_SCHEMA,
    GeneralWorkflowConfig,
    load_any_workflow,
    run_general_workflow,
)


def _render_synthetic_4view_session(tmp_path: Path) -> Path:
    """Build a 4-view synthetic dark-line STEM session with 1 open curve + 1 closed loop."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    h, w = 160, 160
    cx, cy = 80.0, 80.0
    tilts = [-18.0, -6.0, 6.0, 18.0]

    # Ground-truth 3-D open curve (D_alpha) and closed loop (Loop_beta)
    s = np.linspace(0.0, 1.0, 120)
    open_3d = np.column_stack(
        [
            -50.0 + 95.0 * s,
            -38.0 + 18.0 * np.sin(np.pi * s),
            12.0 * np.cos(np.pi * s),
        ]
    )
    th = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    loop_3d = np.column_stack(
        [
            10.0 + 22.0 * np.cos(th),
            34.0 + 18.0 * np.sin(th),
            6.0 * np.sin(th),
        ]
    )

    views_json = []
    open_seeds = {}
    loop_seeds = {}
    open_obs = {}
    loop_obs = {}
    for vid, ang in enumerate(tilts):
        canvas = np.full((h, w), 220.0, dtype=np.float32)
        p_open = project_ortho(open_3d, ang, 0.0) + np.array([cx, cy])
        p_loop = project_ortho(loop_3d, ang, 0.0) + np.array([cx, cy])
        cv2.polylines(
            canvas,
            [np.rint(p_open).astype(np.int32)],
            False,
            45.0,
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        cv2.polylines(
            canvas,
            [np.rint(p_loop).astype(np.int32)],
            True,
            45.0,
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        canvas = cv2.GaussianBlur(canvas, (0, 0), 0.8)
        img_name = f"v{vid}.tif"
        cv2.imwrite(
            str(tmp_path / img_name), np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
        )

        views_json.append(
            {
                "id": vid,
                "tilt_deg": ang,
                "phi_deg": 0.0,
                "affine_2x2": [[1.0, 0.0], [0.0, 1.0]],
                "offset_xy": [0.0, 0.0],
                "img": img_name,
            }
        )
        wps = [
            p_open[0].tolist(),
            p_open[len(p_open) // 2].tolist(),
            p_open[-1].tolist(),
        ]
        open_seeds[str(vid)] = {
            "kind": "open",
            "waypoints": wps,
            "roi": [10, 10, 150, 85],
            "dark_weight": 0.7,
            "snap_radius": 4,
        }
        open_obs[str(vid)] = {
            "polyline": np.round(p_open[::2], 3).tolist(),
            "sigma_px": 1.0,
        }
        lc = p_loop.mean(axis=0)
        rx = float(np.ptp(p_loop[:, 0]) * 0.52)
        ry = float(np.ptp(p_loop[:, 1]) * 0.52)
        loop_seeds[str(vid)] = {
            "kind": "closed",
            "center": lc.tolist(),
            "rx": rx,
            "ry": ry,
            "radial_min": 0.45,
            "roi": [
                max(0, int(lc[0] - 1.8 * rx)),
                max(0, int(lc[1] - 1.8 * ry)),
                min(w, int(lc[0] + 1.8 * rx)),
                min(h, int(lc[1] + 1.8 * ry)),
            ],
            "dark_weight": 0.7,
        }
        loop_obs[str(vid)] = {
            "polyline": np.round(p_loop[::2], 3).tolist(),
            "sigma_px": 1.0,
        }

    session = {
        "version": 2,
        "schema": "fixed-topology-continuous-curve-graph",
        "topology_version": "synthetic-4view-test",
        "reference_view_id": 1,
        "views": views_json,
        "nodes": [
            {"node_id": "n_s", "kind": "free_endpoint", "observations": {}},
            {"node_id": "n_e", "kind": "free_endpoint", "observations": {}},
            {"node_id": "n_loop", "kind": "periodic_seam", "observations": {}},
        ],
        "edges": [
            {
                "edge_id": "D_alpha",
                "start_node_id": "n_s",
                "end_node_id": "n_e",
                "periodic": False,
                "n_control_points": 8,
                "observations": open_obs,
            },
            {
                "edge_id": "Loop_beta",
                "start_node_id": "n_loop",
                "end_node_id": "n_loop",
                "periodic": True,
                "n_control_points": 10,
                "observations": loop_obs,
            },
        ],
        "image_routes": {
            "schema": "image-route-seeds-v1",
            "image_evidence_config": {
                "polarity": "dark",
                "route_method": "orientation_lifted",
            },
            "seeds": {
                "D_alpha": open_seeds,
                "Loop_beta": loop_seeds,
            },
        },
    }
    sess_path = tmp_path / "synthetic_4view.session.json"
    sess_path.write_text(json.dumps(session, indent=2), encoding="utf-8")
    return sess_path


def test_general_workflow_arbitrary_4view_end_to_end(tmp_path: Path) -> None:
    sess_path = _render_synthetic_4view_session(tmp_path / "data")
    out_dir = tmp_path / "runs"
    settings = WorkflowSettings(
        route_method="orientation_lifted",
        damped=True,
        max_outer_iterations=6,
        run_lovo=True,
        pixel_size_nm=0.5,
        foil_thickness_nm=100.0,
        thickness_sigma_nm=10.0,
        lattice="hcp",
        export_formats=("vtp", "ca", "graphml"),
    )
    cfg = settings.build_general_config(sess_path, out_dir)
    assert cfg.validate() == ()

    run = run_general_workflow(cfg)
    assert run.engineering_passed is True
    assert run.manifest["schema"] == GENERAL_WORKFLOW_SCHEMA
    assert len(run.available_components) == 2
    assert run.report_path is not None and run.report_path.is_file()
    assert "STEM3D Dislocation 3-D Reconstruction Report" in run.report_path.read_text(
        encoding="utf-8"
    )

    # LOVO cross-validation completed on arbitrary 4-view stack
    lovo = json.loads(
        (run.output_dir / "02_support_and_lovo/lovo_validation.json").read_text(
            encoding="utf-8"
        )
    )
    assert lovo["status"] == "COMPLETED"
    assert lovo["summary"]["mean_heldout_rmse_px"] is not None
    assert lovo["summary"]["mean_heldout_rmse_px"] < 4.0

    # Metrics & exports created and readable
    metrics = json.loads(
        (run.output_dir / "03_metrics_and_exports/network_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    assert metrics["units"] == "nm"
    assert metrics["lattice"] == "hcp"
    assert metrics["density"]["calibration_status"] == "CALIBRATED_ESTIMATE"
    assert (
        run.output_dir / "03_metrics_and_exports/exports_3d/dislocations.vtp"
    ).is_file()
    assert (
        run.output_dir / "03_metrics_and_exports/exports_3d/dislocations.ca"
    ).is_file()

    # Unified loaders work cleanly
    reloaded = load_any_workflow(run.output_dir)
    assert reloaded.engineering_passed is True
    net = load_reconstructed_network(run.output_dir, pixel_size_nm=0.5)
    assert net.n_curves == 2
    assert {c.edge_id for c in net.curves} == {"D_alpha", "Loop_beta"}


def test_general_workflow_validation_rejects_bad_inputs(tmp_path: Path) -> None:
    bad = GeneralWorkflowConfig(tmp_path / "missing.json", tmp_path / "out")
    assert len(bad.validate()) == 1


def test_tilt_axis_estimation_resists_bend_contour_and_flags_narrow_range() -> None:
    h, w = 160, 160
    cx, cy = w / 2.0, h / 2.0
    true_phi = 12.0
    tilts = np.linspace(-28.0, 28.0, 9)

    t = np.linspace(0.0, 1.0, 140)
    pts3d = np.vstack(
        [
            np.column_stack(
                [32 * (t - 0.5), 24 * np.sin(2 * np.pi * t), 16 * np.cos(np.pi * t)]
            ),
            np.column_stack([-22 + 44 * t, -20 + 40 * t, -14 + 28 * t]),
        ]
    )
    yy, xx = np.mgrid[0:h, 0:w]
    # Heavy dynamical bend-contour wedge oriented at -35 deg (orthogonal decoy!)
    rad_decoy = math.radians(-35.0)
    coord_decoy = (xx - cx) * math.cos(rad_decoy) + (yy - cy) * math.sin(rad_decoy)

    frames_bend = []
    for idx, ang in enumerate(tilts):
        mass = np.zeros((h, w), dtype=np.float64)
        proj = project_ortho(pts3d, float(ang), true_phi)
        xs, ys = proj[:, 0] + cx, proj[:, 1] + cy
        for x, y in zip(xs, ys):
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            fx, fy = x - x0, y - y0
            if 1 <= x0 < w - 2 and 1 <= y0 < h - 2:
                mass[y0, x0] += (1.0 - fx) * (1.0 - fy)
                mass[y0, x0 + 1] += fx * (1.0 - fy)
                mass[y0 + 1, x0] += (1.0 - fx) * fy
                mass[y0 + 1, x0 + 1] += fx * fy
        mass = cv2.GaussianBlur(mass, (0, 0), 1.4)
        # Moving smooth bend-contour band dominating raw intensity variance
        bend = 65.0 * np.sin(2.0 * np.pi * (coord_decoy + 4.0 * idx) / 140.0)
        frame = 150.0 + bend - 30.0 * mass
        frames_bend.append(frame)

    res_raw = estimate_tilt_axis(
        frames_bend, tilts, angle_range_deg=(-35.0, 35.0), feature_mode="intensity"
    )
    res_auto = estimate_tilt_axis(
        frames_bend, tilts, angle_range_deg=(-35.0, 35.0), feature_mode="auto"
    )
    assert res_auto["feature_mode_used"] == "highpass"
    assert res_auto["low_freq_background_ratio"] > 0.65
    assert res_auto["confidence_status"] == "HIGH_CONFIDENCE"
    assert abs(res_auto["estimated_tilt_axis_deg"] - true_phi) <= 2.5
    # Verify bend-contour suppression dramatically outperforms raw intensity
    assert (
        abs(res_auto["estimated_tilt_axis_deg"] - true_phi)
        < abs(res_raw["estimated_tilt_axis_deg"] - true_phi) - 10.0
    )

    res_ridge = estimate_tilt_axis(
        frames_bend, tilts, angle_range_deg=(-35.0, 35.0), feature_mode="ridge"
    )
    assert abs(res_ridge["estimated_tilt_axis_deg"] - true_phi) <= 6.0

    # Narrow tilt span (< 20 deg) must emit a LOW_CONFIDENCE guardrail warning
    narrow = estimate_tilt_axis(
        frames_bend[3:6], np.array([-4.0, 0.0, 4.0]), angle_range_deg=(-35.0, 35.0)
    )
    assert narrow["confidence_status"].startswith("LOW_CONFIDENCE")
    assert len(narrow["warnings"]) >= 1


def test_seed_draft_undo_redo_propagate_all_and_autosave(tmp_path: Path) -> None:
    imgs = {}
    views = []
    for vid, ang in enumerate([-20.0, 0.0, 20.0]):
        arr = np.full((120, 120), 200, dtype=np.uint8)
        cv2.line(arr, (20, 60), (100, 60), 40, 2)
        p = tmp_path / f"img_{vid}.png"
        cv2.imwrite(str(p), arr)
        imgs[vid] = arr
        views.append(
            {
                "id": vid,
                "tilt_deg": ang,
                "phi_deg": 0.0,
                "affine_2x2": [[1.0, 0.0], [0.0, 1.0]],
                "offset_xy": [0.0, 0.0],
                "img": str(p),
            }
        )

    draft = SeedDraftSession(views, imgs, base_dir=tmp_path)
    autosave_file = tmp_path / "draft.autosave.json"
    draft.enable_autosave(autosave_file)

    draft.add_edge("D01", kind="open")
    draft.add_open_waypoint("D01", 1, (20.0, 60.0))
    draft.add_open_waypoint("D01", 1, (100.0, 60.0))
    assert autosave_file.is_file()
    assert len(draft.edges["D01"]["seeds"][1]["waypoints"]) == 2

    # Propagate to views 0 and 2
    n_prop = draft.propagate_seed_all_views(
        "D01", 1, overwrite=False, apply_foreshortening=True
    )
    assert n_prop == 2
    assert set(draft.edges["D01"]["seeds"]) == {0, 1, 2}

    # Undo propagation -> back to only view 1
    assert draft.can_undo is True
    assert draft.undo() is True
    assert set(draft.edges["D01"]["seeds"]) == {1}

    # Redo propagation -> views 0, 1, 2 restored
    assert draft.can_redo is True
    assert draft.redo() is True
    assert set(draft.edges["D01"]["seeds"]) == {0, 1, 2}

    # Verify atomic autosave is valid v2 JSON
    saved = json.loads(autosave_file.read_text(encoding="utf-8"))
    assert saved["version"] == 2
    assert set(saved["image_routes"]["seeds"]["D01"]) == {"0", "1", "2"}
