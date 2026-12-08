"""Tests for v1.2.0 Phase B physics & algorithm upgrades:
1. Dual-axis (alpha/beta) & SO(3) orthographic geometry + missing-wedge compression
2. Multi-beam diffraction image auto-registration & crossing-masked g·b=0 SNR scoring
3. Generalized Leave-One-View-Out (LOVO) topology hypothesis discrimination
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.distance import cdist

from stem3d.app.burgers_dialog import BurgersWorkbenchModel
from stem3d.cli import main as cli_main
from stem3d.core.curves.continuous_curve_graph import (
    EdgeObservation,
    EdgeSpec,
    GraphSpec,
    GraphViewSpec,
    NodeSpec,
    evaluate_edge,
    make_dual_axis_rotation_matrix,
    project_points,
)
from stem3d.core.curves.image_route_integration import (
    RouteIntegrationConfig,
    fit_components,
)
from stem3d.core.curves.multibeam_visibility import (
    register_diffraction_image,
    run_multibeam_auto_burgers,
)
from stem3d.core.geometry import (
    dual_axis_rotation,
    project_ortho,
    project_ortho_dual_axis,
    tilt_rotation,
    triangulate_multiview_dual_axis,
)
from stem3d.io.export_3d import ReconstructedCurve3D, ReconstructedNetwork3D
from stem3d.io.session import load_graph_session, save_graph_session
from stem3d.workflows.topology_lovo import (
    compare_junction_vs_independent_lovo,
    split_junction_hypothesis,
)


def test_dual_axis_alpha_beta_and_so3_reduces_missing_wedge_error(
    tmp_path: Path,
) -> None:
    # 1. Exact reduction to single-axis when beta_deg == 0
    assert np.allclose(
        dual_axis_rotation(15.0, 0.0, 12.0),
        tilt_rotation(15.0, 12.0),
        atol=1e-6,
    )
    pts_test = np.array([[10.0, -5.0, 12.0], [-4.0, 8.0, -9.0]])
    assert np.allclose(
        project_ortho_dual_axis(pts_test, 15.0, 0.0, 12.0),
        project_ortho(pts_test, 15.0, 12.0),
        atol=1e-5,
    )

    # Improper reflection matrix must be rejected by GraphViewSpec
    with pytest.raises(ValueError, match="proper orthogonal"):
        GraphViewSpec(
            view_id=0, tilt_deg=0.0, rotation_matrix=np.diag([1.0, 1.0, -1.0])
        )

    # Positional 5-arg constructor (used by quantitative_validation.apply_calibration_draw)
    v_pos = GraphViewSpec(
        0, 8.0, 1.5, np.eye(2, dtype=np.float64), np.array([2.0, -1.0])
    )
    assert v_pos.affine.shape == (2, 2) and np.allclose(v_pos.offset, [2.0, -1.0])
    assert v_pos.beta_deg == 0.0 and v_pos.rotation_matrix is None

    # 2. Multi-view dual-axis triangulation recovers 3-D point cleanly
    rots = [
        dual_axis_rotation(0.0, 0.0),
        dual_axis_rotation(20.0, 0.0),
        dual_axis_rotation(0.0, 20.0),
        dual_axis_rotation(-18.0, 16.0),
    ]
    p_true = np.array([14.5, -9.2, 18.7])
    obs = [
        (i, float((R @ p_true)[0]), float((R @ p_true)[1])) for i, R in enumerate(rots)
    ]
    p_rec, cond = triangulate_multiview_dual_axis(obs, rots, ref_idx=0)
    assert p_rec is not None and np.allclose(p_rec, p_true, atol=1e-5)
    assert cond < 6.0

    # 3. Full curve-graph solver on dual-axis views + v2 JSON round-trip
    s = np.linspace(0.0, 1.0, 50)
    # Dislocation lying mostly along X (parallel to primary phi=0 tilt axis) with Z arch!
    gt_3d = np.column_stack(
        [
            40.0 + 90.0 * s,
            80.0 + 6.0 * np.sin(np.pi * s),
            18.0 * np.sin(np.pi * s),
        ]
    )
    single_angles = [(-18.0, 0.0), (-9.0, 0.0), (0.0, 0.0), (9.0, 0.0), (18.0, 0.0)]
    dual_angles = [(0.0, 0.0), (-18.0, 0.0), (18.0, 0.0), (0.0, -18.0), (0.0, 18.0)]

    def _build_graph(angle_pairs: list[tuple[float, float]]) -> GraphSpec:
        views = {
            i: GraphViewSpec(view_id=i, tilt_deg=a, beta_deg=b, phi_deg=0.0)
            for i, (a, b) in enumerate(angle_pairs)
        }
        ref_id = next(
            i for i, (a, b) in enumerate(angle_pairs) if a == 0.0 and b == 0.0
        )
        ref_v = views[ref_id]
        edge_obs = {}
        start_obs = {}
        end_obs = {}
        for i, v in views.items():
            proj = project_points(gt_3d, v, ref_v.tilt_deg, reference_view=ref_v)
            edge_obs[i] = EdgeObservation(polyline=proj, sigma_px=1.0)
            start_obs[i] = proj[0]
            end_obs[i] = proj[-1]
        return GraphSpec(
            views=views,
            nodes={
                "ns": NodeSpec("ns", "free_endpoint", observations=start_obs),
                "ne": NodeSpec("ne", "free_endpoint", observations=end_obs),
            },
            edges=[
                EdgeSpec(
                    edge_id="D_parallel",
                    start_node_id="ns",
                    end_node_id="ne",
                    observations=edge_obs,
                    periodic=False,
                    n_control_points=7,
                )
            ],
            reference_view_id=ref_id,
        )

    g_single = _build_graph(single_angles)
    g_dual = _build_graph(dual_angles)

    # Save & reload dual-axis session v2 JSON verifying beta_deg round-trip
    sess_file = tmp_path / "dual_axis.session.json"
    save_graph_session(str(sess_file), g_dual)
    reloaded = load_graph_session(str(sess_file))["graph_spec"]
    assert reloaded.views[3].beta_deg == pytest.approx(-18.0)
    assert reloaded.views[4].beta_deg == pytest.approx(18.0)
    assert np.allclose(
        make_dual_axis_rotation_matrix(0.0, 18.0, 0.0),
        dual_axis_rotation(0.0, 18.0, 0.0),
    )

    _, geom_single, _ = fit_components(g_single, RouteIntegrationConfig())
    _, geom_dual, _ = fit_components(reloaded, RouteIntegrationConfig())
    assert geom_single is not None and geom_dual is not None

    # Dual-axis beta views strictly tighten 3-D covariance (missing-wedge compression!)
    cov_trace_single = float(np.trace(geom_single.covariance))
    cov_trace_dual = float(np.trace(geom_dual.covariance))
    assert cov_trace_dual < cov_trace_single

    rec_dual = evaluate_edge(
        geom_dual.edge_control_points["D_parallel"], s, periodic=False
    )
    geom_err_3d = float(np.mean(cdist(rec_dual, gt_3d).min(axis=1)))
    assert geom_err_3d < 0.75


def test_multibeam_auto_registration_snr_scoring_and_cli_burgers_auto(
    tmp_path: Path,
) -> None:
    h, w = 220, 220
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(11)

    # Two crossing dislocations in 3-D:
    # D_screw: b = 1/2[1 1 1], along (30, 110) -> (190, 110) (horizontal in image)
    # D_cross: b = 1/2[-1 1 1], along (110, 30) -> (110, 190) (vertical, crossing D_screw!)
    t = np.linspace(0.0, 1.0, 65)
    pts_screw = np.column_stack([30.0 + 160.0 * t, np.full_like(t, 110.0), 10.0 * t])
    pts_cross = np.column_stack([np.full_like(t, 110.0), 30.0 + 160.0 * t, -8.0 * t])

    def _draw_micrograph(
        show_screw: bool,
        show_cross: bool,
        shift_xy: tuple[float, float] = (0.0, 0.0),
        bend_amp: float = 0.0,
    ) -> np.ndarray:
        dx, dy = shift_xy
        img = np.full((h, w), 190.0, dtype=np.float64)
        if bend_amp > 0.0:
            img += bend_amp * np.sin(2.0 * np.pi * (xx + 0.5 * yy) / 180.0)
        if show_screw:
            img -= (
                70.0
                * np.exp(-0.5 * ((yy - (110.0 + dy)) / 1.5) ** 2)
                * ((xx >= 28.0 + dx) & (xx <= 192.0 + dx))
            )
        if show_cross:
            img -= (
                70.0
                * np.exp(-0.5 * ((xx - (110.0 + dx)) / 1.5) ** 2)
                * ((yy >= 28.0 + dy) & (yy <= 192.0 + dy))
            )
        # Also draw a static fiducial frame mark in the corners visible across all g
        for fx, fy in ((45.0, 45.0), (175.0, 175.0), (175.0, 45.0), (45.0, 175.0)):
            img -= 55.0 * np.exp(
                -0.5 * (((xx - (fx + dx)) ** 2 + (yy - (fy + dy)) ** 2) / 3.0**2)
            )
        img += rng.normal(0.0, 3.0, size=(h, w))
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    ref_img = _draw_micrograph(True, True, (0.0, 0.0), bend_amp=10.0)
    # g1=(1,-1,0): g·[111]=0 (D_screw INVISIBLE), g·[-111]=-2 (D_cross VISIBLE)
    g1_img = _draw_micrograph(False, True, (6.0, -3.5), bend_amp=30.0)
    # g2=(1,0,-1): g·[111]=0 (D_screw INVISIBLE), g·[-111]=-2 (D_cross VISIBLE)
    g2_img = _draw_micrograph(False, True, (-4.0, 5.0), bend_amp=25.0)
    # g3=(1,1,0): g·[111]=2 (D_screw VISIBLE), g·[-111]=0 (D_cross INVISIBLE)
    g3_img = _draw_micrograph(True, False, (2.5, 2.0), bend_amp=20.0)

    # 1. Verify bend-contour-resistant registration accuracy (even with 50% dislocations vanished)
    reg1 = register_diffraction_image(ref_img, g1_img)
    assert reg1["status"] == "REGISTERED"
    assert abs(reg1["shift_xy"][0] - 6.0) < 0.8
    assert abs(reg1["shift_xy"][1] - (-3.5)) < 1.2

    net = ReconstructedNetwork3D(
        curves=(
            ReconstructedCurve3D("D_screw", pts_screw, np.ones(len(t), bool)),
            ReconstructedCurve3D("D_cross", pts_cross, np.ones(len(t), bool)),
        ),
        units="px",
    )
    g_imgs = [((1, -1, 0), g1_img), ((1, 0, -1), g2_img), ((1, 1, 0), g3_img)]

    # 2. End-to-end auto-registration -> crossing-masked SNR -> unique BCC Burgers certification
    certified_net, report, vis_table, md = run_multibeam_auto_burgers(
        net, g_imgs, "bcc", ref_image=ref_img, polarity="dark", register=True
    )
    assert report["auto_scoring"]["guardrail"] == "AUTO_SCORED_REVIEW_RECOMMENDED"
    screw_vis = {tuple(r["g"]): r["visibility"] for r in vis_table["D_screw"]}
    cross_vis = {tuple(r["g"]): r["visibility"] for r in vis_table["D_cross"]}
    assert screw_vis[(1, -1, 0)] == "invisible"
    assert screw_vis[(1, 0, -1)] == "invisible"
    assert screw_vis[(1, 1, 0)] == "visible"
    assert cross_vis[(1, 1, 0)] == "invisible"
    assert cross_vis[(1, -1, 0)] == "visible"

    # Both crossing dislocations are uniquely certified from the 3 raw shifted g-images!
    assert report["n_certified_unique"] == 2
    assert certified_net.curves[0].burgers_certified is True
    assert np.allclose(certified_net.curves[0].burgers_vector, [0.5, 0.5, 0.5])
    assert certified_net.curves[1].burgers_certified is True
    assert np.allclose(np.abs(certified_net.curves[1].burgers_vector), [0.5, 0.5, 0.5])
    assert "AUTO_SCORED_REVIEW_RECOMMENDED" in md

    # 3. BurgersWorkbenchModel.auto_score_from_images populates GUI matrix cleanly
    wb = BurgersWorkbenchModel(net, lattice="bcc")
    wb.auto_score_from_images(g_imgs, ref_image=ref_img, polarity="dark")
    _, wb_rep, _ = wb.solve()
    assert wb_rep["n_certified_unique"] == 2

    # 4. CLI `stem3d burgers-auto` end-to-end smoke check
    ref_p = tmp_path / "ref.tif"
    g1_p = tmp_path / "g1.tif"
    g2_p = tmp_path / "g2.tif"
    g3_p = tmp_path / "g3.tif"
    for p, im in ((ref_p, ref_img), (g1_p, g1_img), (g2_p, g2_img), (g3_p, g3_img)):
        cv2.imwrite(str(p), im)
    sess_p = tmp_path / "solved.json"
    sess_p.write_text(
        json.dumps(
            {
                "version": 2,
                "edges": [
                    {
                        "edge_id": "D_screw",
                        "periodic": False,
                        "start_node_id": "a",
                        "end_node_id": "b",
                    },
                    {
                        "edge_id": "D_cross",
                        "periodic": False,
                        "start_node_id": "c",
                        "end_node_id": "d",
                    },
                ],
                "result": {
                    "geometry_status": "ok",
                    "edge_control_points": {
                        "D_screw": pts_screw[::10].tolist(),
                        "D_cross": pts_cross[::10].tolist(),
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    out_cli = tmp_path / "cli_auto"
    rc = cli_main(
        [
            "burgers-auto",
            str(sess_p),
            "--ref-image",
            str(ref_p),
            "--g-images",
            f"1,-1,0={g1_p};1,0,-1={g2_p};1,1,0={g3_p}",
            "--lattice",
            "bcc",
            "--output-dir",
            str(out_cli),
        ]
    )
    assert rc == 0
    assert (out_cli / "auto_visibility_table.json").is_file()
    assert (out_cli / "burgers_auto_report.md").is_file()
    assert (out_cli / "exports_certified" / "dislocations.ca").is_file()


def test_generalized_topology_lovo_discriminates_false_junction_vs_true_junction(
    tmp_path: Path,
) -> None:
    # 5 views spanning [-24, +24] deg (dual-axis included for strong Z leverage)
    view_angles = [
        (-24.0, 0.0),
        (-12.0, 0.0),
        (0.0, 0.0),
        (12.0, 0.0),
        (24.0, 0.0),
    ]
    views = {
        i: GraphViewSpec(view_id=i, tilt_deg=a, beta_deg=b, phi_deg=0.0)
        for i, (a, b) in enumerate(view_angles)
    }
    ref_v = views[2]
    s = np.linspace(0.0, 1.0, 45)

    def _make_junction_graph(z_offset_branch2: float) -> GraphSpec:
        # Branch 1 ends at (100, 100, 0); Branch 2 starts at (100, 100, z_offset_branch2).
        # At view 2 (0 deg) they overlap at (100, 100), so a naive user might connect J01!
        b1_3d = np.column_stack([40.0 + 60.0 * s, 60.0 + 40.0 * s, -8.0 * (1.0 - s)])
        b2_3d = np.column_stack(
            [
                100.0 + 60.0 * s,
                100.0 + 45.0 * s,
                z_offset_branch2 + 6.0 * s,
            ]
        )
        b1_obs = {}
        b2_obs = {}
        j_obs = {}
        n1_obs = {}
        n2_obs = {}
        for i, v in views.items():
            p1 = project_points(b1_3d, v, ref_v.tilt_deg, reference_view=ref_v)
            p2 = project_points(b2_3d, v, ref_v.tilt_deg, reference_view=ref_v)
            b1_obs[i] = EdgeObservation(polyline=p1, sigma_px=1.0)
            b2_obs[i] = EdgeObservation(polyline=p2, sigma_px=1.0)
            n1_obs[i] = p1[0]
            n2_obs[i] = p2[-1]
            j_obs[i] = 0.5 * (p1[-1] + p2[0])
        return GraphSpec(
            views=views,
            nodes={
                "n1": NodeSpec("n1", "free_endpoint", observations=n1_obs),
                "n2": NodeSpec("n2", "free_endpoint", observations=n2_obs),
                "J01": NodeSpec("J01", "junction", observations=j_obs),
            },
            edges=[
                EdgeSpec("B1", "n1", "J01", b1_obs, periodic=False, n_control_points=6),
                EdgeSpec("B2", "J01", "n2", b2_obs, periodic=False, n_control_points=6),
            ],
            reference_view_id=2,
        )

    # Case 1: Physically separated by dZ = 32 px -> false J01 must be rejected!
    g_false_j = _make_junction_graph(z_offset_branch2=32.0)
    split_g, inc = split_junction_hypothesis(g_false_j, "J01")
    assert set(inc) == {"B1", "B2"}
    assert "J01" not in split_g.nodes

    res_false = compare_junction_vs_independent_lovo(
        g_false_j, junction_id="J01", margin_px=0.5
    )
    pw_false = res_false["results"]["J01"]["pairwise_comparisons"][0]
    assert pw_false["verdict"] == "FAVORS_INDEPENDENT"
    assert pw_false["mean_delta_px"] < -0.5

    # Case 2: Genuine 3-D junction (dZ = 0) -> connected RMSE near zero & NOT rejected
    g_true_j = _make_junction_graph(z_offset_branch2=0.0)
    res_true = compare_junction_vs_independent_lovo(
        g_true_j, junction_id="J01", margin_px=0.5
    )
    h_conn = res_true["results"]["J01"]["hypotheses"]["connected"]
    pw_true = res_true["results"]["J01"]["pairwise_comparisons"][0]
    assert h_conn["mean_heldout_rmse_px"] < 0.5
    assert pw_true["verdict"] != "FAVORS_INDEPENDENT"

    # Case 3: CLI `stem3d topology-lovo` writes JSON + Markdown reports
    sess_path = tmp_path / "false_j.session.json"
    save_graph_session(str(sess_path), g_false_j)
    out_dir = tmp_path / "lovo_cli"
    rc = cli_main(["topology-lovo", str(sess_path), "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "topology_lovo_report.json").is_file()
    assert "FAVORS_INDEPENDENT" in (out_dir / "topology_lovo_report.md").read_text(
        encoding="utf-8"
    )
