"""Headless tests for the SNT-style interactive seed editor model and PyVista 3-D renderer."""

from __future__ import annotations

import json

import numpy as np
import pytest

from stem3d.app.seed_editor import SeedDraftSession, compute_auto_roi
from stem3d.app.viewer_3d import build_pyvista_tube_meshes, render_network_3d_screenshot
from stem3d.cli import main as cli_main
from stem3d.io.export_3d import ReconstructedCurve3D, ReconstructedNetwork3D
from stem3d.io.image_route_session import _seed_mapping
from stem3d.io.session import load_graph_session
from stem3d.resources import DEMO_IMAGES, DEMO_SESSION


def test_seed_draft_session_round_trip_valid_v2(tmp_path):
    draft = SeedDraftSession.from_stack(
        DEMO_IMAGES, fallback_tilts=[-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0]
    )
    assert len(draft.views) == 8
    assert draft.reference_view_id == 3  # 0 deg view

    # Author an open curve on view 3 and copy to view 4
    draft.add_open_waypoint("C01", 3, (220.0, 320.0))
    draft.add_open_waypoint("C01", 3, (300.0, 380.0))
    draft.copy_seed_to_view("C01", 3, 4, shift_xy=(1.5, -0.5))

    # Author a closed dislocation loop on views 3 and 4
    draft.set_closed_seed("C02", 3, (350.0, 420.0), rx=30.0, ry=25.0)
    draft.copy_seed_to_view("C02", 3, 4)

    # Live preview works with both isotropic and orientation-lifted routing
    pts_iso = draft.preview_route("C01", 3, method="isotropic")
    pts_ori = draft.preview_route("C01", 3, method="orientation_lifted")
    pts_loop = draft.preview_route("C02", 3)
    assert pts_iso is not None and len(pts_iso) >= 10
    assert pts_ori is not None and len(pts_ori) >= 10
    assert pts_loop is not None and len(pts_loop) >= 20

    # Save and verify strict compatibility with stem3d's version-2 loader & seed mapper
    out_path = draft.save_session(tmp_path / "authored.session.json")
    loaded = load_graph_session(str(out_path))
    seeds, spec = _seed_mapping(loaded["raw"], loaded["graph_spec"])
    assert set(seeds) == {"C01", "C02"}
    assert set(seeds["C01"]) == {3, 4}
    assert spec["image_evidence_config"]["route_method"] == "orientation_lifted"


def test_seed_draft_loads_bundled_mo_session():
    draft = SeedDraftSession.from_session_file(DEMO_SESSION)
    assert len(draft.views) == 8
    assert len(draft.edges) == 7
    assert "C01" in draft.edges and "C06" in draft.edges
    roi = compute_auto_roi(
        np.array([[10.0, 20.0], [50.0, 80.0]]), (100, 100), pad_px=15
    )
    assert roi == [0, 5, 66, 96]


def test_pyvista_tube_meshes_and_headless_3d_screenshot(tmp_path):
    pytest.importorskip("pyvista")
    t = np.linspace(0.0, 2.0 * np.pi, 65)[:-1]
    loop = np.column_stack([20.0 * np.cos(t), 20.0 * np.sin(t), 4.0 * np.sin(2.0 * t)])
    open_c = np.column_stack(
        [np.linspace(-25, 25, 40), np.linspace(-10, 15, 40), np.linspace(-5, 12, 40)]
    )
    mask = np.ones(40, dtype=bool)
    mask[30:] = False
    net = ReconstructedNetwork3D(
        curves=(
            ReconstructedCurve3D(
                "C01", open_c, mask, periodic=False, overall_status="PARTIAL"
            ),
            ReconstructedCurve3D(
                "C02",
                loop,
                np.ones(len(loop), bool),
                periodic=True,
                overall_status="PASS",
            ),
        ),
        units="px",
    )
    # Pure VTK tube geometry verification (works cleanly without OpenGL/WindowServer)
    meshes = build_pyvista_tube_meshes(net, show_unresolved=True)
    resolved_meshes = [m for m in meshes if m["resolved"]]
    unresolved_meshes = [m for m in meshes if not m["resolved"]]
    assert len(resolved_meshes) == 2
    assert len(unresolved_meshes) == 1
    for rec in resolved_meshes:
        assert rec["mesh"].n_points > 100
        assert "curvature" in rec["mesh"].point_data
        assert "abs_torsion" in rec["mesh"].point_data

    # Offscreen headless PNG rendering
    png = render_network_3d_screenshot(
        net, tmp_path / "view3d.png", backend="matplotlib", color_by="curvature"
    )
    assert png.is_file() and png.stat().st_size > 2000

    # Also test CLI view3d --screenshot --backend matplotlib
    session = {
        "version": 2,
        "schema": "fixed-topology-continuous-curve-graph",
        "reference_view_id": 0,
        "views": [
            {"id": 0, "tilt_deg": 0.0, "phi_deg": 0.0, "img": "a.tif"},
            {"id": 1, "tilt_deg": 8.0, "phi_deg": 0.0, "img": "b.tif"},
        ],
        "nodes": [
            {"node_id": "N0", "kind": "free_endpoint", "observations": {}},
            {"node_id": "N1", "kind": "free_endpoint", "observations": {}},
        ],
        "edges": [
            {
                "edge_id": "E1",
                "start_node_id": "N0",
                "end_node_id": "N1",
                "periodic": False,
                "n_control_points": 6,
                "observations": {},
            }
        ],
        "result": {
            "geometry_status": "ok",
            "edge_control_points": {
                "E1": [[float(i * 10), float(i * 3), float(i * 2)] for i in range(6)]
            },
        },
    }
    sess_path = tmp_path / "solved.json"
    sess_path.write_text(json.dumps(session), encoding="utf-8")
    cli_png = tmp_path / "cli_view3d.png"
    rc = cli_main(
        [
            "view3d",
            str(sess_path),
            "--color-by",
            "edge_id",
            "--backend",
            "matplotlib",
            "--screenshot",
            str(cli_png),
        ]
    )
    assert rc == 0 and cli_png.is_file() and cli_png.stat().st_size > 2000
