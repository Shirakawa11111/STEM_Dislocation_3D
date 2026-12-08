"""Headless tests for v1.1.0 Zero-CLI Workstation features:
- Persistent workspace config, recent history, and material presets
- Multi-beam g·b = 0 BurgersWorkbenchModel & certified OVITO/ParaView export
- SeedDraftSession semi-automatic curve suggestion & shared Y-junction authoring
- 3-D viewer screw/edge character coloring, vector SVG, and 360° turntable GIF
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from stem3d.app.burgers_dialog import (
    BurgersWorkbenchModel,
    format_g_label,
    parse_g_vector_text,
)
from stem3d.app.project_dialogs import WorkflowSettings
from stem3d.app.seed_editor import SeedDraftSession
from stem3d.app.viewer_3d import (
    VALID_COLOR_BY,
    build_pyvista_tube_meshes,
    export_turntable_gif,
    render_network_3d_screenshot,
)
from stem3d.app.workspace_config import (
    MATERIAL_PRESETS,
    WorkspaceConfig,
    load_workspace_config,
    save_workspace_config,
    settings_from_dict,
    settings_to_dict,
)
from stem3d.cli import main as cli_main
from stem3d.io.export_3d import ReconstructedCurve3D, ReconstructedNetwork3D
from stem3d.io.session import load_graph_session


def test_workspace_config_persistence_recent_history_and_material_presets(
    tmp_path: Path,
) -> None:
    cfg_file = tmp_path / ".stem3d" / "config.json"
    assert load_workspace_config(cfg_file).recent_sessions == []

    # Create real and stale paths
    sess_a = tmp_path / "a.session.json"
    sess_b = tmp_path / "b.session.json"
    sess_a.write_text("{}", encoding="utf-8")
    sess_b.write_text("{}", encoding="utf-8")
    run_a = tmp_path / "run_01"
    run_a.mkdir()

    # Apply every curated material preset
    for pid in ("bcc_mo", "fcc_ni_al", "hcp_mg_ti", "irradiated_voids"):
        assert pid in MATERIAL_PRESETS
        ws = WorkflowSettings.from_material_preset(pid)
        assert ws.lattice == MATERIAL_PRESETS[pid].lattice
        assert ws.lattice_constant == pytest.approx(
            MATERIAL_PRESETS[pid].lattice_constant_nm
        )

    hcp_settings = WorkflowSettings.from_material_preset("hcp_mg_ti")
    hcp_settings.pixel_size_nm = 0.42

    cfg = WorkspaceConfig(
        last_preset="hcp_mg_ti",
        last_color_by="character",
        last_settings=settings_to_dict(hcp_settings),
    )
    cfg.record_session(sess_a)
    cfg.record_session(sess_b)
    cfg.record_session(sess_a)  # deduplicated & moved to front
    cfg.record_run(run_a)
    cfg.recent_sessions.append(str(tmp_path / "deleted.session.json"))

    saved = save_workspace_config(cfg, cfg_file)
    assert saved.is_file()

    reloaded = load_workspace_config(cfg_file)
    assert reloaded.last_color_by == "character"
    assert [p.name for p in reloaded.existing_recent_sessions()] == [
        "a.session.json",
        "b.session.json",
    ]
    assert [p.name for p in reloaded.existing_recent_runs()] == ["run_01"]

    restored_settings = settings_from_dict(reloaded.last_settings, WorkflowSettings)
    assert restored_settings.lattice == "hcp"
    assert restored_settings.pixel_size_nm == pytest.approx(0.42)
    assert restored_settings.lattice_constant == pytest.approx(0.2950)


def test_burgers_workbench_model_bcc_hcp_cycle_and_certified_export(
    tmp_path: Path,
) -> None:
    assert parse_g_vector_text("1, -1, 0", "bcc") == (1, -1, 0)
    assert parse_g_vector_text("(1 0 -1 0)", "hcp") == (1, 0, -1, 0)
    assert format_g_label((1, -1, 0)) == "(1 -1 0)"
    with pytest.raises(ValueError, match="h \\+ k \\+ i = 0"):
        parse_g_vector_text("1, 1, 0, 0", "hcp")

    t = np.linspace(0.0, 40.0, 41)
    u_screw = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    u_edge = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    net = ReconstructedNetwork3D(
        curves=(
            ReconstructedCurve3D(
                "D_screw", t[:, None] * u_screw[None, :], np.ones(len(t), bool)
            ),
            ReconstructedCurve3D(
                "D_edge",
                np.array([20.0, 0.0, 0.0]) + t[:, None] * u_edge[None, :],
                np.ones(len(t), bool),
            ),
        ),
        units="nm",
        pixel_size_nm=0.5,
    )

    wb = BurgersWorkbenchModel(net, lattice="bcc", lattice_constant=0.3147)
    assert wb.cycle_visibility("D_screw", (1, -1, 0)) == "invisible"
    wb.set_visibility("D_screw", (1, 0, -1), "invisible")
    wb.set_visibility("D_screw", (1, 1, 0), "visible")
    wb.set_visibility("D_edge", (1, -1, 0), "invisible")  # ambiguous (single g)

    updated, report, md = wb.solve()
    assert report["n_certified_unique"] == 1
    assert report["n_ambiguous"] == 1
    assert updated.curves[0].burgers_certified is True
    assert updated.curves[1].burgers_certified is False
    assert "CERTIFIED_UNIQUE" in md and "AMBIGUOUS_MULTIPLE_CANDIDATES" in md

    # Export and verify visibility table JSON round-trip + certified files
    res = wb.export_certified(tmp_path / "burgers_out", formats=("vtp", "ca"))
    assert res["visibility_table_path"].is_file()
    assert res["report_md_path"].is_file()
    vtp_txt = res["exported_files"]["vtp"].read_text(encoding="utf-8")
    ca_txt = res["exported_files"]["ca"].read_text(encoding="utf-8")
    assert 'Name="character_angle_deg"' in vtp_txt
    assert "0.5 0.5 0.5" in ca_txt

    wb2 = BurgersWorkbenchModel(net, lattice="bcc")
    wb2.load_visibility_table(
        json.loads(res["visibility_table_path"].read_text(encoding="utf-8"))
    )
    assert wb2.to_visibility_table() == wb.to_visibility_table()

    # Switching lattice to HCP swaps presets to 4-index vectors
    wb2.set_lattice("hcp")
    assert all(len(g) == 4 for g in wb2.g_vectors)


def test_seed_editor_auto_suggest_curves_and_junction_authoring_roundtrip(
    tmp_path: Path,
) -> None:
    # Draw synthetic dark-line STEM frame with 2 crisp open curves and 1 closed loop
    h, w = 220, 220
    img = np.full((h, w), 220, dtype=np.uint8)
    cv2.line(img, (20, 45), (195, 45), 35, thickness=3, lineType=cv2.LINE_AA)
    cv2.line(img, (25, 110), (190, 110), 35, thickness=3, lineType=cv2.LINE_AA)
    cv2.ellipse(
        img, (110, 175), (36, 22), 0, 0, 360, 35, thickness=3, lineType=cv2.LINE_AA
    )
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    p0 = tmp_path / "v0.tif"
    p1 = tmp_path / "v1.tif"
    cv2.imwrite(str(p0), img)
    cv2.imwrite(str(p1), img)

    views = [
        {
            "id": 0,
            "tilt_deg": 0.0,
            "phi_deg": 0.0,
            "affine_2x2": [[1.0, 0.0], [0.0, 1.0]],
            "offset_xy": [0.0, 0.0],
            "img": str(p0),
        },
        {
            "id": 1,
            "tilt_deg": 10.0,
            "phi_deg": 0.0,
            "affine_2x2": [[1.0, 0.0], [0.0, 1.0]],
            "offset_xy": [0.0, 0.0],
            "img": str(p1),
        },
    ]
    draft = SeedDraftSession(views, {0: img, 1: img}, base_dir=tmp_path)

    # 1. Semi-automatic curve suggestion detects multiple dislocation candidates
    created = draft.auto_suggest_curves(0, max_curves=6, min_length_px=25.0)
    assert len(created) >= 2
    assert all(eid in draft.edges for eid in created)

    # Single Undo reverses the entire auto-suggest batch cleanly; Redo restores it
    assert draft.undo() is True
    assert draft.edges == {}
    assert draft.redo() is True
    assert len(draft.edges) == len(created)

    # 2. Y-junction authoring: 3 open branches converging near (100, 100)
    j_draft = SeedDraftSession(views, {0: img, 1: img}, base_dir=tmp_path)
    j_draft.add_open_waypoint("B1", 0, (40.0, 45.0))
    j_draft.add_open_waypoint("B1", 0, (98.0, 102.0))
    j_draft.add_open_waypoint("B2", 0, (103.0, 99.0))
    j_draft.add_open_waypoint("B2", 0, (170.0, 45.0))
    j_draft.add_open_waypoint("B3", 0, (100.0, 105.0))
    j_draft.add_open_waypoint("B3", 0, (100.0, 180.0))
    for b in ("B1", "B2", "B3"):
        j_draft.propagate_seed_all_views(b, 0)

    jids = j_draft.auto_snap_junctions(0, snap_radius_px=12.0)
    assert jids == ["J01"]
    assert len(j_draft.junctions["J01"]) == 3
    pos = j_draft.junction_positions_in_view(0)
    assert "J01" in pos
    assert abs(pos["J01"][0] - 100.33) < 2.0

    # Save to version-2 JSON and verify shared NodeSpec(kind="junction") & reload
    sess_file = j_draft.save_session(tmp_path / "y_junction.session.json", atomic=True)
    loaded = load_graph_session(str(sess_file))
    nodes_by_id = {n["node_id"]: n for n in loaded["raw"]["nodes"]}
    assert "J01" in nodes_by_id
    assert nodes_by_id["J01"]["kind"] == "junction"
    assert set(nodes_by_id["J01"]["observations"]) == {"0", "1"}

    edges_by_id = {e["edge_id"]: e for e in loaded["raw"]["edges"]}
    assert edges_by_id["B1"]["end_node_id"] == "J01"
    assert edges_by_id["B2"]["start_node_id"] == "J01"
    assert edges_by_id["B3"]["start_node_id"] == "J01"

    reloaded_draft = SeedDraftSession.from_session_file(sess_file)
    assert "J01" in reloaded_draft.junctions
    assert len(reloaded_draft.junctions["J01"]) == 3


def test_viewer_3d_character_coloring_svg_and_turntable_gif(tmp_path: Path) -> None:
    assert "character" in VALID_COLOR_BY
    t = np.linspace(0.0, 50.0, 51)
    u_screw = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    u_edge = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    net = ReconstructedNetwork3D(
        curves=(
            ReconstructedCurve3D(
                "Screw",
                t[:, None] * u_screw[None, :],
                np.ones(len(t), bool),
                burgers_vector=(0.5, 0.5, 0.5),
                burgers_certified=True,
            ),
            ReconstructedCurve3D(
                "Edge",
                np.array([15.0, 0.0, 0.0]) + t[:, None] * u_edge[None, :],
                np.ones(len(t), bool),
                burgers_vector=(0.5, 0.5, 0.5),
                burgers_certified=True,
            ),
            ReconstructedCurve3D(
                "Uncertified",
                np.array([0.0, 20.0, 0.0]) + t[:, None] * np.array([0.0, 0.0, 1.0]),
                np.ones(len(t), bool),
            ),
        ),
        units="nm",
        pixel_size_nm=0.5,
    )

    # Pure-Python optional PyVista tube character scalar check
    try:
        import pyvista  # noqa: F401

        has_pv = True
    except ImportError:
        has_pv = False
    if has_pv:
        recs = build_pyvista_tube_meshes(net)
        assert any(
            r["has_character"] and "character_angle_deg" in r["mesh"].point_data
            for r in recs
        )

    # PNG + vector SVG publication figures colored by screw/edge character
    png = render_network_3d_screenshot(
        net, tmp_path / "char.png", backend="matplotlib", color_by="character"
    )
    svg = render_network_3d_screenshot(
        net, tmp_path / "char.svg", backend="matplotlib", color_by="character"
    )
    assert png.is_file() and png.stat().st_size > 2000
    assert svg.is_file() and "<svg" in svg.read_text(encoding="utf-8")

    # Multi-frame 360° headless turntable GIF
    gif = export_turntable_gif(
        net, tmp_path / "spin.gif", color_by="character", n_frames=6, fps=10, dpi=80
    )
    assert gif.is_file() and gif.stat().st_size > 5000
    with Image.open(gif) as im:
        assert getattr(im, "n_frames", 1) == 6

    # Also test CLI `stem3d view3d --turntable-gif --color-by character`
    sess_file = tmp_path / "solved.json"
    sess_file.write_text(
        json.dumps(
            {
                "version": 2,
                "edges": [
                    {
                        "edge_id": "E1",
                        "periodic": False,
                        "start_node_id": "a",
                        "end_node_id": "b",
                    }
                ],
                "result": {
                    "geometry_status": "ok",
                    "edge_control_points": {
                        "E1": [
                            [float(i * 10), float(i * 3), float(i * 2)]
                            for i in range(6)
                        ]
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    cli_gif = tmp_path / "cli_spin.gif"
    rc = cli_main(
        [
            "view3d",
            str(sess_file),
            "--color-by",
            "character",
            "--turntable-gif",
            str(cli_gif),
            "--gif-frames",
            "5",
        ]
    )
    assert rc == 0 and cli_gif.is_file()
    with Image.open(cli_gif) as im2:
        assert getattr(im2, "n_frames", 1) == 5
