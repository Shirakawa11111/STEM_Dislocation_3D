"""Tests for v0.7: multi-beam g·b=0 Burgers certification & screw/edge character,
orientation-lifted closed-loop routing, LazyTiltStack, and 2K/4K ROI fast previews.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest

from stem3d.app.seed_editor import SeedDraftSession
from stem3d.cli import main as cli_main
from stem3d.core.curves.burgers_analysis import (
    DiffractionObservation,
    apply_burgers_visibility_table,
    compute_dislocation_character,
    format_burgers_report_markdown,
    solve_burgers_invisibility,
)
from stem3d.core.curves.image_routes import closed_image_route, route_responses_roi
from stem3d.core.curves.orientation_routes import orientation_lifted_closed_route
from stem3d.io.export_3d import (
    ReconstructedCurve3D,
    ReconstructedNetwork3D,
    export_network,
)
from stem3d.io.stack_import import open_lazy_tilt_stack


def test_burgers_invisibility_bcc_fcc_hcp_and_ambiguity() -> None:
    # 1. BCC unique 1/2[1 1 1] from two linearly independent invisible g vectors
    bcc_res = solve_burgers_invisibility(
        [
            DiffractionObservation((1, -1, 0), "invisible"),
            DiffractionObservation((1, 0, -1), "invisible"),
            DiffractionObservation((1, 1, 0), "visible"),
        ],
        "bcc",
    )
    assert bcc_res["status"] == "CERTIFIED_UNIQUE"
    assert bcc_res["invisible_g_rank"] == 2
    assert bcc_res["certified_burgers"]["indices"] == [1, 1, 1]
    assert np.allclose(bcc_res["certified_burgers"]["cartesian"], [0.5, 0.5, 0.5])

    # 2. BCC ambiguous from a single g -> recommends distinguishing next g vectors
    bcc_amb = solve_burgers_invisibility(
        [DiffractionObservation((1, -1, 0), "invisible")],
        "bcc",
    )
    assert bcc_amb["status"] == "AMBIGUOUS_MULTIPLE_CANDIDATES"
    assert bcc_amb["n_consistent_candidates"] == 3  # 1/2[111], 1/2[11-1], [001]
    assert len(bcc_amb["recommended_next_g"]) >= 2

    # 3. FCC unique 1/2[1 1 0]
    fcc_res = solve_burgers_invisibility(
        [
            DiffractionObservation((1, -1, 1), "invisible"),
            DiffractionObservation((0, 0, 2), "invisible"),
        ],
        "fcc",
    )
    assert fcc_res["status"] == "CERTIFIED_UNIQUE"
    assert fcc_res["certified_burgers"]["indices"] == [1, 1, 0]

    # 4. HCP <a> dislocation 1/3[1 1 -2 0] via 4-index Miller-Bravais g vectors
    hcp_a = solve_burgers_invisibility(
        [
            DiffractionObservation((0, 0, 0, 2), "invisible"),
            DiffractionObservation((1, -1, 0, 0), "invisible"),
            DiffractionObservation((1, 0, -1, 0), "visible"),
        ],
        "hcp",
        c_over_a=1.587,
    )
    assert hcp_a["status"] == "CERTIFIED_UNIQUE"
    assert "<a>" in hcp_a["certified_burgers"]["family"]
    assert hcp_a["certified_burgers"]["indices"] == [1, 1, -2, 0]

    # 5. HCP <c+a> dislocation 1/3[1 1 -2 3]
    hcp_ca = solve_burgers_invisibility(
        [
            DiffractionObservation((1, -1, 0, 0), "invisible"),
            DiffractionObservation((1, 0, -1, -1), "invisible"),
            DiffractionObservation((0, 0, 0, 2), "visible"),
        ],
        "hcp",
        c_over_a=1.587,
    )
    assert hcp_ca["status"] == "CERTIFIED_UNIQUE"
    assert "<c+a>" in hcp_ca["certified_burgers"]["family"]

    # 6. Contradictory observations -> INCONSISTENT_OBSERVATIONS
    bad = solve_burgers_invisibility(
        [
            DiffractionObservation((1, 0, 0), "invisible"),
            DiffractionObservation((0, 1, 0), "invisible"),
            DiffractionObservation((0, 0, 1), "invisible"),
        ],
        "bcc",
    )
    assert bad["status"] == "INCONSISTENT_OBSERVATIONS"


def test_dislocation_character_screw_edge_and_certified_ovito_vtp_export(
    tmp_path: Path,
) -> None:
    t = np.linspace(0.0, 50.0, 61)
    u_screw = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    u_edge = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)

    c_screw = ReconstructedCurve3D(
        "ScrewLine", t[:, None] * u_screw[None, :], np.ones(len(t), bool)
    )
    c_edge = ReconstructedCurve3D(
        "EdgeLine",
        np.array([10.0, 0.0, 0.0]) + t[:, None] * u_edge[None, :],
        np.ones(len(t), bool),
    )
    c_unknown = ReconstructedCurve3D(
        "AmbigLine",
        np.array([0.0, 25.0, 0.0]) + t[:, None] * np.array([0.0, 0.0, 1.0])[None, :],
        np.ones(len(t), bool),
    )

    ch_screw = compute_dislocation_character(c_screw, (0.5, 0.5, 0.5))
    assert ch_screw["dominant_character"] == "SCREW_DOMINANT"
    assert ch_screw["screw_fraction"] == pytest.approx(1.0)
    assert ch_screw["mean_character_angle_deg"] < 1.0

    ch_edge = compute_dislocation_character(c_edge, (0.5, 0.5, 0.5))
    assert ch_edge["dominant_character"] == "EDGE_DOMINANT"
    assert ch_edge["edge_fraction"] == pytest.approx(1.0)
    assert ch_edge["mean_character_angle_deg"] > 89.0
    # b x u = [1,1,1] x [1,-1,0] = [1, 1, -2]
    expected_n = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
    assert abs(np.dot(ch_edge["mean_glide_plane_normal"], expected_n)) > 0.999

    net = ReconstructedNetwork3D(
        curves=(c_screw, c_edge, c_unknown), units="nm", pixel_size_nm=0.5
    )
    vis_table = {
        "ScrewLine": [
            {"g": [1, -1, 0], "visibility": "invisible"},
            {"g": [1, 0, -1], "visibility": "invisible"},
        ],
        "EdgeLine": [
            {"g": [1, -1, 0], "visibility": "invisible"},
            {"g": [1, 0, -1], "visibility": "invisible"},
        ],
        "AmbigLine": [{"g": [1, -1, 0], "visibility": "invisible"}],
    }
    updated_net, rep = apply_burgers_visibility_table(net, vis_table, "bcc")
    assert rep["n_certified_unique"] == 2
    assert updated_net.curves[0].burgers_certified is True
    assert updated_net.curves[2].burgers_certified is False
    assert updated_net.curves[2].burgers_vector is None
    md = format_burgers_report_markdown(rep)
    assert "CERTIFIED_UNIQUE" in md and "AMBIGUOUS_MULTIPLE_CANDIDATES" in md

    # Export certified VTP + OVITO CA and verify pure-Python content + optional reader round-trips
    paths = export_network(
        updated_net, tmp_path / "exp", formats=("vtp", "ca", "opendis"), lattice="BCC"
    )
    vtp_txt = paths["vtp"].read_text(encoding="utf-8")
    assert 'Name="character_angle_deg"' in vtp_txt
    ca_txt = paths["ca"].read_text(encoding="utf-8")
    assert "0.5 0.5 0.5" in ca_txt
    assert "0 0 0" in ca_txt

    try:
        import pyvista as pv
    except ImportError:
        pv = None
    if pv is not None:
        mesh = pv.read(str(paths["vtp"]))
        assert "character_angle_deg" in mesh.point_data
        angles = np.asarray(mesh.point_data["character_angle_deg"])
        assert np.nanmean(angles[:61]) < 1.0  # ScrewLine ~ 0 deg
        assert np.nanmean(angles[61:122]) > 89.0  # EdgeLine ~ 90 deg
        assert np.allclose(angles[122:], -1.0)  # AmbigLine uncertified -> -1.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from ovito.io import import_file as ovito_import_file
        except ImportError:
            ovito_import_file = None
        if ovito_import_file is not None:
            ca_data = ovito_import_file(str(paths["ca"])).compute()
            bs = [
                np.asarray(line.true_burgers_vector, dtype=float)
                for line in ca_data.dislocations.lines
            ]
            assert np.allclose(bs[0], [0.5, 0.5, 0.5], atol=1e-4)
            assert np.allclose(bs[1], [0.5, 0.5, 0.5], atol=1e-4)
            assert np.allclose(bs[2], [0.0, 0.0, 0.0], atol=1e-4)

    # Also verify CLI `stem3d burgers` on a solved session JSON
    sess_file = tmp_path / "solved.json"
    sess_file.write_text(
        json.dumps(
            {
                "version": 2,
                "edges": [
                    {
                        "edge_id": "ScrewLine",
                        "periodic": False,
                        "start_node_id": "a",
                        "end_node_id": "b",
                    }
                ],
                "result": {
                    "geometry_status": "ok",
                    "edge_control_points": {
                        "ScrewLine": (
                            np.linspace(0, 50, 6)[:, None] * u_screw[None, :]
                        ).tolist()
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    vis_file = tmp_path / "vis.json"
    vis_file.write_text(json.dumps(vis_table), encoding="utf-8")
    out_cli = tmp_path / "burgers_cli"
    rc = cli_main(
        [
            "burgers",
            str(sess_file),
            "--visibility-table",
            str(vis_file),
            "--lattice",
            "bcc",
            "--output-dir",
            str(out_cli),
        ]
    )
    assert rc == 0
    assert (out_cli / "burgers_report.json").is_file()
    assert (out_cli / "exports_certified/dislocations.ca").is_file()


def test_orientation_lifted_closed_loop_resists_crossing_decoy() -> None:
    h, w = 140, 140
    cx, cy, rx, ry = 70.0, 70.0, 28.0, 22.0
    yy, xx = np.mgrid[0:h, 0:w]
    # True elliptical loop (moderate response 0.55)
    r_ell = np.hypot((xx - cx) / rx, (yy - cy) / ry)
    loop_resp = 0.55 * np.exp(-0.5 * ((r_ell - 1.0) / 0.065) ** 2)
    # Brighter horizontal crossing dislocation cutting right through the loop center
    decoy = 0.98 * np.exp(-0.5 * ((yy - cy) / 1.5) ** 2)
    resp = np.clip(np.maximum(0.02, np.maximum(loop_resp, decoy)), 0.0, 1.0)

    pts_iso = closed_image_route(resp, (cx, cy), rx, ry, method="isotropic")
    pts_ori = orientation_lifted_closed_route(resp, (cx, cy), rx, ry)
    pts_via_wrapper = closed_image_route(
        resp, (cx, cy), rx, ry, method="orientation_lifted"
    )
    assert np.allclose(pts_ori, pts_via_wrapper)

    r_iso = np.hypot((pts_iso[:, 0] - cx) / rx, (pts_iso[:, 1] - cy) / ry)
    r_ori = np.hypot((pts_ori[:, 0] - cx) / rx, (pts_ori[:, 1] - cy) / ry)
    max_err_iso = float(np.max(np.abs(r_iso - 1.0))) * max(rx, ry)
    max_err_ori = float(np.max(np.abs(r_ori - 1.0))) * max(rx, ry)

    # Isotropic polar DP gets pulled deep along the bright crossing line (>10 px),
    # whereas tangent-aligned orientation lifting stays locked onto the loop (<1 px).
    assert max_err_iso > 8.0
    assert max_err_ori < 1.5
    assert float(np.mean(np.abs(r_ori - 1.0))) * max(rx, ry) < 0.8

    with pytest.raises(ValueError, match="unsupported closed route method"):
        closed_image_route(resp, (cx, cy), rx, ry, method="bad_mode")


def test_lazy_tilt_stack_lru_bound_and_2k_roi_fast_preview(tmp_path: Path) -> None:
    # 1. LazyTiltStack LRU memory bound on 12-frame directory
    stack_dir = tmp_path / "stack12"
    stack_dir.mkdir()
    for i in range(12):
        arr = np.full((128, 128), 100 + i * 5, dtype=np.uint8)
        cv2.imwrite(str(stack_dir / f"frame_{i:02d}.tif"), arr)
    (stack_dir / "tilts.txt").write_text(
        "\n".join(f"frame_{i:02d}.tif {float(i * 2 - 10)}" for i in range(12)) + "\n",
        encoding="utf-8",
    )

    lazy = open_lazy_tilt_stack(stack_dir, max_cached_frames=3)
    assert len(lazy) == 12
    assert lazy.cached_frame_count == 0
    for i in range(12):
        frame = lazy[i]
        assert frame.shape == (128, 128)
        assert int(frame[0, 0]) == 100 + i * 5
        assert lazy.cached_frame_count <= 3
    assert lazy.estimate_cached_mb() < 1.0
    mat = lazy.materialize()
    assert mat.n_frames == 12

    # 2. Fast ROI-clipped route preview on a 2048x2048 (4 MP) synthetic frame
    big = np.full((2048, 2048), 215, dtype=np.uint8)
    cv2.line(big, (900, 1024), (1120, 1024), 40, thickness=3, lineType=cv2.LINE_AA)
    big_path = tmp_path / "frame_2k.tif"
    cv2.imwrite(str(big_path), big)

    r_crop, d_crop, (ox, oy) = route_responses_roi(
        big, [880, 990, 1140, 1060], {"polarity": "dark"}, pad_px=24
    )
    assert r_crop.shape[0] < 200 and r_crop.shape[1] < 400
    assert ox == 856 and oy == 966

    draft = SeedDraftSession(
        [
            {
                "id": 0,
                "tilt_deg": 0.0,
                "phi_deg": 0.0,
                "affine_2x2": [[1.0, 0.0], [0.0, 1.0]],
                "offset_xy": [0.0, 0.0],
                "img": str(big_path),
            }
        ],
        {0: big},
        base_dir=tmp_path,
    )
    draft.add_open_waypoint("BigLine", 0, (900.0, 1024.0))
    draft.add_open_waypoint("BigLine", 0, (1120.0, 1024.0))
    pts = draft.preview_route("BigLine", 0, method="orientation_lifted")
    assert pts is not None and len(pts) > 150
    # Fast ROI path must NOT have populated the full-frame 2K response cache!
    assert 0 not in draft._response_cache
    assert float(np.max(np.abs(pts[:, 1] - 1024.0))) < 2.0
