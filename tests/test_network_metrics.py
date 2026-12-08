"""Unit tests for HCP slip systems, 3-D network metrics, and PoreSpy void coupling."""

from __future__ import annotations

import json
import math

import numpy as np

from stem3d.cli import main as cli_main
from stem3d.core.curves.crystallographic_prior import (
    hcp_direction_to_cartesian,
    hcp_plane_to_cartesian,
    hcp_slip_systems,
)
from stem3d.core.curves.network_metrics import (
    analyze_dislocation_network,
    analyze_dislocation_void_proximity,
    format_network_metrics_markdown,
)
from stem3d.io.export_3d import ReconstructedCurve3D, ReconstructedNetwork3D


def test_hcp_slip_systems_counts_and_orthogonality():
    expected = {
        "basal": 3,
        "prismatic": 3,
        "pyramidal_a": 6,
        "pyramidal_ca": 12,
        "pyramidal2_ca": 6,
    }
    for fam, count in expected.items():
        systems = hcp_slip_systems((fam,), c_over_a=1.587)
        assert len(systems) == count
        for sys in systems:
            assert abs(float(np.dot(sys.plane_normal_unit, sys.burgers_unit))) < 1e-12

    # Check <a> Burgers vector magnitude = 1.0 a and [0001] normal along z
    b_a = np.asarray(hcp_direction_to_cartesian((2, -1, -1, 0), scale=1.0 / 3.0))
    assert np.isclose(np.linalg.norm(b_a), 1.0, atol=1e-12)
    n_basal = np.asarray(hcp_plane_to_cartesian((0, 0, 0, 1), c_over_a=1.587))
    assert np.allclose(n_basal / np.linalg.norm(n_basal), [0.0, 0.0, 1.0], atol=1e-12)


def test_analytical_circle_helix_junction_and_void_proximity():
    th = np.linspace(0.0, 2.0 * np.pi, 129)[:-1]
    circle = np.column_stack(
        [20.0 * np.cos(th) + 50.0, 20.0 * np.sin(th) + 50.0, np.full_like(th, 15.0)]
    )

    t_h = np.linspace(0.0, 2.0 * np.pi, 120)
    a, b = 10.0, 5.0
    helix = np.column_stack([a * np.cos(t_h) + 10.0, a * np.sin(t_h) + 10.0, b * t_h])

    s = np.linspace(0.0, 15.0, 25)
    arms = [
        np.column_stack(
            [
                80.0 + s * math.cos(k * 2 * math.pi / 3),
                20.0 + s * math.sin(k * 2 * math.pi / 3),
                np.full_like(s, 10.0),
            ]
        )
        for k in range(3)
    ]

    net = ReconstructedNetwork3D(
        curves=(
            ReconstructedCurve3D(
                "loop_R20", circle, np.ones(len(circle), bool), periodic=True
            ),
            ReconstructedCurve3D(
                "helix", helix, np.ones(len(helix), bool), periodic=False
            ),
            ReconstructedCurve3D(
                "y1",
                arms[0],
                np.ones(len(s), bool),
                start_node_id="J0",
                end_node_id="E1",
            ),
            ReconstructedCurve3D(
                "y2",
                arms[1],
                np.ones(len(s), bool),
                start_node_id="J0",
                end_node_id="E2",
            ),
            ReconstructedCurve3D(
                "y3",
                arms[2],
                np.ones(len(s), bool),
                start_node_id="J0",
                end_node_id="E3",
            ),
        ),
        units="nm",
        pixel_size_nm=0.5,
    )

    xx, yy, zz = np.mgrid[0:100, 0:100, 0:50]
    void_mask = (xx - 70) ** 2 + (yy - 50) ** 2 + (zz - 15) ** 2 <= 6**2

    rep = analyze_dislocation_network(
        net,
        lattice="hcp",
        orientation_crystal_to_sample=np.eye(3),
        foil_thickness_nm=100.0,
        fov_area_nm2=1e4,
        pixel_size_sigma_nm=0.02,
        thickness_sigma_nm=5.0,
        void_mask_3d=void_mask,
        void_voxel_size=1.0,
        pinning_radius=3.0,
    )
    by_id = {c["edge_id"]: c for c in rep["per_curve"]}

    c_loop = by_id["loop_R20"]
    assert abs(c_loop["mean_curvature"] - 1.0 / 20.0) < 5e-4
    assert c_loop["mean_abs_torsion"] < 1e-4
    assert abs(c_loop["loop_vector_area"] - math.pi * 400.0) < 2.0
    assert c_loop["top_habit_planes"][0]["plane_family"] == "{0001}"
    assert c_loop["top_habit_planes"][0]["misorientation_deg"] < 1e-4

    c_hel = by_id["helix"]
    assert abs(c_hel["mean_curvature"] - a / (a**2 + b**2)) < 1e-3
    assert abs(c_hel["mean_abs_torsion"] - b / (a**2 + b**2)) < 1e-3
    assert c_hel["planarity_index"] < 0.75
    assert c_hel["glide_character_hint"] == "nonplanar_3d"

    assert rep["topology"]["node_degree_distribution"]["3"] == 1
    assert abs(rep["topology"]["mean_junction_angle_deg"] - 120.0) < 1e-3
    assert rep["density"]["calibration_status"] == "CALIBRATED_ESTIMATE"
    assert rep["density"]["density_m_minus2"] > 0
    assert len(rep["density"]["density_ci95_m_minus2"]) == 2

    vp = rep["void_proximity"]
    assert vp["n_voids"] == 1
    assert vp["per_curve"][0]["min_distance"] == 0.0
    assert vp["per_curve"][0]["pinned_length_fraction"] > 0.05

    md = format_network_metrics_markdown(rep)
    assert "3-D Dislocation Network Quantitative Metrics" in md
    assert "Void / Precipitate Spatial Coupling" in md


def test_uncalibrated_network_stays_honest_and_cli_analyze(tmp_path):
    pts = np.column_stack(
        [np.linspace(0, 50, 30), np.zeros(30), np.linspace(0, 10, 30)]
    )
    net = ReconstructedNetwork3D(
        curves=(ReconstructedCurve3D("E1", pts, np.ones(30, bool)),),
        units="px",
        pixel_size_nm=None,
    )
    rep = analyze_dislocation_network(net)
    assert rep["density"]["calibration_status"] == "UNCALIBRATED_PIXEL_UNITS"
    assert rep["density"]["density_m_minus2"] is None

    # Empty void mask edge case
    vp = analyze_dislocation_void_proximity(net, np.zeros((10, 10, 10), dtype=bool))
    assert vp["n_voids"] == 0 and vp["network_pinned_length_fraction"] == 0.0

    # CLI analyze on solved session JSON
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
    out_dir = tmp_path / "metrics_out"
    rc = cli_main(["analyze", str(sess_path), "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "network_metrics.json").is_file()
    assert (out_dir / "network_metrics_report.md").is_file()
