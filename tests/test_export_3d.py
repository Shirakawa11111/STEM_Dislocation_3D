"""Round-trip tests for VTP, OVITO CA, OpenDiS, GraphML, and SWC 3-D exports."""

from __future__ import annotations

import json
import warnings
import xml.etree.ElementTree as ET

import numpy as np

from stem3d.cli import main as cli_main
from stem3d.io.export_3d import (
    ReconstructedCurve3D,
    ReconstructedNetwork3D,
    export_network,
    export_ovito_ca,
    export_vtp,
    load_reconstructed_network,
)


def _sample_network() -> ReconstructedNetwork3D:
    th = np.linspace(0.0, 2.0 * np.pi, 65)[:-1]
    loop_pts = np.column_stack(
        [
            20.0 * np.cos(th) + 50.0,
            20.0 * np.sin(th) + 50.0,
            5.0 * np.sin(2.0 * th) + 10.0,
        ]
    )
    open_pts = np.column_stack(
        [
            np.linspace(0.0, 80.0, 50),
            10.0 * np.sin(np.linspace(0.0, np.pi, 50)),
            np.linspace(0.0, 30.0, 50),
        ]
    )
    mask_open = np.ones(50, dtype=bool)
    mask_open[35:] = False
    return ReconstructedNetwork3D(
        curves=(
            ReconstructedCurve3D(
                "C01",
                open_pts,
                mask_open,
                periodic=False,
                start_node_id="N1",
                end_node_id="N2",
                overall_status="PARTIAL",
            ),
            ReconstructedCurve3D(
                "C02",
                loop_pts,
                np.ones(len(loop_pts), dtype=bool),
                periodic=True,
                overall_status="PASS",
                burgers_vector=(0.5, 0.5, 0.5),
                burgers_certified=True,
            ),
        ),
        units="nm",
        pixel_size_nm=0.5,
    )


def test_export_all_formats_and_round_trip(tmp_path):
    net = _sample_network()
    paths = export_network(net, tmp_path, lattice="BCC", lattice_constant=0.3147)
    assert set(paths) == {"vtp", "ca", "opendis", "graphml", "swc"}
    for p in paths.values():
        assert p.is_file() and p.stat().st_size > 0

    # OpenDiS JSON contract
    od = json.loads(paths["opendis"].read_text(encoding="utf-8"))
    assert od["schema"] == "stem3d-opendis-topology-v1"
    assert od["n_nodes"] > 0 and od["n_segments"] > 0
    edge_ids = {s["edge_id"] for s in od["segments"]}
    assert edge_ids == {"C01", "C02"}

    # SWC line count check
    swc_rows = [
        line
        for line in paths["swc"].read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert len(swc_rows) == 50 + 64

    # Pure-Python VTP / GraphML / CA structural checks (always run)
    vtp_txt = paths["vtp"].read_text(encoding="utf-8")
    for arr in ("edge_index", "resolved_mask", "arc_length", "curvature", "torsion"):
        assert f'Name="{arr}"' in vtp_txt
    assert "<graphml" in paths["graphml"].read_text(encoding="utf-8")
    assert "CA_FILE_VERSION 6" in paths["ca"].read_text(encoding="utf-8")

    # PyVista VTP round-trip (when pyvista is installed)
    try:
        import pyvista as pv
    except ImportError:
        pv = None
    if pv is not None:
        mesh = pv.read(str(paths["vtp"]))
        assert mesh.n_cells == 2
        assert mesh.n_points == 50 + 65  # closed loop closes end-to-start
        for arr in (
            "edge_index",
            "resolved_mask",
            "arc_length",
            "curvature",
            "torsion",
        ):
            assert arr in mesh.point_data

    # NetworkX GraphML round-trip (when networkx is installed)
    try:
        import networkx as nx
    except ImportError:
        nx = None
    if nx is not None:
        g = nx.read_graphml(str(paths["graphml"]))
        assert g.number_of_edges() == 2

    # OVITO CA round-trip (when ovito is installed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from ovito import io as ovito_io
        except ImportError:
            ovito_io = None
    if ovito_io is not None:
        data = ovito_io.import_file(str(paths["ca"])).compute()
        lines = data.dislocations.lines
        assert len(lines) == 2
        assert lines[0].is_loop is False
        assert np.allclose(lines[0].true_burgers_vector, [0.0, 0.0, 0.0])
        assert lines[1].is_loop is True
        assert np.allclose(lines[1].true_burgers_vector, [0.5, 0.5, 0.5])


def test_only_resolved_export_omits_unresolved_tail(tmp_path):
    net = _sample_network()
    vtp_all = export_vtp(net, tmp_path / "all.vtp", only_resolved=False)
    vtp_res = export_vtp(net, tmp_path / "res.vtp", only_resolved=True)
    ca_res = export_ovito_ca(net, tmp_path / "res.ca", only_resolved=True)
    assert ca_res.is_file()
    n_all = int(ET.parse(vtp_all).find(".//Piece").attrib["NumberOfPoints"])
    n_res = int(ET.parse(vtp_res).find(".//Piece").attrib["NumberOfPoints"])
    assert n_res < n_all
    try:
        import pyvista as pv
    except ImportError:
        pv = None
    if pv is not None:
        assert pv.read(str(vtp_res)).n_points < pv.read(str(vtp_all)).n_points


def test_cli_export_from_solved_session_json(tmp_path):
    # Create minimal solved version-2 session JSON
    session = {
        "version": 2,
        "schema": "fixed-topology-continuous-curve-graph",
        "reference_view_id": 0,
        "views": [
            {"id": 0, "tilt_deg": 0.0, "phi_deg": 0.0, "img": "a.tif"},
            {"id": 1, "tilt_deg": 10.0, "phi_deg": 0.0, "img": "b.tif"},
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
                "E1": [[float(i * 10), float(i * 2), float(i * 3)] for i in range(6)]
            },
        },
    }
    sess_path = tmp_path / "solved.json"
    sess_path.write_text(json.dumps(session), encoding="utf-8")
    loaded = load_reconstructed_network(sess_path, pixel_size_nm=0.5)
    assert loaded.n_curves == 1 and loaded.units == "nm"

    out_dir = tmp_path / "exported"
    rc = cli_main(
        [
            "export",
            str(sess_path),
            "--formats",
            "vtp,ca,swc",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "dislocations.vtp").is_file()
    assert (out_dir / "dislocations.ca").is_file()
    assert (out_dir / "dislocations.swc").is_file()
