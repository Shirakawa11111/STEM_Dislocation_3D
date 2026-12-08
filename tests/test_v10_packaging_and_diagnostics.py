"""Tests for v1.0: stem3d doctor, rotating logging, session schema auditing,
napari npe2 manifest/hooks, packaging specs, and tutorial/release files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from stem3d.app.napari_bridge import (
    napari_get_reader,
    read_napari_layers,
    write_shapes_to_vtp,
)
from stem3d.cli import main as cli_main
from stem3d.logging_utils import (
    configure_logging,
    environment_report,
    format_doctor_report,
    validate_session_schema,
)
from stem3d.resources import DEMO_SESSION

REPO = Path(__file__).resolve().parents[1]


def test_doctor_cli_logging_and_session_schema_audit(tmp_path: Path, capsys) -> None:
    # 1. Rotating logging writes cleanly without duplicate handlers (and closes cleanly for Windows)
    logger1 = configure_logging(tmp_path, level="INFO")
    try:
        n_handlers = len(logger1.handlers)
        logger2 = configure_logging(tmp_path, level="INFO")
        assert len(logger2.handlers) == n_handlers
        logger1.info("stem3d diagnostic test message")
        log_file = tmp_path / "stem3d.log"
        assert log_file.is_file()
        assert "stem3d diagnostic test message" in log_file.read_text(encoding="utf-8")
    finally:
        for h in list(logger1.handlers):
            base = getattr(h, "baseFilename", "")
            if base and Path(base).resolve().parent == tmp_path.resolve():
                logger1.removeHandler(h)
                h.close()

    # 2. Bundled demo session passes schema validation cleanly
    audit_ok = validate_session_schema(DEMO_SESSION)
    assert audit_ok["valid"] is True
    assert audit_ok["summary"]["n_views"] == 8
    assert audit_ok["summary"]["n_edges"] == 7

    # 3. Malformed session triggers clear errors and non-zero doctor exit code
    bad_sess = tmp_path / "broken.session.json"
    bad_sess.write_text(
        json.dumps(
            {"version": 1, "views": [{"id": 0, "tilt_deg": "bad"}], "edges": []}
        ),
        encoding="utf-8",
    )
    audit_bad = validate_session_schema(bad_sess)
    assert audit_bad["valid"] is False
    assert len(audit_bad["errors"]) >= 2

    rc_ok = cli_main(["doctor", "--session", str(DEMO_SESSION), "--json"])
    assert rc_ok == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["bundled_mo_demo_intact"] is True
    assert out_json["session_audit"]["valid"] is True

    rc_bad = cli_main(["doctor", "--session", str(bad_sess)])
    assert rc_bad == 2
    assert "INVALID" in capsys.readouterr().out

    rep = environment_report()
    assert "STEM3D Doctor" in format_doctor_report(rep)


def test_napari_npe2_manifest_reader_and_vtp_writer(tmp_path: Path) -> None:
    manifest_path = REPO / "stem3d" / "napari.yaml"
    assert manifest_path.is_file()
    txt = manifest_path.read_text(encoding="utf-8")
    assert "stem3d.app.napari_bridge:napari_get_reader" in txt
    assert "stem3d.app.napari_bridge:write_shapes_to_vtp" in txt

    # Reader recognizes bundled .session.json and rejects unrelated file
    assert napari_get_reader(tmp_path / "unrelated.txt") is None
    reader = napari_get_reader(DEMO_SESSION)
    assert callable(reader)
    layers = read_napari_layers(DEMO_SESSION)
    layer_types = [t for _, _, t in layers]
    assert "image" in layer_types
    assert "points" in layer_types

    # Writer exports napari (z, y, x) shapes directly to valid .vtp
    vtp_out = tmp_path / "napari_export.vtp"
    written = write_shapes_to_vtp(
        str(vtp_out),
        [np.array([[0.0, 10.0, 20.0], [5.0, 15.0, 25.0], [10.0, 20.0, 30.0]])],
        {},
    )
    assert len(written) == 1 and Path(written[0]).resolve() == vtp_out.resolve()
    assert vtp_out.is_file()
    assert "<VTKFile" in vtp_out.read_text(encoding="utf-8")


def test_release_packaging_metadata_and_tutorials_present() -> None:
    pyproject_text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        pyproject = tomllib.loads(pyproject_text)
        assert "all" in pyproject["project"]["optional-dependencies"]
        assert (
            pyproject["project"]["entry-points"]["napari.manifest"]["stem3d"]
            == "stem3d:napari.yaml"
        )
        assert (
            "napari.yaml" in pyproject["tool"]["setuptools"]["package-data"]["stem3d"]
        )
    else:
        assert "[project.optional-dependencies]" in pyproject_text
        assert "\nall =" in pyproject_text
        assert '[project.entry-points."napari.manifest"]' in pyproject_text
        assert 'stem3d = "stem3d:napari.yaml"' in pyproject_text
        assert '"napari.yaml"' in pyproject_text

    for rel in (
        "README.md",
        "CITATION.cff",
        "packaging/stem3d.spec",
        "packaging/build_app.py",
        ".github/workflows/ci.yml",
        ".github/workflows/release.yml",
        "docs/tutorials/01_new_tilt_series_end_to_end.md",
        "docs/tutorials/02_burgers_and_ovito_paraview.md",
    ):
        p = REPO / rel
        assert p.is_file() and p.stat().st_size > 100, (
            f"Missing/empty release asset: {rel}"
        )
