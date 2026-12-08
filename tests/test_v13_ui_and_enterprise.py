"""Tests for v1.3: dark scientific UI theme, English UI strings & error formatting,
SHA-256 .stem3dproj project archives, anonymized support bundles, file-backed
doctor output, enterprise CI/Release gates, and live workstation smoke test.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from stem3d.app.i18n import (
    _STRINGS,
    format_user_error,
    format_user_error_text,
    normalize_language,
    tr,
)
from stem3d.app.theme import (
    COLORS,
    style_dark_2d_axes,
    style_dark_3d_axes,
    style_dark_figure,
)
from stem3d.app.workspace_config import (
    WorkspaceConfig,
    load_workspace_config,
    save_workspace_config,
)
from stem3d.cli import main as cli_main
from stem3d.io.project_archive import (
    PROJECT_ARCHIVE_SCHEMA,
    export_project_archive,
    import_project_archive,
    verify_project_archive,
)
from stem3d.io.session import load_graph_session
from stem3d.logging_utils import create_support_bundle
from stem3d.resources import DEMO_SESSION

REPO = Path(__file__).resolve().parents[1]


def test_english_ui_strings_and_friendly_error_translation() -> None:
    en_keys = set(_STRINGS["en"])
    assert len(en_keys) >= 30
    assert normalize_language("EN_US") == "en"
    assert normalize_language(None) == "en"
    assert tr("btn_run", "en") == "Run workflow"

    for exc in (
        FileNotFoundError("/missing/file.tif"),
        ImportError("No module named 'pyvista'", name="pyvista"),
        PermissionError("Read-only directory"),
        ValueError("tilt_deg must be finite"),
        RuntimeError("unexpected solver failure"),
    ):
        info = format_user_error(exc, lang="en")
        assert info["title"]
        assert info["summary"]
        assert info["suggestion"]
        rendered = format_user_error_text(exc, lang="en")
        assert info["summary"] in rendered
        assert info["suggestion"] in rendered


def test_dark_scientific_theme_helpers() -> None:
    fig = Figure(figsize=(8, 4))
    ax2 = fig.add_subplot(121)
    ax3 = fig.add_subplot(122, projection="3d")
    style_dark_figure(fig)
    style_dark_2d_axes(ax2)
    style_dark_3d_axes(ax3)

    # Verify figure & axes adopted the dark palette (non-white luminance)
    r, g, b, _ = fig.patch.get_facecolor()
    assert max(r, g, b) < 0.25
    r2, g2, b2, _ = ax2.get_facecolor()
    assert max(r2, g2, b2) < 0.20
    assert COLORS["canvas"].startswith("#")


def test_workspace_config_language_persistence(tmp_path: Path) -> None:
    cfg_path = tmp_path / "workspace_cfg.json"
    cfg = WorkspaceConfig(language="en", last_color_by="character")
    save_workspace_config(cfg, config_path=cfg_path)
    loaded = load_workspace_config(config_path=cfg_path)
    assert loaded.language == "en"
    assert loaded.last_color_by == "character"


def test_project_archive_roundtrip_tamper_and_zipslip(tmp_path: Path, capsys) -> None:
    archive_path = tmp_path / "mo_bundle.stem3dproj"
    out = export_project_archive(
        archive_path,
        session_path=DEMO_SESSION,
        settings={"route_method": "orientation_lifted", "damped": True},
        burgers_report={"lattice": "bcc", "n_certified_unique": 2},
        include_images=True,
        notes="v1.3 provenance test",
    )
    assert out.is_file()

    audit = verify_project_archive(out)
    assert audit["valid"] is True
    assert audit["errors"] == []
    assert audit["manifest"]["schema"] == PROJECT_ARCHIVE_SCHEMA
    assert audit["manifest"]["n_bundled_images"] == 8
    assert audit["checked_files"] >= 11

    # Extract to an isolated folder and verify load_graph_session resolves bundled images
    extracted = import_project_archive(out, tmp_path / "restored", verify=True)
    assert extracted["session_path"] is not None
    assert extracted["settings"]["damped"] is True
    assert extracted["burgers_report"]["n_certified_unique"] == 2
    loaded = load_graph_session(str(extracted["session_path"]))
    assert len(loaded["raw"]["views"]) == 8
    for v in loaded["raw"]["views"]:
        img_p = (extracted["session_path"].parent / v["img"]).resolve()
        assert img_p.is_file()

    # Tampering a bundled file must be detected by SHA-256 verification
    tampered = tmp_path / "tampered.stem3dproj"
    with zipfile.ZipFile(out, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "session/session.json":
                data = data + b" "
            zout.writestr(info, data)

    tamper_audit = verify_project_archive(tampered)
    assert tamper_audit["valid"] is False
    assert "session/session.json" in tamper_audit["mismatches"]
    with pytest.raises(ValueError, match="verification failed"):
        import_project_archive(tampered, tmp_path / "should_fail", verify=True)

    # Zip-slip path traversal must always be rejected
    evil_zip = tmp_path / "zipslip.stem3dproj"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr(
            "project_manifest.json",
            json.dumps({"schema": PROJECT_ARCHIVE_SCHEMA, "files_sha256": {}}),
        )
        zf.writestr("../../escaped.txt", "pwned")
    with pytest.raises(ValueError, match="unsafe archive member path"):
        import_project_archive(evil_zip, tmp_path / "safe_root", verify=False)

    # CLI project save / verify / open round-trip
    cli_arch = tmp_path / "cli_project.stem3dproj"
    assert (
        cli_main(
            [
                "project",
                "save",
                "--session",
                str(DEMO_SESSION),
                "--output",
                str(cli_arch),
            ]
        )
        == 0
    )
    assert cli_main(["project", "verify", str(tampered)]) == 2
    capsys.readouterr()
    assert cli_main(["project", "verify", str(cli_arch), "--json"]) == 0
    ver_payload = json.loads(capsys.readouterr().out)
    assert ver_payload["valid"] is True
    assert (
        cli_main(
            [
                "project",
                "open",
                str(cli_arch),
                "--output-dir",
                str(tmp_path / "cli_open"),
            ]
        )
        == 0
    )
    assert (tmp_path / "cli_open" / "session" / "session.json").is_file()


def test_support_bundle_redaction_and_doctor_output_cli(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    home_str = str(Path.home())
    (log_dir / "stem3d.log").write_text(
        f"2026-11-26 [INFO] Opened {home_str}/secret_dataset/tilt.tif\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({"recent_sessions": [f"{home_str}/private/s.json"]}),
        encoding="utf-8",
    )

    bundle = create_support_bundle(
        tmp_path / "diag.zip",
        session_path=DEMO_SESSION,
        log_dir=log_dir,
        config_path=cfg_path,
    )
    assert bundle.is_file()
    with zipfile.ZipFile(bundle, "r") as zf:
        names = set(zf.namelist())
        assert "bundle_manifest.json" in names
        assert "doctor_report.json" in names
        assert "doctor_report.txt" in names
        assert "logs/stem3d.log" in names
        assert "workspace_config.json" in names
        redacted_log = zf.read("logs/stem3d.log").decode("utf-8")
        assert home_str not in redacted_log
        assert "~/secret_dataset/tilt.tif" in redacted_log
        redacted_cfg = zf.read("workspace_config.json").decode("utf-8")
        assert home_str not in redacted_cfg

    # File-backed `stem3d doctor --json --output <file>` (Windows console=False smoke-test path)
    doc_out = tmp_path / "doctor_out.json"
    assert cli_main(["doctor", "--json", "--output", str(doc_out)]) == 0
    rep = json.loads(doc_out.read_text(encoding="utf-8"))
    assert rep["bundled_mo_demo_intact"] is True
    assert rep["core_packages"]["numpy"]["installed"] is True

    # CLI `stem3d support-bundle`
    sb_out = tmp_path / "cli_support.zip"
    assert (
        cli_main(
            [
                "support-bundle",
                "--output",
                str(sb_out),
                "--session",
                str(DEMO_SESSION),
                "--log-dir",
                str(log_dir),
            ]
        )
        == 0
    )
    assert sb_out.is_file()


def test_enterprise_ci_and_release_quality_gates(tmp_path: Path) -> None:
    import subprocess
    import sys

    rel_txt = (REPO / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    assert (
        "STEM3D.app/Contents/MacOS/STEM3D doctor --json --output smoke_doctor.json"
        in rel_txt
    )
    assert "STEM3D.exe" in rel_txt and "smoke_doctor.json" in rel_txt
    assert "python packaging/verify_smoke_doctor.py smoke_doctor.json" in rel_txt
    assert (REPO / "packaging" / "verify_smoke_doctor.py").is_file()

    # Exercise verify_smoke_doctor.py end-to-end on a real doctor report
    smoke_json = tmp_path / "smoke_doctor.json"
    assert cli_main(["doctor", "--json", "--output", str(smoke_json)]) == 0
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "packaging" / "verify_smoke_doctor.py"),
            str(smoke_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Desktop binary smoke test PASSED" in proc.stdout
    assert not smoke_json.exists()

    ci_txt = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pytest --cov=stem3d" in ci_txt
    assert "mypy --ignore-missing-imports" in ci_txt
    assert "pip-audit" in ci_txt

    for wf_path in sorted((REPO / ".github" / "workflows").glob("*.yml")):
        txt = wf_path.read_text(encoding="utf-8")
        for lineno, line in enumerate(txt.splitlines(), 1):
            stripped = line.strip()
            assert not stripped.startswith("if: !"), (
                f"{wf_path.name}:{lineno} starts YAML scalar with unquoted '!'"
            )
        try:
            import yaml

            parsed = yaml.safe_load(txt)
            assert isinstance(parsed, dict) and "jobs" in parsed
        except ImportError:
            pass


def test_mo_workflow_window_api_and_dark_3d_linecollection_render(
    tmp_path: Path,
) -> None:
    import inspect

    import numpy as np
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    from stem3d.app.mo_workflow_view import MoWorkflowWindow
    from stem3d.io.export_3d import _pointwise_frenet

    # Verify all refactored v1.3 workstation methods exist and stale ones are removed
    for method_name in (
        "_draw_welcome_canvas",
        "_clear_inline_cbar",
        "_refresh_open_menu",
        "_handle_open_menu",
        "_refresh_export_menu",
        "_handle_export_menu",
        "save_project_archive_dialog",
        "open_project_archive_dialog",
        "export_support_bundle_dialog",
        "_show_friendly_error",
        "draw",
        "sync_controls",
    ):
        assert callable(getattr(MoWorkflowWindow, method_name, None)), method_name

    src = inspect.getsource(MoWorkflowWindow)
    for removed_attr in (
        "self.load_session_button",
        "self.demo_button",
        "self.load_result_button",
        "self.export3d_button",
        "self.report_button",
        "self.save_3d_media_button",
        "self.recent_menu",
        "_refresh_recent_menu",
        "self.lang_button",
    ):
        assert removed_attr not in src, (
            f"Stale UI reference left behind: {removed_attr}"
        )

    # Verify headless Agg rendering of dark studio 2D + 3D Line3DCollection + colorbar
    fig = Figure(figsize=(10, 4.8), dpi=100, layout="constrained")
    FigureCanvasAgg(fig)
    style_dark_figure(fig)
    ax2 = fig.add_subplot(121)
    ax3 = fig.add_subplot(122, projection="3d")
    style_dark_2d_axes(ax2)
    style_dark_3d_axes(ax3)

    t = np.linspace(0.0, 2.0 * np.pi, 60)
    xyz = np.column_stack([20.0 * np.cos(t), 20.0 * np.sin(t), 5.0 * t])
    _, curv, _ = _pointwise_frenet(xyz, periodic=False)
    segs = np.stack([xyz[:-1], xyz[1:]], axis=1)
    norm = Normalize(vmin=0.0, vmax=max(float(np.max(curv)), 1e-4))
    cmap = colormaps["plasma"]
    lc = Line3DCollection(segs, cmap=cmap, norm=norm, linewidths=2.0)
    lc.set_array(0.5 * (curv[:-1] + curv[1:]))
    ax3.add_collection3d(lc)
    out_png = tmp_path / "dark_studio_smoke.png"
    fig.savefig(out_png)
    assert out_png.is_file() and out_png.stat().st_size > 2000
