"""Structured rotating logging, environment diagnostics, and session schema auditing."""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import platform
import sys
import zipfile
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from stem3d import BLAS_THREAD_VARIABLES, __version__
from stem3d.resources import DEMO_IMAGES, DEMO_SESSION

_LOGGER_NAME = "stem3d"


def configure_logging(
    output_dir: str | Path | None = None,
    *,
    level: str = "INFO",
    log_filename: str = "stem3d.log",
    max_bytes: int = 2 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """Configure structured rotating file logging for ``stem3d`` without duplicate handlers."""
    logger = logging.getLogger(_LOGGER_NAME)
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    logger.setLevel(numeric)

    if output_dir is not None:
        log_path = (Path(output_dir).resolve() / log_filename).resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        already = any(
            isinstance(h, RotatingFileHandler)
            and Path(getattr(h, "baseFilename", "")).resolve() == log_path
            for h in logger.handlers
        )
        if not already:
            handler = RotatingFileHandler(
                str(log_path),
                maxBytes=int(max_bytes),
                backupCount=int(backup_count),
                encoding="utf-8",
            )
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            logger.addHandler(handler)
    return logger


def validate_session_schema(session_path: str | Path) -> dict[str, Any]:
    """Audit a version-2 ``stem3d`` session JSON and return structured diagnostics."""
    path = Path(session_path).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    summary: dict[str, Any] = {"path": str(path)}

    if not path.is_file():
        return {
            "valid": False,
            "errors": [f"Session file not found: {path}"],
            "warnings": [],
            "summary": summary,
        }

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {
            "valid": False,
            "errors": [f"Invalid JSON: {exc}"],
            "warnings": [],
            "summary": summary,
        }

    if not isinstance(raw, dict):
        return {
            "valid": False,
            "errors": ["Root JSON value must be an object"],
            "warnings": [],
            "summary": summary,
        }

    version = raw.get("version")
    summary["version"] = version
    if version != 2:
        errors.append(f"Expected session version 2, got {version!r}")

    views = raw.get("views", [])
    if not isinstance(views, list) or len(views) < 2:
        errors.append(
            f"Expected at least 2 views, got {len(views) if isinstance(views, list) else type(views).__name__}"
        )
    else:
        summary["n_views"] = len(views)
        seen_vids: set[str] = set()
        tilts: list[float] = []
        for idx, v in enumerate(views):
            if not isinstance(v, dict) or "id" not in v:
                errors.append(f"View entry #{idx} is missing 'id'")
                continue
            vid = str(v["id"])
            if vid in seen_vids:
                errors.append(f"Duplicate view id {vid!r}")
            seen_vids.add(vid)
            try:
                t = float(v["tilt_deg"])
                if not math.isfinite(t):
                    errors.append(f"View {vid}: tilt_deg must be finite")
                else:
                    tilts.append(t)
            except (KeyError, TypeError, ValueError):
                errors.append(f"View {vid}: missing or non-numeric tilt_deg")
            img_ref = v.get("img")
            if not img_ref:
                errors.append(f"View {vid}: missing 'img' path")
            else:
                img_p = Path(img_ref)
                if not img_p.is_absolute():
                    img_p = path.parent / img_p
                if not img_p.is_file():
                    errors.append(f"View {vid}: image file missing ({img_p})")
        if len(tilts) >= 2:
            span = max(tilts) - min(tilts)
            summary["tilt_range_deg"] = [min(tilts), max(tilts)]
            if span < 5.0:
                warnings.append(
                    f"Very narrow tilt range ({span:.1f} deg); depth reconstruction may be ill-conditioned"
                )

    edges = raw.get("edges", [])
    if not isinstance(edges, list) or len(edges) < 1:
        warnings.append(
            "Session declares 0 edges (skeleton session — add curves in `stem3d seed`)"
        )
        summary["n_edges"] = 0
    else:
        summary["n_edges"] = len(edges)
        seen_eids: set[str] = set()
        for e in edges:
            eid = str(e.get("edge_id", ""))
            if not eid:
                errors.append("Edge entry is missing 'edge_id'")
            elif eid in seen_eids:
                errors.append(f"Duplicate edge_id {eid!r}")
            seen_eids.add(eid)

    ir = raw.get("image_routes")
    if isinstance(ir, dict):
        if ir.get("schema") != "image-route-seeds-v1":
            errors.append(f"Unexpected image_routes schema: {ir.get('schema')!r}")
        seeds = ir.get("seeds", {})
        if isinstance(edges, list) and edges:
            missing_seeds = [
                str(e["edge_id"])
                for e in edges
                if str(e.get("edge_id", "")) not in seeds
            ]
            if missing_seeds:
                warnings.append(
                    f"Declared edges without image_routes seeds: {missing_seeds}"
                )
    else:
        warnings.append("No 'image_routes' seed block present")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
    }


def _pkg_status(module_name: str) -> dict[str, Any]:
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return {"installed": False, "version": None}
    try:
        from importlib.metadata import version as dist_version

        # Map import names whose distribution name differs
        dist_map = {"cv2": "opencv-python", "skimage": "scikit-image"}
        ver = dist_version(dist_map.get(module_name, module_name))
    except Exception:
        ver = "installed"
    return {"installed": True, "version": ver}


def environment_report(session_path: str | Path | None = None) -> dict[str, Any]:
    """Collect a comprehensive runtime & capability report for ``stem3d doctor``."""
    core_pkgs = ("numpy", "scipy", "cv2", "skimage", "matplotlib", "customtkinter")
    optional_pkgs = (
        "pyvista",
        "ovito",
        "napari",
        "tifffile",
        "mrcfile",
        "rosettasciio",
        "networkx",
        "bm3d",
    )
    demo_ok = (
        DEMO_SESSION.is_file()
        and DEMO_IMAGES.is_dir()
        and len(list(DEMO_IMAGES.glob("*.tif"))) == 8
    )
    report: dict[str, Any] = {
        "stem3d_version": __version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "blas_env": {k: os.environ.get(k) for k in BLAS_THREAD_VARIABLES},
        "bundled_mo_demo_intact": demo_ok,
        "core_packages": {p: _pkg_status(p) for p in core_pkgs},
        "optional_packages": {p: _pkg_status(p) for p in optional_pkgs},
    }
    if session_path is not None:
        report["session_audit"] = validate_session_schema(session_path)
    return report


def format_doctor_report(report: dict[str, Any]) -> str:
    """Format an :func:`environment_report` dictionary for human-readable CLI output."""
    lines = [
        f"STEM3D Doctor - v{report['stem3d_version']}",
        f"Python: {report['python_version']} | Platform: {report['platform']} | CPUs: {report['cpu_count']}",
        f"Bundled Mo demo data: {'OK (8 views)' if report['bundled_mo_demo_intact'] else 'MISSING'}",
        "",
        "Core dependencies:",
    ]
    for name, info in report["core_packages"].items():
        mark = "OK" if info["installed"] else "MISSING"
        ver = f" ({info['version']})" if info["version"] else ""
        lines.append(f"  [{mark:7s}] {name}{ver}")
    lines.append("")
    lines.append("Optional ecosystem capabilities:")
    for name, info in report["optional_packages"].items():
        mark = "READY" if info["installed"] else "not set"
        ver = f" ({info['version']})" if info["version"] else ""
        lines.append(f"  [{mark:7s}] {name}{ver}")
    if "session_audit" in report:
        sa = report["session_audit"]
        lines.append("")
        lines.append(
            f"Session schema audit ({sa['summary'].get('path')}): {'VALID' if sa['valid'] else 'INVALID'}"
        )
        for err in sa["errors"]:
            lines.append(f"  ERROR: {err}")
        for warn in sa["warnings"]:
            lines.append(f"  WARN:  {warn}")
    return "\n".join(lines)


def _sanitize_text_for_support(text: str) -> str:
    """Redact the local user's home directory path before bundling logs."""
    home = str(Path.home())
    if home and len(home) > 1:
        text = text.replace(home, "~")
    return text


def create_support_bundle(
    output_zip: str | Path,
    *,
    session_path: str | Path | None = None,
    log_dir: str | Path | None = None,
    config_path: str | Path | None = None,
) -> Path:
    """Package sanitized diagnostics, doctor report, and logs into a support ``.zip``."""
    out = Path(output_zip).resolve()
    if out.suffix.lower() != ".zip":
        out = out.with_suffix(".zip")
    out.parent.mkdir(parents=True, exist_ok=True)

    rep = environment_report(session_path)
    rep_json = _sanitize_text_for_support(
        json.dumps(rep, indent=2, ensure_ascii=False) + "\n"
    )
    rep_txt = _sanitize_text_for_support(format_doctor_report(rep) + "\n")

    manifest = {
        "schema": "stem3d-support-bundle-v1",
        "stem3d_version": __version__,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "redacted_home_paths": True,
    }

    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "bundle_manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        )
        zf.writestr("doctor_report.json", rep_json)
        zf.writestr("doctor_report.txt", rep_txt)

        if log_dir is not None:
            ld = Path(log_dir)
            for lf in sorted(ld.glob("stem3d.log*")):
                if lf.is_file():
                    raw_log = lf.read_text(encoding="utf-8", errors="replace")
                    zf.writestr(f"logs/{lf.name}", _sanitize_text_for_support(raw_log))

        cfg_p = (
            Path(config_path)
            if config_path is not None
            else Path.home() / ".stem3d" / "config.json"
        )
        if cfg_p.is_file():
            raw_cfg = cfg_p.read_text(encoding="utf-8", errors="replace")
            zf.writestr("workspace_config.json", _sanitize_text_for_support(raw_cfg))

    return out


__all__ = [
    "configure_logging",
    "create_support_bundle",
    "environment_report",
    "format_doctor_report",
    "validate_session_schema",
]
