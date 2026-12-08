"""Self-contained ``.stem3dproj`` project archive with SHA-256 provenance verification.

Bundles a version-2 session, its tilt-series frames (optional), settings,
reconstruction summaries/exports, and a ``project_manifest.json`` recording
per-file SHA-256 digests so a reconstruction project can be archived, audited,
or handed off across workstations with tamper/corruption detection.
"""

from __future__ import annotations

import copy
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stem3d import __version__

PROJECT_ARCHIVE_SCHEMA = "stem3d-project-archive-v1"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_member_path(extract_root: Path, member_name: str) -> Path:
    """Prevent zip-slip path traversal when extracting archive entries."""
    root = extract_root.resolve()
    target = (root / member_name).resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"unsafe archive member path: {member_name!r}")
    return target


def export_project_archive(
    output_path: str | Path,
    *,
    session_path: str | Path | None = None,
    run_dir: str | Path | None = None,
    settings: dict[str, Any] | None = None,
    burgers_report: dict[str, Any] | None = None,
    include_images: bool = True,
    notes: str = "",
) -> Path:
    """Create a self-contained ``.stem3dproj`` zip archive with SHA-256 manifest."""
    out = Path(output_path).resolve()
    if out.suffix.lower() not in {".stem3dproj", ".zip"}:
        out = out.with_suffix(".stem3dproj")
    out.parent.mkdir(parents=True, exist_ok=True)

    payloads: dict[str, bytes] = {}
    bundled_images: list[str] = []

    if session_path is not None:
        sp = Path(session_path).resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"session file not found: {sp}")
        raw = json.loads(sp.read_text(encoding="utf-8"))
        raw_copy = copy.deepcopy(raw)
        if include_images and isinstance(raw_copy.get("views"), list):
            seen_names: set[str] = set()
            for v in raw_copy["views"]:
                img_ref = v.get("img")
                if not img_ref:
                    continue
                img_p = Path(img_ref)
                if not img_p.is_absolute():
                    img_p = (sp.parent / img_p).resolve()
                if img_p.is_file():
                    arc_name = img_p.name
                    idx = 1
                    while arc_name in seen_names:
                        arc_name = f"{img_p.stem}_{idx}{img_p.suffix}"
                        idx += 1
                    seen_names.add(arc_name)
                    rel_member = f"images/{arc_name}"
                    payloads[rel_member] = img_p.read_bytes()
                    bundled_images.append(rel_member)
                    v["img"] = f"../images/{arc_name}"
        payloads["session/session.json"] = (
            json.dumps(raw_copy, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")

    if settings is not None:
        payloads["settings.json"] = (
            json.dumps(settings, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")

    if burgers_report is not None:
        payloads["burgers_report.json"] = (
            json.dumps(burgers_report, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")

    if run_dir is not None:
        rd = Path(run_dir).resolve()
        if rd.is_dir():
            for rel_candidate in (
                "workflow_run.json",
                "02_support_and_lovo/lovo_validation.json",
                "03_metrics_and_exports/network_metrics.json",
                "03_metrics_and_exports/network_metrics_report.md",
            ):
                p = rd / rel_candidate
                if p.is_file():
                    payloads[f"run_artifacts/{rel_candidate}"] = p.read_bytes()
            exp_dir = rd / "03_metrics_and_exports" / "exports_3d"
            if exp_dir.is_dir():
                for ef in sorted(exp_dir.iterdir()):
                    if ef.is_file():
                        payloads[f"run_artifacts/exports_3d/{ef.name}"] = (
                            ef.read_bytes()
                        )

    files_sha256 = {
        name: _sha256_bytes(data) for name, data in sorted(payloads.items())
    }
    manifest = {
        "schema": PROJECT_ARCHIVE_SCHEMA,
        "stem3d_version": __version__,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": str(notes),
        "has_session": "session/session.json" in payloads,
        "n_bundled_images": len(bundled_images),
        "files_sha256": files_sha256,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )

    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project_manifest.json", manifest_bytes)
        for name in sorted(payloads):
            zf.writestr(name, payloads[name])
    return out


def verify_project_archive(archive_path: str | Path) -> dict[str, Any]:
    """Verify structural integrity and SHA-256 provenance digests of a ``.stem3dproj`` archive."""
    path = Path(archive_path).resolve()
    if not path.is_file():
        return {
            "valid": False,
            "errors": [f"Archive not found: {path}"],
            "checked_files": 0,
            "missing": [],
            "mismatches": [],
            "manifest": None,
        }

    errors: list[str] = []
    missing: list[str] = []
    mismatches: list[str] = []
    checked = 0
    manifest: dict[str, Any] | None = None

    try:
        with zipfile.ZipFile(path, mode="r") as zf:
            names = set(zf.namelist())
            if "project_manifest.json" not in names:
                return {
                    "valid": False,
                    "errors": ["Missing project_manifest.json"],
                    "checked_files": 0,
                    "missing": ["project_manifest.json"],
                    "mismatches": [],
                    "manifest": None,
                }
            loaded_manifest = json.loads(
                zf.read("project_manifest.json").decode("utf-8")
            )
            if not isinstance(loaded_manifest, dict):
                errors.append("project_manifest.json root must be an object")
            else:
                manifest = loaded_manifest
                if manifest.get("schema") != PROJECT_ARCHIVE_SCHEMA:
                    errors.append(
                        f"Unexpected archive schema: {manifest.get('schema')!r}"
                    )
                digests = manifest.get("files_sha256", {})
                if not isinstance(digests, dict):
                    errors.append("Manifest files_sha256 must be an object")
                else:
                    for rel, expected_hash in digests.items():
                        if rel not in names:
                            missing.append(rel)
                            continue
                        actual = _sha256_bytes(zf.read(rel))
                        checked += 1
                        if actual != expected_hash:
                            mismatches.append(rel)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        errors.append(f"Corrupt archive: {exc}")

    if missing:
        errors.append(f"Missing files: {missing}")
    if mismatches:
        errors.append(f"SHA-256 digest mismatches: {mismatches}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "checked_files": checked,
        "missing": missing,
        "mismatches": mismatches,
        "manifest": manifest,
    }


def import_project_archive(
    archive_path: str | Path,
    extract_dir: str | Path,
    *,
    verify: bool = True,
) -> dict[str, Any]:
    """Verify and safely extract a ``.stem3dproj`` archive into ``extract_dir``."""
    path = Path(archive_path).resolve()
    if verify:
        audit = verify_project_archive(path)
        if not audit["valid"]:
            raise ValueError(
                f"project archive verification failed: {'; '.join(audit['errors'])}"
            )

    dest = Path(extract_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = _safe_member_path(dest, info.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info.filename))

    manifest = json.loads((dest / "project_manifest.json").read_text(encoding="utf-8"))
    sess = dest / "session" / "session.json"
    settings_p = dest / "settings.json"
    burgers_p = dest / "burgers_report.json"
    return {
        "extract_dir": dest,
        "manifest": manifest,
        "session_path": sess if sess.is_file() else None,
        "settings": (
            json.loads(settings_p.read_text(encoding="utf-8"))
            if settings_p.is_file()
            else None
        ),
        "burgers_report": (
            json.loads(burgers_p.read_text(encoding="utf-8"))
            if burgers_p.is_file()
            else None
        ),
    }


__all__ = [
    "PROJECT_ARCHIVE_SCHEMA",
    "export_project_archive",
    "import_project_archive",
    "verify_project_archive",
]
