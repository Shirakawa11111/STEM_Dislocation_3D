"""Run manifests: provenance for every saved reconstruction.

Each save writes ``<prefix>_run_manifest.json`` capturing the full
parameter set, SHA-256 of the input images, the stem3d version, the git
commit, and the runtime environment, so that the provenance of a result
can be audited.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping, Sequence


def _git_commit(repo_dir: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return out or None
    except Exception:
        return None


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_run_manifest(
    prefix: str,
    params: Mapping[str, object],
    inputs: Sequence[str] = (),
    repo_dir: str | None = None,
) -> str:
    """Write ``<prefix>_run_manifest.json`` and return its path."""
    from stem3d import __version__

    repo_dir = repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    inputs_info = {}
    for p in inputs:
        key = os.path.basename(str(p)) or str(p)
        try:
            inputs_info[key] = {
                "path": str(p),
                "sha256": _sha256(str(p)),
                "bytes": os.path.getsize(str(p)),
            }
        except Exception as exc:
            inputs_info[key] = {"path": str(p), "error": str(exc)}
    payload = {
        "manifest_version": 1,
        "generated": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "stem3d_version": __version__,
        "git_commit": _git_commit(repo_dir),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "params": dict(params),
        "inputs": inputs_info,
    }
    path = f"{prefix}_run_manifest.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
    return path
