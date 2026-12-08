"""Verify the JSON output written by a frozen STEM3D desktop binary smoke test."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def verify_smoke_doctor(report_path: str | Path, *, remove_after: bool = True) -> dict:
    """Validate a ``stem3d doctor --json --output`` report produced by a frozen bundle."""
    path = Path(report_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Smoke-test doctor JSON was not written by desktop binary: {path.resolve()}"
        )
    rep = json.loads(path.read_text(encoding="utf-8"))
    if rep.get("bundled_mo_demo_intact") is not True:
        raise AssertionError(f"Bundled Mo demo data missing in frozen bundle: {rep}")
    core = rep.get("core_packages", {})
    missing = [name for name, info in core.items() if not info.get("installed")]
    if missing:
        raise AssertionError(f"Missing core packages in frozen bundle: {missing}")

    version = rep.get("stem3d_version", "unknown")
    plat = rep.get("platform", "unknown")
    line = f"Desktop binary smoke test PASSED: STEM3D v{version} ({plat})"
    print(line)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"### {line}\n")

    if remove_after:
        path.unlink(missing_ok=True)
    return rep


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    target = Path(args[0]) if args else Path("smoke_doctor.json")
    verify_smoke_doctor(target, remove_after=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
