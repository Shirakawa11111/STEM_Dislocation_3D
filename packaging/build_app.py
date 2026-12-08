"""Build a standalone offline STEM3D desktop application bundle via PyInstaller.

Usage:
    pip install pyinstaller
    python packaging/build_app.py [--clean]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "packaging" / "stem3d.spec"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean", action="store_true", help="wipe build/ and dist/ before building"
    )
    args = parser.parse_args()

    if args.clean:
        for d in (ROOT / "build", ROOT / "dist"):
            if d.exists():
                shutil.rmtree(d)

    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", str(SPEC)]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
