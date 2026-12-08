# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for standalone offline STEM3D desktop bundles.

Build on macOS (.app / .dmg) or Windows (.exe):
    python packaging/build_app.py
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
DATA_FILES = [
    (str(ROOT / "stem3d" / "data"), "stem3d/data"),
    (str(ROOT / "stem3d" / "napari.yaml"), "stem3d"),
]
DATA_FILES += collect_data_files("customtkinter")

HIDDEN_IMPORTS = (
    collect_submodules("stem3d")
    + [
        "scipy.special._cdflib",
        "scipy.sparse.csgraph._validation",
        "skimage.filters.ridges",
        "matplotlib.backends.backend_tkagg",
    ]
)

a = Analysis(
    [str(ROOT / "stem3d" / "__main__.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=DATA_FILES,
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "ruff", "IPython", "jupyter"],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="STEM3D",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="STEM3D",
)

app = BUNDLE(
    coll,
    name="STEM3D.app",
    icon=None,
    bundle_identifier="io.github.shirakawa11111.stem3d",
    info_plist={
        "NSHighResolutionCapable": True,
        "CFBundleShortVersionString": "1.3.0",
    },
)
