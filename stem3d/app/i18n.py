"""English UI strings and human-friendly diagnostic error formatting."""

from __future__ import annotations

from typing import Any

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en",)

_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "STEM3D Dislocation Workstation",
        "btn_import_align": "Import / Align",
        "menu_open": "Open",
        "opt_open_session": "Open session (.json)",
        "opt_open_result": "Open result (workflow_run.json)",
        "opt_mo_demo": "Load bundled Mo demo",
        "opt_open_proj": "Open archive (.stem3dproj)",
        "btn_seed_editor": "Seed Editor",
        "btn_burgers": "Burgers g·b=0",
        "btn_topo_lovo": "Topology LOVO",
        "btn_settings": "Settings",
        "menu_export": "Export",
        "opt_export_3d": "Export 3D (VTP / OVITO / ...)",
        "opt_save_media": "Save 3D Figure / 360° GIF",
        "opt_html_report": "Open HTML report",
        "opt_save_proj": "Save archive (.stem3dproj)",
        "opt_support_bundle": "Export diagnostic bundle (.zip)",
        "lbl_object": "Object",
        "lbl_view": "View",
        "lbl_color": "Color",
        "btn_pyvista": "3D PyVista",
        "chk_sources": "Sources",
        "chk_reproj": "Reprojection",
        "chk_unresolved": "Unresolved",
        "tab_geo": "Images and 3D",
        "tab_states": "Layered status",
        "tab_metrics": "Network metrics",
        "tab_log": "Run log",
        "btn_output_dir": "Output folder",
        "btn_cancel": "Cancel",
        "btn_run": "Run workflow",
        "status_welcome": "Import/Align a tilt series, open a session/.stem3dproj, or load the Mo demo",
        "welcome_title": "STEM3D Dislocation 3-D Reconstruction Workstation",
        "welcome_steps": (
            "Quick-Start Workflow\n\n"
            "  1. Load Data — Click Open → Load bundled Mo demo, or Import / Align a stack\n"
            "  2. Author Seeds — Open Seed Editor to trace, Auto-suggest, or Snap junctions\n"
            "  3. Reconstruct — Choose a material preset in Settings, then click Run workflow\n"
            "  4. Analyze & Export — Use Burgers g·b=0, Topology LOVO, 3D PyVista, or Export"
        ),
        "all_objects": "All objects",
    },
}


def normalize_language(lang: str | None) -> str:
    return "en"


def tr(key: str, lang: str = "en") -> str:
    """Resolve a UI message key in English."""
    return _STRINGS["en"].get(key, key)


def format_user_error(exc: BaseException, lang: str = "en") -> dict[str, Any]:
    """Translate a Python exception into an actionable, user-friendly diagnostic message."""
    raw = str(exc).strip() or exc.__class__.__name__

    if isinstance(exc, FileNotFoundError):
        return {
            "title": "File Not Found",
            "summary": raw,
            "suggestion": (
                "Verify the file still exists and that relative image paths inside session JSON files are intact."
            ),
        }
    if isinstance(exc, ImportError):
        pkg = getattr(exc, "name", None) or "optional package"
        return {
            "title": "Optional Dependency Missing",
            "summary": raw,
            "suggestion": (
                f'Install the missing dependency with `pip install {pkg}` (or `pip install -e ".[all]"`) and run `stem3d doctor`.'
            ),
        }
    if isinstance(exc, PermissionError):
        return {
            "title": "Permission Denied",
            "summary": raw,
            "suggestion": (
                "Check write permissions on the output directory and close any app locking the target file."
            ),
        }
    if isinstance(exc, ValueError):
        return {
            "title": "Invalid Input or Schema",
            "summary": raw,
            "suggestion": (
                "Check tilt angles, calibration fields, or run `stem3d doctor --session <file>` to audit the session."
            ),
        }
    return {
        "title": "Operation Failed",
        "summary": raw,
        "suggestion": (
            "Inspect the Run log tab or choose Export ▾ → Export diagnostic bundle (.zip) to collect diagnostics."
        ),
    }


def format_user_error_text(exc: BaseException, lang: str = "en") -> str:
    info = format_user_error(exc, lang=lang)
    return f"{info['summary']}\n\nSuggested action:\n{info['suggestion']}"


__all__ = [
    "SUPPORTED_LANGUAGES",
    "format_user_error",
    "format_user_error_text",
    "normalize_language",
    "tr",
]
