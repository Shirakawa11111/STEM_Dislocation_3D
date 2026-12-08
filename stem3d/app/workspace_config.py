"""Persistent desktop workspace configuration, recent history, and material presets.

Stores recent session/run paths, last-used reconstruction settings, and preferred
3-D coloring mode in ``~/.stem3d/config.json`` using atomic writes. All functions
accept an explicit ``config_path`` for isolated headless testing.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MaterialPreset:
    """Scientifically curated material preset for quick workstation setup."""

    preset_id: str
    label: str
    lattice: str | None
    lattice_constant_nm: float
    c_over_a: float = 1.587
    route_method: str = "orientation_lifted"
    damped: bool = True
    max_outer_iterations: int = 12
    run_lovo: bool = True
    export_formats: tuple[str, ...] = ("vtp", "ca", "opendis", "graphml", "swc")
    notes: str = ""


MATERIAL_PRESETS: dict[str, MaterialPreset] = {
    "bcc_mo": MaterialPreset(
        preset_id="bcc_mo",
        label="BCC Molybdenum (Mo, a=0.3147 nm)",
        lattice="bcc",
        lattice_constant_nm=0.3147,
        notes="1/2<111> & <100> dislocations on {110}/{112}/{123} slip planes.",
    ),
    "fcc_ni_al": MaterialPreset(
        preset_id="fcc_ni_al",
        label="FCC Ni / Al / Cu (a=0.3524 nm)",
        lattice="fcc",
        lattice_constant_nm=0.3524,
        notes="1/2<110> dislocations & Shockley partials on {111} slip planes.",
    ),
    "hcp_mg_ti": MaterialPreset(
        preset_id="hcp_mg_ti",
        label="HCP Mg / Ti / Zr (c/a=1.587, a=0.295 nm)",
        lattice="hcp",
        lattice_constant_nm=0.2950,
        c_over_a=1.587,
        notes="<a>, <c>, and <c+a> 4-index Miller-Bravais basal/prismatic/pyramidal systems.",
    ),
    "irradiated_voids": MaterialPreset(
        preset_id="irradiated_voids",
        label="Irradiated BCC Fe-Cr (Void Pinning, a=0.2866 nm)",
        lattice="bcc",
        lattice_constant_nm=0.2866,
        notes="Configured for dislocation-defect proximity analysis with 3-D binary masks.",
    ),
}


def default_config_path() -> Path:
    """Return the default user configuration file path (``~/.stem3d/config.json``)."""
    return Path.home() / ".stem3d" / "config.json"


@dataclass
class WorkspaceConfig:
    """Persisted desktop workstation preferences and recent project history."""

    recent_sessions: list[str] = field(default_factory=list)
    recent_runs: list[str] = field(default_factory=list)
    last_preset: str | None = None
    last_color_by: str = "edge_id"
    language: str = "en"
    last_settings: dict[str, Any] = field(default_factory=dict)
    max_recent: int = 10

    def record_session(self, path: str | Path) -> None:
        resolved = str(Path(path).resolve())
        self.recent_sessions = [
            resolved,
            *[p for p in self.recent_sessions if p != resolved],
        ][: self.max_recent]

    def record_run(self, path: str | Path) -> None:
        resolved = str(Path(path).resolve())
        self.recent_runs = [
            resolved,
            *[p for p in self.recent_runs if p != resolved],
        ][: self.max_recent]

    def existing_recent_sessions(self) -> list[Path]:
        return [Path(p) for p in self.recent_sessions if Path(p).is_file()]

    def existing_recent_runs(self) -> list[Path]:
        return [Path(p) for p in self.recent_runs if Path(p).is_dir()]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "stem3d-workspace-config-v1",
            "recent_sessions": list(self.recent_sessions),
            "recent_runs": list(self.recent_runs),
            "last_preset": self.last_preset,
            "last_color_by": self.last_color_by,
            "language": self.language,
            "last_settings": dict(self.last_settings),
            "max_recent": int(self.max_recent),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> WorkspaceConfig:
        return cls(
            recent_sessions=[
                str(p) for p in raw.get("recent_sessions", []) if isinstance(p, str)
            ],
            recent_runs=[
                str(p) for p in raw.get("recent_runs", []) if isinstance(p, str)
            ],
            last_preset=(
                str(raw["last_preset"]) if raw.get("last_preset") is not None else None
            ),
            last_color_by=str(raw.get("last_color_by", "edge_id")),
            language=str(raw.get("language", "en")),
            last_settings=dict(raw.get("last_settings", {}))
            if isinstance(raw.get("last_settings"), dict)
            else {},
            max_recent=max(1, int(raw.get("max_recent", 10))),
        )


def load_workspace_config(config_path: str | Path | None = None) -> WorkspaceConfig:
    """Load workspace config from disk, returning clean defaults if absent or corrupt."""
    path = Path(config_path) if config_path is not None else default_config_path()
    if not path.is_file():
        return WorkspaceConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return WorkspaceConfig()
        return WorkspaceConfig.from_dict(raw)
    except (OSError, ValueError, TypeError):
        return WorkspaceConfig()


def save_workspace_config(
    config: WorkspaceConfig, config_path: str | Path | None = None
) -> Path:
    """Atomically write ``config`` to disk and return the saved file path."""
    path = (
        Path(config_path) if config_path is not None else default_config_path()
    ).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(serialized, encoding="utf-8")
    os.replace(tmp, path)
    return path


def settings_to_dict(settings: Any) -> dict[str, Any]:
    """Serialize a ``WorkflowSettings`` instance to JSON-friendly primitives."""
    return {
        "workflow_mode": str(settings.workflow_mode),
        "route_method": str(settings.route_method),
        "damped": bool(settings.damped),
        "max_outer_iterations": int(settings.max_outer_iterations),
        "run_lovo": bool(settings.run_lovo),
        "pixel_size_nm": settings.pixel_size_nm,
        "foil_thickness_nm": settings.foil_thickness_nm,
        "thickness_sigma_nm": float(settings.thickness_sigma_nm),
        "lattice": settings.lattice,
        "c_over_a": float(settings.c_over_a),
        "lattice_constant": float(getattr(settings, "lattice_constant", 1.0)),
        "crystal_context_path": (
            str(settings.crystal_context_path)
            if settings.crystal_context_path is not None
            else None
        ),
        "void_mask_path": (
            str(settings.void_mask_path)
            if settings.void_mask_path is not None
            else None
        ),
        "export_formats": list(settings.export_formats),
    }


def settings_from_dict(raw: dict[str, Any], settings_cls: Any) -> Any:
    """Reconstruct ``WorkflowSettings`` from persisted config, ignoring stale paths."""
    kwargs: dict[str, Any] = {}
    for key in (
        "workflow_mode",
        "route_method",
        "damped",
        "max_outer_iterations",
        "run_lovo",
        "pixel_size_nm",
        "foil_thickness_nm",
        "thickness_sigma_nm",
        "lattice",
        "c_over_a",
        "lattice_constant",
    ):
        if key in raw:
            kwargs[key] = raw[key]
    if "export_formats" in raw and isinstance(raw["export_formats"], list):
        kwargs["export_formats"] = tuple(str(x) for x in raw["export_formats"])
    for path_key in ("crystal_context_path", "void_mask_path"):
        val = raw.get(path_key)
        if val and Path(val).is_file():
            kwargs[path_key] = Path(val)
    return settings_cls(**kwargs)


__all__ = [
    "MATERIAL_PRESETS",
    "MaterialPreset",
    "WorkspaceConfig",
    "default_config_path",
    "load_workspace_config",
    "save_workspace_config",
    "settings_from_dict",
    "settings_to_dict",
]
