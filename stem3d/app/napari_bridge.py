"""Optional napari multi-view tilt-stack + 3-D dislocation curve bridge.

Lazy-imports ``napari`` so ``stem3d`` remains lightweight when napari is not
installed.  When available, opens the tilt-series frames as a scrollable image
layer alongside 2-D route seeds and reconstructed 3-D curves.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from stem3d.io.export_3d import load_reconstructed_network
from stem3d.io.images import read_display_image
from stem3d.io.session import load_graph_session


def is_napari_available() -> bool:
    return importlib.util.find_spec("napari") is not None


def read_napari_layers(
    source: str | Path,
    *,
    pixel_size_nm: float | None = None,
    crystal_context_path: str | Path | None = None,
) -> list[tuple[Any, dict[str, Any], str]]:
    """Build napari ``LayerDataTuple`` entries ``(data, meta, layer_type)`` without requiring Qt."""
    path = Path(source).resolve()
    layers: list[tuple[Any, dict[str, Any], str]] = []

    session_file: Path | None = None
    if path.is_dir() and (path / "01_integration" / "input_session.json").is_file():
        session_file = path / "01_integration" / "input_session.json"
    elif path.is_file() and path.name == "workflow_run.json":
        cand = path.parent / "01_integration" / "input_session.json"
        if cand.is_file():
            session_file = cand
    elif path.is_file() and path.suffix.lower() == ".json":
        session_file = path

    if session_file is not None:
        loaded = load_graph_session(str(session_file))
        raw = loaded["raw"]
        frames = []
        view_id_to_index = {}
        for idx, v in enumerate(raw.get("views", [])):
            view_id_to_index[str(v["id"])] = idx
            img_p = Path(v["img"])
            if not img_p.is_absolute():
                img_p = (session_file.parent / img_p).resolve()
            img = read_display_image(img_p)
            if img is not None:
                frames.append(img)
        if frames:
            layers.append(
                (
                    np.stack(frames, axis=0),
                    {"name": "STEM Tilt Series", "colormap": "gray"},
                    "image",
                )
            )
        seed_pts = []
        for by_v in raw.get("image_routes", {}).get("seeds", {}).values():
            for raw_vid, seed in by_v.items():
                z_idx = view_id_to_index.get(str(raw_vid))
                if z_idx is None:
                    continue
                if seed.get("kind") == "open":
                    for x, y in seed.get("waypoints", []):
                        seed_pts.append([z_idx, float(y), float(x)])
                elif "center" in seed:
                    cx, cy = seed["center"]
                    seed_pts.append([z_idx, float(cy), float(cx)])
        if seed_pts:
            layers.append(
                (
                    np.asarray(seed_pts, dtype=np.float64),
                    {"name": "Route Seeds", "size": 8, "face_color": "cyan"},
                    "points",
                )
            )

    try:
        network = load_reconstructed_network(
            path,
            pixel_size_nm=pixel_size_nm,
            crystal_context_path=crystal_context_path,
        )
        paths_3d = [
            c.points[:, ::-1] for c in network.curves
        ]  # (z, y, x) order for napari
        if paths_3d:
            layers.append(
                (
                    paths_3d,
                    {
                        "shape_type": "path",
                        "name": f"3D Dislocations ({network.units})",
                        "edge_width": 2.0,
                        "edge_color": "lime",
                    },
                    "shapes",
                )
            )
    except Exception:
        pass

    return layers


def napari_get_reader(path: str | Path | list[str]) -> Any:
    """``npe2`` reader contribution hook for ``workflow_run.json`` and ``*.session.json``."""
    if isinstance(path, list):
        return None
    p = Path(path)
    is_supported = (p.is_dir() and (p / "workflow_run.json").is_file()) or (
        p.is_file()
        and (p.name == "workflow_run.json" or p.name.endswith(".session.json"))
    )
    if not is_supported:
        return None
    return lambda target: read_napari_layers(target)


def write_shapes_to_vtp(path: str, data: Any, attributes: dict[str, Any]) -> list[str]:
    """``npe2`` writer contribution exporting a napari 3-D shapes layer to VTK ``.vtp``."""
    from stem3d.io.export_3d import (
        ReconstructedCurve3D,
        ReconstructedNetwork3D,
        export_vtp,
    )

    curves = []
    for idx, shape in enumerate(data):
        arr = np.asarray(shape, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 2:
            continue
        xyz = arr[:, ::-1]  # napari (z, y, x) -> stem3d (x, y, z)
        curves.append(
            ReconstructedCurve3D(
                edge_id=f"shape_{idx:02d}",
                points=xyz,
                resolved_mask=np.ones(len(xyz), dtype=bool),
            )
        )
    net = ReconstructedNetwork3D(curves=tuple(curves), units="px")
    out = export_vtp(net, path)
    return [str(out)]


def open_in_napari(
    source: str | Path,
    *,
    pixel_size_nm: float | None = None,
    crystal_context_path: str | Path | None = None,
    run_event_loop: bool = True,
) -> Any:
    """Load a ``stem3d`` workflow run or session into a ``napari.Viewer``."""
    try:
        import napari
    except ImportError as exc:
        raise ImportError(
            "Opening stem3d data in napari requires installing napari: "
            "pip install 'napari[all]'"
        ) from exc

    path = Path(source).resolve()
    viewer = napari.Viewer(title=f"STEM3D — {path.name}")
    for data, meta, layer_type in read_napari_layers(
        path,
        pixel_size_nm=pixel_size_nm,
        crystal_context_path=crystal_context_path,
    ):
        getattr(viewer, f"add_{layer_type}")(data, **meta)

    if run_event_loop:
        napari.run()
    return viewer


__all__ = [
    "is_napari_available",
    "napari_get_reader",
    "open_in_napari",
    "read_napari_layers",
    "write_shapes_to_vtp",
]
