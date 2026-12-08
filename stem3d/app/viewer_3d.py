"""Hardware-accelerated interactive 3-D PyVista/VTK dislocation viewer.

Renders ``ReconstructedNetwork3D`` curves as shaded 3-D tubes colored by object
ID, curvature, Frenet torsion, resolved support, or layered conservative status,
with optional crystal-axis overlays and offscreen publication screenshot export.
``pyvista`` is lazy-imported so ``stem3d`` keeps a minimal core dependency set,
and pure VTK tube geometry construction (:func:`build_pyvista_tube_meshes`) is
separated from OpenGL rendering so it works cleanly in headless environments.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from stem3d.io.export_3d import (
    _STATUS_CODES,
    ReconstructedNetwork3D,
    _pointwise_frenet,
)

_PALETTE = (
    "#287fc0",
    "#cc7933",
    "#349b70",
    "#c85b8f",
    "#8b68bf",
    "#239c9c",
    "#cbb343",
    "#e05252",
)

VALID_COLOR_BY: tuple[str, ...] = (
    "edge_id",
    "curvature",
    "torsion",
    "character",
    "resolved",
    "status",
)


def _curve_character_angles(curve: Any, n_pts: int) -> np.ndarray | None:
    """Return pointwise character angles in degrees [0, 90] if certified, else ``None``."""
    raw = getattr(curve, "character_angle_deg", None)
    if raw is not None and len(raw) >= 2:
        arr = np.asarray(raw, dtype=np.float64)
        if len(arr) == n_pts - 1:
            arr = np.r_[arr, arr[0]]
        if len(arr) == n_pts and np.any(np.isfinite(arr) & (arr >= 0.0)):
            return arr
    b = getattr(curve, "burgers_vector", None)
    if getattr(curve, "burgers_certified", False) and b is not None:
        b_vec = np.asarray(b, dtype=np.float64)
        bn = float(np.linalg.norm(b_vec))
        if bn > 1e-12:
            b_u = b_vec / bn
            pts = np.asarray(curve.points, dtype=np.float64)
            if len(pts) == n_pts - 1:
                pts = np.vstack((pts, pts[0]))
            tang = np.gradient(pts, axis=0)
            tn = np.linalg.norm(tang, axis=1, keepdims=True)
            tang = np.divide(tang, np.maximum(tn, 1e-12))
            cos_a = np.clip(np.abs(tang @ b_u), 0.0, 1.0)
            return np.degrees(np.arccos(cos_a))
    return None


def is_pyvista_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("pyvista") is not None


def build_pyvista_tube_meshes(
    network: ReconstructedNetwork3D,
    *,
    tube_radius: float | None = None,
    show_unresolved: bool = True,
) -> list[dict[str, Any]]:
    """Build PyVista/VTK 3-D tube ``PolyData`` meshes without opening an OpenGL context."""
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError(
            "Building PyVista 3-D tube meshes requires 'pyvista': pip install pyvista"
        ) from exc

    all_pts = network.all_points(only_resolved=False)
    if len(all_pts):
        span = float(np.linalg.norm(np.ptp(all_pts, axis=0)))
        radius = (
            float(tube_radius) if tube_radius is not None else max(span * 0.0045, 0.35)
        )
    else:
        radius = 1.0

    def _polyline_mesh(pts: np.ndarray) -> Any:
        n = len(pts)
        lines = np.empty(n + 1, dtype=np.int64)
        lines[0] = n
        lines[1:] = np.arange(n, dtype=np.int64)
        return pv.PolyData(pts, lines=lines)

    records: list[dict[str, Any]] = []
    for idx, curve in enumerate(network.curves):
        color = _PALETTE[idx % len(_PALETTE)]
        pts = curve.points
        mask = curve.resolved_mask
        if curve.periodic and np.linalg.norm(pts[0] - pts[-1]) > 1e-10:
            pts = np.vstack((pts, pts[0]))
            mask = np.r_[mask, mask[0]]
        _, curv, tors = _pointwise_frenet(pts, periodic=curve.periodic)
        char_ang = _curve_character_angles(curve, len(pts))

        changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        resolved_runs = [
            slice(a, b) for a, b in zip(changes[::2], changes[1::2]) if b - a >= 2
        ]
        inv_changes = np.flatnonzero(np.diff(np.r_[False, ~mask, False]))
        unresolved_runs = [
            slice(a, b)
            for a, b in zip(inv_changes[::2], inv_changes[1::2])
            if b - a >= 2
        ]

        for r_idx, sl in enumerate(resolved_runs):
            seg = pts[sl]
            mesh = _polyline_mesh(seg)
            mesh.point_data["curvature"] = curv[sl]
            mesh.point_data["abs_torsion"] = np.abs(tors[sl])
            mesh.point_data["resolved"] = np.ones(len(seg), dtype=np.float64)
            mesh.point_data["status_code"] = np.full(
                len(seg), _STATUS_CODES.get(curve.overall_status, -2), dtype=np.float64
            )
            mesh.point_data["character_angle_deg"] = (
                char_ang[sl]
                if char_ang is not None
                else np.full(len(seg), -1.0, dtype=np.float64)
            )
            tube = mesh.tube(radius=radius, n_sides=16)
            records.append(
                {
                    "edge_id": curve.edge_id,
                    "resolved": True,
                    "has_character": char_ang is not None,
                    "color": color,
                    "label": curve.edge_id if r_idx == 0 else None,
                    "mesh": tube,
                }
            )

        if show_unresolved:
            for sl in unresolved_runs:
                seg = pts[sl]
                mesh = _polyline_mesh(seg)
                tube = mesh.tube(radius=radius * 0.45, n_sides=10)
                records.append(
                    {
                        "edge_id": curve.edge_id,
                        "resolved": False,
                        "color": color,
                        "label": None,
                        "mesh": tube,
                    }
                )
    return records


def build_pyvista_plotter(
    network: ReconstructedNetwork3D,
    *,
    color_by: str = "edge_id",
    tube_radius: float | None = None,
    show_unresolved: bool = True,
    crystal_context: Mapping[str, Any] | None = None,
    background: str = "#161a20",
    off_screen: bool = False,
    window_size: tuple[int, int] = (1200, 860),
) -> Any:
    """Create a configured ``pyvista.Plotter`` for a 3-D dislocation network."""
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError(
            "Interactive 3-D tube visualization requires 'pyvista': pip install pyvista"
        ) from exc

    if color_by not in VALID_COLOR_BY:
        raise ValueError(
            f"color_by must be one of {', '.join(VALID_COLOR_BY)}; got {color_by!r}"
        )

    plotter = pv.Plotter(off_screen=bool(off_screen), window_size=list(window_size))
    plotter.set_background(background)

    records = build_pyvista_tube_meshes(
        network, tube_radius=tube_radius, show_unresolved=show_unresolved
    )
    for rec in records:
        tube = rec["mesh"]
        if not rec["resolved"]:
            plotter.add_mesh(
                tube,
                color="#c85a6a" if color_by == "resolved" else rec["color"],
                opacity=0.35,
                style="wireframe",
            )
            continue
        if color_by == "edge_id":
            plotter.add_mesh(
                tube, color=rec["color"], smooth_shading=True, label=rec["label"]
            )
        elif color_by == "curvature":
            plotter.add_mesh(
                tube,
                scalars="curvature",
                cmap="viridis",
                smooth_shading=True,
                scalar_bar_args={"title": f"Curvature (1/{network.units})"},
            )
        elif color_by == "torsion":
            plotter.add_mesh(
                tube,
                scalars="abs_torsion",
                cmap="plasma",
                smooth_shading=True,
                scalar_bar_args={"title": f"|Torsion| (1/{network.units})"},
            )
        elif color_by == "character":
            if rec.get("has_character", False):
                plotter.add_mesh(
                    tube,
                    scalars="character_angle_deg",
                    cmap="coolwarm",
                    clim=(0.0, 90.0),
                    smooth_shading=True,
                    scalar_bar_args={
                        "title": "Character angle θ(b,u) [0°=screw, 90°=edge]"
                    },
                )
            else:
                plotter.add_mesh(
                    tube, color="#8a96a8", opacity=0.75, smooth_shading=True
                )
        elif color_by == "resolved":
            plotter.add_mesh(
                tube, color="#19b5a6", smooth_shading=True, label=rec["label"]
            )
        elif color_by == "status":
            plotter.add_mesh(
                tube,
                scalars="status_code",
                cmap="coolwarm",
                clim=(-3, 3),
                smooth_shading=True,
                scalar_bar_args={"title": "Conservative status code"},
            )

    all_pts = network.all_points(only_resolved=False)
    if crystal_context is not None and len(all_pts):
        origin = all_pts.mean(axis=0)
        axis_len = max(float(np.linalg.norm(np.ptp(all_pts, axis=0))) * 0.25, 10.0)
        rot = np.asarray(
            crystal_context.get("rotation_reference_to_crystal", np.eye(3)),
            dtype=np.float64,
        )
        labels = crystal_context.get("axis_labels", ["[100]", "[010]", "[001]"])
        axis_colors = ("#ff5555", "#55dd77", "#5599ff")
        for k in range(3):
            direction = (
                rot[k] if network.coordinate_frame == "reference_view" else np.eye(3)[k]
            )
            arrow = pv.Arrow(
                start=origin,
                direction=direction,
                scale=axis_len,
                tip_length=0.22,
                tip_radius=0.07,
                shaft_radius=0.025,
            )
            plotter.add_mesh(arrow, color=axis_colors[k])
            plotter.add_point_labels(
                [origin + direction * axis_len * 1.08],
                [str(labels[k])],
                text_color=axis_colors[k],
                font_size=14,
                shape=None,
                always_visible=True,
            )

    if color_by == "edge_id" and network.n_curves:
        plotter.add_legend(bcolor=(0.1, 0.12, 0.16), face="line")
    plotter.add_axes(
        xlabel=f"X ({network.units})",
        ylabel=f"Y ({network.units})",
        zlabel=f"Z ({network.units})",
    )
    plotter.show_bounds(
        grid="back",
        location="outer",
        color="#8a96a8",
        xtitle=f"X ({network.units})",
        ytitle=f"Y ({network.units})",
        ztitle=f"Z ({network.units})",
    )
    plotter.add_title(
        f"STEM3D Dislocation Network ({network.n_curves} curves, {network.units})",
        font_size=11,
        color="#e6ecf5",
    )
    return plotter


def show_network_3d(network: ReconstructedNetwork3D, **kwargs: Any) -> None:
    """Open an interactive PyVista 3-D window for a reconstructed network."""
    plotter = build_pyvista_plotter(network, off_screen=False, **kwargs)
    plotter.show()


def _build_matplotlib_3d_figure(
    network: ReconstructedNetwork3D,
    *,
    color_by: str = "edge_id",
    show_unresolved: bool = True,
    crystal_context: Mapping[str, Any] | None = None,
    figsize: tuple[float, float] = (9.2, 7.0),
    dpi: int = 150,
) -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    if color_by not in VALID_COLOR_BY:
        raise ValueError(
            f"color_by must be one of {', '.join(VALID_COLOR_BY)}; got {color_by!r}"
        )

    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    all_pts = network.all_points(only_resolved=False)
    lc_last = None

    for idx, curve in enumerate(network.curves):
        color = _PALETTE[idx % len(_PALETTE)]
        pts = curve.points
        mask = curve.resolved_mask
        if curve.periodic and np.linalg.norm(pts[0] - pts[-1]) > 1e-10:
            pts = np.vstack((pts, pts[0]))
            mask = np.r_[mask, mask[0]]
        _, curv, tors = _pointwise_frenet(pts, periodic=curve.periodic)
        char_ang = _curve_character_angles(curve, len(pts))

        changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for r_idx, (a, b) in enumerate(zip(changes[::2], changes[1::2])):
            if b - a < 2:
                continue
            seg = pts[a:b]
            if color_by in {"curvature", "torsion"}:
                vals = curv[a:b] if color_by == "curvature" else np.abs(tors[a:b])
                segs = np.stack([seg[:-1], seg[1:]], axis=1)
                lc = Line3DCollection(
                    segs,
                    cmap="viridis" if color_by == "curvature" else "plasma",
                    linewidth=2.4,
                    norm=plt.Normalize(0.0, 0.08 if color_by == "curvature" else 0.12),
                )
                lc.set_array(0.5 * (vals[:-1] + vals[1:]))
                ax.add_collection3d(lc)
                lc_last = lc
            elif color_by == "character":
                if char_ang is not None:
                    vals = char_ang[a:b]
                    segs = np.stack([seg[:-1], seg[1:]], axis=1)
                    lc = Line3DCollection(
                        segs,
                        cmap="coolwarm",
                        linewidth=2.6,
                        norm=plt.Normalize(0.0, 90.0),
                    )
                    lc.set_array(0.5 * (vals[:-1] + vals[1:]))
                    ax.add_collection3d(lc)
                    lc_last = lc
                else:
                    ax.plot(
                        seg[:, 0],
                        seg[:, 1],
                        seg[:, 2],
                        color="#8a96a8",
                        lw=1.9,
                        alpha=0.75,
                    )
            else:
                ax.plot(
                    seg[:, 0],
                    seg[:, 1],
                    seg[:, 2],
                    color="#19b5a6" if color_by == "resolved" else color,
                    lw=2.2,
                    label=curve.edge_id if r_idx == 0 else None,
                )

        if show_unresolved:
            inv = np.flatnonzero(np.diff(np.r_[False, ~mask, False]))
            for a, b in zip(inv[::2], inv[1::2]):
                if b - a >= 2:
                    seg = pts[a:b]
                    ax.plot(
                        seg[:, 0],
                        seg[:, 1],
                        seg[:, 2],
                        color=color,
                        ls="--",
                        lw=1.2,
                        alpha=0.55,
                    )

    if len(all_pts):
        lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
        span = np.maximum(hi - lo, 1.0)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(span)
    axis_names = (
        tuple(crystal_context.get("axis_labels", ("[100]", "[010]", "[001]")))
        if crystal_context is not None
        else ("X", "Y", "Z")
    )
    ax.set_xlabel(f"{axis_names[0]} ({network.units})")
    ax.set_ylabel(f"{axis_names[1]} ({network.units})")
    ax.set_zlabel(f"{axis_names[2]} ({network.units})")
    ax.set_title(
        f"STEM3D Dislocation Network ({network.n_curves} curves, {network.units})"
    )
    if color_by == "edge_id" and network.n_curves:
        ax.legend(loc="upper right", fontsize=8)
    elif lc_last is not None:
        if color_by == "curvature":
            lbl = f"Curvature κ (1/{network.units})"
        elif color_by == "torsion":
            lbl = f"|Frenet torsion| |τ| (1/{network.units})"
        else:
            lbl = "Character angle θ(b, u) [0°=screw, 90°=edge]"
        fig.colorbar(lc_last, ax=ax, shrink=0.58, pad=0.14, label=lbl)
    fig.subplots_adjust(left=0.04, right=0.90, bottom=0.06, top=0.92)
    return fig, ax


def _render_matplotlib_3d(
    network: ReconstructedNetwork3D,
    output_path: Path,
    *,
    color_by: str = "edge_id",
    show_unresolved: bool = True,
    crystal_context: Mapping[str, Any] | None = None,
    dpi: int = 180,
) -> Path:
    import matplotlib.pyplot as plt

    fig, _ = _build_matplotlib_3d_figure(
        network,
        color_by=color_by,
        show_unresolved=show_unresolved,
        crystal_context=crystal_context,
        dpi=dpi,
    )
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def export_turntable_gif(
    network: ReconstructedNetwork3D,
    output_gif: str | Path,
    *,
    color_by: str = "edge_id",
    n_frames: int = 36,
    fps: int = 12,
    elevation: float = 22.0,
    show_unresolved: bool = True,
    crystal_context: Mapping[str, Any] | None = None,
    dpi: int = 110,
) -> Path:
    """Render a headless 360° rotating 3-D turntable GIF for presentations & papers."""
    import io

    import matplotlib.pyplot as plt
    from PIL import Image

    out = Path(output_gif)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_count = max(4, int(n_frames))
    duration_ms = max(20, int(round(1000.0 / max(1, int(fps)))))

    fig, ax = _build_matplotlib_3d_figure(
        network,
        color_by=color_by,
        show_unresolved=show_unresolved,
        crystal_context=crystal_context,
        figsize=(6.8, 5.4),
        dpi=dpi,
    )
    pil_frames: list[Any] = []
    try:
        for idx in range(frames_count):
            azim = (360.0 * idx) / frames_count
            ax.view_init(elev=float(elevation), azim=azim)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi)
            buf.seek(0)
            pil_frames.append(Image.open(buf).convert("RGB"))
    finally:
        plt.close(fig)

    pil_frames[0].save(
        str(out),
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out


def render_network_3d_screenshot(
    network: ReconstructedNetwork3D,
    output_path: str | Path,
    *,
    backend: str = "pyvista",
    **kwargs: Any,
) -> Path:
    """Render an offscreen publication-quality 3-D figure (PNG/SVG/PDF via Matplotlib or PyVista)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if backend == "matplotlib" or out.suffix.lower() in {".svg", ".pdf"}:
        return _render_matplotlib_3d(
            network,
            out,
            color_by=kwargs.get("color_by", "edge_id"),
            show_unresolved=kwargs.get("show_unresolved", True),
            crystal_context=kwargs.get("crystal_context"),
            dpi=int(kwargs.get("dpi", 180)),
        )
    if backend == "pyvista":
        plotter = build_pyvista_plotter(network, off_screen=True, **kwargs)
        plotter.show(screenshot=str(out), auto_close=True)
        return out
    raise ValueError(f"unsupported screenshot backend: {backend!r}")


__all__ = [
    "VALID_COLOR_BY",
    "build_pyvista_plotter",
    "build_pyvista_tube_meshes",
    "export_turntable_gif",
    "is_pyvista_available",
    "render_network_3d_screenshot",
    "show_network_3d",
]
