"""Unified 3-D reconstructed dislocation network model and standard scientific exporters.

Exports reconstructed curves from ``stem3d`` workflow runs, ``GraphResult`` objects,
or stereo ``PairResult`` objects into standard materials-science and 3-D
visualization formats without requiring any external binary or GPL dependency:

* **VTK XML PolyData (``.vtp``)**: ParaView, PyVista, and Tomviz compatible,
  preserving per-point ``resolved_mask``, ``arc_length``, ``curvature``,
  ``torsion``, and ``uncertainty_sigma`` scalars.
* **OVITO Crystal Analysis (``.ca``, version 6)**: Directly readable by OVITO's
  Dislocation Network importer alongside MD/DXA simulations. Uncertified Burgers
  vectors are written explicitly as ``(0, 0, 0)`` ("Other") rather than invented.
* **OpenDiS / ParaDiS topology (``.opendis.json`` & ``.data``)**: Node-segment
  network representation ready for discrete dislocation dynamics (DDD) inspection.
* **GraphML (``.graphml``)** and **SWC (``.swc``)**: Standard graph and tubular
  centerline formats for NetworkX, Skan, SNT, VesselVio, and napari-tracing.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

import numpy as np

from stem3d.core.curves.continuous_curve_graph import (
    GraphResult,
    GraphSpec,
    evaluate_edge,
)
from stem3d.core.curves.partial_image_routes import mask_runs
from stem3d.io.crystal_context import load_display_context, reference_to_crystal

_STATUS_CODES: dict[str, int] = {
    "CONFIRMED": 3,
    "PASS": 2,
    "PARTIAL": 1,
    "INCOMPLETE_ASSESSMENT": 0,
    "AMBIGUOUS_RECONSTRUCTION": -1,
    "UNASSESSED": -2,
    "FAILED": -3,
}

_LATTICE_STRUCTURE_ID: dict[str, int] = {
    "FCC": 1,
    "HCP": 2,
    "BCC": 3,
    "DIAMOND": 4,
    "HEX_DIAMOND": 5,
}


@dataclass(frozen=True)
class ReconstructedCurve3D:
    """One reconstructed 3-D dislocation curve with explicit support boundaries."""

    edge_id: str
    points: np.ndarray
    resolved_mask: np.ndarray
    periodic: bool = False
    start_node_id: str | None = None
    end_node_id: str | None = None
    overall_status: str = "UNASSESSED"
    layer_states: Mapping[str, str] = field(default_factory=dict)
    burgers_vector: tuple[float, float, float] | None = None
    burgers_certified: bool = False
    point_uncertainty: np.ndarray | None = None

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
            raise ValueError(f"curve {self.edge_id!r} points must have shape (N>=2, 3)")
        if not np.all(np.isfinite(pts)):
            raise ValueError(f"curve {self.edge_id!r} contains non-finite coordinates")
        mask = np.asarray(self.resolved_mask, dtype=bool)
        if mask.shape != (len(pts),):
            raise ValueError(f"curve {self.edge_id!r} resolved_mask length mismatch")
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "resolved_mask", mask)
        if self.point_uncertainty is not None:
            unc = np.asarray(self.point_uncertainty, dtype=np.float64)
            if unc.shape != (len(pts),):
                raise ValueError(
                    f"curve {self.edge_id!r} point_uncertainty length mismatch"
                )
            object.__setattr__(self, "point_uncertainty", unc)

    @property
    def resolved_fraction(self) -> float:
        return float(np.mean(self.resolved_mask)) if len(self.resolved_mask) else 0.0

    def supported_runs(self) -> list[np.ndarray]:
        """Return contiguous resolved coordinate runs of length >= 2."""
        runs = mask_runs(self.resolved_mask)
        if self.periodic and self.resolved_mask.all():
            pts = self.points
            if np.linalg.norm(pts[0] - pts[-1]) > 1e-10:
                pts = np.vstack((pts, pts[0]))
            return [pts]
        if (
            self.periodic
            and len(runs) > 1
            and self.resolved_mask[0]
            and self.resolved_mask[-1]
        ):
            merged = np.r_[runs[-1], runs[0]]
            runs = [merged, *runs[1:-1]]
        return [self.points[r] for r in runs if len(r) >= 2]


@dataclass(frozen=True)
class ReconstructedNetwork3D:
    """Collection of reconstructed 3-D curves with unit and coordinate provenance."""

    curves: tuple[ReconstructedCurve3D, ...]
    units: str = "px"
    coordinate_frame: str = "reference_view"
    pixel_size_nm: float | None = None
    source_path: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def n_curves(self) -> int:
        return len(self.curves)

    def all_points(self, *, only_resolved: bool = False) -> np.ndarray:
        chunks = []
        for curve in self.curves:
            pts = curve.points[curve.resolved_mask] if only_resolved else curve.points
            if len(pts):
                chunks.append(pts)
        if not chunks:
            return np.empty((0, 3), dtype=np.float64)
        return np.vstack(chunks)


def _pointwise_frenet(
    points: np.ndarray, *, periodic: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pointwise cumulative arc length, curvature, and Frenet torsion."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        zeros = np.zeros(n, dtype=np.float64)
        return zeros, zeros, zeros
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(ds)]
    if n < 4 or arc[-1] <= 1e-10:
        return arc, np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    # Use uniform parameter step scaled by mean spacing for stable derivatives.
    mean_ds = max(float(arc[-1]) / max(n - 1, 1), 1e-12)
    if periodic:
        # Remove duplicate closing point if present while differentiating
        closed_dup = np.linalg.norm(pts[0] - pts[-1]) <= 1e-10
        core = pts[:-1] if closed_dup else pts
        m = len(core)
        if m < 4:
            return arc, np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        step = max(float(arc[-1]) / m, 1e-12)
        d1 = (np.roll(core, -1, axis=0) - np.roll(core, 1, axis=0)) / (2.0 * step)
        d2 = (np.roll(core, -1, axis=0) - 2.0 * core + np.roll(core, 1, axis=0)) / (
            step**2
        )
        d3 = (
            np.roll(core, -2, axis=0)
            - 2.0 * np.roll(core, -1, axis=0)
            + 2.0 * np.roll(core, 1, axis=0)
            - np.roll(core, 2, axis=0)
        ) / (2.0 * step**3)
        if closed_dup:
            d1 = np.vstack((d1, d1[0]))
            d2 = np.vstack((d2, d2[0]))
            d3 = np.vstack((d3, d3[0]))
    else:
        d1 = np.gradient(pts, mean_ds, axis=0, edge_order=2)
        d2 = np.gradient(d1, mean_ds, axis=0, edge_order=2)
        d3 = np.gradient(d2, mean_ds, axis=0, edge_order=2)

    cross12 = np.cross(d1, d2)
    cross_norm = np.linalg.norm(cross12, axis=1)
    speed = np.linalg.norm(d1, axis=1)
    curvature = np.divide(
        cross_norm,
        speed**3,
        out=np.zeros(n, dtype=np.float64),
        where=speed > 1e-10,
    )
    triple = np.einsum("ij,ij->i", cross12, d3)
    cross_sq = cross_norm**2
    # Torsion is geometrically ill-defined where curvature approaches zero.
    torsion = np.divide(
        triple,
        cross_sq,
        out=np.zeros(n, dtype=np.float64),
        where=cross_sq > 1e-12,
    )
    return arc, curvature, torsion


def network_from_graph_result(
    graph: GraphSpec,
    result: GraphResult,
    *,
    n_samples: int = 201,
    pixel_size_nm: float | None = None,
    crystal_context: Mapping[str, Any] | None = None,
    layer_decisions: Mapping[str, Mapping[str, Any]] | None = None,
    source_path: str | None = None,
) -> ReconstructedNetwork3D:
    """Build a :class:`ReconstructedNetwork3D` from an in-memory ``GraphSpec`` and ``GraphResult``."""
    scale = 1.0 if pixel_size_nm is None else float(pixel_size_nm)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("pixel_size_nm must be positive when provided")
    s_grid = np.linspace(0.0, 1.0, int(n_samples))
    curves: list[ReconstructedCurve3D] = []
    for edge in graph.edges:
        eid = str(edge.edge_id)
        cp = result.edge_control_points.get(
            edge.edge_id, result.edge_control_points.get(eid)
        )
        if cp is None:
            continue
        xyz = np.asarray(evaluate_edge(cp, s_grid, edge.periodic), dtype=np.float64)
        if crystal_context is not None:
            xyz = reference_to_crystal(xyz, crystal_context)
        xyz = xyz * scale
        dec = (layer_decisions or {}).get(eid, {})
        layers = {
            k: str(v.get("state", "UNASSESSED"))
            for k, v in dec.get("layers", {}).items()
            if isinstance(v, Mapping)
        }
        curves.append(
            ReconstructedCurve3D(
                edge_id=eid,
                points=xyz,
                resolved_mask=np.ones(len(xyz), dtype=bool),
                periodic=bool(edge.periodic),
                start_node_id=str(edge.start_node_id)
                if edge.start_node_id is not None
                else None,
                end_node_id=str(edge.end_node_id)
                if edge.end_node_id is not None
                else None,
                overall_status=str(dec.get("overall_state", "UNASSESSED")),
                layer_states=layers,
            )
        )
    return ReconstructedNetwork3D(
        curves=tuple(curves),
        units="nm" if pixel_size_nm is not None else "px",
        coordinate_frame="crystal_display"
        if crystal_context is not None
        else "reference_view",
        pixel_size_nm=float(pixel_size_nm) if pixel_size_nm is not None else None,
        source_path=source_path,
        metadata={
            "certified_orientation": bool(
                crystal_context.get("certified_orientation", False)
            )
            if crystal_context
            else False,
            "calibrated_scale": pixel_size_nm is not None,
        },
    )


def network_from_pair_result(
    pair_result: Any,
    *,
    edge_id: str = "pair_dislocation",
    pixel_size_nm: float | None = None,
) -> ReconstructedNetwork3D:
    """Wrap a two-view :class:`stem3d.pipeline.PairResult` into a ``ReconstructedNetwork3D``."""
    pts3d = np.asarray(pair_result.pts3d, dtype=np.float64)
    if pts3d.ndim == 2 and pts3d.shape[0] == 3 and pts3d.shape[1] != 3:
        pts3d = pts3d.T
    elif pts3d.ndim == 2 and pts3d.shape[0] == 3 and pts3d.shape[1] == 3:
        pts3d = pts3d.T
    scale = 1.0 if pixel_size_nm is None else float(pixel_size_nm)
    if len(pts3d) < 2:
        return ReconstructedNetwork3D(curves=(), units="nm" if pixel_size_nm else "px")
    curve = ReconstructedCurve3D(
        edge_id=edge_id,
        points=pts3d * scale,
        resolved_mask=np.ones(len(pts3d), dtype=bool),
        periodic=False,
        overall_status="TWO_VIEW_STEREO",
    )
    return ReconstructedNetwork3D(
        curves=(curve,),
        units="nm" if pixel_size_nm is not None else "px",
        coordinate_frame="reference_view",
        pixel_size_nm=float(pixel_size_nm) if pixel_size_nm is not None else None,
    )


def load_reconstructed_network(
    source: str | Path,
    *,
    n_samples: int = 201,
    pixel_size_nm: float | None = None,
    crystal_context_path: str | Path | None = None,
) -> ReconstructedNetwork3D:
    """Load a reconstructed 3-D dislocation network from a workflow directory or session JSON.

    Supports:
    * A finished workflow directory containing ``workflow_run.json`` (integrates
      both full-integration components and stage-02 partial supported geometries
      with their explicit ``resolved_mask`` and ``layered_decisions.json``);
    * A direct path to ``workflow_run.json``;
    * A version-2 solved session JSON (e.g. ``01_integration/reconstruction_session.json``).
    """
    path = Path(source).resolve()
    crystal_ctx = (
        load_display_context(crystal_context_path) if crystal_context_path else None
    )
    scale = 1.0 if pixel_size_nm is None else float(pixel_size_nm)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("pixel_size_nm must be positive when provided")

    if path.is_file() and path.name == "workflow_run.json":
        run_dir = path.parent
    elif path.is_dir() and (path / "workflow_run.json").is_file():
        run_dir = path
    elif path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        result_block = raw.get("result")
        if not result_block or not result_block.get("edge_control_points"):
            raise ValueError(
                f"session file {path} does not contain fitted 3-D control points"
            )
        # Build lightweight GraphResult-compatible shim
        s_grid = np.linspace(0.0, 1.0, int(n_samples))
        curves = []
        for edge in raw.get("edges", []):
            eid = str(edge["edge_id"])
            cp = result_block["edge_control_points"].get(eid)
            if cp is None:
                continue
            xyz = np.asarray(
                evaluate_edge(cp, s_grid, bool(edge.get("periodic", False))),
                dtype=np.float64,
            )
            if crystal_ctx is not None:
                xyz = reference_to_crystal(xyz, crystal_ctx)
            curves.append(
                ReconstructedCurve3D(
                    edge_id=eid,
                    points=xyz * scale,
                    resolved_mask=np.ones(len(xyz), dtype=bool),
                    periodic=bool(edge.get("periodic", False)),
                    start_node_id=str(edge.get("start_node_id"))
                    if edge.get("start_node_id") is not None
                    else None,
                    end_node_id=str(edge.get("end_node_id"))
                    if edge.get("end_node_id") is not None
                    else None,
                    overall_status=str(
                        result_block.get("geometry_status", "UNASSESSED")
                    ),
                )
            )
        return ReconstructedNetwork3D(
            curves=tuple(curves),
            units="nm" if pixel_size_nm is not None else "px",
            coordinate_frame="crystal_display"
            if crystal_ctx is not None
            else "reference_view",
            pixel_size_nm=float(pixel_size_nm) if pixel_size_nm is not None else None,
            source_path=str(path),
            metadata={"source_kind": "solved_session_json"},
        )
    else:
        raise FileNotFoundError(
            f"cannot locate workflow_run.json or solved session at {path}"
        )

    manifest = json.loads((run_dir / "workflow_run.json").read_text(encoding="utf-8"))
    decisions_path = run_dir / "02_decision" / "layered_decisions.json"
    decisions_by_edge: dict[str, dict[str, Any]] = {}
    if decisions_path.is_file():
        dec_data = json.loads(decisions_path.read_text(encoding="utf-8"))
        decisions_by_edge = {str(o["edge_id"]): o for o in dec_data.get("objects", [])}

    def _resolve_in_run(recorded: str | None) -> Path | None:
        if not recorded:
            return None
        p = Path(recorded)
        if p.is_file():
            return p
        rel = run_dir / p.parent.name / p.name
        return rel if rel.is_file() else None

    s_grid = np.linspace(0.0, 1.0, int(n_samples))
    curves: list[ReconstructedCurve3D] = []
    for comp in manifest.get("geometry_components", []):
        if comp.get("status") != "AVAILABLE_CONDITIONAL_GEOMETRY":
            continue
        eid = str(comp["edge_id"])
        periodic = bool(comp.get("periodic", False))
        session_file = _resolve_in_run(comp.get("geometry_source_session"))
        support_file = _resolve_in_run(comp.get("supported_geometry_source"))

        start_nid = None
        end_nid = None
        if session_file is not None:
            payload = json.loads(session_file.read_text(encoding="utf-8"))
            edge_rec = next(
                (e for e in payload.get("edges", []) if str(e["edge_id"]) == eid),
                None,
            )
            if edge_rec is not None:
                start_nid = (
                    str(edge_rec.get("start_node_id"))
                    if edge_rec.get("start_node_id") is not None
                    else None
                )
                end_nid = (
                    str(edge_rec.get("end_node_id"))
                    if edge_rec.get("end_node_id") is not None
                    else None
                )
        else:
            payload = {}

        if support_file is not None:
            sup_data = json.loads(support_file.read_text(encoding="utf-8"))
            sup_edges = sup_data.get("edges", [])
            if sup_edges:
                xyz = np.asarray(sup_edges[0]["curve3d"], dtype=np.float64)
                resolved = np.asarray(sup_edges[0]["resolved_mask"], dtype=bool)
            else:
                continue
        elif session_file is not None:
            cp = payload.get("result", {}).get("edge_control_points", {}).get(eid)
            if cp is None:
                continue
            xyz = np.asarray(evaluate_edge(cp, s_grid, periodic), dtype=np.float64)
            resolved = np.ones(len(xyz), dtype=bool)
        else:
            continue

        if crystal_ctx is not None:
            xyz = reference_to_crystal(xyz, crystal_ctx)
        xyz = xyz * scale

        dec = decisions_by_edge.get(eid, {})
        layer_states = {
            k: str(v.get("state", "UNASSESSED"))
            for k, v in dec.get("layers", {}).items()
            if isinstance(v, Mapping)
        }
        curves.append(
            ReconstructedCurve3D(
                edge_id=eid,
                points=xyz,
                resolved_mask=resolved,
                periodic=periodic,
                start_node_id=start_nid,
                end_node_id=end_nid,
                overall_status=str(dec.get("overall_state", "UNASSESSED")),
                layer_states=layer_states,
            )
        )

    return ReconstructedNetwork3D(
        curves=tuple(curves),
        units="nm" if pixel_size_nm is not None else "px",
        coordinate_frame="crystal_display"
        if crystal_ctx is not None
        else "reference_view",
        pixel_size_nm=float(pixel_size_nm) if pixel_size_nm is not None else None,
        source_path=str(run_dir),
        metadata={
            "source_kind": "mo_workflow_run",
            "certified_orientation": bool(
                crystal_ctx.get("certified_orientation", False)
            )
            if crystal_ctx
            else False,
            "calibrated_scale": pixel_size_nm is not None,
        },
    )


def _format_floats(values: Sequence[float] | np.ndarray) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def export_vtp(
    network: ReconstructedNetwork3D,
    path: str | Path,
    *,
    only_resolved: bool = False,
) -> Path:
    """Export the 3-D dislocation network to VTK XML PolyData (``.vtp``).

    Readable directly by ParaView, PyVista, and Tomviz.  Every polyline cell
    retains pointwise ``resolved_mask``, ``arc_length``, ``curvature``,
    ``torsion``, ``uncertainty_sigma``, and ``edge_index`` arrays plus cell-level
    ``periodic``, ``resolved_fraction``, and ``overall_status_code`` attributes.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    all_pts: list[np.ndarray] = []
    pt_resolved: list[np.ndarray] = []
    pt_arc: list[np.ndarray] = []
    pt_curv: list[np.ndarray] = []
    pt_tors: list[np.ndarray] = []
    pt_unc: list[np.ndarray] = []
    pt_edge_idx: list[np.ndarray] = []
    pt_char_angle: list[np.ndarray] = []

    connectivity: list[int] = []
    offsets: list[int] = []
    cell_edge_idx: list[int] = []
    cell_periodic: list[int] = []
    cell_status: list[int] = []
    cell_res_frac: list[float] = []

    pt_offset = 0
    for idx, curve in enumerate(network.curves):
        segments: list[tuple[np.ndarray, np.ndarray, np.ndarray | None, bool]] = []
        if only_resolved:
            for seg in curve.supported_runs():
                segments.append(
                    (
                        seg,
                        np.ones(len(seg), dtype=bool),
                        None,
                        bool(curve.periodic and curve.resolved_mask.all()),
                    )
                )
        else:
            pts = curve.points
            mask = curve.resolved_mask
            unc = curve.point_uncertainty
            if curve.periodic and np.linalg.norm(pts[0] - pts[-1]) > 1e-10:
                pts = np.vstack((pts, pts[0]))
                mask = np.r_[mask, mask[0]]
                unc = np.r_[unc, unc[0]] if unc is not None else None
            segments.append((pts, mask, unc, curve.periodic))

        for seg_pts, seg_mask, seg_unc, seg_periodic in segments:
            n = len(seg_pts)
            if n < 2:
                continue
            arc, curv, tors = _pointwise_frenet(seg_pts, periodic=seg_periodic)
            all_pts.append(seg_pts)
            pt_resolved.append(seg_mask.astype(np.int32))
            pt_arc.append(arc)
            pt_curv.append(curv)
            pt_tors.append(tors)
            pt_unc.append(
                seg_unc if seg_unc is not None else np.full(n, np.nan, dtype=np.float64)
            )
            pt_edge_idx.append(np.full(n, idx, dtype=np.int32))
            if (
                curve.burgers_vector is not None
                and float(np.linalg.norm(curve.burgers_vector)) > 1e-12
            ):
                b_hat = np.asarray(curve.burgers_vector, dtype=np.float64)
                b_hat = b_hat / float(np.linalg.norm(b_hat))
                d1 = np.gradient(seg_pts, axis=0)
                dn = np.linalg.norm(d1, axis=1)
                ang = np.full(n, -1.0, dtype=np.float64)
                ok_d = dn > 1e-10
                if np.any(ok_d):
                    u_hat = d1[ok_d] / dn[ok_d, None]
                    ang[ok_d] = np.degrees(
                        np.arccos(np.clip(np.abs(u_hat @ b_hat), 0.0, 1.0))
                    )
                pt_char_angle.append(ang)
            else:
                pt_char_angle.append(np.full(n, -1.0, dtype=np.float64))

            connectivity.extend(range(pt_offset, pt_offset + n))
            pt_offset += n
            offsets.append(len(connectivity))

            cell_edge_idx.append(idx)
            cell_periodic.append(1 if curve.periodic else 0)
            cell_status.append(_STATUS_CODES.get(curve.overall_status, -2))
            cell_res_frac.append(curve.resolved_fraction)

    n_points = pt_offset
    n_lines = len(offsets)
    pts_flat = np.vstack(all_pts).ravel() if all_pts else np.empty(0, dtype=np.float64)
    res_flat = (
        np.concatenate(pt_resolved) if pt_resolved else np.empty(0, dtype=np.int32)
    )
    arc_flat = np.concatenate(pt_arc) if pt_arc else np.empty(0, dtype=np.float64)
    curv_flat = np.concatenate(pt_curv) if pt_curv else np.empty(0, dtype=np.float64)
    tors_flat = np.concatenate(pt_tors) if pt_tors else np.empty(0, dtype=np.float64)
    unc_flat = (
        np.nan_to_num(np.concatenate(pt_unc), nan=-1.0)
        if pt_unc
        else np.empty(0, dtype=np.float64)
    )
    eidx_flat = (
        np.concatenate(pt_edge_idx) if pt_edge_idx else np.empty(0, dtype=np.int32)
    )
    char_flat = (
        np.concatenate(pt_char_angle)
        if pt_char_angle
        else np.empty(0, dtype=np.float64)
    )

    edge_legend = ";".join(f"{i}:{c.edge_id}" for i, c in enumerate(network.curves))

    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">',
        f'  <!-- stem3d_units="{_xml_escape(network.units)}" stem3d_frame="{_xml_escape(network.coordinate_frame)}" stem3d_edge_legend="{_xml_escape(edge_legend)}" -->',
        "  <PolyData>",
        f'    <Piece NumberOfPoints="{n_points}" NumberOfVerts="0" NumberOfLines="{n_lines}" NumberOfStrips="0" NumberOfPolys="0">',
        '      <PointData Scalars="edge_index">',
        f'        <DataArray type="Int32" Name="edge_index" format="ascii">{" ".join(map(str, eidx_flat.tolist()))}</DataArray>',
        f'        <DataArray type="Int32" Name="resolved_mask" format="ascii">{" ".join(map(str, res_flat.tolist()))}</DataArray>',
        f'        <DataArray type="Float64" Name="arc_length" format="ascii">{_format_floats(arc_flat)}</DataArray>',
        f'        <DataArray type="Float64" Name="curvature" format="ascii">{_format_floats(curv_flat)}</DataArray>',
        f'        <DataArray type="Float64" Name="torsion" format="ascii">{_format_floats(tors_flat)}</DataArray>',
        f'        <DataArray type="Float64" Name="uncertainty_sigma" format="ascii">{_format_floats(unc_flat)}</DataArray>',
        f'        <DataArray type="Float64" Name="character_angle_deg" format="ascii">{_format_floats(char_flat)}</DataArray>',
        "      </PointData>",
        '      <CellData Scalars="edge_index">',
        f'        <DataArray type="Int32" Name="edge_index" format="ascii">{" ".join(map(str, cell_edge_idx))}</DataArray>',
        f'        <DataArray type="Int32" Name="periodic" format="ascii">{" ".join(map(str, cell_periodic))}</DataArray>',
        f'        <DataArray type="Int32" Name="overall_status_code" format="ascii">{" ".join(map(str, cell_status))}</DataArray>',
        f'        <DataArray type="Float64" Name="resolved_fraction" format="ascii">{_format_floats(cell_res_frac)}</DataArray>',
        "      </CellData>",
        "      <Points>",
        f'        <DataArray type="Float64" NumberOfComponents="3" format="ascii">{_format_floats(pts_flat)}</DataArray>',
        "      </Points>",
        "      <Lines>",
        f'        <DataArray type="Int64" Name="connectivity" format="ascii">{" ".join(map(str, connectivity))}</DataArray>',
        f'        <DataArray type="Int64" Name="offsets" format="ascii">{" ".join(map(str, offsets))}</DataArray>',
        "      </Lines>",
        "    </Piece>",
        "  </PolyData>",
        "</VTKFile>",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


_OVITO_CA_STRUCTURES = """CA_FILE_VERSION 6
CA_LIB_VERSION 0.0.0
STRUCTURE_TYPES 5
STRUCTURE_TYPE 1
NAME fcc
FULL_NAME FCC
COLOR 0.400000006 1.0 0.400000006
TYPE LATTICE
BURGERS_VECTOR_FAMILIES 6
BURGERS_VECTOR_FAMILY ID 0
Other
0.0 0.0 0.0
0.9 0.2 0.2
BURGERS_VECTOR_FAMILY ID 1
1/2<110> (Perfect)
0.5 0.5 0.0
0.2 0.2 1.0
BURGERS_VECTOR_FAMILY ID 2
1/6<112> (Shockley)
0.1666666667 0.1666666667 0.3333333433
0.0 1.0 0.0
BURGERS_VECTOR_FAMILY ID 3
1/6<110> (Stair-rod)
0.1666666667 0.1666666667 0.0
1.0 0.0 1.0
BURGERS_VECTOR_FAMILY ID 4
1/3<100> (Hirth)
0.3333333333 0.0 0.0
1.0 1.0 0.0
BURGERS_VECTOR_FAMILY ID 5
1/3<111> (Frank)
0.3333333333 0.3333333333 0.3333333333
0.0 1.0 1.0
END_STRUCTURE_TYPE
STRUCTURE_TYPE 2
NAME hcp
FULL_NAME HCP
COLOR 1.0 0.400000006 0.400000006
TYPE LATTICE
BURGERS_VECTOR_FAMILIES 6
BURGERS_VECTOR_FAMILY ID 0
Other
0.0 0.0 0.0
0.9 0.2 0.2
BURGERS_VECTOR_FAMILY ID 1
1/3<1-210>
0.7071067812 0.0 0.0
0.0 1.0 0.0
BURGERS_VECTOR_FAMILY ID 2
<0001>
0.0 0.0 1.1547005384
0.2 0.2 1.0
BURGERS_VECTOR_FAMILY ID 3
<1-100>
0.0 1.2247448714 0.0
1.0 0.0 1.0
BURGERS_VECTOR_FAMILY ID 4
1/3<1-100>
0.0 0.4082482905 0.0
1.0 0.5 0.0
BURGERS_VECTOR_FAMILY ID 5
1/3<1-213>
0.7071067812 0.0 1.1547005384
1.0 1.0 0.0
END_STRUCTURE_TYPE
STRUCTURE_TYPE 3
NAME bcc
FULL_NAME BCC
COLOR 0.400000006 0.400000006 1.0
TYPE LATTICE
BURGERS_VECTOR_FAMILIES 4
BURGERS_VECTOR_FAMILY ID 0
Other
0.0 0.0 0.0
0.9 0.2 0.2
BURGERS_VECTOR_FAMILY ID 1
1/2<111>
0.5 0.5 0.5
0.0 1.0 0.0
BURGERS_VECTOR_FAMILY ID 2
<100>
1.0 0.0 0.0
1.0 0.3000000119 0.8000000119
BURGERS_VECTOR_FAMILY ID 3
<110>
1.0 1.0 0.0
0.2 0.5 1.0
END_STRUCTURE_TYPE
STRUCTURE_TYPE 4
NAME diamond
FULL_NAME Cubic diamond
COLOR 0.0745098069 0.6274510026 0.9960784316
TYPE LATTICE
BURGERS_VECTOR_FAMILIES 5
BURGERS_VECTOR_FAMILY ID 0
Other
0.0 0.0 0.0
0.9 0.2 0.2
BURGERS_VECTOR_FAMILY ID 1
1/2<110>
0.5 0.5 0.0
0.2 0.2 1.0
BURGERS_VECTOR_FAMILY ID 2
1/6<112>
0.1666666667 0.1666666667 0.3333333333
0.0 1.0 0.0
BURGERS_VECTOR_FAMILY ID 3
1/6<110>
0.1666666667 0.1666666667 0.0
1.0 0.0 1.0
BURGERS_VECTOR_FAMILY ID 4
1/3<111>
0.3333333333 0.3333333333 0.3333333333
0.0 1.0 1.0
END_STRUCTURE_TYPE
STRUCTURE_TYPE 5
NAME hex_diamond
FULL_NAME Hexagonal diamond
COLOR 0.9960784316 0.5372549295 0.0
TYPE LATTICE
BURGERS_VECTOR_FAMILIES 5
BURGERS_VECTOR_FAMILY ID 0
Other
0.0 0.0 0.0
0.9 0.2 0.2
BURGERS_VECTOR_FAMILY ID 1
1/3<1-210>
0.7071067812 0.0 0.0
0.0 1.0 0.0
BURGERS_VECTOR_FAMILY ID 2
<0001>
0.0 0.0 1.1547005384
0.2 0.2 1.0
BURGERS_VECTOR_FAMILY ID 3
<1-100>
0.0 1.2247448714 0.0
1.0 0.0 1.0
BURGERS_VECTOR_FAMILY ID 4
1/3<1-100>
0.0 0.4082482905 0.0
1.0 0.5 0.0
END_STRUCTURE_TYPE"""


def export_ovito_ca(
    network: ReconstructedNetwork3D,
    path: str | Path,
    *,
    lattice: str = "BCC",
    lattice_constant: float = 1.0,
    orientation_crystal_to_sample: Sequence[Sequence[float]] | None = None,
    burgers_map: Mapping[str, Sequence[float]] | None = None,
    only_resolved: bool = False,
    padding_fraction: float = 0.08,
) -> Path:
    """Export the 3-D dislocation network to OVITO Crystal Analysis (``.ca`` v6).

    When ``burgers_map`` does not assign a Burgers vector to an edge (and the
    curve itself carries none), ``(0, 0, 0)`` is written so OVITO classifies it
    honestly under family 0 ("Other") instead of fabricating a Burgers vector.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    struct_id = _LATTICE_STRUCTURE_ID.get(lattice.upper())
    if struct_id is None:
        raise ValueError(
            f"unsupported OVITO lattice {lattice!r}; expected {sorted(_LATTICE_STRUCTURE_ID)}"
        )
    if not math.isfinite(lattice_constant) or lattice_constant <= 0:
        raise ValueError("lattice_constant must be positive")

    segments: list[tuple[np.ndarray, tuple[float, float, float], bool]] = []
    for curve in network.curves:
        b_raw = (
            burgers_map[curve.edge_id]
            if burgers_map and curve.edge_id in burgers_map
            else curve.burgers_vector
        )
        b_vec = (
            (float(b_raw[0]), float(b_raw[1]), float(b_raw[2]))
            if b_raw is not None
            else (0.0, 0.0, 0.0)
        )
        if only_resolved:
            runs = curve.supported_runs()
            for r in runs:
                is_closed = bool(curve.periodic and curve.resolved_mask.all())
                segments.append((r, b_vec, is_closed))
        else:
            pts = curve.points
            if curve.periodic and np.linalg.norm(pts[0] - pts[-1]) > 1e-10:
                pts = np.vstack((pts, pts[0]))
            segments.append((pts, b_vec, curve.periodic))

    if segments:
        stacked = np.vstack([s[0] for s in segments])
        lo = stacked.min(axis=0)
        hi = stacked.max(axis=0)
        span = np.maximum(hi - lo, 1.0)
        pad = span * float(padding_fraction)
        origin = lo - pad
        extents = span + 2.0 * pad
    else:
        origin = np.zeros(3, dtype=np.float64)
        extents = np.ones(3, dtype=np.float64) * 10.0

    orient = (
        np.eye(3, dtype=np.float64)
        if orientation_crystal_to_sample is None
        else np.asarray(orientation_crystal_to_sample, dtype=np.float64)
    )
    if orient.shape != (3, 3):
        raise ValueError("orientation_crystal_to_sample must have shape (3, 3)")
    orient_scaled = orient * float(lattice_constant)

    lines = [
        _OVITO_CA_STRUCTURES,
        f"SIMULATION_CELL_ORIGIN {origin[0]:.8g} {origin[1]:.8g} {origin[2]:.8g}",
        "SIMULATION_CELL_MATRIX",
        f"{extents[0]:.8g} 0.0 0.0",
        f"0.0 {extents[1]:.8g} 0.0",
        f"0.0 0.0 {extents[2]:.8g}",
        "PBC_FLAGS 0 0 0",
        "CLUSTERS 1",
        "CLUSTER 1",
        f"CLUSTER_STRUCTURE {struct_id}",
        "CLUSTER_ORIENTATION",
        f"{orient_scaled[0, 0]:.8g} {orient_scaled[0, 1]:.8g} {orient_scaled[0, 2]:.8g}",
        f"{orient_scaled[1, 0]:.8g} {orient_scaled[1, 1]:.8g} {orient_scaled[1, 2]:.8g}",
        f"{orient_scaled[2, 0]:.8g} {orient_scaled[2, 1]:.8g} {orient_scaled[2, 2]:.8g}",
        "CLUSTER_COLOR 1.0 1.0 1.0",
        "CLUSTER_SIZE 1",
        "END_CLUSTER",
        "CLUSTER_TRANSITIONS 0",
        f"DISLOCATIONS {len(segments)}",
    ]

    for seg_id, (pts, b_vec, _is_closed) in enumerate(segments):
        lines.append(str(seg_id))
        lines.append(f"{b_vec[0]:.8g} {b_vec[1]:.8g} {b_vec[2]:.8g}")
        lines.append("1")  # cluster id
        lines.append(str(len(pts)))
        for p in pts:
            lines.append(f"{p[0]:.8g} {p[1]:.8g} {p[2]:.8g}")

    lines.append("DISLOCATION_JUNCTIONS")
    # OVITO CA v6 writes two lines per segment (forward node, backward node) as
    # ``<target_is_forward> <target_segment_id>``. A closed loop links its forward
    # end to its own backward end (0 seg) and backward end to forward end (1 seg);
    # an open segment terminates at itself on each end (1 seg, then 0 seg).
    for seg_id, (_pts, _b_vec, is_closed) in enumerate(segments):
        if is_closed:
            lines.append(f"0 {seg_id}")
            lines.append(f"1 {seg_id}")
        else:
            lines.append(f"1 {seg_id}")
            lines.append(f"0 {seg_id}")

    lines.append("DEFECT_MESH_VERTICES 0")
    lines.append("DEFECT_MESH_FACETS 0")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_opendis(
    network: ReconstructedNetwork3D,
    path: str | Path,
    *,
    burgers_map: Mapping[str, Sequence[float]] | None = None,
    only_resolved: bool = False,
    subsample_step: int = 1,
) -> Path:
    """Export node-segment topology compatible with OpenDiS / PyDiS workflows (JSON)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    step = max(1, int(subsample_step))

    nodes: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    node_id_by_key: dict[str, int] = {}

    def _add_node(
        xyz: np.ndarray, *, tag: str | None = None, constraint: int = 0
    ) -> int:
        if tag is not None and tag in node_id_by_key:
            return node_id_by_key[tag]
        nid = len(nodes)
        nodes.append(
            {
                "id": nid,
                "tag": tag,
                "position": [float(xyz[0]), float(xyz[1]), float(xyz[2])],
                "constraint": constraint,
            }
        )
        if tag is not None:
            node_id_by_key[tag] = nid
        return nid

    for curve in network.curves:
        b_raw = (
            burgers_map[curve.edge_id]
            if burgers_map and curve.edge_id in burgers_map
            else curve.burgers_vector
        )
        b_vec = (
            [float(b_raw[0]), float(b_raw[1]), float(b_raw[2])]
            if b_raw is not None
            else [0.0, 0.0, 0.0]
        )
        b_cert = bool(
            (burgers_map and curve.edge_id in burgers_map) or curve.burgers_certified
        )

        runs = curve.supported_runs() if only_resolved else [curve.points]
        for run_idx, raw_pts in enumerate(runs):
            if len(raw_pts) < 2:
                continue
            indices = list(range(0, len(raw_pts) - 1, step)) + [len(raw_pts) - 1]
            pts = raw_pts[indices]
            is_full_closed = bool(
                curve.periodic and (not only_resolved or curve.resolved_mask.all())
            )
            if (
                is_full_closed
                and np.linalg.norm(pts[0] - pts[-1]) <= 1e-10
                and len(pts) > 2
            ):
                pts = pts[:-1]

            node_ids = []
            for k, p in enumerate(pts):
                tag = None
                if not is_full_closed and len(runs) == 1:
                    if k == 0 and curve.start_node_id is not None:
                        tag = f"declared:{curve.start_node_id}"
                    elif k == len(pts) - 1 and curve.end_node_id is not None:
                        tag = f"declared:{curve.end_node_id}"
                constraint = 7 if (not is_full_closed and k in {0, len(pts) - 1}) else 0
                node_ids.append(_add_node(p, tag=tag, constraint=constraint))

            pairs = list(zip(node_ids[:-1], node_ids[1:]))
            if is_full_closed and len(node_ids) >= 3:
                pairs.append((node_ids[-1], node_ids[0]))
            for n1, n2 in pairs:
                segments.append(
                    {
                        "node1": n1,
                        "node2": n2,
                        "edge_id": curve.edge_id,
                        "run_index": run_idx,
                        "burgers_vector": b_vec,
                        "burgers_certified": b_cert,
                        "resolved_fraction": curve.resolved_fraction,
                        "overall_status": curve.overall_status,
                    }
                )

    all_pts = network.all_points(only_resolved=only_resolved)
    if len(all_pts):
        bounds = {
            "min": all_pts.min(axis=0).tolist(),
            "max": all_pts.max(axis=0).tolist(),
        }
    else:
        bounds = {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}

    payload = {
        "schema": "stem3d-opendis-topology-v1",
        "units": network.units,
        "coordinate_frame": network.coordinate_frame,
        "pixel_size_nm": network.pixel_size_nm,
        "only_resolved": bool(only_resolved),
        "bounds": bounds,
        "n_nodes": len(nodes),
        "n_segments": len(segments),
        "nodes": nodes,
        "segments": segments,
        "claim_boundary": (
            "Reconstructed 3-D curve topology exported for OpenDiS/PyDiS inspection. "
            "Burgers vectors default to [0, 0, 0] unless independently certified."
        ),
    }
    out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def export_graphml(network: ReconstructedNetwork3D, path: str | Path) -> Path:
    """Export coarse dislocation network topology (nodes & curves) to GraphML."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    graph_nodes: dict[str, tuple[float, float, float, str]] = {}
    graph_edges: list[dict[str, Any]] = []

    for curve in network.curves:
        arc, curv, tors = _pointwise_frenet(curve.points, periodic=curve.periodic)
        length = float(arc[-1]) if len(arc) else 0.0
        mean_curv = (
            float(np.mean(curv[curve.resolved_mask]))
            if np.any(curve.resolved_mask)
            else 0.0
        )
        mean_tors = (
            float(np.mean(np.abs(tors[curve.resolved_mask])))
            if np.any(curve.resolved_mask)
            else 0.0
        )

        if curve.periodic:
            nid = f"loop:{curve.edge_id}"
            centroid = curve.points.mean(axis=0)
            graph_nodes[nid] = (
                float(centroid[0]),
                float(centroid[1]),
                float(centroid[2]),
                "periodic_loop",
            )
            src, dst = nid, nid
        else:
            src = (
                f"node:{curve.start_node_id}"
                if curve.start_node_id
                else f"start:{curve.edge_id}"
            )
            dst = (
                f"node:{curve.end_node_id}"
                if curve.end_node_id
                else f"end:{curve.edge_id}"
            )
            p0, p1 = curve.points[0], curve.points[-1]
            graph_nodes.setdefault(
                src, (float(p0[0]), float(p0[1]), float(p0[2]), "endpoint")
            )
            graph_nodes.setdefault(
                dst, (float(p1[0]), float(p1[1]), float(p1[2]), "endpoint")
            )

        graph_edges.append(
            {
                "id": curve.edge_id,
                "source": src,
                "target": dst,
                "length": length,
                "periodic": curve.periodic,
                "resolved_fraction": curve.resolved_fraction,
                "overall_status": curve.overall_status,
                "mean_curvature": mean_curv,
                "mean_abs_torsion": mean_tors,
            }
        )

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="x" for="node" attr.name="x" attr.type="double"/>',
        '  <key id="y" for="node" attr.name="y" attr.type="double"/>',
        '  <key id="z" for="node" attr.name="z" attr.type="double"/>',
        '  <key id="kind" for="node" attr.name="kind" attr.type="string"/>',
        '  <key id="length" for="edge" attr.name="length" attr.type="double"/>',
        '  <key id="periodic" for="edge" attr.name="periodic" attr.type="boolean"/>',
        '  <key id="resolved_fraction" for="edge" attr.name="resolved_fraction" attr.type="double"/>',
        '  <key id="overall_status" for="edge" attr.name="overall_status" attr.type="string"/>',
        '  <key id="mean_curvature" for="edge" attr.name="mean_curvature" attr.type="double"/>',
        '  <key id="mean_abs_torsion" for="edge" attr.name="mean_abs_torsion" attr.type="double"/>',
        '  <graph id="stem3d_dislocations" edgedefault="undirected">',
    ]
    for nid, (x, y, z, kind) in graph_nodes.items():
        lines.append(f'    <node id="{_xml_escape(nid)}">')
        lines.append(f'      <data key="x">{x:.8g}</data>')
        lines.append(f'      <data key="y">{y:.8g}</data>')
        lines.append(f'      <data key="z">{z:.8g}</data>')
        lines.append(f'      <data key="kind">{_xml_escape(kind)}</data>')
        lines.append("    </node>")
    for e in graph_edges:
        lines.append(
            f'    <edge id="{_xml_escape(e["id"])}" source="{_xml_escape(e["source"])}" target="{_xml_escape(e["target"])}">'
        )
        lines.append(f'      <data key="length">{e["length"]:.8g}</data>')
        lines.append(
            f'      <data key="periodic">{"true" if e["periodic"] else "false"}</data>'
        )
        lines.append(
            f'      <data key="resolved_fraction">{e["resolved_fraction"]:.8g}</data>'
        )
        lines.append(
            f'      <data key="overall_status">{_xml_escape(e["overall_status"])}</data>'
        )
        lines.append(
            f'      <data key="mean_curvature">{e["mean_curvature"]:.8g}</data>'
        )
        lines.append(
            f'      <data key="mean_abs_torsion">{e["mean_abs_torsion"]:.8g}</data>'
        )
        lines.append("    </edge>")
    lines.append("  </graph>")
    lines.append("</graphml>")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_swc(
    network: ReconstructedNetwork3D,
    path: str | Path,
    *,
    default_radius: float = 1.0,
    only_resolved: bool = False,
) -> Path:
    """Export 3-D curves in standard SWC tubular centerline format (SNT / napari-tracing)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# stem3d SWC export (units={network.units}, frame={network.coordinate_frame})",
        "# id type x y z radius parent",
    ]
    sample_id = 1
    for curve_idx, curve in enumerate(network.curves):
        runs = curve.supported_runs() if only_resolved else [curve.points]
        type_id = 2 if curve.periodic else 3
        lines.append(
            f"# curve {curve_idx}: {curve.edge_id} (status={curve.overall_status})"
        )
        for seg in runs:
            parent = -1
            for pt in seg:
                lines.append(
                    f"{sample_id} {type_id} {pt[0]:.6g} {pt[1]:.6g} {pt[2]:.6g} {default_radius:.4g} {parent}"
                )
                parent = sample_id
                sample_id += 1
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_network(
    network: ReconstructedNetwork3D,
    output_dir: str | Path,
    *,
    formats: Sequence[str] = ("vtp", "ca", "opendis", "graphml", "swc"),
    stem: str = "dislocations",
    lattice: str = "BCC",
    lattice_constant: float = 1.0,
    burgers_map: Mapping[str, Sequence[float]] | None = None,
    only_resolved: bool = False,
) -> dict[str, Path]:
    """Export a ``ReconstructedNetwork3D`` to multiple formats in one call."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}
    for fmt in formats:
        key = fmt.strip().lower()
        if key == "vtp":
            exported[key] = export_vtp(
                network, root / f"{stem}.vtp", only_resolved=only_resolved
            )
        elif key == "ca":
            exported[key] = export_ovito_ca(
                network,
                root / f"{stem}.ca",
                lattice=lattice,
                lattice_constant=lattice_constant,
                burgers_map=burgers_map,
                only_resolved=only_resolved,
            )
        elif key == "opendis":
            exported[key] = export_opendis(
                network,
                root / f"{stem}.opendis.json",
                burgers_map=burgers_map,
                only_resolved=only_resolved,
            )
        elif key == "graphml":
            exported[key] = export_graphml(network, root / f"{stem}.graphml")
        elif key == "swc":
            exported[key] = export_swc(
                network, root / f"{stem}.swc", only_resolved=only_resolved
            )
        else:
            raise ValueError(f"unsupported export format: {fmt!r}")
    return exported


__all__ = [
    "ReconstructedCurve3D",
    "ReconstructedNetwork3D",
    "export_graphml",
    "export_network",
    "export_opendis",
    "export_ovito_ca",
    "export_swc",
    "export_vtp",
    "load_reconstructed_network",
    "network_from_graph_result",
    "network_from_pair_result",
]
