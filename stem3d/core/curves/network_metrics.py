"""Materials-science 3-D dislocation network quantitative analysis and PoreSpy bridge.

Complements :mod:`stem3d.core.curves.material_metrics` and
:mod:`stem3d.core.curves.crystallographic_prior` with network-level metrics
inspired by ``PoreSpy``, ``VMTK``, ``Skan``, and ``VesselVio``:

* **Differential geometry (VMTK-style)**: arc length, chord length, tortuosity,
  Frenet-Serret curvature ``kappa(s)`` and torsion ``tau(s)`` (distinguishing
  planar glide from cross-slip / climb), SVD best-fit plane & planarity index.
* **Loop & habit-plane analysis**: signed loop vector area, equivalent radius,
  habit-plane normal, and optional crystallographic plane-family ranking across
  FCC, BCC, and HCP lattices.
* **3-D graph topology (Skan / VesselVio-style)**: node degree distribution,
  3-D junction bifurcation angles between incident tangents, curve-to-curve
  minimum 3-D separation matrix, and tangent orientation-tensor anisotropy.
* **Volumetric dislocation density with uncertainty propagation**: Monte Carlo
  confidence intervals incorporating pixel-size, foil-thickness, and pointwise
  3-D localization uncertainties; honestly reports ``UNCALIBRATED_PIXEL_UNITS``
  when physical scale is absent.
* **Multi-defect spatial coupling (PoreSpy bridge)**: 3-D Euclidean distance
  transform from segmented voids/precipitates to reconstructed dislocation lines
  to quantify pinning fractions and nearest-defect spacing.

All quantities operate strictly on resolved curve intervals (``resolved_mask``)
without bridging across unsupported extensions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import label as nd_label
from scipy.spatial import cKDTree

from stem3d.core.curves.crystallographic_prior import (
    SlipSystem,
    bcc_slip_systems,
    fcc_slip_systems,
    hcp_slip_systems,
)
from stem3d.core.curves.material_metrics import resample_curve_arclength
from stem3d.io.export_3d import ReconstructedCurve3D, ReconstructedNetwork3D


def _frenet_curvature_and_torsion(
    points: np.ndarray, *, periodic: bool = False, n_samples: int = 128
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute arc-length-resampled curvature and Frenet torsion."""
    pts = np.asarray(points, dtype=np.float64)
    if periodic and np.linalg.norm(pts[0] - pts[-1]) > 1e-10:
        pts_len = np.vstack((pts, pts[0]))
    else:
        pts_len = pts
    arc = float(np.linalg.norm(np.diff(pts_len, axis=0), axis=1).sum())
    if len(pts) < 4 or arc <= 1e-10:
        return arc, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    sampled = resample_curve_arclength(
        pts, n_samples=max(32, int(n_samples)), periodic=periodic
    )
    m = len(sampled)
    h = arc / (m if periodic else (m - 1))
    if periodic:
        d1 = (np.roll(sampled, -1, axis=0) - np.roll(sampled, 1, axis=0)) / (2.0 * h)
        d2 = (
            np.roll(sampled, -1, axis=0) - 2.0 * sampled + np.roll(sampled, 1, axis=0)
        ) / (h**2)
        d3 = (
            np.roll(sampled, -2, axis=0)
            - 2.0 * np.roll(sampled, -1, axis=0)
            + 2.0 * np.roll(sampled, 1, axis=0)
            - np.roll(sampled, 2, axis=0)
        ) / (2.0 * h**3)
    else:
        d1 = np.gradient(sampled, h, axis=0, edge_order=2)
        d2 = np.gradient(d1, h, axis=0, edge_order=2)
        d3 = np.gradient(d2, h, axis=0, edge_order=2)

    cross12 = np.cross(d1, d2)
    cross_norm = np.linalg.norm(cross12, axis=1)
    speed = np.linalg.norm(d1, axis=1)
    kappa = np.divide(
        cross_norm,
        speed**3,
        out=np.zeros(m, dtype=np.float64),
        where=speed > 1e-10,
    )
    triple = np.einsum("ij,ij->i", cross12, d3)
    # Trim boundary finite-difference artifacts on open curves.
    sl = slice(None) if periodic else slice(3, -3)
    k_int = kappa[sl]
    cn_int = cross_norm[sl]
    tr_int = triple[sl]
    # Torsion is only well-conditioned where curvature exceeds a small geometric floor.
    curv_floor = max(1e-6, 0.05 / max(arc, 1e-6))
    valid_tors = k_int >= curv_floor
    if np.any(valid_tors):
        tau = tr_int[valid_tors] / np.maximum(cn_int[valid_tors] ** 2, 1e-18)
    else:
        tau = np.empty(0, dtype=np.float64)
    return arc, k_int, tau


def _best_fit_plane(
    points: np.ndarray,
) -> tuple[tuple[float, float, float] | None, float | None, float | None]:
    """SVD best-fit plane: returns ``(unit_normal, rms_deviation, planarity_index)``."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return None, None, None
    centered = pts - pts.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if len(singular) < 3 or singular[0] <= 1e-10:
        return None, None, None
    normal = vt[-1]
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    # Canonical sign for deterministic output
    for comp in normal:
        if abs(comp) > 1e-9:
            if comp < 0:
                normal = -normal
            break
    signed_dist = centered @ normal
    rms_dev = float(np.sqrt(np.mean(signed_dist**2)))
    if singular[1] <= 1e-10:
        # Collinear (straight) line lies inside infinitely many planes -> trivially planar.
        planarity = 1.0
    else:
        planarity = float(np.clip(1.0 - singular[2] / singular[1], 0.0, 1.0))
    return (float(normal[0]), float(normal[1]), float(normal[2])), rms_dev, planarity


def _systems_for_lattice(
    lattice: str, c_over_a: float = 1.587
) -> tuple[SlipSystem, ...]:
    key = lattice.strip().lower()
    if key == "fcc":
        return fcc_slip_systems()
    if key == "bcc":
        return bcc_slip_systems()
    if key == "hcp":
        return hcp_slip_systems(c_over_a=c_over_a)
    raise ValueError(
        f"unsupported lattice {lattice!r}; expected 'fcc', 'bcc', or 'hcp'"
    )


def _rank_habit_planes(
    plane_normal_sample: Sequence[float],
    orientation_crystal_to_sample: np.ndarray,
    systems: Sequence[SlipSystem],
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    n_sample = np.asarray(plane_normal_sample, dtype=np.float64)
    n_sample = n_sample / max(float(np.linalg.norm(n_sample)), 1e-12)
    n_crystal = orientation_crystal_to_sample.T @ n_sample
    seen: dict[tuple[str, tuple[float, float, float]], float] = {}
    for sys in systems:
        n_sys = sys.plane_normal_unit
        ang = math.degrees(
            math.acos(float(np.clip(abs(np.dot(n_crystal, n_sys)), 0.0, 1.0)))
        )
        key = (
            sys.plane_family,
            tuple(round(float(v), 5) for v in sys.plane_normal_crystal),
        )
        if key not in seen or ang < seen[key]:
            seen[key] = ang
    ranked = sorted(seen.items(), key=lambda kv: (kv[1], kv[0][0], kv[0][1]))[
        : int(top_k)
    ]
    return [
        {
            "plane_family": fam,
            "plane_normal_crystal": list(vec),
            "misorientation_deg": float(ang),
        }
        for (fam, vec), ang in ranked
    ]


@dataclass(frozen=True)
class CurveNetworkMetrics:
    """Quantitative geometry metrics for a single reconstructed 3-D dislocation curve."""

    edge_id: str
    periodic: bool
    overall_status: str
    resolved_fraction: float
    n_resolved_runs: int
    supported_length: float
    chord_length: float | None
    tortuosity: float | None
    mean_curvature: float | None
    rms_curvature: float | None
    max_curvature: float | None
    mean_abs_torsion: float | None
    rms_torsion: float | None
    best_fit_plane_normal: tuple[float, float, float] | None
    rms_out_of_plane_deviation: float | None
    planarity_index: float | None
    glide_character_hint: str
    loop_vector_area: float | None = None
    equivalent_loop_radius: float | None = None
    loop_normal: tuple[float, float, float] | None = None
    top_habit_planes: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "periodic": self.periodic,
            "overall_status": self.overall_status,
            "resolved_fraction": self.resolved_fraction,
            "n_resolved_runs": self.n_resolved_runs,
            "supported_length": self.supported_length,
            "chord_length": self.chord_length,
            "tortuosity": self.tortuosity,
            "mean_curvature": self.mean_curvature,
            "rms_curvature": self.rms_curvature,
            "max_curvature": self.max_curvature,
            "mean_abs_torsion": self.mean_abs_torsion,
            "rms_torsion": self.rms_torsion,
            "best_fit_plane_normal": list(self.best_fit_plane_normal)
            if self.best_fit_plane_normal is not None
            else None,
            "rms_out_of_plane_deviation": self.rms_out_of_plane_deviation,
            "planarity_index": self.planarity_index,
            "glide_character_hint": self.glide_character_hint,
            "loop_vector_area": self.loop_vector_area,
            "equivalent_loop_radius": self.equivalent_loop_radius,
            "loop_normal": list(self.loop_normal)
            if self.loop_normal is not None
            else None,
            "top_habit_planes": list(self.top_habit_planes),
        }


def analyze_curve_geometry(
    curve: ReconstructedCurve3D,
    *,
    orientation_crystal_to_sample: np.ndarray | None = None,
    slip_systems: Sequence[SlipSystem] | None = None,
) -> CurveNetworkMetrics:
    """Compute VMTK/PoreSpy-style differential and planar metrics for one curve."""
    runs = curve.supported_runs()
    fully_closed = bool(curve.periodic and curve.resolved_mask.all())

    total_length = 0.0
    curv_chunks: list[np.ndarray] = []
    tors_chunks: list[np.ndarray] = []
    for seg in runs:
        is_closed_seg = fully_closed and len(runs) == 1
        arc, kappa, tau = _frenet_curvature_and_torsion(seg, periodic=is_closed_seg)
        total_length += arc
        if len(kappa):
            curv_chunks.append(kappa)
        if len(tau):
            tors_chunks.append(tau)

    all_curv = (
        np.concatenate(curv_chunks) if curv_chunks else np.empty(0, dtype=np.float64)
    )
    all_tors = (
        np.concatenate(tors_chunks) if tors_chunks else np.empty(0, dtype=np.float64)
    )

    chord = None
    tortuosity = None
    if not fully_closed and len(runs) == 1 and len(runs[0]) >= 2:
        chord = float(np.linalg.norm(runs[0][-1] - runs[0][0]))
        if chord > 1e-10:
            tortuosity = float(total_length / chord)

    resolved_pts = curve.points[curve.resolved_mask]
    plane_normal, rms_plane, planarity = _best_fit_plane(resolved_pts)
    if planarity is None:
        glide_hint = "insufficient_points"
    elif planarity >= 0.92:
        glide_hint = "planar_candidate"
    elif planarity >= 0.75:
        glide_hint = "moderately_nonplanar"
    else:
        glide_hint = "nonplanar_3d"

    loop_area = None
    loop_radius = None
    loop_norm = None
    if fully_closed and len(resolved_pts) >= 3:
        loop = (
            resolved_pts[:-1]
            if np.linalg.norm(resolved_pts[0] - resolved_pts[-1]) < 1e-10
            else resolved_pts
        )
        centered = loop - loop.mean(axis=0)
        area_vec = 0.5 * np.sum(
            np.cross(centered, np.roll(centered, -1, axis=0)), axis=0
        )
        area_mag = float(np.linalg.norm(area_vec))
        loop_area = area_mag
        loop_radius = float(math.sqrt(area_mag / math.pi)) if area_mag > 0 else 0.0
        if area_mag > 1e-12:
            ln = area_vec / area_mag
            loop_norm = (float(ln[0]), float(ln[1]), float(ln[2]))

    habit_planes: tuple[dict[str, Any], ...] = ()
    if (
        orientation_crystal_to_sample is not None
        and slip_systems
        and plane_normal is not None
    ):
        habit_planes = tuple(
            _rank_habit_planes(
                loop_norm if loop_norm is not None else plane_normal,
                orientation_crystal_to_sample,
                slip_systems,
            )
        )

    return CurveNetworkMetrics(
        edge_id=curve.edge_id,
        periodic=curve.periodic,
        overall_status=curve.overall_status,
        resolved_fraction=curve.resolved_fraction,
        n_resolved_runs=len(runs),
        supported_length=float(total_length),
        chord_length=chord,
        tortuosity=tortuosity,
        mean_curvature=float(np.mean(all_curv)) if len(all_curv) else None,
        rms_curvature=float(np.sqrt(np.mean(all_curv**2))) if len(all_curv) else None,
        max_curvature=float(np.max(all_curv)) if len(all_curv) else None,
        mean_abs_torsion=float(np.mean(np.abs(all_tors))) if len(all_tors) else None,
        rms_torsion=float(np.sqrt(np.mean(all_tors**2))) if len(all_tors) else None,
        best_fit_plane_normal=plane_normal,
        rms_out_of_plane_deviation=rms_plane,
        planarity_index=planarity,
        glide_character_hint=glide_hint,
        loop_vector_area=loop_area,
        equivalent_loop_radius=loop_radius,
        loop_normal=loop_norm,
        top_habit_planes=habit_planes,
    )


def _endpoint_tangent(pts: np.ndarray, *, at_start: bool) -> np.ndarray | None:
    """Compute outgoing unit tangent vector from a curve endpoint."""
    if len(pts) < 2:
        return None
    k = min(len(pts) - 1, 4)
    vec = (pts[k] - pts[0]) if at_start else (pts[-1 - k] - pts[-1])
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-12 else None


def _topology_and_junctions(
    network: ReconstructedNetwork3D, *, junction_tolerance: float = 1.5
) -> dict[str, Any]:
    """Extract node degree distribution and 3-D bifurcation angles at junctions."""
    # Group open endpoints by declared node_id first, then cluster geometric proximity.
    endpoints: list[dict[str, Any]] = []
    for curve in network.curves:
        if curve.periodic:
            continue
        pts = curve.points
        if len(pts) < 2:
            continue
        t_start = _endpoint_tangent(pts, at_start=True)
        t_end = _endpoint_tangent(pts, at_start=False)
        endpoints.append(
            {
                "edge_id": curve.edge_id,
                "end": "start",
                "declared_node": curve.start_node_id,
                "xyz": pts[0],
                "tangent": t_start,
            }
        )
        endpoints.append(
            {
                "edge_id": curve.edge_id,
                "end": "end",
                "declared_node": curve.end_node_id,
                "xyz": pts[-1],
                "tangent": t_end,
            }
        )

    n = len(endpoints)
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            same_declared = (
                endpoints[i]["declared_node"] is not None
                and endpoints[i]["declared_node"] == endpoints[j]["declared_node"]
            )
            near_geom = float(
                np.linalg.norm(endpoints[i]["xyz"] - endpoints[j]["xyz"])
            ) <= float(junction_tolerance)
            if same_declared or near_geom:
                parent[_find(i)] = _find(j)

    clusters: dict[int, list[dict[str, Any]]] = {}
    for i, ep in enumerate(endpoints):
        clusters.setdefault(_find(i), []).append(ep)

    degree_hist: dict[str, int] = {}
    junctions: list[dict[str, Any]] = []
    all_angles: list[float] = []
    for members in clusters.values():
        deg = len(members)
        degree_hist[str(deg)] = degree_hist.get(str(deg), 0) + 1
        if deg >= 2:
            center = np.mean([m["xyz"] for m in members], axis=0)
            pair_angles: list[dict[str, Any]] = []
            for a in range(deg):
                for b in range(a + 1, deg):
                    ta, tb = members[a]["tangent"], members[b]["tangent"]
                    if ta is None or tb is None:
                        continue
                    ang = math.degrees(
                        math.acos(float(np.clip(np.dot(ta, tb), -1.0, 1.0)))
                    )
                    all_angles.append(ang)
                    pair_angles.append(
                        {
                            "edge_a": members[a]["edge_id"],
                            "edge_b": members[b]["edge_id"],
                            "angle_deg": float(ang),
                        }
                    )
            junctions.append(
                {
                    "degree": deg,
                    "position": [float(v) for v in center],
                    "incident_edges": [m["edge_id"] for m in members],
                    "declared_nodes": sorted(
                        {
                            str(m["declared_node"])
                            for m in members
                            if m["declared_node"] is not None
                        }
                    ),
                    "pair_angles_deg": pair_angles,
                }
            )

    return {
        "n_open_curves": sum(not c.periodic for c in network.curves),
        "n_periodic_loops": sum(c.periodic for c in network.curves),
        "n_topological_nodes": len(clusters),
        "node_degree_distribution": degree_hist,
        "n_junctions_deg_ge_2": len(junctions),
        "junctions": junctions,
        "mean_junction_angle_deg": float(np.mean(all_angles)) if all_angles else None,
        "min_junction_angle_deg": float(np.min(all_angles)) if all_angles else None,
        "max_junction_angle_deg": float(np.max(all_angles)) if all_angles else None,
    }


def _curve_separation_and_anisotropy(network: ReconstructedNetwork3D) -> dict[str, Any]:
    """Compute pairwise 3-D minimum separations and line-tangent orientation tensor."""
    ids = [c.edge_id for c in network.curves]
    pts_by_curve = [c.points[c.resolved_mask] for c in network.curves]
    n = len(ids)
    pairwise: dict[str, dict[str, float]] = {eid: {} for eid in ids}
    nearest_dists: list[float] = []

    trees = [cKDTree(p) if len(p) else None for p in pts_by_curve]
    for i in range(n):
        best_i = math.inf
        for j in range(n):
            if i == j or trees[i] is None or trees[j] is None:
                continue
            d = float(np.min(trees[j].query(pts_by_curve[i])[0]))
            pairwise[ids[i]][ids[j]] = d
            if d < best_i:
                best_i = d
        if math.isfinite(best_i):
            nearest_dists.append(best_i)

    # Length-weighted tangent orientation tensor T = (1/L) sum_k ds_k * t_k (x) t_k
    tensor = np.zeros((3, 3), dtype=np.float64)
    total_w = 0.0
    for curve in network.curves:
        for seg in curve.supported_runs():
            if len(seg) < 2:
                continue
            diffs = np.diff(seg, axis=0)
            ds = np.linalg.norm(diffs, axis=1)
            valid = ds > 1e-12
            if not np.any(valid):
                continue
            t_hat = diffs[valid] / ds[valid, None]
            w = ds[valid]
            tensor += (t_hat * w[:, None]).T @ t_hat
            total_w += float(np.sum(w))

    if total_w > 1e-12:
        tensor /= total_w
        eigvals, eigvecs = np.linalg.eigh(tensor)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        anisotropy = float(1.0 - eigvals[2] / max(eigvals[0], 1e-12))
        principal_dir = [float(v) for v in eigvecs[:, 0]]
        eig_list = [float(v) for v in eigvals]
    else:
        anisotropy = None
        principal_dir = None
        eig_list = None

    return {
        "nearest_curve_separation_min": float(min(nearest_dists))
        if nearest_dists
        else None,
        "nearest_curve_separation_median": float(np.median(nearest_dists))
        if nearest_dists
        else None,
        "pairwise_minimum_separation": pairwise,
        "tangent_orientation_eigenvalues": eig_list,
        "tangent_principal_direction": principal_dir,
        "tangent_anisotropy_index": anisotropy,
    }


def _volumetric_density_with_uncertainty(
    network: ReconstructedNetwork3D,
    total_length: float,
    *,
    foil_thickness_nm: float | None = None,
    fov_area_nm2: float | None = None,
    volume_nm3: float | None = None,
    pixel_size_sigma_nm: float = 0.0,
    thickness_sigma_nm: float = 0.0,
    n_mc_draws: int = 512,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute volumetric dislocation density rho = L / V with Monte Carlo uncertainty."""
    if network.units != "nm" or network.pixel_size_nm is None:
        return {
            "calibration_status": "UNCALIBRATED_PIXEL_UNITS",
            "total_supported_length_px": float(total_length),
            "density_m_minus2": None,
            "density_cm_minus2": None,
            "claim_boundary": (
                "Physical pixel size is not calibrated; volumetric dislocation "
                "density in m^-2 cannot be certified without scale and foil thickness."
            ),
        }

    # Estimate volume from explicit volume_nm3 or fov_area_nm2 * foil_thickness_nm
    vol_nm3 = volume_nm3
    vol_source = "explicit_volume_nm3"
    if vol_nm3 is None and foil_thickness_nm is not None:
        if fov_area_nm2 is None:
            pts = network.all_points(only_resolved=True)
            if len(pts) >= 2:
                span = np.ptp(pts[:, :2], axis=0)
                fov_area_nm2 = float(max(span[0], 1e-6) * max(span[1], 1e-6))
                vol_source = "bounding_xy_times_foil_thickness"
        else:
            vol_source = "explicit_fov_area_times_foil_thickness"
        if fov_area_nm2 is not None:
            vol_nm3 = float(fov_area_nm2) * float(foil_thickness_nm)

    if vol_nm3 is None or vol_nm3 <= 0:
        return {
            "calibration_status": "SCALE_CALIBRATED_VOLUME_MISSING",
            "total_supported_length_nm": float(total_length),
            "density_m_minus2": None,
            "density_cm_minus2": None,
            "claim_boundary": (
                "Foil thickness or sampling volume is required to convert total "
                "dislocation length (nm) into volumetric density (m^-2)."
            ),
        }

    # 1 nm^-2 = 1e18 m^-2 = 1e14 cm^-2
    rho_nm2 = float(total_length) / float(vol_nm3)
    rho_m2 = rho_nm2 * 1e18
    rho_cm2 = rho_nm2 * 1e14

    ci_m2 = None
    sigma_m2 = None
    if (
        pixel_size_sigma_nm > 0
        or thickness_sigma_nm > 0
        or any(c.point_uncertainty is not None for c in network.curves)
    ):
        rng = np.random.default_rng(int(seed))
        px0 = float(network.pixel_size_nm)
        t0 = float(foil_thickness_nm) if foil_thickness_nm is not None else None
        draws = []
        for _ in range(max(32, int(n_mc_draws))):
            scale_factor = (
                max(1e-3, rng.normal(px0, pixel_size_sigma_nm) / px0)
                if pixel_size_sigma_nm > 0
                else 1.0
            )
            t_factor = (
                max(1e-3, rng.normal(t0, thickness_sigma_nm) / t0)
                if (t0 is not None and thickness_sigma_nm > 0)
                else 1.0
            )
            # Perturb curve points if pointwise uncertainty is attached
            len_draw = 0.0
            for c in network.curves:
                if c.point_uncertainty is not None:
                    noise = rng.normal(
                        0.0, c.point_uncertainty[:, None], size=c.points.shape
                    )
                    noisy = (c.points + noise) * scale_factor
                    tmp = ReconstructedCurve3D(
                        c.edge_id, noisy, c.resolved_mask, periodic=c.periodic
                    )
                    for seg in tmp.supported_runs():
                        len_draw += float(
                            np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()
                        )
                else:
                    for seg in c.supported_runs():
                        len_draw += (
                            float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
                            * scale_factor
                        )
            # Volume scales as scale_factor^2 * t_factor when using xy FOV * thickness,
            # or scale_factor^3 if volume derived isotropically.
            vol_draw = float(vol_nm3) * (scale_factor**2) * t_factor
            draws.append((len_draw / max(vol_draw, 1e-18)) * 1e18)
        arr = np.asarray(draws, dtype=np.float64)
        sigma_m2 = float(np.std(arr, ddof=1))
        lo, hi = np.percentile(arr, (2.5, 97.5))
        ci_m2 = [float(lo), float(hi)]

    return {
        "calibration_status": "CALIBRATED_ESTIMATE",
        "volume_source": vol_source,
        "volume_nm3": float(vol_nm3),
        "total_supported_length_nm": float(total_length),
        "density_nm_minus2": rho_nm2,
        "density_m_minus2": rho_m2,
        "density_cm_minus2": rho_cm2,
        "density_sigma_m_minus2": sigma_m2,
        "density_ci95_m_minus2": ci_m2,
    }


def analyze_dislocation_void_proximity(
    network: ReconstructedNetwork3D,
    void_mask_3d: np.ndarray,
    *,
    voxel_size: float | Sequence[float] = 1.0,
    origin_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    pinning_radius: float = 5.0,
    only_resolved: bool = True,
) -> dict[str, Any]:
    """Quantify 3-D spatial coupling between dislocations and voids/precipitates (PoreSpy bridge).

    Parameters
    ----------
    network:
        Reconstructed 3-D dislocation network in matching physical/pixel units.
    void_mask_3d:
        3-D boolean array indexed as ``(nx, ny, nz)`` where ``True`` marks void or
        precipitate voxels (e.g., segmented via ``PoreSpy`` or ``Tomviz``).
    voxel_size:
        Scalar or ``(dx, dy, dz)`` voxel spacing in ``network.units``.
    origin_xyz:
        World coordinates of voxel ``(0, 0, 0)``.
    pinning_radius:
        Threshold surface distance (in ``network.units``) used to compute the
        fraction of dislocation length potentially pinned by voids/precipitates.
    """
    mask = np.asarray(void_mask_3d, dtype=bool)
    if mask.ndim != 3:
        raise ValueError(f"void_mask_3d must be 3-D, got shape {mask.shape}")
    if np.ndim(voxel_size) == 0:
        spacing = np.full(3, float(voxel_size), dtype=np.float64)
    else:
        spacing = np.asarray(voxel_size, dtype=np.float64)
    if spacing.shape != (3,) or np.any(spacing <= 0):
        raise ValueError("voxel_size must be positive scalar or 3-vector")
    origin = np.asarray(origin_xyz, dtype=np.float64)
    if origin.shape != (3,):
        raise ValueError("origin_xyz must have shape (3,)")

    _, n_voids = nd_label(mask)
    porosity = float(np.mean(mask))
    if not np.any(mask):
        return {
            "n_voids": 0,
            "void_volume_fraction": 0.0,
            "pinning_radius": float(pinning_radius),
            "units": network.units,
            "per_curve": [],
            "network_pinned_length_fraction": 0.0,
            "network_min_distance": None,
            "network_mean_distance": None,
        }

    # Euclidean distance outside voids (0 inside voids)
    edt = distance_transform_edt(~mask, sampling=tuple(spacing.tolist()))
    shape = np.array(mask.shape, dtype=np.int64)

    per_curve: list[dict[str, Any]] = []
    total_len = 0.0
    total_pinned_len = 0.0
    all_dists: list[np.ndarray] = []

    for curve in network.curves:
        runs = curve.supported_runs() if only_resolved else [curve.points]
        curve_dists: list[np.ndarray] = []
        curve_len = 0.0
        curve_pinned = 0.0
        for seg in runs:
            if len(seg) < 2:
                continue
            ijk = np.rint((seg - origin[None, :]) / spacing[None, :]).astype(np.int64)
            inside = np.all((ijk >= 0) & (ijk < shape[None, :]), axis=1)
            if not np.any(inside):
                continue
            d_vals = np.full(len(seg), np.nan, dtype=np.float64)
            d_vals[inside] = edt[ijk[inside, 0], ijk[inside, 1], ijk[inside, 2]]
            curve_dists.append(d_vals[inside])

            seg_ds = np.linalg.norm(np.diff(seg, axis=0), axis=1)
            mid_d = 0.5 * (d_vals[:-1] + d_vals[1:])
            valid_edge = np.isfinite(mid_d)
            curve_len += float(np.sum(seg_ds[valid_edge]))
            curve_pinned += float(
                np.sum(seg_ds[valid_edge & (mid_d <= float(pinning_radius))])
            )

        flat = (
            np.concatenate(curve_dists)
            if curve_dists
            else np.empty(0, dtype=np.float64)
        )
        if len(flat):
            all_dists.append(flat)
        total_len += curve_len
        total_pinned_len += curve_pinned
        per_curve.append(
            {
                "edge_id": curve.edge_id,
                "evaluated_length": curve_len,
                "pinned_length": curve_pinned,
                "pinned_length_fraction": (curve_pinned / curve_len)
                if curve_len > 0
                else 0.0,
                "min_distance": float(np.min(flat)) if len(flat) else None,
                "mean_distance": float(np.mean(flat)) if len(flat) else None,
                "median_distance": float(np.median(flat)) if len(flat) else None,
            }
        )

    net_flat = np.concatenate(all_dists) if all_dists else np.empty(0, dtype=np.float64)
    return {
        "schema": "stem3d-dislocation-void-proximity-v1",
        "units": network.units,
        "n_voids": int(n_voids),
        "void_volume_fraction": porosity,
        "pinning_radius": float(pinning_radius),
        "network_evaluated_length": total_len,
        "network_pinned_length": total_pinned_len,
        "network_pinned_length_fraction": (total_pinned_len / total_len)
        if total_len > 0
        else 0.0,
        "network_min_distance": float(np.min(net_flat)) if len(net_flat) else None,
        "network_mean_distance": float(np.mean(net_flat)) if len(net_flat) else None,
        "network_median_distance": float(np.median(net_flat))
        if len(net_flat)
        else None,
        "per_curve": per_curve,
    }


def analyze_dislocation_network(
    network: ReconstructedNetwork3D,
    *,
    lattice: str | None = None,
    c_over_a: float = 1.587,
    orientation_crystal_to_sample: Sequence[Sequence[float]] | None = None,
    foil_thickness_nm: float | None = None,
    fov_area_nm2: float | None = None,
    volume_nm3: float | None = None,
    pixel_size_sigma_nm: float = 0.0,
    thickness_sigma_nm: float = 0.0,
    junction_tolerance: float = 1.5,
    void_mask_3d: np.ndarray | None = None,
    void_voxel_size: float | Sequence[float] = 1.0,
    void_origin_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    pinning_radius: float = 5.0,
) -> dict[str, Any]:
    """Run the full 3-D dislocation network quantitative analysis suite."""
    orient = (
        np.asarray(orientation_crystal_to_sample, dtype=np.float64)
        if orientation_crystal_to_sample is not None
        else None
    )
    systems = _systems_for_lattice(lattice, c_over_a=c_over_a) if lattice else None

    per_curve = [
        analyze_curve_geometry(
            curve,
            orientation_crystal_to_sample=orient,
            slip_systems=systems,
        )
        for curve in network.curves
    ]
    total_length = float(sum(c.supported_length for c in per_curve))
    tortuosities = [c.tortuosity for c in per_curve if c.tortuosity is not None]
    curvatures = [c.mean_curvature for c in per_curve if c.mean_curvature is not None]
    torsions = [c.mean_abs_torsion for c in per_curve if c.mean_abs_torsion is not None]
    planarities = [
        c.planarity_index for c in per_curve if c.planarity_index is not None
    ]

    topology = _topology_and_junctions(network, junction_tolerance=junction_tolerance)
    spatial = _curve_separation_and_anisotropy(network)
    density = _volumetric_density_with_uncertainty(
        network,
        total_length,
        foil_thickness_nm=foil_thickness_nm,
        fov_area_nm2=fov_area_nm2,
        volume_nm3=volume_nm3,
        pixel_size_sigma_nm=pixel_size_sigma_nm,
        thickness_sigma_nm=thickness_sigma_nm,
    )

    result: dict[str, Any] = {
        "schema": "stem3d-network-metrics-v1",
        "units": network.units,
        "coordinate_frame": network.coordinate_frame,
        "pixel_size_nm": network.pixel_size_nm,
        "lattice": lattice,
        "summary": {
            "n_curves": network.n_curves,
            "total_supported_length": total_length,
            "mean_tortuosity": float(np.mean(tortuosities)) if tortuosities else None,
            "mean_curvature": float(np.mean(curvatures)) if curvatures else None,
            "mean_abs_torsion": float(np.mean(torsions)) if torsions else None,
            "mean_planarity_index": float(np.mean(planarities))
            if planarities
            else None,
            "tangent_anisotropy_index": spatial["tangent_anisotropy_index"],
            "nearest_curve_separation_min": spatial["nearest_curve_separation_min"],
        },
        "density": density,
        "topology": topology,
        "spatial": spatial,
        "per_curve": [c.to_dict() for c in per_curve],
        "claim_boundary": (
            "All geometry metrics are integrated strictly over resolved sample "
            "intervals. Planarity and slip-plane rankings are geometric indicators "
            "and do not substitute for g.b diffraction-contrast certification."
        ),
    }

    if void_mask_3d is not None:
        result["void_proximity"] = analyze_dislocation_void_proximity(
            network,
            void_mask_3d,
            voxel_size=void_voxel_size,
            origin_xyz=void_origin_xyz,
            pinning_radius=pinning_radius,
        )
    return result


def format_network_metrics_markdown(report: Mapping[str, Any]) -> str:
    """Render a structured network-metrics dictionary into a readable Markdown report."""
    units = report.get("units", "px")
    summary = report.get("summary", {})
    density = report.get("density", {})
    topo = report.get("topology", {})

    def _fmt(val: Any, fmt: str = ".4g") -> str:
        if val is None:
            return "—"
        return format(float(val), fmt)

    lines = [
        "# 3-D Dislocation Network Quantitative Metrics",
        "",
        f"- **Units / Frame**: `{units}` / `{report.get('coordinate_frame', 'reference_view')}`",
        f"- **Curves analyzed**: {summary.get('n_curves', 0)} (open: {topo.get('n_open_curves', 0)}, periodic loops: {topo.get('n_periodic_loops', 0)})",
        f"- **Total supported length**: {_fmt(summary.get('total_supported_length'))} {units}",
        f"- **Mean tortuosity (open)**: {_fmt(summary.get('mean_tortuosity'))}",
        f"- **Mean curvature / |torsion|**: {_fmt(summary.get('mean_curvature'))} / {_fmt(summary.get('mean_abs_torsion'))} {units}⁻¹",
        f"- **Mean planarity index**: {_fmt(summary.get('mean_planarity_index'))} (1.0 = planar)",
        f"- **Tangent anisotropy index**: {_fmt(summary.get('tangent_anisotropy_index'))}",
        f"- **Min curve-to-curve 3-D separation**: {_fmt(summary.get('nearest_curve_separation_min'))} {units}",
        f"- **Density status**: `{density.get('calibration_status')}`",
    ]
    if density.get("density_m_minus2") is not None:
        rho_line = f"- **Volumetric density ρ**: `{density['density_m_minus2']:.3e} m⁻²` (`{density['density_cm_minus2']:.3e} cm⁻²`)"
        if density.get("density_ci95_m_minus2"):
            lo, hi = density["density_ci95_m_minus2"]
            rho_line += f" — 95% CI `[{lo:.3e}, {hi:.3e}] m⁻²`"
        lines.append(rho_line)

    lines.extend(
        [
            "",
            "## Per-Curve Summary",
            "",
            f"| Edge | Type | Resolved | Length ({units}) | Tortuosity | Mean κ ({units}⁻¹) | Mean |τ| ({units}⁻¹) | Planarity | Hint |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for c in report.get("per_curve", []):
        kind = "Loop" if c["periodic"] else "Open"
        lines.append(
            f"| `{c['edge_id']}` | {kind} | {c['resolved_fraction'] * 100:.1f}% | "
            f"{_fmt(c['supported_length'])} | {_fmt(c['tortuosity'])} | "
            f"{_fmt(c['mean_curvature'])} | {_fmt(c['mean_abs_torsion'])} | "
            f"{_fmt(c['planarity_index'])} | {c['glide_character_hint']} |"
        )

    if "void_proximity" in report:
        vp = report["void_proximity"]
        lines.extend(
            [
                "",
                "## Void / Precipitate Spatial Coupling",
                "",
                f"- **Voids detected**: {vp['n_voids']} (volume fraction: {vp['void_volume_fraction'] * 100:.2f}%)",
                f"- **Pinned length fraction (≤ {vp['pinning_radius']} {units})**: {vp['network_pinned_length_fraction'] * 100:.1f}%",
                f"- **Min / Median distance to void surface**: {_fmt(vp['network_min_distance'])} / {_fmt(vp['network_median_distance'])} {units}",
            ]
        )

    lines.extend(["", f"> *Claim boundary*: {report.get('claim_boundary', '')}", ""])
    return "\n".join(lines)


__all__ = [
    "CurveNetworkMetrics",
    "analyze_curve_geometry",
    "analyze_dislocation_network",
    "analyze_dislocation_void_proximity",
    "format_network_metrics_markdown",
]
