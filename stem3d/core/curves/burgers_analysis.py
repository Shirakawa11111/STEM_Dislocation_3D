"""Multi-beam g·b = 0 invisibility solver and 3-D dislocation character analysis.

Implements classical two-beam / multi-beam diffraction-contrast Burgers vector
determination for BCC, FCC, and HCP crystals alongside pointwise 3-D screw /
mixed / edge character analysis along reconstructed curves:

* **Exact reciprocal inner product** ``g · b`` in both 3-index cubic ``(h, k, l)``
  and 4-index hexagonal Miller-Bravais ``(h, k, i, l)`` conventions.
* **Residual edge contrast factor** ``m = (1/8) |g · (b × u)|`` when a 3-D line
  direction ``u`` (in crystal coordinates) is available, distinguishing pure
  screw extinction (``g · b = 0, m = 0``) from faint residual edge contrast
  (``g · b = 0, m > 0.08``).
* **Strict scientific certification**: returns ``CERTIFIED_UNIQUE`` only when
  observations uniquely determine ``±b`` with zero contradictions; otherwise
  reports ``AMBIGUOUS_MULTIPLE_CANDIDATES`` (together with recommended next
  distinguishing diffraction vectors ``g``) or ``INCONSISTENT_OBSERVATIONS``.
* **Pointwise 3-D character analysis**: computes acute angle
  ``alpha(s) = arccos(|b_hat · u_hat(s)|)`` along resolved segments, classifying
  screw (``<= 20°``), mixed (``20°–70°``), and edge (``>= 70°``) length fractions
  and local glide-plane normals ``b × u``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from stem3d.core.curves.crystallographic_prior import (
    _family,
    _hcp_unique_hkil,
    hcp_direction_to_cartesian,
    hcp_plane_to_cartesian,
)
from stem3d.io.export_3d import ReconstructedCurve3D, ReconstructedNetwork3D


@dataclass(frozen=True)
class BurgersCandidate:
    """One sign-canonical candidate Burgers vector ``±b`` in crystal coordinates."""

    label: str
    family: str
    lattice: str
    indices: tuple[int, ...]
    scale: float
    cartesian: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "family": self.family,
            "lattice": self.lattice,
            "indices": list(self.indices),
            "scale": self.scale,
            "cartesian": [round(float(x), 6) for x in self.cartesian],
        }


@dataclass(frozen=True)
class DiffractionObservation:
    """One two-beam / multi-beam diffraction contrast observation for a dislocation."""

    g_indices: tuple[int, ...]
    visibility: str  # "visible" | "invisible" | "weak"
    label: str = ""

    def __post_init__(self) -> None:
        vis = self.visibility.strip().lower()
        if vis not in {"visible", "invisible", "weak"}:
            raise ValueError(
                f"visibility must be 'visible', 'invisible', or 'weak', got {self.visibility!r}"
            )
        object.__setattr__(self, "visibility", vis)
        idx = tuple(int(x) for x in self.g_indices)
        if len(idx) not in {3, 4}:
            raise ValueError(
                f"g_indices must have length 3 (hkl) or 4 (hkil), got {idx}"
            )
        if len(idx) == 4 and idx[0] + idx[1] + idx[2] != 0:
            raise ValueError(f"4-index HCP g vector must satisfy h+k+i=0, got {idx}")
        if all(v == 0 for v in idx):
            raise ValueError("g_indices cannot be the zero vector")
        object.__setattr__(self, "g_indices", idx)


def _format_scaled_dir(indices: tuple[int, ...], scale: float) -> str:
    idx_str = " ".join(str(x) for x in indices)
    if abs(scale - 1.0) < 1e-9:
        return f"[{idx_str}]"
    if abs(scale - 0.5) < 1e-9:
        return f"1/2[{idx_str}]"
    if abs(scale - 1.0 / 3.0) < 1e-9:
        return f"1/3[{idx_str}]"
    if abs(scale - 1.0 / 6.0) < 1e-9:
        return f"1/6[{idx_str}]"
    return f"{scale:.3g}[{idx_str}]"


def candidate_burgers_vectors(
    lattice: str,
    *,
    c_over_a: float = 1.587,
    include_partials: bool = False,
) -> tuple[BurgersCandidate, ...]:
    """Enumerate sign-canonical physical Burgers vector candidates for BCC, FCC, or HCP."""
    lat = lattice.strip().lower()
    out: list[BurgersCandidate] = []
    if lat == "bcc":
        specs = [("1/2<111>", (1, 1, 1), 0.5), ("<100>", (1, 0, 0), 1.0)]
        if include_partials:
            specs.append(("<110>", (1, 1, 0), 1.0))
        for fam, seed, sc in specs:
            for vec in _family(seed):
                cart: tuple[float, float, float] = (
                    float(sc * vec[0]),
                    float(sc * vec[1]),
                    float(sc * vec[2]),
                )
                out.append(
                    BurgersCandidate(
                        label=_format_scaled_dir(vec, sc),
                        family=fam,
                        lattice="bcc",
                        indices=vec,
                        scale=sc,
                        cartesian=cart,
                    )
                )
        return tuple(out)

    if lat == "fcc":
        specs = [("1/2<110>", (1, 1, 0), 0.5)]
        if include_partials:
            specs.extend(
                [
                    ("1/6<112>", (1, 1, 2), 1.0 / 6.0),
                    ("1/3<111>", (1, 1, 1), 1.0 / 3.0),
                ]
            )
        for fam, seed, sc in specs:
            for vec in _family(seed):
                cart = (
                    float(sc * vec[0]),
                    float(sc * vec[1]),
                    float(sc * vec[2]),
                )
                out.append(
                    BurgersCandidate(
                        label=_format_scaled_dir(vec, sc),
                        family=fam,
                        lattice="fcc",
                        indices=vec,
                        scale=sc,
                        cartesian=cart,
                    )
                )
        return tuple(out)

    if lat == "hcp":
        hcp_specs = [
            ("1/3<11-20> (<a>)", (1, 1, -2, 0), 1.0 / 3.0),
            ("<0001> (<c>)", (0, 0, 0, 1), 1.0),
            ("1/3<11-23> (<c+a>)", (1, 1, -2, 3), 1.0 / 3.0),
        ]
        for fam, hcp_seed, sc in hcp_specs:
            for uvtw in _hcp_unique_hkil(hcp_seed):
                cart = hcp_direction_to_cartesian(uvtw, c_over_a=c_over_a, scale=sc)
                out.append(
                    BurgersCandidate(
                        label=_format_scaled_dir(uvtw, sc),
                        family=fam,
                        lattice="hcp",
                        indices=uvtw,
                        scale=sc,
                        cartesian=cart,
                    )
                )
        return tuple(out)

    raise ValueError(
        f"unsupported lattice {lattice!r}; expected 'bcc', 'fcc', or 'hcp'"
    )


def _g_to_cartesian(
    g_indices: tuple[int, ...], lattice: str, c_over_a: float
) -> np.ndarray:
    lat = lattice.strip().lower()
    if lat == "hcp":
        if len(g_indices) == 3:
            h, k, l_idx = g_indices
            hkil: tuple[int, int, int, int] = (h, k, -(h + k), l_idx)
        elif len(g_indices) == 4:
            hkil = (
                int(g_indices[0]),
                int(g_indices[1]),
                int(g_indices[2]),
                int(g_indices[3]),
            )
        else:
            raise ValueError(
                f"HCP lattice expects 3- or 4-index g-vector, got {g_indices}"
            )
        return np.asarray(
            hcp_plane_to_cartesian(hkil, c_over_a=c_over_a), dtype=np.float64
        )
    if len(g_indices) != 3:
        raise ValueError(
            f"cubic lattice {lattice!r} expects 3-index (h, k, l), got {g_indices}"
        )
    return np.asarray(g_indices, dtype=np.float64)


def compute_g_dot_b(
    g_indices: tuple[int, ...],
    candidate: BurgersCandidate,
    *,
    c_over_a: float = 1.587,
) -> float:
    """Compute exact reciprocal dot product ``g · b``."""
    g_cart = _g_to_cartesian(g_indices, candidate.lattice, c_over_a)
    b_cart = np.asarray(candidate.cartesian, dtype=np.float64)
    return float(np.dot(g_cart, b_cart))


def _default_probe_g_vectors(lattice: str) -> tuple[tuple[int, ...], ...]:
    lat = lattice.strip().lower()
    if lat == "bcc":
        return (
            (1, 1, 0),
            (1, -1, 0),
            (1, 0, 1),
            (1, 0, -1),
            (0, 1, 1),
            (0, 1, -1),
            (2, 0, 0),
            (0, 2, 0),
            (0, 0, 2),
            (1, 1, 2),
            (1, -1, 2),
            (2, 1, 1),
        )
    if lat == "fcc":
        return (
            (1, 1, 1),
            (-1, 1, 1),
            (1, -1, 1),
            (1, 1, -1),
            (2, 0, 0),
            (0, 2, 0),
            (0, 0, 2),
            (2, 2, 0),
            (2, -2, 0),
            (2, 0, 2),
            (0, 2, 2),
        )
    if lat == "hcp":
        return (
            (0, 0, 0, 2),
            (1, -1, 0, 0),
            (1, 0, -1, 0),
            (0, 1, -1, 0),
            (1, -1, 0, 1),
            (1, 0, -1, 1),
            (0, 1, -1, 1),
            (1, 1, -2, 0),
            (2, -1, -1, 0),
            (1, -2, 1, 0),
        )
    return ()


def solve_burgers_invisibility(
    observations: Sequence[DiffractionObservation],
    lattice: str,
    *,
    c_over_a: float = 1.587,
    line_direction_crystal: Sequence[float] | None = None,
    include_partials: bool = False,
    zero_tol: float = 1e-6,
    weak_gb_threshold: float = 0.55,
    residual_edge_threshold: float = 0.08,
) -> dict[str, Any]:
    """Solve candidate Burgers vectors ``±b`` from multi-beam diffraction contrast.

    Returns a structured certification report with explicit ``status``:
    ``CERTIFIED_UNIQUE``, ``AMBIGUOUS_MULTIPLE_CANDIDATES``,
    ``INCONSISTENT_OBSERVATIONS``, or ``NO_OBSERVATIONS``.
    """
    if not observations:
        return {
            "status": "NO_OBSERVATIONS",
            "lattice": lattice.lower(),
            "certified_burgers": None,
            "n_consistent_candidates": 0,
            "consistent_candidates": [],
            "recommended_next_g": [],
        }

    candidates = candidate_burgers_vectors(
        lattice, c_over_a=c_over_a, include_partials=include_partials
    )
    u_hat: np.ndarray | None = None
    if line_direction_crystal is not None:
        u_vec = np.asarray(line_direction_crystal, dtype=np.float64)
        u_norm = float(np.linalg.norm(u_vec))
        if u_norm > 1e-12:
            u_hat = u_vec / u_norm

    evaluated: list[dict[str, Any]] = []
    consistent: list[BurgersCandidate] = []

    for cand in candidates:
        b_cart = np.asarray(cand.cartesian, dtype=np.float64)
        checks: list[dict[str, Any]] = []
        contradictions = 0
        n_extinct_hits = 0

        for obs in observations:
            g_cart = _g_to_cartesian(obs.g_indices, cand.lattice, c_over_a)
            gb = float(np.dot(g_cart, b_cart))
            abs_gb = abs(gb)
            m_res: float | None = None
            if u_hat is not None:
                m_res = float(abs(np.dot(g_cart, np.cross(b_cart, u_hat))) / 8.0)

            if obs.visibility == "invisible":
                ok = abs_gb <= zero_tol
                if ok:
                    n_extinct_hits += 1
            elif obs.visibility == "visible":
                ok = abs_gb > zero_tol
            else:  # "weak": either g·b=0 with edge residual contrast, or partial |g·b|<=weak_gb_threshold
                if abs_gb <= zero_tol:
                    ok = (
                        True
                        if m_res is None
                        else (m_res >= residual_edge_threshold * 0.5)
                    )
                else:
                    ok = abs_gb <= weak_gb_threshold

            if not ok:
                contradictions += 1
            checks.append(
                {
                    "g_indices": list(obs.g_indices),
                    "visibility": obs.visibility,
                    "g_dot_b": round(gb, 6),
                    "residual_m": round(m_res, 4) if m_res is not None else None,
                    "consistent": bool(ok),
                }
            )

        rec = {
            **cand.to_dict(),
            "n_contradictions": contradictions,
            "n_invisible_matches": n_extinct_hits,
            "checks": checks,
        }
        evaluated.append(rec)
        if contradictions == 0:
            consistent.append(cand)

    # Check linear independence of invisible g vectors for strict textbook certification
    inv_g_vecs = [
        _g_to_cartesian(o.g_indices, lattice, c_over_a)
        for o in observations
        if o.visibility == "invisible"
    ]
    inv_rank = (
        int(np.linalg.matrix_rank(np.vstack(inv_g_vecs), tol=1e-6)) if inv_g_vecs else 0
    )

    # Recommend next distinguishing diffraction vectors if >1 candidates survive
    recommended_next_g: list[dict[str, Any]] = []
    if len(consistent) > 1:
        used_g = {o.g_indices for o in observations}
        for g_probe in _default_probe_g_vectors(lattice):
            if g_probe in used_g:
                continue
            extinct_mask = [
                abs(compute_g_dot_b(g_probe, c, c_over_a=c_over_a)) <= zero_tol
                for c in consistent
            ]
            n_ext = sum(extinct_mask)
            if 0 < n_ext < len(consistent):
                # Prefer splits that divide remaining candidates most evenly
                balance = min(n_ext, len(consistent) - n_ext)
                recommended_next_g.append(
                    {
                        "g_indices": list(g_probe),
                        "extinct_candidates": [
                            c.label for c, fl in zip(consistent, extinct_mask) if fl
                        ],
                        "visible_candidates": [
                            c.label for c, fl in zip(consistent, extinct_mask) if not fl
                        ],
                        "split_balance": balance,
                    }
                )
        recommended_next_g.sort(
            key=lambda r: (-r["split_balance"], tuple(abs(x) for x in r["g_indices"]))
        )
        recommended_next_g = recommended_next_g[:5]

    if len(consistent) == 0:
        status = "INCONSISTENT_OBSERVATIONS"
        certified = None
    elif len(consistent) == 1:
        status = "CERTIFIED_UNIQUE"
        certified = consistent[0].to_dict()
    else:
        status = "AMBIGUOUS_MULTIPLE_CANDIDATES"
        certified = None

    return {
        "status": status,
        "lattice": lattice.lower(),
        "c_over_a": float(c_over_a) if lattice.lower() == "hcp" else None,
        "n_observations": len(observations),
        "invisible_g_rank": inv_rank,
        "n_consistent_candidates": len(consistent),
        "certified_burgers": certified,
        "consistent_candidates": [c.to_dict() for c in consistent],
        "recommended_next_g": recommended_next_g,
        "all_candidates": evaluated,
        "claim_boundary": (
            "Burgers vector certification requires independent two-beam/multi-beam "
            "diffraction contrast under known crystal orientation; sign (±b) requires "
            "inside-outside contrast analysis."
        ),
    }


def compute_dislocation_character(
    curve: ReconstructedCurve3D,
    burgers_crystal: Sequence[float],
    *,
    orientation_crystal_to_sample: Sequence[Sequence[float]] | None = None,
    screw_cutoff_deg: float = 20.0,
    edge_cutoff_deg: float = 70.0,
) -> dict[str, Any]:
    """Compute pointwise 3-D screw / mixed / edge character along resolved segments."""
    b_crys = np.asarray(burgers_crystal, dtype=np.float64)
    if b_crys.shape != (3,) or float(np.linalg.norm(b_crys)) <= 1e-12:
        raise ValueError("burgers_crystal must be a nonzero 3-vector")

    if orientation_crystal_to_sample is not None:
        R = np.asarray(orientation_crystal_to_sample, dtype=np.float64)
        if R.shape != (3, 3):
            raise ValueError("orientation_crystal_to_sample must have shape (3, 3)")
        b_vec = R @ b_crys
    else:
        b_vec = b_crys
    b_hat = b_vec / float(np.linalg.norm(b_vec))

    pts = curve.points
    n = len(pts)
    angles_deg = np.full(n, np.nan, dtype=np.float64)
    glide_normals = np.full((n, 3), np.nan, dtype=np.float64)

    screw_len = 0.0
    mixed_len = 0.0
    edge_len = 0.0
    total_len = 0.0
    weighted_angle = 0.0

    # Evaluate tangents strictly on resolved intervals so unresolved tails are excluded
    for seg in curve.supported_runs():
        if len(seg) < 2:
            continue
        diffs = np.diff(seg, axis=0)
        ds = np.linalg.norm(diffs, axis=1)
        valid = ds > 1e-10
        if not np.any(valid):
            continue
        u_seg = diffs[valid] / ds[valid, None]
        cos_a = np.clip(np.abs(u_seg @ b_hat), 0.0, 1.0)
        ang = np.degrees(np.arccos(cos_a))
        lens = ds[valid]
        total_len += float(np.sum(lens))
        weighted_angle += float(np.sum(ang * lens))
        screw_len += float(np.sum(lens[ang <= screw_cutoff_deg]))
        edge_len += float(np.sum(lens[ang >= edge_cutoff_deg]))
        mixed_len += float(
            np.sum(lens[(ang > screw_cutoff_deg) & (ang < edge_cutoff_deg)])
        )

    # Also compute pointwise array aligned with curve.points for VTP/PyVista export
    if n >= 2:
        d1 = np.gradient(pts, axis=0)
        dn = np.linalg.norm(d1, axis=1)
        ok = curve.resolved_mask & (dn > 1e-10)
        if np.any(ok):
            u_pts = d1[ok] / dn[ok, None]
            cos_p = np.clip(np.abs(u_pts @ b_hat), 0.0, 1.0)
            angles_deg[ok] = np.degrees(np.arccos(cos_p))
            cross_bu = np.cross(np.broadcast_to(b_hat, u_pts.shape), u_pts)
            cn = np.linalg.norm(cross_bu, axis=1)
            non_screw = cn > 0.15
            if np.any(non_screw):
                idx_ok = np.flatnonzero(ok)[non_screw]
                glide_normals[idx_ok] = cross_bu[non_screw] / cn[non_screw, None]

    valid_angles = angles_deg[np.isfinite(angles_deg)]
    if total_len > 1e-10:
        screw_frac = screw_len / total_len
        mixed_frac = mixed_len / total_len
        edge_frac = edge_len / total_len
        mean_ang = weighted_angle / total_len
    else:
        screw_frac = mixed_frac = edge_frac = 0.0
        mean_ang = float("nan")

    if not math.isfinite(mean_ang):
        dominant = "UNRESOLVED"
    elif screw_frac >= 0.6:
        dominant = "SCREW_DOMINANT"
    elif edge_frac >= 0.6:
        dominant = "EDGE_DOMINANT"
    else:
        dominant = "MIXED"

    # Mean glide-plane normal across non-screw resolved points (sign-aligned via SVD)
    gn_valid = glide_normals[np.all(np.isfinite(glide_normals), axis=1)]
    mean_glide_normal: list[float] | None = None
    if len(gn_valid) >= 3:
        _, _, vt = np.linalg.svd(gn_valid, full_matrices=False)
        n_mean = vt[0] / max(float(np.linalg.norm(vt[0])), 1e-12)
        mean_glide_normal = [round(float(x), 5) for x in n_mean]

    return {
        "edge_id": curve.edge_id,
        "burgers_vector": [round(float(x), 6) for x in b_crys],
        "dominant_character": dominant,
        "mean_character_angle_deg": round(mean_ang, 2)
        if math.isfinite(mean_ang)
        else None,
        "median_character_angle_deg": round(float(np.median(valid_angles)), 2)
        if len(valid_angles)
        else None,
        "screw_fraction": round(screw_frac, 4),
        "mixed_fraction": round(mixed_frac, 4),
        "edge_fraction": round(edge_frac, 4),
        "mean_glide_plane_normal": mean_glide_normal,
        "pointwise_angle_deg": angles_deg,
    }


def apply_burgers_visibility_table(
    network: ReconstructedNetwork3D,
    visibility_table: Mapping[str, Sequence[Mapping[str, Any]]],
    lattice: str,
    *,
    c_over_a: float = 1.587,
    orientation_crystal_to_sample: Sequence[Sequence[float]] | None = None,
    include_partials: bool = False,
) -> tuple[ReconstructedNetwork3D, dict[str, Any]]:
    """Run multi-beam ``g·b = 0`` certification across a reconstructed network.

    Returns ``(updated_network, report)``. Only edges whose observations uniquely
    certify ``±b`` receive ``burgers_certified = True`` and a nonzero
    ``burgers_vector``; ambiguous or unobserved edges retain ``None`` / ``(0,0,0)``.
    """
    updated_curves: list[ReconstructedCurve3D] = []
    per_edge_reports: dict[str, Any] = {}
    n_certified = 0

    for curve in network.curves:
        raw_obs = visibility_table.get(curve.edge_id, [])
        obs_list = [
            DiffractionObservation(
                g_indices=tuple(int(x) for x in item["g"]),
                visibility=str(item["visibility"]),
                label=str(item.get("label", "")),
            )
            for item in raw_obs
        ]
        # Compute dominant curve line direction (crystal frame) for residual edge m factor
        line_dir: np.ndarray | None = None
        pts_res = curve.points[curve.resolved_mask]
        if len(pts_res) >= 3:
            centered = pts_res - pts_res.mean(axis=0)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            u_sample = vt[0]
            if orientation_crystal_to_sample is not None:
                R = np.asarray(orientation_crystal_to_sample, dtype=np.float64)
                line_dir = R.T @ u_sample
            else:
                line_dir = u_sample

        solve_res = solve_burgers_invisibility(
            obs_list,
            lattice,
            c_over_a=c_over_a,
            line_direction_crystal=(
                line_dir.tolist() if line_dir is not None else None
            ),
            include_partials=include_partials,
        )
        char_summary: dict[str, Any] | None = None
        if solve_res["status"] == "CERTIFIED_UNIQUE" and solve_res["certified_burgers"]:
            raw_b = solve_res["certified_burgers"]["cartesian"]
            b_cart: tuple[float, float, float] = (
                float(raw_b[0]),
                float(raw_b[1]),
                float(raw_b[2]),
            )
            new_curve = replace(curve, burgers_vector=b_cart, burgers_certified=True)
            n_certified += 1
            char = compute_dislocation_character(
                new_curve,
                b_cart,
                orientation_crystal_to_sample=orientation_crystal_to_sample,
            )
            char_summary = {k: v for k, v in char.items() if k != "pointwise_angle_deg"}
        else:
            new_curve = curve

        updated_curves.append(new_curve)
        per_edge_reports[curve.edge_id] = {
            "invisibility": {
                k: v for k, v in solve_res.items() if k != "all_candidates"
            },
            "character": char_summary,
        }

    meta = dict(network.metadata)
    meta["burgers_lattice"] = lattice.lower()
    meta["n_certified_burgers"] = n_certified
    updated_net = replace(network, curves=tuple(updated_curves), metadata=meta)

    n_ambiguous = sum(
        1
        for entry in per_edge_reports.values()
        if entry["invisibility"]["status"] == "AMBIGUOUS_MULTIPLE_CANDIDATES"
    )
    n_inconsistent = sum(
        1
        for entry in per_edge_reports.values()
        if entry["invisibility"]["status"] == "INCONSISTENT_OBSERVATIONS"
    )

    report = {
        "schema": "stem3d-burgers-analysis-v1",
        "lattice": lattice.lower(),
        "c_over_a": float(c_over_a) if lattice.lower() == "hcp" else None,
        "n_curves": network.n_curves,
        "n_certified_unique": n_certified,
        "n_ambiguous": n_ambiguous,
        "n_inconsistent": n_inconsistent,
        "per_curve": per_edge_reports,
    }
    return updated_net, report


def format_burgers_report_markdown(report: Mapping[str, Any]) -> str:
    """Format a multi-beam Burgers analysis report as readable Markdown."""
    lines = [
        "# Multi-Beam g·b = 0 Burgers Vector & Dislocation Character Report",
        "",
        f"- **Lattice**: `{report.get('lattice', '').upper()}`"
        + (f" (c/a = {report['c_over_a']:.3f})" if report.get("c_over_a") else ""),
        f"- **Certified unique curves**: {report.get('n_certified_unique', 0)} / {report.get('n_curves', 0)}",
        "",
        "| Edge | Status | Burgers ±b | Character | Screw / Mixed / Edge | Mean Angle | Next Recommended g |",
        "|---|---|---|---|---|---:|---|",
    ]
    for eid, rec in report.get("per_curve", {}).items():
        inv = rec.get("invisibility", {})
        ch = rec.get("character") or {}
        st = inv.get("status", "NO_OBSERVATIONS")
        cb = inv.get("certified_burgers")
        b_lbl = cb["label"] if cb else "—"
        dom = ch.get("dominant_character", "—")
        if ch:
            frac = f"{ch['screw_fraction'] * 100:.0f}% / {ch['mixed_fraction'] * 100:.0f}% / {ch['edge_fraction'] * 100:.0f}%"
            ang = (
                f"{ch['mean_character_angle_deg']:.1f}°"
                if ch.get("mean_character_angle_deg") is not None
                else "—"
            )
        else:
            frac = "—"
            ang = "—"
        next_gs = inv.get("recommended_next_g", [])
        rec_str = (
            ", ".join(
                f"({''.join(str(x) for x in g['g_indices'])})" for g in next_gs[:2]
            )
            if next_gs
            else "—"
        )
        lines.append(
            f"| `{eid}` | `{st}` | `{b_lbl}` | {dom} | {frac} | {ang} | {rec_str} |"
        )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "BurgersCandidate",
    "DiffractionObservation",
    "apply_burgers_visibility_table",
    "candidate_burgers_vectors",
    "compute_dislocation_character",
    "compute_g_dot_b",
    "format_burgers_report_markdown",
    "solve_burgers_invisibility",
]
