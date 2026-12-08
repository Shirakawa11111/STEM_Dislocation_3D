"""Automatic multi-beam diffraction image registration and g·b = 0 visibility scoring.

Given a reconstructed 3-D dislocation network and a set of two-beam BF/DF-STEM
images acquired under known diffraction vectors ``g``, this module:

1. Registers each diffraction micrograph to the reference view via high-pass
   Hanning-windowed phase correlation (resisting dynamical bend contours and
   disappearing dislocations);
2. Reprojects all 3-D curves into each ``g`` image and samples cross-line
   contrast SNR and Sato ridge support while masking out crossing regions of
   other dislocations;
3. Proposes conservative ``visible`` / ``weak`` / ``invisible`` labels tagged
   ``AUTO_SCORED_REVIEW_RECOMMENDED`` and feeds them directly into the
   :mod:`stem3d.core.curves.burgers_analysis` invisibility solver.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal.windows import tukey

from stem3d.core.curves.burgers_analysis import (
    apply_burgers_visibility_table,
    format_burgers_report_markdown,
)
from stem3d.core.curves.image_routes import route_responses
from stem3d.io.export_3d import ReconstructedNetwork3D


def _load_gray_float(image_or_path: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image_or_path, (str, Path)):
        arr = cv2.imread(str(image_or_path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise FileNotFoundError(f"cannot read diffraction image: {image_or_path}")
    else:
        arr = np.asarray(image_or_path)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D micrograph, got shape {arr.shape}")
    return arr.astype(np.float64, copy=False)


def _highpass_norm(img: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    """2nd-order isotropic linear high-pass suppressing dynamical bend contours."""
    arr = img.astype(np.float64, copy=False)
    s = float(sigma)
    hp1 = arr - cv2.GaussianBlur(arr, (0, 0), s)
    hp2 = hp1 - cv2.GaussianBlur(hp1, (0, 0), s)
    std = float(np.std(hp2))
    return hp2 / max(std, 1e-6)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(a0 * b0) / denom)


def register_diffraction_image(
    ref_image: np.ndarray | str | Path,
    g_image: np.ndarray | str | Path,
    *,
    max_shift_px: float = 40.0,
    highpass_sigma: float = 12.0,
) -> dict[str, Any]:
    """Sub-pixel cross-``g`` registration via bend-contour-suppressed phase correlation.

    Returns ``shift_xy = (dx, dy)`` such that a reference coordinate ``(x, y)``
    lands at ``(x + dx, y + dy)`` in ``g_image``.
    """
    ref = _load_gray_float(ref_image)
    tgt = _load_gray_float(g_image)
    if ref.shape != tgt.shape:
        raise ValueError(
            f"diffraction image shape {tgt.shape} does not match reference {ref.shape}"
        )

    hp_ref = _highpass_norm(ref, sigma=highpass_sigma)
    hp_tgt = _highpass_norm(tgt, sigma=highpass_sigma)
    h, w = ref.shape
    win = np.outer(tukey(h, alpha=0.25), tukey(w, alpha=0.25))

    # cv2.phaseCorrelate(src1, src2) returns (dx, dy) shifting src1 onto src2.
    (dx, dy), response = cv2.phaseCorrelate(
        (hp_ref * win).astype(np.float64),
        (hp_tgt * win).astype(np.float64),
    )
    ncc_before = _ncc(hp_ref, hp_tgt)

    shift_norm = float(np.hypot(dx, dy))
    if not (np.isfinite(dx) and np.isfinite(dy)) or shift_norm > float(max_shift_px):
        return {
            "shift_xy": [0.0, 0.0],
            "phase_response": float(response) if np.isfinite(response) else 0.0,
            "ncc_before": round(ncc_before, 4),
            "ncc_after": round(ncc_before, 4),
            "status": "FALLBACK_ZERO_SHIFT_OUT_OF_RANGE",
        }

    M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
    warped = cv2.warpAffine(
        hp_tgt.astype(np.float32),
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    ).astype(np.float64)
    margin = int(min(max(4, np.ceil(max(abs(dx), abs(dy))) + 2), min(h, w) // 4))
    ncc_after = _ncc(
        hp_ref[margin : h - margin, margin : w - margin],
        warped[margin : h - margin, margin : w - margin],
    )
    if ncc_after < ncc_before - 0.03 and shift_norm > 1.5:
        return {
            "shift_xy": [0.0, 0.0],
            "phase_response": round(float(response), 4),
            "ncc_before": round(ncc_before, 4),
            "ncc_after": round(ncc_before, 4),
            "status": "FALLBACK_ZERO_SHIFT_LOW_CORRELATION",
        }

    return {
        "shift_xy": [round(float(dx), 3), round(float(dy), 3)],
        "phase_response": round(float(response), 4),
        "ncc_before": round(ncc_before, 4),
        "ncc_after": round(ncc_after, 4),
        "status": "REGISTERED",
    }


def _build_other_curve_mask(
    shape: tuple[int, int],
    other_curves_xy: Sequence[np.ndarray],
    radius_px: int = 4,
) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    thickness = max(1, int(2 * radius_px + 1))
    for pts in other_curves_xy:
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 2:
            continue
        poly = np.rint(arr).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [poly], False, 1, thickness=thickness)
    return mask.astype(bool)


def score_curve_visibility_in_image(
    curve_xy: np.ndarray,
    g_image: np.ndarray | str | Path,
    *,
    other_curves_xy: Sequence[np.ndarray] = (),
    shift_xy: Sequence[float] = (0.0, 0.0),
    polarity: str = "dark",
    invisible_snr: float = 1.6,
    visible_snr: float = 3.5,
    ridge_resp: np.ndarray | None = None,
    contrast_map: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure local cross-line contrast SNR and ridge support along one projected curve."""
    img = _load_gray_float(g_image)
    h, w = img.shape
    if contrast_map is None:
        hp = img - cv2.GaussianBlur(img, (0, 0), 14.0)
        contrast = -hp if str(polarity).lower() == "dark" else hp
    else:
        contrast = np.asarray(contrast_map, dtype=np.float64)

    if ridge_resp is None:
        ridge_resp, _ = route_responses(img, {"polarity": str(polarity).lower()})

    shift = np.asarray([float(shift_xy[0]), float(shift_xy[1])], dtype=np.float64)
    pts = np.asarray(curve_xy, dtype=np.float64) + shift[None, :]
    shifted_others = [
        np.asarray(o, dtype=np.float64) + shift[None, :] for o in other_curves_xy
    ]
    other_mask = _build_other_curve_mask((h, w), shifted_others, radius_px=4)

    if pts.ndim != 2 or len(pts) < 2:
        return {
            "visibility": "unmeasured",
            "snr": 0.0,
            "ridge_median": 0.0,
            "ridge_fraction": 0.0,
            "n_samples": 0,
            "guardrail": "INSUFFICIENT_CURVE_SAMPLES",
        }

    tang = np.gradient(pts, axis=0)
    tn = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = np.divide(tang, np.maximum(tn, 1e-8))
    normals = np.column_stack([-tang[:, 1], tang[:, 0]])

    on_offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
    bg_offsets = np.array([-10.0, -8.5, -7.0, 7.0, 8.5, 10.0], dtype=np.float64)

    on_contrast: list[float] = []
    on_ridge: list[float] = []
    bg_vals: list[float] = []

    margin = 11.5
    for p, n in zip(pts, normals):
        x, y = float(p[0]), float(p[1])
        if not (margin <= x <= w - 1 - margin and margin <= y <= h - 1 - margin):
            continue
        xi, yi = int(round(x)), int(round(y))
        if other_mask[yi, xi]:
            continue

        xs_on = x + on_offsets * n[0]
        ys_on = y + on_offsets * n[1]
        c_on = map_coordinates(contrast, [ys_on, xs_on], order=1, mode="nearest")
        r_on = map_coordinates(ridge_resp, [ys_on, xs_on], order=1, mode="nearest")
        on_contrast.append(float(np.max(c_on)))
        on_ridge.append(float(np.max(r_on)))

        xs_bg = x + bg_offsets * n[0]
        ys_bg = y + bg_offsets * n[1]
        keep = [
            k
            for k in range(len(bg_offsets))
            if not other_mask[int(round(ys_bg[k])), int(round(xs_bg[k]))]
        ]
        if keep:
            c_bg = map_coordinates(
                contrast, [ys_bg[keep], xs_bg[keep]], order=1, mode="nearest"
            )
            bg_vals.extend(c_bg.tolist())

    if len(on_contrast) < 3 or len(bg_vals) < 6:
        return {
            "visibility": "unmeasured",
            "snr": 0.0,
            "ridge_median": 0.0,
            "ridge_fraction": 0.0,
            "n_samples": len(on_contrast),
            "guardrail": "CURVE_OUT_OF_FOV_OR_OCCLUDED",
        }

    on_arr = np.asarray(on_contrast, dtype=np.float64)
    r_arr = np.asarray(on_ridge, dtype=np.float64)
    bg_arr = np.asarray(bg_vals, dtype=np.float64)

    bg_med = float(np.median(bg_arr))
    bg_mad = float(np.median(np.abs(bg_arr - bg_med)))
    bg_std_robust = max(1.4826 * bg_mad, float(np.std(bg_arr)) * 0.5, 1.0)
    snr = float((np.median(on_arr) - bg_med) / bg_std_robust)
    r_med = float(np.median(r_arr))
    r_frac = float(np.mean(r_arr >= 0.25))

    if snr >= float(visible_snr) or (
        snr >= 0.78 * float(visible_snr) and r_med >= 0.30
    ):
        vis = "visible"
    elif snr < float(invisible_snr) and r_med < 0.22:
        vis = "invisible"
    else:
        vis = "weak"

    return {
        "visibility": vis,
        "snr": round(snr, 3),
        "ridge_median": round(r_med, 4),
        "ridge_fraction": round(r_frac, 4),
        "n_samples": len(on_contrast),
        "guardrail": "AUTO_SCORED_REVIEW_RECOMMENDED",
    }


def auto_score_multibeam_visibility(
    network: ReconstructedNetwork3D,
    g_images: Sequence[tuple[Sequence[int], np.ndarray | str | Path]],
    *,
    ref_image: np.ndarray | str | Path | None = None,
    polarity: str = "dark",
    register: bool = True,
    manual_shifts_xy: Mapping[tuple[int, ...], Sequence[float]] | None = None,
    invisible_snr: float = 1.6,
    visible_snr: float = 3.5,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Auto-register multi-beam ``g`` micrographs and propose a ``visibility_table``.

    Note: ``network`` curve coordinates must be in reference-view pixel units
    (if ``network.pixel_size_nm`` is set, coordinates are divided back to pixels
    automatically).
    """
    scale_to_px = (
        1.0 / float(network.pixel_size_nm)
        if network.units == "nm" and network.pixel_size_nm
        else 1.0
    )
    curves_xy: dict[str, np.ndarray] = {}
    for curve in network.curves:
        pts_res = curve.points[curve.resolved_mask]
        if len(pts_res) < 2:
            pts_res = curve.points
        curves_xy[curve.edge_id] = pts_res[:, :2] * scale_to_px

    ref_arr = _load_gray_float(ref_image) if ref_image is not None else None
    visibility_table: dict[str, list[dict[str, Any]]] = {
        c.edge_id: [] for c in network.curves
    }
    reg_diagnostics: list[dict[str, Any]] = []
    per_curve_scores: dict[str, list[dict[str, Any]]] = {
        c.edge_id: [] for c in network.curves
    }

    for g_vec, img_src in g_images:
        g_tuple = tuple(int(v) for v in g_vec)
        img = _load_gray_float(img_src)
        reg_info: dict[str, Any]
        if manual_shifts_xy and g_tuple in manual_shifts_xy:
            shift_xy = [
                float(manual_shifts_xy[g_tuple][0]),
                float(manual_shifts_xy[g_tuple][1]),
            ]
            reg_info = {
                "g": list(g_tuple),
                "shift_xy": shift_xy,
                "status": "MANUAL_SHIFT",
            }
        elif register and ref_arr is not None:
            reg_info = register_diffraction_image(ref_arr, img)
            reg_info["g"] = list(g_tuple)
            raw_shift = reg_info["shift_xy"]
            shift_xy = [float(raw_shift[0]), float(raw_shift[1])]
        else:
            shift_xy = [0.0, 0.0]
            reg_info = {
                "g": list(g_tuple),
                "shift_xy": shift_xy,
                "status": "NO_REGISTRATION",
            }
        reg_diagnostics.append(reg_info)

        hp = img - cv2.GaussianBlur(img, (0, 0), 14.0)
        contrast = -hp if str(polarity).lower() == "dark" else hp
        ridge_resp, _ = route_responses(img, {"polarity": str(polarity).lower()})

        for curve in network.curves:
            eid = curve.edge_id
            others = [xy for k, xy in curves_xy.items() if k != eid]
            sc = score_curve_visibility_in_image(
                curves_xy[eid],
                img,
                other_curves_xy=others,
                shift_xy=shift_xy,
                polarity=polarity,
                invisible_snr=invisible_snr,
                visible_snr=visible_snr,
                ridge_resp=ridge_resp,
                contrast_map=contrast,
            )
            sc_rec = {"g": list(g_tuple), **sc}
            per_curve_scores[eid].append(sc_rec)
            if sc["visibility"] != "unmeasured":
                visibility_table[eid].append(
                    {
                        "g": list(g_tuple),
                        "visibility": sc["visibility"],
                        "snr": sc["snr"],
                        "auto_scored": True,
                    }
                )

    diagnostics = {
        "schema": "stem3d-multibeam-auto-visibility-v1",
        "guardrail": "AUTO_SCORED_REVIEW_RECOMMENDED",
        "polarity": str(polarity).lower(),
        "invisible_snr_threshold": float(invisible_snr),
        "visible_snr_threshold": float(visible_snr),
        "registration": reg_diagnostics,
        "per_curve_scores": per_curve_scores,
    }
    return visibility_table, diagnostics


def run_multibeam_auto_burgers(
    network: ReconstructedNetwork3D,
    g_images: Sequence[tuple[Sequence[int], np.ndarray | str | Path]],
    lattice: str,
    *,
    ref_image: np.ndarray | str | Path | None = None,
    c_over_a: float = 1.587,
    include_partials: bool = False,
    polarity: str = "dark",
    register: bool = True,
    invisible_snr: float = 1.6,
    visible_snr: float = 3.5,
) -> tuple[ReconstructedNetwork3D, dict[str, Any], dict[str, Any], str]:
    """End-to-end multi-beam image auto-registration -> SNR scoring -> ``g·b = 0`` certification."""
    vis_table, auto_diag = auto_score_multibeam_visibility(
        network,
        g_images,
        ref_image=ref_image,
        polarity=polarity,
        register=register,
        invisible_snr=invisible_snr,
        visible_snr=visible_snr,
    )
    updated_net, burgers_rep = apply_burgers_visibility_table(
        network,
        vis_table,
        lattice,
        c_over_a=c_over_a,
        include_partials=include_partials,
    )
    burgers_rep["auto_scoring"] = auto_diag
    md = (
        format_burgers_report_markdown(burgers_rep)
        + "\n## Multi-Beam Auto-Scoring Guardrail\n\n"
        + f"- Status: `{auto_diag['guardrail']}` (polarity=`{auto_diag['polarity']}`, "
        + f"thresholds: invisible < `{invisible_snr}`, visible >= `{visible_snr}`)\n"
    )
    return updated_net, burgers_rep, vis_table, md


__all__ = [
    "auto_score_multibeam_visibility",
    "register_diffraction_image",
    "run_multibeam_auto_burgers",
    "score_curve_visibility_in_image",
]
