"""Markerless tilt-series stack alignment and tilt-axis estimation.

Inspired by electron-tomography alignment pipelines (NIST ``ETSpy``, Scott et al.
*Nature* 483, 444–447, 2012, and ``IMOD``), this module complements the two-view
helper in :mod:`stem3d.core.registration` with multi-view alignment routines:

* **Phase correlation with cosine-stretch compensation** (``align_stack_phase_correlation``):
  subpixel Hann-windowed cross-correlation between adjacent views after compensating
  the orthographic ``cos(theta)`` foreshortening perpendicular to the tilt axis.
* **Center-of-Mass + Common-Line (COM-CL)** (``align_stack_com_cl``): locks shifts
  *parallel* to the tilt axis via upsampled 1-D common-line projection cross-correlation
  (strictly invariant under orthographic single-axis tilt), and locks shifts
  *perpendicular* to the tilt axis via sinusoidal center-of-mass regression (or
  cosine-stretched 1-D perpendicular profile correlation for low-contrast foils).
* **Common-line tilt-axis angle estimation** (``estimate_tilt_axis``): sweeps candidate
  in-plane tilt-axis angles and maximizes cross-view common-line consistency.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class AlignmentResult:
    """Output of multi-view tilt-series alignment."""

    aligned_frames: list[np.ndarray]
    shifts_xy: (
        np.ndarray
    )  # (N, 2) measured (dx, dy) displacement of each raw frame vs ref
    tilt_angles_deg: np.ndarray
    reference_index: int
    tilt_axis_deg: float
    method: str
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_report_dict(self) -> dict[str, Any]:
        return {
            "schema": "stem3d-tilt-alignment-report-v1",
            "method": self.method,
            "n_frames": len(self.aligned_frames),
            "reference_index": int(self.reference_index),
            "tilt_axis_deg": float(self.tilt_axis_deg),
            "tilt_angles_deg": [float(a) for a in self.tilt_angles_deg],
            "measured_shifts_xy_px": [
                [float(dx), float(dy)] for dx, dy in self.shifts_xy
            ],
            "diagnostics": self.diagnostics,
            "claim_boundary": (
                "Markerless image-based registration estimates relative translation "
                "only; it does not certify absolute pixel scale or stage angle accuracy."
            ),
        }


def _prepare_contrast(
    frame: np.ndarray, *, invert_contrast: bool = True, highpass_sigma: float = 0.0
) -> np.ndarray:
    """Normalize a 2-D frame to non-negative feature mass for alignment."""
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr.astype(np.float32), cv2.COLOR_BGR2GRAY).astype(
            np.float64
        )
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr)
    lo, hi = np.percentile(finite, (0.5, 99.5))
    arr = np.clip((np.nan_to_num(arr, nan=lo) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    if invert_contrast:
        arr = 1.0 - arr
    if highpass_sigma > 0.0:
        bg = gaussian_filter(arr, sigma=float(highpass_sigma))
        arr = np.maximum(arr - bg, 0.0)
    return arr


def _rotate_to_axis(image: np.ndarray, tilt_axis_deg: float) -> np.ndarray:
    """Rotate frame so tilt axis ``[cos(phi), sin(phi)]`` aligns with horizontal ``+x``."""
    if abs(tilt_axis_deg) < 1e-9:
        return image
    h, w = image.shape[:2]
    center = (0.5 * (w - 1), 0.5 * (h - 1))
    # OpenCV getRotationMatrix2D(+phi) maps (cos phi, sin phi) -> (1, 0) in (x, y).
    mat = cv2.getRotationMatrix2D(center, float(tilt_axis_deg), 1.0)
    return cv2.warpAffine(
        image.astype(np.float32),
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float64)


def _warp_shift(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Apply inverse translation ``(-dx, -dy)`` to align a moving frame onto the reference."""
    h, w = frame.shape[:2]
    mat = np.array([[1.0, 0.0, -float(dx)], [0.0, 1.0, -float(dy)]], dtype=np.float32)
    src = np.asarray(frame, dtype=np.float32)
    warped = cv2.warpAffine(
        src,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return warped.astype(
        frame.dtype if np.issubdtype(frame.dtype, np.floating) else np.float64
    )


def _xcorr_1d_subpixel(
    ref: np.ndarray,
    mov: np.ndarray,
    *,
    upsample: int = 20,
    max_shift: int | None = None,
) -> tuple[float, float]:
    """Estimate 1-D shift of ``mov`` relative to ``ref`` with subpixel FFT accuracy.

    Returns ``(shift, peak_ncc)`` where positive ``shift`` means ``mov`` is shifted
    to the right (larger index) relative to ``ref``.
    """
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(mov, dtype=np.float64)
    n = len(a)
    if n < 8:
        return 0.0, 0.0
    win = np.hanning(n)
    a = (a - np.mean(a)) * win
    b = (b - np.mean(b)) * win
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0, 0.0

    # Zero-pad to avoid wrap-around bias
    m = 1 << int(math.ceil(math.log2(2 * n)))
    fa = np.fft.rfft(a, n=m)
    fb = np.fft.rfft(b, n=m)
    # Cross-correlation C[k] = sum_j a[j] * b[j + k] -> peak at k = +shift when b[x] = a[x - shift]
    cross_spec = np.conj(fa) * fb
    cc = np.fft.irfft(cross_spec, n=m)
    max_lag = min(n // 4 if max_shift is None else int(max_shift), n // 2, m // 2 - 1)
    max_lag = max(1, max_lag)
    pos_part = cc[: max_lag + 1]
    neg_part = cc[-max_lag:]
    lags = np.concatenate((np.arange(-max_lag, 0), np.arange(0, max_lag + 1)))
    vals = np.concatenate((neg_part, pos_part))
    best_idx = int(np.argmax(vals))
    coarse_lag = float(lags[best_idx])
    peak_ncc = float(vals[best_idx] / (norm_a * norm_b))

    # Parabolic subpixel refinement + optional fine upsampled DFT check around peak
    if 0 < best_idx < len(vals) - 1:
        y0, y1, y2 = (
            float(vals[best_idx - 1]),
            float(vals[best_idx]),
            float(vals[best_idx + 1]),
        )
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
            coarse_lag += float(delta)

    if upsample > 1:
        # Local upsampled evaluation via direct Fourier shift search around coarse_lag
        freqs = np.fft.rfftfreq(m)
        cand = np.linspace(coarse_lag - 0.6, coarse_lag + 0.6, 2 * int(upsample) + 1)
        # Evaluate Re(sum cross_spec * exp(+2j*pi*f*lag)) with Hermitian weighting
        weights = np.full(len(freqs), 2.0, dtype=np.float64)
        weights[0] = 1.0
        if m % 2 == 0:
            weights[-1] = 1.0
        phase = np.exp(2.0j * np.pi * np.outer(cand, freqs))
        scores = np.real(phase @ (cross_spec * weights)) / (m * norm_a * norm_b)
        j = int(np.argmax(scores))
        coarse_lag = float(cand[j])
        peak_ncc = float(scores[j])

    return coarse_lag, peak_ncc


def _stretch_perpendicular(image: np.ndarray, ratio: float) -> np.ndarray:
    """Stretch or compress image vertically (perpendicular to horizontal tilt axis)."""
    if abs(ratio - 1.0) < 1e-4 or not np.isfinite(ratio) or ratio <= 0.1:
        return image
    h, w = image.shape[:2]
    cy = 0.5 * (h - 1)
    yy = (np.arange(h, dtype=np.float32) - cy) / float(ratio) + cy
    map_y = np.repeat(yy[:, None], w, axis=1)
    map_x = np.repeat(np.arange(w, dtype=np.float32)[None, :], h, axis=0)
    return cv2.remap(
        image.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    ).astype(np.float64)


def _select_reference_index(
    tilt_angles_deg: np.ndarray, reference_index: int | None
) -> int:
    if reference_index is not None:
        idx = int(reference_index)
        if not 0 <= idx < len(tilt_angles_deg):
            raise ValueError("reference_index out of bounds")
        return idx
    finite = np.isfinite(tilt_angles_deg)
    if np.any(finite):
        finite_idx = np.flatnonzero(finite)
        return int(finite_idx[int(np.argmin(np.abs(tilt_angles_deg[finite_idx])))])
    return len(tilt_angles_deg) // 2


def _axis_shift_to_xy(
    du: float, dv: float, tilt_axis_deg: float
) -> tuple[float, float]:
    phi = math.radians(float(tilt_axis_deg))
    c, s = math.cos(phi), math.sin(phi)
    return (c * du - s * dv, s * du + c * dv)


def _stack_ncc_summary(frames: Sequence[np.ndarray], ref_idx: int) -> float:
    ref = _prepare_contrast(frames[ref_idx], invert_contrast=False)
    ref_z = ref - ref.mean()
    ref_n = float(np.linalg.norm(ref_z))
    if ref_n <= 1e-12:
        return 0.0
    scores = []
    for i, f in enumerate(frames):
        if i == ref_idx:
            continue
        cur = _prepare_contrast(f, invert_contrast=False)
        cur_z = cur - cur.mean()
        cur_n = float(np.linalg.norm(cur_z))
        if cur_n > 1e-12:
            scores.append(float(np.sum(ref_z * cur_z) / (ref_n * cur_n)))
    return float(np.mean(scores)) if scores else 1.0


def align_stack_phase_correlation(
    frames: Sequence[np.ndarray],
    tilt_angles_deg: Sequence[float] | None = None,
    *,
    reference_index: int | None = None,
    tilt_axis_deg: float = 0.0,
    sequential: bool = True,
    cosine_stretch: bool = True,
) -> AlignmentResult:
    """Align a tilt stack using Hann-windowed subpixel phase correlation.

    When ``sequential=True`` (recommended for wide tilt ranges), alignment walks
    outward from the reference (0 deg) view pairwise and applies optional
    ``cos(theta_next) / cos(theta_prev)`` perpendicular stretch compensation.
    """
    n = len(frames)
    if n < 2:
        raise ValueError("tilt stack alignment requires at least two frames")
    angles = (
        np.zeros(n, dtype=np.float64)
        if tilt_angles_deg is None
        else np.asarray(tilt_angles_deg, dtype=np.float64)
    )
    if len(angles) != n:
        raise ValueError("tilt_angles_deg length must match frame count")
    ref_idx = _select_reference_index(angles, reference_index)

    h, w = frames[0].shape[:2]
    hann = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    rot_frames = [
        _rotate_to_axis(_prepare_contrast(f, invert_contrast=False), tilt_axis_deg)
        for f in frames
    ]

    shifts_uv = np.zeros((n, 2), dtype=np.float64)
    responses = np.ones(n, dtype=np.float64)

    def _pair_shift(idx_base: int, idx_mov: int) -> tuple[float, float, float]:
        img_a = rot_frames[idx_base]
        img_b = rot_frames[idx_mov]
        if (
            cosine_stretch
            and math.isfinite(float(angles[idx_base]))
            and math.isfinite(float(angles[idx_mov]))
        ):
            ca = max(abs(math.cos(math.radians(float(angles[idx_base])))), 0.15)
            cb = max(abs(math.cos(math.radians(float(angles[idx_mov])))), 0.15)
            img_b = _stretch_perpendicular(img_b, ca / cb)
        shift, resp = cv2.phaseCorrelate(
            img_a.astype(np.float32), img_b.astype(np.float32), window=hann
        )
        return float(shift[0]), float(shift[1]), float(resp)

    if sequential:
        for i in range(ref_idx + 1, n):
            du, dv, r = _pair_shift(i - 1, i)
            shifts_uv[i] = shifts_uv[i - 1] + np.array([du, dv])
            responses[i] = r
        for i in range(ref_idx - 1, -1, -1):
            du, dv, r = _pair_shift(i + 1, i)
            shifts_uv[i] = shifts_uv[i + 1] + np.array([du, dv])
            responses[i] = r
    else:
        for i in range(n):
            if i == ref_idx:
                continue
            du, dv, r = _pair_shift(ref_idx, i)
            shifts_uv[i] = [du, dv]
            responses[i] = r

    shifts_xy = np.array(
        [_axis_shift_to_xy(du, dv, tilt_axis_deg) for du, dv in shifts_uv],
        dtype=np.float64,
    )
    shifts_xy[ref_idx] = 0.0
    aligned = [_warp_shift(f, dx, dy) for f, (dx, dy) in zip(frames, shifts_xy)]

    return AlignmentResult(
        aligned_frames=aligned,
        shifts_xy=shifts_xy,
        tilt_angles_deg=angles,
        reference_index=ref_idx,
        tilt_axis_deg=float(tilt_axis_deg),
        method="phase_correlation",
        diagnostics={
            "sequential": bool(sequential),
            "cosine_stretch": bool(cosine_stretch),
            "mean_phase_response": float(np.mean(responses)),
            "pre_alignment_mean_ncc": _stack_ncc_summary(frames, ref_idx),
            "post_alignment_mean_ncc": _stack_ncc_summary(aligned, ref_idx),
        },
    )


def align_stack_com_cl(
    frames: Sequence[np.ndarray],
    tilt_angles_deg: Sequence[float],
    *,
    reference_index: int | None = None,
    tilt_axis_deg: float = 0.0,
    cl_upsample: int = 20,
    invert_contrast: bool = True,
    perp_mode: str = "xcorr",
    highpass_sigma: float = 24.0,
    max_shift_px: int | None = None,
) -> AlignmentResult:
    """Align a tilt series using the Common-Line + Center-of-Mass (COM-CL) method.

    * **Parallel to tilt axis (``u``)**: 1-D projection perpendicular to the tilt axis
      is theoretically invariant across tilt angles; subpixel FFT cross-correlation
      (Common-Line) locks ``du`` cleanly across views.
    * **Perpendicular to tilt axis (``v``)**:
      - ``perp_mode="com"``: tracks mass center-of-mass along ``v`` and fits the
        orthographic trajectory ``v_com(theta) = v0 * cos(theta) - z0 * sin(theta)``,
        treating residuals as stage drift (ideal for isolated particles / bright-field
        features with uniform background).
      - ``perp_mode="xcorr"`` (default, robust for continuous BF-STEM dislocation foils):
        aligns perpendicular 1-D profiles pairwise after ``cos(theta)`` stretch
        compensation.
    """
    n = len(frames)
    if n < 2:
        raise ValueError("COM-CL alignment requires at least two frames")
    angles = np.asarray(tilt_angles_deg, dtype=np.float64)
    if len(angles) != n or not np.all(np.isfinite(angles)):
        raise ValueError(
            "COM-CL alignment requires finite tilt_angles_deg for every frame"
        )
    if perp_mode not in {"com", "xcorr"}:
        raise ValueError("perp_mode must be 'com' or 'xcorr'")

    ref_idx = _select_reference_index(angles, reference_index)
    prep = [
        _rotate_to_axis(
            _prepare_contrast(
                f, invert_contrast=invert_contrast, highpass_sigma=highpass_sigma
            ),
            tilt_axis_deg,
        )
        for f in frames
    ]

    # 1. Parallel shifts (u) via Common-Line 1-D projections along u (summing over v)
    profiles_u = [np.mean(img, axis=0) for img in prep]
    ref_profile_u = profiles_u[ref_idx]
    du = np.zeros(n, dtype=np.float64)
    cl_ncc = np.ones(n, dtype=np.float64)
    for i in range(n):
        if i == ref_idx:
            continue
        shift_u, ncc = _xcorr_1d_subpixel(
            ref_profile_u, profiles_u[i], upsample=cl_upsample, max_shift=max_shift_px
        )
        du[i] = shift_u
        cl_ncc[i] = ncc

    # 2. Perpendicular shifts (v)
    dv = np.zeros(n, dtype=np.float64)
    perp_diag: dict[str, Any] = {"perp_mode": perp_mode}
    h = prep[0].shape[0]
    if perp_mode == "com":
        v_coords = np.arange(h, dtype=np.float64) - 0.5 * (h - 1)
        v_com = np.zeros(n, dtype=np.float64)
        for i, img in enumerate(prep):
            prof_v = np.sum(img, axis=1)
            # Subtract edge baseline to avoid border domination
            base = float(np.percentile(prof_v, 10.0))
            mass = np.maximum(prof_v - base, 0.0)
            total = float(np.sum(mass))
            v_com[i] = float(np.sum(mass * v_coords) / total) if total > 1e-12 else 0.0
        rel_rad = np.deg2rad(angles - angles[ref_idx])
        if n >= 3:
            design = np.column_stack([np.cos(rel_rad), -np.sin(rel_rad)])
            params, *_ = np.linalg.lstsq(design, v_com, rcond=None)
            expected = design @ params
            dv = v_com - expected
            dv -= dv[ref_idx]
            perp_diag["com_fit_v0_z0_px"] = [float(params[0]), float(params[1])]
        else:
            dv = v_com - v_com[ref_idx]
    else:
        # Pairwise outward perpendicular profile alignment with cosine foreshortening compensation
        perp_ncc = np.ones(n, dtype=np.float64)
        for direction in (range(ref_idx + 1, n), range(ref_idx - 1, -1, -1)):
            for i in direction:
                prev = i - 1 if i > ref_idx else i + 1
                ca = max(abs(math.cos(math.radians(float(angles[prev])))), 0.15)
                cb = max(abs(math.cos(math.radians(float(angles[i])))), 0.15)
                stretched = _stretch_perpendicular(prep[i], ca / cb)
                prof_a = np.mean(prep[prev], axis=1)
                prof_b = np.mean(stretched, axis=1)
                step_dv, score = _xcorr_1d_subpixel(
                    prof_a, prof_b, upsample=cl_upsample, max_shift=max_shift_px
                )
                dv[i] = dv[prev] + step_dv
                perp_ncc[i] = score
        perp_diag["mean_perp_ncc"] = float(np.mean(perp_ncc))

    shifts_xy = np.array(
        [_axis_shift_to_xy(u, v, tilt_axis_deg) for u, v in zip(du, dv)],
        dtype=np.float64,
    )
    shifts_xy[ref_idx] = 0.0
    aligned = [_warp_shift(f, dx, dy) for f, (dx, dy) in zip(frames, shifts_xy)]

    return AlignmentResult(
        aligned_frames=aligned,
        shifts_xy=shifts_xy,
        tilt_angles_deg=angles,
        reference_index=ref_idx,
        tilt_axis_deg=float(tilt_axis_deg),
        method="com_cl",
        diagnostics={
            "mean_common_line_ncc": float(np.mean(cl_ncc)),
            "per_frame_common_line_ncc": [float(v) for v in cl_ncc],
            **perp_diag,
            "pre_alignment_mean_ncc": _stack_ncc_summary(frames, ref_idx),
            "post_alignment_mean_ncc": _stack_ncc_summary(aligned, ref_idx),
        },
    )


def estimate_tilt_axis(
    frames: Sequence[np.ndarray],
    tilt_angles_deg: Sequence[float],
    *,
    angle_range_deg: tuple[float, float] = (-45.0, 45.0),
    coarse_step_deg: float = 2.0,
    fine_step_deg: float = 0.25,
    invert_contrast: bool = True,
    max_dim: int = 256,
    feature_mode: str = "auto",
    highpass_sigma: float | None = None,
) -> dict[str, Any]:
    """Estimate the in-plane tilt-axis angle ``phi`` (degrees) via Common-Line consistency.

    Under orthographic single-axis tilt about axis angle ``phi``, the 1-D projection
    perpendicular to ``phi`` is invariant across tilt views (up to translation).
    Sweeping ``phi`` and maximizing the mean cross-view common-line correlation
    recovers ``phi`` without fiducial markers.

    ``feature_mode`` controls bend-contour suppression:
    * ``"intensity"`` — raw linear contrast (ideal for clean HAADF/dark-field stacks);
    * ``"highpass"`` — broad Gaussian background subtraction to suppress BF-STEM
      dynamical bend-contour illumination wedges;
    * ``"ridge"`` — multi-scale Sato tubular ridge response emphasizing dislocation
      lines directly;
    * ``"auto"`` (default) — measures the low-frequency background variance fraction
      and switches to ``"highpass"`` automatically when smooth bend-contour contrast
      dominates (``low_freq_ratio > 0.65``).

    Explicit identifiability guardrails (``confidence_status``) flag narrow tilt
    ranges (``< 20 deg``), boundary hits, and flat correlation peaks so unreliable
    estimates are never silently trusted.
    """
    n = len(frames)
    if n < 2:
        raise ValueError("tilt-axis estimation requires at least two frames")
    if feature_mode not in {"auto", "intensity", "highpass", "ridge"}:
        raise ValueError(
            "feature_mode must be one of 'auto', 'intensity', 'highpass', 'ridge'"
        )
    angles = np.asarray(tilt_angles_deg, dtype=np.float64)
    ref_idx = _select_reference_index(angles, None)

    # Downscale frames for fast angle search while preserving linear Radon mass.
    scaled_frames: list[np.ndarray] = []
    for f in frames:
        raw = np.asarray(f, dtype=np.float64)
        if raw.ndim == 3:
            raw = cv2.cvtColor(raw.astype(np.float32), cv2.COLOR_BGR2GRAY).astype(
                np.float64
            )
        raw = np.nan_to_num(raw, nan=float(np.nanmedian(raw)))
        img = (np.median(raw) - raw) if invert_contrast else (raw - np.median(raw))
        h, w = img.shape
        scale = min(1.0, float(max_dim) / float(max(h, w)))
        if scale < 1.0:
            img = cv2.resize(
                img.astype(np.float32),
                (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float64)
        scaled_frames.append(img)

    hh, ww = scaled_frames[0].shape
    sigma_bg = (
        float(highpass_sigma)
        if highpass_sigma is not None and highpass_sigma > 0
        else max(4.5, float(min(hh, ww)) / 28.0)
    )
    # Estimate how much variance sits in smooth low-frequency bend contours.
    ref_f = scaled_frames[ref_idx]
    ref_var = float(np.var(ref_f))
    if ref_var > 1e-12:
        ref_bg = cv2.GaussianBlur(ref_f.astype(np.float32), (0, 0), sigma_bg).astype(
            np.float64
        )
        low_freq_ratio = float(np.var(ref_bg) / ref_var)
    else:
        low_freq_ratio = 0.0

    mode_used = (
        ("highpass" if low_freq_ratio > 0.65 else "intensity")
        if feature_mode == "auto"
        else feature_mode
    )

    yy, xx = np.mgrid[0:hh, 0:ww]
    cy, cx = 0.5 * (hh - 1), 0.5 * (ww - 1)
    r = np.hypot(yy - cy, xx - cx) / max(0.50 * min(hh, ww), 1.0)
    mask = np.clip(1.0 - np.clip((r - 0.82) / 0.15, 0.0, 1.0), 0.0, 1.0)

    prepared: list[np.ndarray] = []
    if mode_used == "ridge":
        from skimage.filters import sato

        for img in scaled_frames:
            hp1 = img - cv2.GaussianBlur(
                img.astype(np.float32), (0, 0), sigma_bg
            ).astype(np.float64)
            hp2 = hp1 - cv2.GaussianBlur(
                hp1.astype(np.float32), (0, 0), sigma_bg
            ).astype(np.float64)
            ridge = sato(hp2, sigmas=(1.0, 2.0, 3.5), black_ridges=False)
            prepared.append(np.asarray(ridge, dtype=np.float64) * mask)
    elif mode_used == "highpass":
        # Second-order linear isotropic high-pass preserves the Radon
        # projection-slice theorem exactly while suppressing smooth bend-contour
        # wavelengths by O((sigma/lambda)^4).
        for img in scaled_frames:
            hp1 = img - cv2.GaussianBlur(
                img.astype(np.float32), (0, 0), sigma_bg
            ).astype(np.float64)
            hp2 = hp1 - cv2.GaussianBlur(
                hp1.astype(np.float32), (0, 0), sigma_bg
            ).astype(np.float64)
            prepared.append(hp2 * mask)
    else:
        for img in scaled_frames:
            prepared.append(img * mask)

    def _score_phi(phi_deg: float) -> float:
        profs = [np.mean(_rotate_to_axis(img, phi_deg), axis=0) for img in prepared]
        ref_p = profs[ref_idx]
        scores = []
        for i, p in enumerate(profs):
            if i == ref_idx:
                continue
            _, ncc = _xcorr_1d_subpixel(ref_p, p, upsample=4)
            scores.append(ncc)
        return float(np.mean(scores)) if scores else 0.0

    lo, hi = float(angle_range_deg[0]), float(angle_range_deg[1])
    coarse_grid = np.arange(lo, hi + 1e-9, float(coarse_step_deg))
    coarse_scores = [_score_phi(float(phi)) for phi in coarse_grid]
    best_coarse = float(coarse_grid[int(np.argmax(coarse_scores))])

    fine_lo = max(lo, best_coarse - float(coarse_step_deg))
    fine_hi = min(hi, best_coarse + float(coarse_step_deg))
    fine_grid = np.arange(fine_lo, fine_hi + 1e-9, float(fine_step_deg))
    fine_scores = [_score_phi(float(phi)) for phi in fine_grid]
    best_idx = int(np.argmax(fine_scores))
    best_phi = float(fine_grid[best_idx])
    best_score = float(fine_scores[best_idx])

    finite_angles = angles[np.isfinite(angles)]
    tilt_span_deg = (
        float(np.max(finite_angles) - np.min(finite_angles))
        if len(finite_angles) >= 2
        else 0.0
    )
    hit_boundary = (best_phi <= lo + float(fine_step_deg) + 1e-9) or (
        best_phi >= hi - float(fine_step_deg) - 1e-9
    )
    peak_prominence = float(best_score - float(np.median(coarse_scores)))

    warnings_list: list[str] = []
    if hit_boundary:
        confidence_status = "LOW_CONFIDENCE_BOUNDARY_HIT"
        warnings_list.append(
            f"Peak angle {best_phi:.2f} deg lies on search boundary [{lo:.1f}, {hi:.1f}] deg"
        )
    elif tilt_span_deg < 20.0:
        confidence_status = "LOW_CONFIDENCE_NARROW_TILT_RANGE"
        warnings_list.append(
            f"Total tilt span is only {tilt_span_deg:.1f} deg (< 20 deg); "
            "common-line tilt-axis estimation is weakly constrained on narrow tilt ranges"
        )
    elif peak_prominence < 0.015:
        confidence_status = "LOW_CONFIDENCE_FLAT_PEAK"
        warnings_list.append(
            f"Common-line NCC peak prominence is small ({peak_prominence:.4f} < 0.015)"
        )
    else:
        confidence_status = "HIGH_CONFIDENCE"

    return {
        "estimated_tilt_axis_deg": best_phi,
        "peak_common_line_ncc": best_score,
        "peak_prominence": peak_prominence,
        "feature_mode_requested": feature_mode,
        "feature_mode_used": mode_used,
        "low_freq_background_ratio": low_freq_ratio,
        "tilt_span_deg": tilt_span_deg,
        "hit_search_boundary": bool(hit_boundary),
        "confidence_status": confidence_status,
        "warnings": warnings_list,
        "coarse_sweep": [
            {"phi_deg": float(a), "score": float(s)}
            for a, s in zip(coarse_grid, coarse_scores)
        ],
        "claim_boundary": (
            "Markerless common-line tilt-axis estimate; sign convention and "
            "crystallographic axis mapping require independent verification."
        ),
    }


def save_aligned_stack_and_session(
    alignment: AlignmentResult,
    output_dir: str | Path,
    *,
    frame_names: Sequence[str] | None = None,
    nominal_pixel_size_nm: float | None = None,
) -> dict[str, Path]:
    """Write aligned frames, alignment report, and an editable version-2 session skeleton."""
    root = Path(output_dir)
    frames_dir = root / "aligned_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    saved_names: list[str] = []
    for idx, frame in enumerate(alignment.aligned_frames):
        base = (
            Path(frame_names[idx]).stem
            if frame_names and idx < len(frame_names)
            else f"view_{idx:03d}"
        )
        fname = f"{base}_aligned.tif"
        out_path = frames_dir / fname
        # Save as float32 TIFF if floating-point with fractional precision, else uint8/uint16
        arr = np.asarray(frame)
        if np.issubdtype(arr.dtype, np.floating):
            lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
            if 0.0 <= lo and hi <= 255.0 and np.allclose(arr, np.rint(arr), atol=1e-4):
                cv2.imwrite(
                    str(out_path), np.clip(np.rint(arr), 0, 255).astype(np.uint8)
                )
            else:
                cv2.imwrite(str(out_path), arr.astype(np.float32))
        else:
            cv2.imwrite(str(out_path), arr)
        saved_names.append(f"aligned_frames/{fname}")

    report_path = root / "alignment_report.json"
    report_path.write_text(
        json.dumps(alignment.to_report_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    views_payload = []
    for idx, (rel_path, tilt) in enumerate(zip(saved_names, alignment.tilt_angles_deg)):
        views_payload.append(
            {
                "id": idx,
                "tilt_deg": float(tilt) if math.isfinite(float(tilt)) else 0.0,
                "phi_deg": float(alignment.tilt_axis_deg),
                "affine_2x2": [[1.0, 0.0], [0.0, 1.0]],
                "offset_xy": [0.0, 0.0],
                "img": rel_path,
            }
        )

    session_skeleton = {
        "version": 2,
        "schema": "fixed-topology-continuous-curve-graph",
        "topology_version": "aligned-stack-skeleton-v1",
        "reference_view_id": int(alignment.reference_index),
        "views": views_payload,
        "nodes": [],
        "edges": [],
        "image_routes": {
            "schema": "image-route-seeds-v1",
            "image_evidence_config": {
                "polarity": "dark",
                "route_method": "orientation_lifted",
            },
            "seeds": {},
        },
        "alignment_provenance": {
            "method": alignment.method,
            "tilt_axis_deg": float(alignment.tilt_axis_deg),
            "nominal_pixel_size_nm": nominal_pixel_size_nm,
            "calibration_status": "NOMINAL_UNVERIFIED",
        },
    }
    session_path = root / "session_skeleton.json"
    session_path.write_text(
        json.dumps(session_skeleton, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "frames_dir": frames_dir,
        "alignment_report": report_path,
        "session_skeleton": session_path,
    }


__all__ = [
    "AlignmentResult",
    "align_stack_com_cl",
    "align_stack_phase_correlation",
    "estimate_tilt_axis",
    "save_aligned_stack_and_session",
]
