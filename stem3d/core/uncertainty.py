"""
Multi-view orthographic triangulation + per-anchor uncertainty propagation.

Given N polylines (one per view, all tracing the same physical dislocation)
together with the per-view tilt geometry (θ_i, φ), this module:

  1. Resamples each polyline to ``n_anchors`` arc-length-uniform anchors
     (so the k-th anchor in view i corresponds physically to the k-th
     anchor in view j, for the same line).
  2. Measures per-anchor 2D position uncertainty σ_2D from the FWHM
     widths via :func:`stem3d.core.anchors.polyline_anchor_and_measure_width`.
  3. For each anchor index k, stacks the (x_i, y_i) observations from all
     views and solves a weighted least-squares orthographic triangulation
     for (X, Y, Z) in the reference-view coordinate frame.
  4. Propagates per-view σ_2D through the (A^T W A)^{-1} formula to give
     a per-anchor 3×3 position covariance and per-axis (σ_X, σ_Y, σ_Z).

Rotations use :func:`stem3d.core.geometry.rotation_matrix_from_axis`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from stem3d.core.anchors import (
    polyline_anchor_and_measure_width,
)
from stem3d.core.geometry import rotation_matrix_from_axis

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ViewSpec:
    """One source view used by the multi-view triangulator."""

    view_id: int
    img_raw: np.ndarray  # grayscale denoised
    tilt_deg: float
    phi_deg: float = 0.0
    img_clahe: np.ndarray | None = None
    img_resnet: np.ndarray | None = None


@dataclass
class LineSpec:
    """One dislocation line, with one polyline per participating view.

    The dict ``polylines_by_view`` maps ``view_id -> (M_i, 2) ndarray``.
    Different views may have different polyline node counts; arc-length
    parameterisation makes the per-anchor correspondence well-defined.

    A line need not appear in every view: only the views listed in
    ``polylines_by_view`` participate in its triangulation.
    """

    line_id: int
    polylines_by_view: dict  # view_id -> np.ndarray (M, 2)
    comment: str = ""


@dataclass
class TriangulatedLine:
    """Output of :func:`triangulate_line_multiview`."""

    line_id: int
    pts3d: np.ndarray  # (n_anchors, 3) in reference-view coords
    sigma_xyz: np.ndarray  # (n_anchors, 3) per-axis 1-σ
    cov: np.ndarray  # (n_anchors, 3, 3) full covariance
    anchors_per_view: dict  # view_id -> List[Anchor]
    used_view_ids: list[int]
    n_used: int  # = len(used_view_ids)
    arc_s: np.ndarray  # (n_anchors,) arc length along reference polyline
    reference_view_id: int  # unique coordinate frame used by every consumer
    rank: np.ndarray  # (n_anchors,) numerical rank of whitened design
    condition_number: np.ndarray  # (n_anchors,) condition number of whitened design


@dataclass(frozen=True)
class TriangulationDiagnostics:
    """Numerical observability diagnostics for one triangulated anchor."""

    rank: int
    singular_values: np.ndarray
    condition_number: float
    status: str


# ---------------------------------------------------------------------------
# Triangulation core
# ---------------------------------------------------------------------------


def _build_rotation_matrices(
    tilts_deg: Sequence[float], phi_deg: float, ref_tilt_deg: float
) -> list[np.ndarray]:
    """For each view tilt, return 3×3 rotation matrix taking world → view.

    Reference frame: the world coordinates equal the *reference view's*
    image-plane (x, y, z=depth) at zero relative tilt.
    """
    phi = math.radians(phi_deg)
    axis = np.array([math.cos(phi), math.sin(phi), 0.0], dtype=np.float64)
    matrices = []
    for theta in tilts_deg:
        delta = math.radians(theta - ref_tilt_deg)
        R = rotation_matrix_from_axis(axis, delta).astype(np.float64)
        matrices.append(R)
    return matrices


def triangulate_anchor_multiview(
    observations: list[tuple[int, float, float]],  # (view_idx, x, y)
    rotations: list[np.ndarray],  # one per view
    sigma_2d_per_view: list[float] | None = None,
    *,
    max_condition: float = 1.0e12,
    return_diagnostics: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, TriangulationDiagnostics]
):
    """
    For one anchor, given ≥2 observations, solve weighted LS for (X, Y, Z)
    and return ``(point3d, cov3x3)``.

    If ``sigma_2d_per_view`` is None or all NaN, falls back to identity weight.
    NaN observations or NaN sigmas in a row drop that row from the system.
    """
    rows_A: list[np.ndarray] = []
    rows_b: list[float] = []
    rows_w: list[float] = []
    for view_idx, x, y in observations:
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if view_idx < 0 or view_idx >= len(rotations):
            continue
        R = rotations[view_idx]
        sigma = (
            sigma_2d_per_view[view_idx] if sigma_2d_per_view is not None else math.nan
        )
        if not math.isfinite(sigma) or sigma <= 1e-9:
            sigma = 1.0  # unit weight
        w = 1.0 / (sigma**2)
        rows_A.append(R[0, :])
        rows_b.append(x)
        rows_w.append(w)
        rows_A.append(R[1, :])
        rows_b.append(y)
        rows_w.append(w)

    def _failure(
        status: str,
        singular_values: np.ndarray | None = None,
        rank: int = 0,
        condition: float = math.inf,
    ):
        point = np.full(3, np.nan, dtype=np.float64)
        covariance = np.full((3, 3), np.nan, dtype=np.float64)
        diagnostics = TriangulationDiagnostics(
            rank=int(rank),
            singular_values=(
                np.asarray(singular_values, dtype=np.float64)
                if singular_values is not None
                else np.empty(0, dtype=np.float64)
            ),
            condition_number=float(condition),
            status=status,
        )
        if return_diagnostics:
            return point, covariance, diagnostics
        return point, covariance

    if len(rows_A) < 4:  # need >= 2 observations (= 4 rows)
        return _failure("insufficient_observations")

    A = np.vstack(rows_A).astype(np.float64)
    b = np.asarray(rows_b, dtype=np.float64)
    w = np.asarray(rows_w, dtype=np.float64)

    # Solve the whitened system by SVD.  This avoids squaring the condition
    # number, as a normal-equation inverse would, and lets callers reject a
    # nominally over-determined but depth-unobservable view configuration.
    sqrt_w = np.sqrt(w)
    A_white = A * sqrt_w[:, None]
    b_white = b * sqrt_w
    try:
        U, singular_values, Vt = np.linalg.svd(A_white, full_matrices=False)
    except np.linalg.LinAlgError:
        return _failure("svd_failed")

    if singular_values.size == 0:
        return _failure("rank_deficient", singular_values)
    tolerance = max(A_white.shape) * np.finfo(np.float64).eps * singular_values[0]
    rank = int(np.sum(singular_values > tolerance))
    condition = (
        float(singular_values[0] / singular_values[-1])
        if singular_values[-1] > tolerance
        else math.inf
    )
    if rank < 3:
        return _failure(
            "rank_deficient",
            singular_values,
            rank=rank,
            condition=condition,
        )
    if not math.isfinite(condition) or condition > max_condition:
        return _failure(
            "ill_conditioned",
            singular_values,
            rank=rank,
            condition=condition,
        )

    pt3d = Vt.T @ ((U.T @ b_white) / singular_values)
    cov = (Vt.T / (singular_values**2)) @ Vt
    diagnostics = TriangulationDiagnostics(
        rank=rank,
        singular_values=singular_values.astype(np.float64),
        condition_number=condition,
        status="ok",
    )
    if return_diagnostics:
        return (
            pt3d.astype(np.float64),
            cov.astype(np.float64),
            diagnostics,
        )
    return pt3d.astype(np.float64), cov.astype(np.float64)


def triangulate_line_multiview(
    line: LineSpec,
    views_by_id: dict,  # view_id -> ViewSpec
    n_anchors: int,
    ref_view_id: int | None = None,
    normal_half_width_px: int = 15,
    fit_r2_threshold: float = 0.7,
    local_otsu_radius: int = 8,
) -> TriangulatedLine:
    """Triangulate one dislocation line across all the views it appears in."""
    used_ids = sorted(line.polylines_by_view.keys())
    if len(used_ids) < 2:
        raise ValueError(
            f"line {line.line_id}: need polylines in >=2 views, got {len(used_ids)}"
        )
    if ref_view_id is None:
        # Default to the view closest to zero tilt.  Graph-level callers should
        # choose the reference view once and pass the same id for every edge.
        ref_view_id = min(views_by_id, key=lambda vid: abs(views_by_id[vid].tilt_deg))
    if ref_view_id not in views_by_id:
        raise ValueError(f"line {line.line_id}: unknown ref_view_id {ref_view_id}")

    # 1. Resample + width-measure each view's polyline.
    anchors_per_view: dict = {}
    for vid in used_ids:
        spec = views_by_id[vid]
        anchors_per_view[vid] = polyline_anchor_and_measure_width(
            img_raw=spec.img_raw,
            polyline_xy=line.polylines_by_view[vid],
            img_clahe=spec.img_clahe,
            img_resnet=spec.img_resnet,
            n_anchors=n_anchors,
            normal_half_width_px=normal_half_width_px,
            fit_r2_threshold=fit_r2_threshold,
            line_id=line.line_id,
            view_id=vid,
            local_otsu_radius=local_otsu_radius,
        )

    # 2. Build rotation matrices relative to reference view's tilt.
    tilt_list = [views_by_id[vid].tilt_deg for vid in used_ids]
    phi = views_by_id[ref_view_id].phi_deg
    ref_tilt = views_by_id[ref_view_id].tilt_deg
    rotations = _build_rotation_matrices(tilt_list, phi, ref_tilt)
    # Map view_id -> index in the rotations / used_ids list
    vid_to_idx = {vid: i for i, vid in enumerate(used_ids)}

    # 3. Per-anchor: stack observations + sigmas, triangulate.
    pts3d = np.full((n_anchors, 3), np.nan, dtype=np.float64)
    sigma_xyz = np.full((n_anchors, 3), np.nan, dtype=np.float64)
    cov_arr = np.full((n_anchors, 3, 3), np.nan, dtype=np.float64)
    rank_arr = np.zeros(n_anchors, dtype=np.int32)
    condition_arr = np.full(n_anchors, np.inf, dtype=np.float64)

    for k in range(n_anchors):
        observations: list[tuple[int, float, float]] = []
        sigmas: list[float] = [math.nan] * len(used_ids)
        for vid in used_ids:
            anchor = anchors_per_view[vid][k]
            observations.append((vid_to_idx[vid], anchor.x, anchor.y))
            sigmas[vid_to_idx[vid]] = anchor.sigma_2d_px
        pt3d, cov, diagnostics = triangulate_anchor_multiview(
            observations,
            rotations,
            sigmas,
            return_diagnostics=True,
        )
        pts3d[k] = pt3d
        cov_arr[k] = cov
        rank_arr[k] = diagnostics.rank
        condition_arr[k] = diagnostics.condition_number
        if np.all(np.isfinite(np.diag(cov))):
            sigma_xyz[k] = np.sqrt(np.maximum(np.diag(cov), 0.0))

    # ``arc_s`` is a sampling coordinate, not the global frame definition.  If
    # an edge is locally absent from the graph reference view, use any observed
    # view for this one-dimensional bookkeeping while retaining the same 3-D
    # reference frame for the actual triangulation.
    sampling_view_id = ref_view_id if ref_view_id in anchors_per_view else used_ids[0]
    sampling_anchors = anchors_per_view[sampling_view_id]
    arc_s = np.array([a.arc_s for a in sampling_anchors], dtype=np.float64)

    return TriangulatedLine(
        line_id=line.line_id,
        pts3d=pts3d,
        sigma_xyz=sigma_xyz,
        cov=cov_arr,
        anchors_per_view=anchors_per_view,
        used_view_ids=used_ids,
        n_used=len(used_ids),
        arc_s=arc_s,
        reference_view_id=int(ref_view_id),
        rank=rank_arr,
        condition_number=condition_arr,
    )


# ---------------------------------------------------------------------------
# In-sample reprojection consistency metric
# ---------------------------------------------------------------------------


def view_disagreement_residuals(
    triangulated: TriangulatedLine,
    rotations_by_view: dict,  # view_id -> 3×3 R relative to ref
) -> dict:
    """
    For each anchor, project the triangulated 3D point back to each view and
    compare to the user's observed (x, y).

    These views were used to fit the 3-D point, so the returned residuals are
    an in-sample reprojection consistency diagnostic, not a measure of
    independent accuracy.

    Returns
    -------
    dict
        ``{view_id -> ndarray of shape (n_anchors, 2)}`` (Δx, Δy in pixels).
    """
    n = triangulated.pts3d.shape[0]
    out: dict = {}
    for vid in triangulated.used_view_ids:
        if vid not in rotations_by_view:
            continue
        R = rotations_by_view[vid]
        residuals = np.full((n, 2), np.nan, dtype=np.float64)
        anchors = triangulated.anchors_per_view[vid]
        for k in range(n):
            X, Y, Z = triangulated.pts3d[k]
            if not (np.isfinite(X) and np.isfinite(Y) and np.isfinite(Z)):
                continue
            x_pred = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z
            y_pred = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z
            residuals[k, 0] = anchors[k].x - x_pred
            residuals[k, 1] = anchors[k].y - y_pred
        out[vid] = residuals
    return out


def build_rotations_by_view(
    views_by_id: dict, used_view_ids: list[int], ref_view_id: int
) -> dict:
    """Helper: build the rotation map keyed by view_id (not list index)."""
    phi = views_by_id[ref_view_id].phi_deg
    ref_tilt = views_by_id[ref_view_id].tilt_deg
    out = {}
    for vid in used_view_ids:
        delta = math.radians(views_by_id[vid].tilt_deg - ref_tilt)
        axis = np.array(
            [math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0.0],
            dtype=np.float64,
        )
        out[vid] = rotation_matrix_from_axis(axis, delta).astype(np.float64)
    return out


__all__ = [
    "ViewSpec",
    "LineSpec",
    "TriangulatedLine",
    "TriangulationDiagnostics",
    "triangulate_anchor_multiview",
    "triangulate_line_multiview",
    "view_disagreement_residuals",
    "build_rotations_by_view",
]
