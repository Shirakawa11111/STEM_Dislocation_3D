"""Orthographic tilt geometry for TEM stereo reconstruction.

Imaging model::

    x_theta = x0*cos(theta) - z*sin(theta)
    y_theta = y0                    (after in-plane rotation to the tilt axis)

``triangulate_two_view`` uses reference-view-anchored semantics (X, Y taken
from view 1; only z estimated); the general least-squares solver over
n >= 2 views is ``triangulate_multiview_ortho``, of which the two-view
anchored solve is the reference-view special case.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np

logger = logging.getLogger(__name__)

#: below this |sin(theta)| the depth axis is effectively unobservable
DEGENERATE_SIN_THETA = 1e-4


def rotation_matrix_from_axis(axis: np.ndarray, theta: float) -> np.ndarray:
    """Rodrigues rotation matrix about ``axis`` (need not be normalized)."""
    axis = np.asarray(axis, dtype=np.float32)
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    x, y, z = axis
    c = math.cos(theta)
    s = math.sin(theta)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float32,
    )


def tilt_axis_vector(tilt_axis_deg: float) -> np.ndarray:
    """In-plane tilt-axis unit vector a = [cos(phi), sin(phi), 0]."""
    phi = math.radians(tilt_axis_deg)
    return np.array([math.cos(phi), math.sin(phi), 0.0], dtype=np.float32)


def tilt_rotation(tilt_deg: float, tilt_axis_deg: float = 0.0) -> np.ndarray:
    """Rotation matrix for a stage tilt of ``tilt_deg`` about the in-plane axis."""
    return rotation_matrix_from_axis(
        tilt_axis_vector(tilt_axis_deg), math.radians(tilt_deg)
    )


def dual_axis_rotation(
    alpha_deg: float,
    beta_deg: float = 0.0,
    tilt_axis_deg: float = 0.0,
) -> np.ndarray:
    """Double-tilt TEM stage rotation ``R_beta(phi + 90°) @ R_alpha(phi)``.

    Reduces identically to :func:`tilt_rotation` when ``beta_deg == 0``.
    Returns a ``(3, 3)`` float64 proper orthogonal rotation matrix.
    """
    phi_a = math.radians(float(tilt_axis_deg))
    phi_b = phi_a + 0.5 * math.pi
    ax_a = np.array([math.cos(phi_a), math.sin(phi_a), 0.0], dtype=np.float64)
    ax_b = np.array([math.cos(phi_b), math.sin(phi_b), 0.0], dtype=np.float64)

    def _rodrigues64(axis: np.ndarray, angle_deg: float) -> np.ndarray:
        th = math.radians(float(angle_deg))
        kx, ky, kz = axis
        K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
        return (
            np.eye(3, dtype=np.float64)
            + math.sin(th) * K
            + (1.0 - math.cos(th)) * (K @ K)
        )

    r_a = _rodrigues64(ax_a, alpha_deg)
    if abs(float(beta_deg)) == 0.0:
        return r_a
    r_b = _rodrigues64(ax_b, beta_deg)
    return r_b @ r_a


def project_ortho(
    points3d: np.ndarray, tilt_deg: float, tilt_axis_deg: float = 0.0
) -> np.ndarray:
    """Orthographic projection of (N, 3) lab-frame points into the tilted view.

    Returns (N, 2) image coordinates: the first two components of R @ P.
    """
    P = np.asarray(points3d, dtype=np.float32)
    R = tilt_rotation(tilt_deg, tilt_axis_deg)
    return (R @ P.T).T[:, :2]


def project_ortho_dual_axis(
    points3d: np.ndarray,
    alpha_deg: float,
    beta_deg: float = 0.0,
    tilt_axis_deg: float = 0.0,
    *,
    rotation_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Orthographic projection under a double-tilt ``(alpha, beta)`` or arbitrary SO(3) rotation."""
    P = np.asarray(points3d, dtype=np.float64)
    one = P.ndim == 1
    P2 = np.atleast_2d(P)
    if P2.shape[1] != 3:
        raise ValueError("points3d must have shape (N, 3) or (3,)")
    if rotation_matrix is not None:
        R = np.asarray(rotation_matrix, dtype=np.float64)
        if R.shape != (3, 3):
            raise ValueError("rotation_matrix must have shape (3, 3)")
    else:
        R = dual_axis_rotation(alpha_deg, beta_deg, tilt_axis_deg)
    proj = (R @ P2.T).T[:, :2]
    return proj[0] if one else proj


def triangulate_two_view(
    pts1: np.ndarray,
    pts2: np.ndarray,
    matches: Sequence[tuple[int, int]],
    tilt_deg: float,
    tilt_axis_deg: float = 0.0,
    degenerate: str = "warn",
) -> np.ndarray:
    """Reference-view-anchored orthographic triangulation.

    (X, Y) are taken from the untilted view; the single unknown z is solved
    per match by least squares from the tilted view's two equations.

    ``degenerate`` policy for |sin(theta)| < DEGENERATE_SIN_THETA:
      - "warn": log a warning and set z = 0
      - "raise": raise ValueError

    Returns a (3, N) float32 array.
    """
    pts1 = np.asarray(pts1, dtype=np.float32)
    pts2 = np.asarray(pts2, dtype=np.float32)
    if pts1.size == 0 or pts2.size == 0 or len(matches) == 0:
        return np.empty((3, 0), dtype=np.float32)
    theta = math.radians(tilt_deg)
    if abs(math.sin(theta)) < DEGENERATE_SIN_THETA:
        if degenerate == "raise":
            raise ValueError("Tilt angle too small for triangulation.")
        logger.warning(
            "Degenerate tilt geometry (|sin theta| < %g): depth is unobservable, z forced to 0.",
            DEGENERATE_SIN_THETA,
        )
    R = tilt_rotation(tilt_deg, tilt_axis_deg)
    pts3d = np.zeros((3, len(matches)), dtype=np.float32)
    for k, (i1, i2) in enumerate(matches):
        x1, y1 = pts1[i1]
        x2, y2 = pts2[i2]
        rhs = np.array(
            [x2 - (R[0, 0] * x1 + R[0, 1] * y1), y2 - (R[1, 0] * x1 + R[1, 1] * y1)],
            dtype=np.float32,
        )
        A = np.array([[R[0, 2]], [R[1, 2]]], dtype=np.float32)
        if np.linalg.norm(A) < 1e-6:
            z = 0.0
        else:
            z_solution, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
            z = float(z_solution[0])
        pts3d[:, k] = np.array([x1, y1, z], dtype=np.float32)
    return pts3d


def triangulate_multiview_ortho(
    observations: list[tuple[int, float, float]],
    tilt_degs: list[float],
    tilt_axis_deg: float = 0.0,
    ref_idx: int = 0,
):
    """Unweighted least-squares orthographic triangulation from >= 2 views.

    ``observations`` are (view_idx, x, y); rotations are taken relative to
    the reference view. Returns (3,) float32 or None when under-determined.
    For the weighted variant with covariance propagation see
    ``stem3d.core.uncertainty.triangulate_anchor_multiview``.
    """
    if len(observations) < 2:
        return None
    if ref_idx < 0 or ref_idx >= len(tilt_degs):
        return None
    tilt0 = tilt_degs[ref_idx]
    axis = tilt_axis_vector(tilt_axis_deg)
    rotations = []
    for t in tilt_degs:
        theta = math.radians(t - tilt0)
        rotations.append(rotation_matrix_from_axis(axis, theta))
    A_rows = []
    b_vals = []
    for view_idx, x, y in observations:
        if view_idx < 0 or view_idx >= len(rotations):
            continue
        R = rotations[view_idx]
        A_rows.append(R[0, :])
        b_vals.append(x)
        A_rows.append(R[1, :])
        b_vals.append(y)
    if len(A_rows) < 4:
        return None
    A = np.vstack(A_rows).astype(np.float32)
    b = np.array(b_vals, dtype=np.float32)
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return sol.astype(np.float32)


def triangulate_multiview_dual_axis(
    observations: Sequence[tuple[int, float, float]],
    view_rotations: Sequence[np.ndarray],
    ref_idx: int = 0,
) -> tuple[np.ndarray | None, float]:
    """Multi-view orthographic triangulation for dual-axis or general SO(3) views.

    Returns ``(point3d_in_ref_frame, condition_number)`` where ``point3d`` is
    ``None`` if the linear system is rank-deficient.
    """
    if len(observations) < 2 or not (0 <= ref_idx < len(view_rotations)):
        return None, math.inf
    R_ref = np.asarray(view_rotations[ref_idx], dtype=np.float64)
    A_rows: list[np.ndarray] = []
    b_vals: list[float] = []
    for view_idx, x, y in observations:
        if not (0 <= view_idx < len(view_rotations)):
            continue
        R_rel = np.asarray(view_rotations[view_idx], dtype=np.float64) @ R_ref.T
        A_rows.append(R_rel[0, :])
        b_vals.append(float(x))
        A_rows.append(R_rel[1, :])
        b_vals.append(float(y))
    if len(A_rows) < 4:
        return None, math.inf
    A = np.vstack(A_rows)
    b = np.asarray(b_vals, dtype=np.float64)
    sv = np.linalg.svd(A, compute_uv=False)
    if len(sv) < 3 or sv[-1] <= 1e-10 * sv[0]:
        return None, math.inf
    cond = float(sv[0] / sv[-1])
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return sol.astype(np.float64), cond
