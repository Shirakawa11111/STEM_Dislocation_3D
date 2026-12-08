"""Reconstruction quality metrics.

``compute_reproj_errors_ortho`` projects reconstructed 3D anchors back
into both views with the same orthographic tilt model and measures the
offset to the nearest skeleton pixel.  This is a
self-consistency check, not an independent measure of 3D accuracy.
"""

from __future__ import annotations

import math

import numpy as np


def resolvable_density_cm2(separation_limit_nm: float) -> float:
    """Practically resolvable dislocation areal density for a circular
    exclusion area of radius ``separation_limit_nm`` (e.g. 34 nm
    -> ~2.8e10 cm^-2)."""
    r_cm = separation_limit_nm * 1e-7
    return 1.0 / (math.pi * r_cm * r_cm)


def compute_reproj_errors_ortho(
    points1,
    points2,
    pts3d,
    matches,
    tilt_deg: float,
    tilt_axis_deg: float,
    skel1=None,
    skel2=None,
    pixel_size: float = 1.0,
):
    theta = np.deg2rad(tilt_deg)
    phi = np.deg2rad(tilt_axis_deg)
    Rphi = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    Rphit = Rphi.T
    coords1 = None
    coords2 = None
    if skel1 is not None:
        coords1 = np.column_stack(np.nonzero(skel1 > 0))
    if skel2 is not None:
        coords2 = np.column_stack(np.nonzero(skel2 > 0))

    def nearest_offset(pt, coords):
        if coords is None or coords.size == 0:
            return np.array([np.nan, np.nan], dtype=np.float32)
        diffs = coords.astype(np.float32) - pt  # (N,2)
        idx = np.argmin(np.sum(diffs * diffs, axis=1))
        return -diffs[idx]  # predicted minus nearest skeleton

    err1 = []
    err2 = []
    for _match, p3 in zip(matches, pts3d.T):
        xlab, ylab, z = p3
        x0r, y0r = Rphit @ np.array([xlab, ylab])
        # Tilt is about the aligned x' axis: x' is invariant and depth mixes
        # with the perpendicular y' coordinate.
        xt = x0r
        yt = y0r * np.cos(theta) - z * np.sin(theta)
        x0, y0 = Rphi @ np.array([x0r, y0r])
        xtl, ytl = Rphi @ np.array([xt, yt])
        pred1 = np.array([x0, y0], dtype=np.float32)
        pred2 = np.array([xtl, ytl], dtype=np.float32)
        err1.append(nearest_offset(pred1, coords1))
        err2.append(nearest_offset(pred2, coords2))
    err1 = np.array(err1) * float(pixel_size)
    err2 = np.array(err2) * float(pixel_size)
    return err1, err2
