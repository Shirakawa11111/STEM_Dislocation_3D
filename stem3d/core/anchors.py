"""
Endpoint-anchored stereographic feature points with per-anchor width estimates.

Anchors are selected geometrically rather than by SIFT ranking:
  * Per-segment endpoint identification (degree-1 skeleton nodes).
  * Arc-length-uniform interior anchor sampling (user-controllable N per segment).
  * Per-anchor width measurement via 4 methods (binary mask thickness,
    CLAHE FWHM, raw-denoised FWHM, ResNet-denoised FWHM).
  * Per-anchor 2D position uncertainty sigma_2d derived from width.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from stem3d.core.matching import _order_component_path, _resample_polyline_2d

try:
    from scipy.optimize import curve_fit

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - scipy is in our requirements
    curve_fit = None  # type: ignore[assignment]
    _HAS_SCIPY = False

try:
    import cv2

    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    _HAS_CV2 = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Factor converting Gaussian sigma to Full-Width-Half-Maximum.
_SIGMA_TO_FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))  # ~= 2.3548200450309493

#: Floor on sigma_2d to avoid reporting sub-pixel certainty below the limit of
#: the binary mask resolution.
_SIGMA_FLOOR_PX = 0.5


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Anchor:
    """One feature-point anchor with position, role, tangent, and 4 widths."""

    # --- Geometry ---
    x: float
    y: float
    line_id: int
    role: str  # "endpoint_start" | "endpoint_end" | "interior"
    tangent_deg: float
    arc_s: float

    # --- Width measurements (NaN if measurement failed) ---
    width_A_mask: float
    width_B_clahe: float
    width_C_raw: float
    width_D_resnet: float

    # --- Derived uncertainty ---
    sigma_2d_px: float

    # --- Fit quality (Gaussian R^2 for B/C/D) ---
    fit_r2_B: float = float("nan")
    fit_r2_C: float = float("nan")
    fit_r2_D: float = float("nan")

    def valid(self) -> bool:
        """True if at least one width measurement produced a finite result."""
        widths = (
            self.width_A_mask,
            self.width_B_clahe,
            self.width_C_raw,
            self.width_D_resnet,
        )
        return any(np.isfinite(w) and w > 0 for w in widths)


# ---------------------------------------------------------------------------
# Numerical primitives
# ---------------------------------------------------------------------------


def _gaussian(
    x: np.ndarray, amp: float, mu: float, sigma: float, offset: float
) -> np.ndarray:
    """1D Gaussian: amp * exp(-(x-mu)^2 / (2 sigma^2)) + offset."""
    return amp * np.exp(-((x - mu) ** 2) / (2.0 * sigma**2)) + offset


def fit_fwhm_from_profile(
    profile: Sequence[float],
    invert: bool = True,
    min_sigma_px: float = 0.5,
    max_sigma_factor: float = 1.0,
) -> tuple[float, float]:
    """
    Fit a 1D Gaussian to ``profile`` and return ``(FWHM_pixels, r2_goodness)``.

    Parameters
    ----------
    profile : sequence of float
        1D intensity profile sampled perpendicular to the dislocation tangent.
    invert : bool, default True
        If True, treat dark-on-bright (dislocations are dark in BF-STEM) by
        flipping the sign of the signal so the Gaussian peaks up.
    min_sigma_px : float
        Reject fits with sigma below this (sub-pixel spurious).
    max_sigma_factor : float
        Reject fits with sigma larger than this times profile length
        (unphysical — the fit absorbed the whole profile).

    Returns
    -------
    fwhm : float
        Full Width Half Maximum in pixels, or NaN on fit failure / rejection.
    r2 : float
        Coefficient of determination of the Gaussian fit (1.0 perfect).
        Returned as 0.0 on fit failure.
    """
    if not _HAS_SCIPY:
        return float("nan"), 0.0

    profile_arr = np.asarray(profile, dtype=float)
    # Drop NaNs (border-of-image samples); require at least 7 valid points
    finite = np.isfinite(profile_arr)
    if int(np.sum(finite)) < 7:
        return float("nan"), 0.0

    x = np.arange(len(profile_arr), dtype=float)[finite]
    signal = -profile_arr[finite] if invert else profile_arr[finite]

    amp0 = float(signal.max() - signal.min())
    if amp0 < 1e-6:
        return float("nan"), 0.0
    mu0 = float(x[np.argmax(signal)])
    sigma0 = max(1.5, len(x) / 6.0)
    offset0 = float(signal.min())

    try:
        popt, _ = curve_fit(
            _gaussian,
            x,
            signal,
            p0=[amp0, mu0, sigma0, offset0],
            maxfev=800,
        )
    except Exception:
        return float("nan"), 0.0

    sigma_fit = abs(float(popt[2]))
    if sigma_fit < min_sigma_px:
        return float("nan"), 0.0
    if sigma_fit > max_sigma_factor * len(profile_arr):
        return float("nan"), 0.0

    fwhm = _SIGMA_TO_FWHM * sigma_fit

    # Goodness of fit
    resid = signal - _gaussian(x, *popt)
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((signal - signal.mean()) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot

    return float(fwhm), float(r2)


def mask_thickness_at_center(profile_binary: Sequence[int]) -> float:
    """
    Return the count of consecutive 1-valued samples passing through the
    center of a 1D binary profile.

    Returns 0.0 if the center sample is off-dislocation (=0).

    Accepts 0/1 or 0/255 binary encoding.
    """
    b = np.asarray(profile_binary)
    n = len(b)
    if n == 0:
        return 0.0
    b01 = (b > 0).astype(np.int32)
    center = n // 2
    if b01[center] == 0:
        return 0.0
    left = center
    while left > 0 and b01[left - 1] == 1:
        left -= 1
    right = center
    while right < n - 1 and b01[right + 1] == 1:
        right += 1
    return float(right - left + 1)


def extract_normal_profile(
    img: np.ndarray,
    center_xy: tuple[float, float],
    tangent_deg: float,
    half_width_px: int,
) -> np.ndarray:
    """
    Sample a 1D intensity profile of ``img`` along the direction perpendicular
    to ``tangent_deg`` (so perpendicular = tangent + 90°), centred at
    ``center_xy``, with ``2*half_width_px + 1`` samples.

    Uses bilinear interpolation. Returns NaN for any sample that lands
    outside the image.

    Notes
    -----
    Convention: the image array is indexed ``img[row=y, col=x]``.
    ``tangent_deg`` is measured CCW from the +x axis in image coordinates
    (consistent with ``math.atan2(dy, dx)`` * 180 / pi).
    """
    h, w = img.shape[:2]

    # Perpendicular direction: rotate tangent by +90 deg
    normal_rad = math.radians(tangent_deg + 90.0)
    dx = math.cos(normal_rad)
    dy = math.sin(normal_rad)

    n_samples = 2 * int(half_width_px) + 1
    offsets = np.arange(-half_width_px, half_width_px + 1, dtype=np.float64)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    xs = cx + offsets * dx
    ys = cy + offsets * dy

    profile = np.empty(n_samples, dtype=np.float64)
    img_f = img.astype(np.float64)

    for i in range(n_samples):
        fx = xs[i]
        fy = ys[i]
        if not (0.0 <= fx <= w - 1.0) or not (0.0 <= fy <= h - 1.0):
            profile[i] = np.nan
            continue
        x0 = int(math.floor(fx))
        y0 = int(math.floor(fy))
        x1 = min(x0 + 1, w - 1)
        y1 = min(y0 + 1, h - 1)
        wx = fx - x0
        wy = fy - y0
        v = (
            (1.0 - wx) * (1.0 - wy) * img_f[y0, x0]
            + wx * (1.0 - wy) * img_f[y0, x1]
            + (1.0 - wx) * wy * img_f[y1, x0]
            + wx * wy * img_f[y1, x1]
        )
        profile[i] = v
    return profile


def compute_anchor_widths(
    center_xy: tuple[float, float],
    tangent_deg: float,
    img_raw: np.ndarray,
    img_clahe: np.ndarray,
    mask_binary: np.ndarray,
    img_resnet: np.ndarray | None = None,
    half_width_px: int = 15,
    fit_r2_threshold: float = 0.7,
) -> dict:
    """
    Measure width at a single anchor using all four methods.

    Returns a dict with keys:
        width_A_mask, width_B_clahe, width_C_raw, width_D_resnet,
        fit_r2_B, fit_r2_C, fit_r2_D, sigma_2d_px
    """
    # --- A: binary mask thickness ---
    profile_A = extract_normal_profile(
        mask_binary, center_xy, tangent_deg, half_width_px
    )
    # For binary data, NaNs (out-of-image) should be treated as 0.
    profile_A_int = np.where(np.isfinite(profile_A), profile_A, 0.0)
    width_A = mask_thickness_at_center(profile_A_int.astype(np.int32))

    # --- B/C/D: Gaussian-FWHM from intensity profiles ---
    profile_B = extract_normal_profile(img_clahe, center_xy, tangent_deg, half_width_px)
    width_B, r2_B = fit_fwhm_from_profile(profile_B, invert=True)

    profile_C = extract_normal_profile(img_raw, center_xy, tangent_deg, half_width_px)
    width_C, r2_C = fit_fwhm_from_profile(profile_C, invert=True)

    if img_resnet is not None:
        profile_D = extract_normal_profile(
            img_resnet, center_xy, tangent_deg, half_width_px
        )
        width_D, r2_D = fit_fwhm_from_profile(profile_D, invert=True)
    else:
        width_D, r2_D = float("nan"), float("nan")

    # Consolidated sigma: use min of valid fwhm measurements / FWHM-to-sigma.
    candidate_widths = []
    # A (mask) is always geometric; include if > 0.
    if width_A > 0:
        candidate_widths.append(width_A)
    if np.isfinite(width_B) and r2_B >= fit_r2_threshold:
        candidate_widths.append(width_B)
    if np.isfinite(width_C) and r2_C >= fit_r2_threshold:
        candidate_widths.append(width_C)
    if np.isfinite(width_D) and (not np.isfinite(r2_D) or r2_D >= fit_r2_threshold):
        candidate_widths.append(width_D)

    if candidate_widths:
        sigma_2d = max(_SIGMA_FLOOR_PX, min(candidate_widths) / _SIGMA_TO_FWHM)
    else:
        sigma_2d = float("nan")

    return dict(
        width_A_mask=float(width_A),
        width_B_clahe=float(width_B),
        width_C_raw=float(width_C),
        width_D_resnet=float(width_D),
        fit_r2_B=float(r2_B),
        fit_r2_C=float(r2_C),
        fit_r2_D=float(r2_D),
        sigma_2d_px=float(sigma_2d),
    )


def estimate_tangent_deg_from_path(
    path: np.ndarray,
    index: int,
    window: int = 2,
) -> float:
    """
    Estimate local tangent direction (deg) at path[index] by fitting a line
    through neighbors within ``window`` indices on each side.

    ``path`` is an (N, 2) array of pixel coordinates in (col=x, row=y) order.
    """
    path = np.asarray(path, dtype=float)
    n = path.shape[0]
    if n < 2:
        return 0.0
    i0 = max(0, index - window)
    i1 = min(n, index + window + 1)
    segment = path[i0:i1]
    if segment.shape[0] < 2:
        return 0.0
    # Use first and last points of the window for robustness.
    dx = segment[-1, 0] - segment[0, 0]
    dy = segment[-1, 1] - segment[0, 1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return 0.0
    return math.degrees(math.atan2(dy, dx))


# ---------------------------------------------------------------------------
# Segment iteration
# ---------------------------------------------------------------------------


def _iter_skeleton_components(
    skeleton: np.ndarray,
    min_length_px: int,
) -> Iterable[tuple[int, np.ndarray, bool]]:
    """
    Yield ``(component_id, ordered_path, closed)`` for each skeleton component
    whose *pixel area* >= min_length_px.  Small components are filtered early
    via ``cv2.connectedComponentsWithStats`` (much faster than Python BFS),
    and only surviving components go through the expensive topology
    ordering in :func:`stem3d.core.matching._order_component_path`.

    Arc length is re-computed from the ordered path after tracing, so final
    anchors always satisfy the ``min_length_px`` constraint in arc-length
    terms as well (strictly tighter than pixel area).
    """
    # cv2 path: fast C++ connected components + area filter.
    if _HAS_CV2:
        skel_u8 = (skeleton > 0).astype(np.uint8)
        n_cc, labels, stats, _centroids = cv2.connectedComponentsWithStats(
            skel_u8, connectivity=8
        )
        component_id = 0
        for lbl in range(1, n_cc):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < max(2, min_length_px):
                continue
            ys_c, xs_c = np.nonzero(labels == lbl)
            if ys_c.size < 2:
                continue
            # _order_component_path expects a list of (row, col) tuples.
            component = list(zip(ys_c.tolist(), xs_c.tolist()))
            try:
                path, closed = _order_component_path(skeleton, component)
            except Exception:
                continue
            if path.shape[0] < 2:
                continue
            diffs = np.diff(path, axis=0)
            arc_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
            if arc_len < min_length_px:
                continue
            # _order_component_path returns (row, col) — convert to (x=col, y=row).
            path_xy = np.column_stack([path[:, 1], path[:, 0]]).astype(np.float64)
            yield component_id, path_xy, closed
            component_id += 1
        return

    # Fallback: Python BFS (slow on large skeletons).
    ys, xs = np.nonzero(skeleton)
    if ys.size == 0:
        return

    visited = np.zeros_like(skeleton, dtype=bool)
    component_id = 0
    for y0, x0 in zip(ys, xs):
        if visited[y0, x0]:
            continue
        queue = [(int(y0), int(x0))]
        component: list[tuple[int, int]] = []
        visited[y0, x0] = True
        while queue:
            ypt, xpt = queue.pop()
            component.append((ypt, xpt))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nyp, nxp = ypt + dy, xpt + dx
                    if 0 <= nyp < skeleton.shape[0] and 0 <= nxp < skeleton.shape[1]:
                        if skeleton[nyp, nxp] and not visited[nyp, nxp]:
                            visited[nyp, nxp] = True
                            queue.append((nyp, nxp))

        if len(component) < max(2, min_length_px):
            continue
        try:
            path, closed = _order_component_path(skeleton, component)
        except Exception:
            continue
        if path.shape[0] < 2:
            continue
        diffs = np.diff(path, axis=0)
        arc_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
        if arc_len < min_length_px:
            continue
        path_xy = np.column_stack([path[:, 1], path[:, 0]]).astype(np.float64)
        yield component_id, path_xy, closed
        component_id += 1


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def endpoint_anchor_and_measure_width(
    img_raw: np.ndarray,
    img_clahe: np.ndarray,
    mask_binary: np.ndarray,
    skeleton: np.ndarray,
    img_resnet: np.ndarray | None = None,
    n_per_segment: int = 5,
    min_segment_length_px: int = 20,
    normal_half_width_px: int = 15,
    fit_r2_threshold: float = 0.7,
) -> list[Anchor]:
    """
    Produce a list of :class:`Anchor` for each qualifying skeleton segment.
    """
    anchors: list[Anchor] = []

    for comp_id, path_xy, closed in _iter_skeleton_components(
        skeleton, min_segment_length_px
    ):
        # Resample the path to n_per_segment anchors (endpoints + interior).
        sampled = _resample_polyline_2d(path_xy, n_per_segment, closed)
        if sampled.shape[0] == 0:
            continue

        # Arc length along the segment, for per-anchor arc_s.
        diffs = np.diff(path_xy, axis=0)
        arc_len_total = float(np.sum(np.linalg.norm(diffs, axis=1)))
        n_sampled = sampled.shape[0]

        for k in range(n_sampled):
            x_a, y_a = float(sampled[k, 0]), float(sampled[k, 1])
            # Find nearest index on original path for tangent estimation.
            dists = np.hypot(path_xy[:, 0] - x_a, path_xy[:, 1] - y_a)
            nearest_idx = int(np.argmin(dists))
            tangent_deg = estimate_tangent_deg_from_path(path_xy, nearest_idx)

            if n_sampled == 1:
                arc_s = 0.0
            else:
                arc_s = arc_len_total * (k / (n_sampled - 1))

            if k == 0 and not closed:
                role = "endpoint_start"
            elif k == n_sampled - 1 and not closed:
                role = "endpoint_end"
            else:
                role = "interior"

            widths = compute_anchor_widths(
                center_xy=(x_a, y_a),
                tangent_deg=tangent_deg,
                img_raw=img_raw,
                img_clahe=img_clahe,
                mask_binary=mask_binary,
                img_resnet=img_resnet,
                half_width_px=normal_half_width_px,
                fit_r2_threshold=fit_r2_threshold,
            )

            anchors.append(
                Anchor(
                    x=x_a,
                    y=y_a,
                    line_id=comp_id,
                    role=role,
                    tangent_deg=tangent_deg,
                    arc_s=arc_s,
                    **widths,
                )
            )

    return anchors


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def save_anchor_widths_csv(path: str, anchors: Sequence[Anchor]) -> None:
    """Write anchors to CSV. One row per anchor, all Anchor fields as columns."""
    if not anchors:
        # Create an empty file with the header for consistency.
        empty = Anchor(
            x=0.0,
            y=0.0,
            line_id=0,
            role="interior",
            tangent_deg=0.0,
            arc_s=0.0,
            width_A_mask=0.0,
            width_B_clahe=0.0,
            width_C_raw=0.0,
            width_D_resnet=0.0,
            sigma_2d_px=0.0,
        )
        fields = list(asdict(empty).keys())
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(fields)
        return

    fields = list(asdict(anchors[0]).keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for a in anchors:
            writer.writerow(asdict(a))


# ---------------------------------------------------------------------------
# Inter-view matching (segment-size rank + index)
# ---------------------------------------------------------------------------


def match_anchors_by_segment_and_index(
    anchors_left: Sequence[Anchor],
    anchors_right: Sequence[Anchor],
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """
    Naive correspondence by segment rank and anchor index:
    1. Group anchors by ``line_id`` within each view.
    2. Rank segments by anchor count (largest first).
    3. Pair segments by rank; within each pair, match anchors by index.

    Returns ``(pts1, pts2, matches)`` where ``pts1``/``pts2`` are (N,2) float
    arrays and ``matches`` is a list of ``(i, i)`` identity tuples (compatible
    with downstream ``triangulate_ortho`` / ``filter_matches_ransac``).
    """

    def _group_by_line(anchors: Sequence[Anchor]) -> list[list[Anchor]]:
        groups: dict = {}
        for a in anchors:
            groups.setdefault(a.line_id, []).append(a)
        for k in groups:
            # Sort within-segment by arc_s so endpoint_start comes first.
            groups[k].sort(key=lambda a: a.arc_s)
        return sorted(groups.values(), key=lambda g: -len(g))

    g_l = _group_by_line(anchors_left)
    g_r = _group_by_line(anchors_right)

    pts1_list: list[tuple[float, float]] = []
    pts2_list: list[tuple[float, float]] = []
    matches: list[tuple[int, int]] = []
    idx = 0
    for seg_l, seg_r in zip(g_l, g_r):
        n = min(len(seg_l), len(seg_r))
        for k in range(n):
            pts1_list.append((seg_l[k].x, seg_l[k].y))
            pts2_list.append((seg_r[k].x, seg_r[k].y))
            matches.append((idx, idx))
            idx += 1

    pts1 = (
        np.asarray(pts1_list, dtype=np.float32)
        if pts1_list
        else np.empty((0, 2), dtype=np.float32)
    )
    pts2 = (
        np.asarray(pts2_list, dtype=np.float32)
        if pts2_list
        else np.empty((0, 2), dtype=np.float32)
    )
    return pts1, pts2, matches


# ---------------------------------------------------------------------------
# Polyline-based anchors (no skeleton dependency)
# ---------------------------------------------------------------------------


def polyline_anchor_and_measure_width(
    img_raw: np.ndarray,
    polyline_xy: np.ndarray,
    img_clahe: np.ndarray | None = None,
    img_resnet: np.ndarray | None = None,
    n_anchors: int = 10,
    normal_half_width_px: int = 15,
    fit_r2_threshold: float = 0.7,
    line_id: int = 0,
    view_id: int = 0,
    local_otsu_radius: int = 8,
) -> list[Anchor]:
    """
    Generate ``n_anchors`` arc-length-uniform anchors along a user-defined
    polyline and measure width at each via up to 4 methods.

    No skeleton, no global binary mask — width-A is computed from a *local*
    Otsu binarization of an ``(2*local_otsu_radius+1)`` patch around each
    anchor (still useful as a geometric cross-check on the FWHM methods).

    Parameters
    ----------
    img_raw : ndarray
        Grayscale denoised input image (raw-denoised).
    polyline_xy : ndarray, shape (M, 2)
        User-clicked nodes ``[endpoint_start, waypoint_1, ..., endpoint_end]``.
        Must have at least 2 points.
    img_clahe : ndarray, optional
        Pre-computed CLAHE-enhanced image for B-method FWHM. If None, B is NaN.
    img_resnet : ndarray, optional
        Pre-computed ResNet-denoised image for D-method FWHM. If None, D is NaN.
    n_anchors : int, default 10
        Total anchors including the two endpoints.
    normal_half_width_px : int, default 15
        Half-width of the perpendicular intensity profile.
    fit_r2_threshold : float, default 0.7
        Minimum Gaussian R² to accept a FWHM into the σ_2D pool.
    line_id : int
        Identifier of the dislocation line; carried through to ``Anchor.line_id``.
    view_id : int
        Identifier of the source view; stored in ``Anchor.view_id`` so
        downstream multi-view code can group anchors.
    local_otsu_radius : int, default 8
        Patch half-size for the local Otsu mask used by width-A.

    Returns
    -------
    list of Anchor
    """
    polyline = np.asarray(polyline_xy, dtype=np.float64)
    if polyline.ndim != 2 or polyline.shape[1] != 2 or polyline.shape[0] < 2:
        raise ValueError("polyline_xy must have shape (M, 2) with M >= 2")
    if n_anchors < 2:
        raise ValueError("n_anchors must be >= 2 (need start + end)")

    # Arc-length-uniform sampling along the polyline.
    sampled = _resample_polyline_2d(polyline, n_anchors, closed=False)
    if sampled.shape[0] != n_anchors:  # numerical edge case
        sampled = sampled[:n_anchors]

    # Total arc length for arc_s computation.
    diffs = np.diff(polyline, axis=0)
    total_arc = float(np.sum(np.linalg.norm(diffs, axis=1)))

    # CLAHE fallback: if not given, compute on the fly so width-B is informative.
    if img_clahe is None:
        if _HAS_CV2:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img_clahe_local = clahe.apply(
                img_raw if img_raw.dtype == np.uint8 else img_raw.astype(np.uint8)
            )
        else:
            img_clahe_local = img_raw  # graceful degradation
    else:
        img_clahe_local = img_clahe

    anchors: list[Anchor] = []
    for k in range(sampled.shape[0]):
        x_a = float(sampled[k, 0])
        y_a = float(sampled[k, 1])

        # Local tangent: from sampled[k-1] -> sampled[k+1].
        if 0 < k < sampled.shape[0] - 1:
            tx = sampled[k + 1, 0] - sampled[k - 1, 0]
            ty = sampled[k + 1, 1] - sampled[k - 1, 1]
        elif k == 0:
            tx = sampled[1, 0] - sampled[0, 0]
            ty = sampled[1, 1] - sampled[0, 1]
        else:
            tx = sampled[-1, 0] - sampled[-2, 0]
            ty = sampled[-1, 1] - sampled[-2, 1]
        if abs(tx) < 1e-9 and abs(ty) < 1e-9:
            tangent_deg = 0.0
        else:
            tangent_deg = math.degrees(math.atan2(ty, tx))

        arc_s = total_arc * (k / max(1, sampled.shape[0] - 1))
        if k == 0:
            role = "endpoint_start"
        elif k == sampled.shape[0] - 1:
            role = "endpoint_end"
        else:
            role = "interior"

        # Local Otsu mask for width-A (no global skeleton/binarize needed).
        local_mask = _local_otsu_mask(img_raw, (x_a, y_a), local_otsu_radius)

        widths = compute_anchor_widths(
            center_xy=(x_a, y_a),
            tangent_deg=tangent_deg,
            img_raw=img_raw,
            img_clahe=img_clahe_local,
            mask_binary=local_mask,
            img_resnet=img_resnet,
            half_width_px=normal_half_width_px,
            fit_r2_threshold=fit_r2_threshold,
        )

        anchor = Anchor(
            x=x_a,
            y=y_a,
            line_id=line_id,
            role=role,
            tangent_deg=tangent_deg,
            arc_s=arc_s,
            **widths,
        )
        anchor.view_id = view_id  # set on the dataclass instance
        anchors.append(anchor)

    return anchors


def _local_otsu_mask(
    img: np.ndarray, center_xy: tuple[float, float], radius: int
) -> np.ndarray:
    """
    Return a *full-size* binary mask that is non-zero only inside a square
    patch around ``center_xy`` of half-size ``radius``, where pixels darker
    than the Otsu threshold computed on that patch are set to 1.

    Used by polyline_anchor_and_measure_width to give compute_anchor_widths
    a local mask without requiring a global binarize/skeletonize pass.
    """
    h, w = img.shape[:2]
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    full_mask = np.zeros((h, w), dtype=np.uint8)
    if x1 <= x0 or y1 <= y0:
        return full_mask
    patch = img[y0:y1, x0:x1]
    if patch.size == 0:
        return full_mask
    if _HAS_CV2:
        # cv2 Otsu requires uint8.
        patch_u8 = patch.astype(np.uint8) if patch.dtype != np.uint8 else patch
        _, patch_bin = cv2.threshold(
            patch_u8, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        full_mask[y0:y1, x0:x1] = patch_bin
    else:
        # Pure-numpy Otsu fallback.
        thresh = float(np.mean(patch))
        full_mask[y0:y1, x0:x1] = (patch < thresh).astype(np.uint8)
    return full_mask


# ---------------------------------------------------------------------------
# Anchor.view_id field
# ---------------------------------------------------------------------------
# The dataclass is defined above without view_id; a class-level default makes
# attribute access work on anchors created without an explicit view_id.
if not hasattr(Anchor, "view_id"):
    Anchor.view_id = 0  # type: ignore[attr-defined]


__all__ = [
    "Anchor",
    "fit_fwhm_from_profile",
    "mask_thickness_at_center",
    "extract_normal_profile",
    "compute_anchor_widths",
    "estimate_tangent_deg_from_path",
    "endpoint_anchor_and_measure_width",
    "polyline_anchor_and_measure_width",
    "match_anchors_by_segment_and_index",
    "save_anchor_widths_csv",
    "_local_otsu_mask",
]
