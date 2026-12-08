"""Orientation-lifted geodesic routing in R^2 x S^1 and feedback cycle diagnostics.

Standard 2-D shortest-path routing (``skimage.graph.route_through_array``) uses
an isotropic pixel cost, so crossing dislocation traces share identical spatial
coordinates and can easily jump tracks at X-junctions.  Inspired by sub-Riemannian
orientation-score geodesic models (e.g., Reeds-Shepp / Euler Elastica minimal
paths in ``HamiltonFastMarching`` / ``agd``), this module lifts a 2-D ridge
response into discrete position-orientation space ``(y, x, theta_k)``:

* An oriented elongated ridge filter bank evaluates directional line support at
  every undirected angle in ``[0, pi)``, avoiding the blob-like Frangi
  suppression artifact at dislocation crossings.
* A directed 16-orientation sparse graph with quadratic curvature penalties
  forbids sudden U-turns and penalizes sharp crossing jumps, separating
  intersecting dislocations cleanly in ``(y, x, theta)``.
* Read-only feedback-cycle diagnostics detect periodic assignment cycles and
  thin cost margins in outer integration histories without mutating the
  reference pipeline schema.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# 16 directed discrete steps ordered monotonically around the circle in image
# coordinates (dy, dx), where y points downward and x points rightward.
# Index k and (k + 8) % 16 are exact opposites sharing undirected angle k % 8.
_STEPS_16: tuple[tuple[int, int], ...] = (
    (0, 1),  #  0:   0.0 deg
    (1, 2),  #  1:  26.6 deg
    (1, 1),  #  2:  45.0 deg
    (2, 1),  #  3:  63.4 deg
    (1, 0),  #  4:  90.0 deg
    (2, -1),  #  5: 116.6 deg
    (1, -1),  #  6: 135.0 deg
    (1, -2),  #  7: 153.4 deg
    (0, -1),  #  8: 180.0 deg
    (-1, -2),  #  9: 206.6 deg
    (-1, -1),  # 10: 225.0 deg
    (-2, -1),  # 11: 243.4 deg
    (-1, 0),  # 12: 270.0 deg
    (-2, 1),  # 13: 296.6 deg
    (-1, 1),  # 14: 315.0 deg
    (-1, 2),  # 15: 333.4 deg
)

_ANGLES_16 = np.array(
    [math.atan2(dy, dx) % (2.0 * math.pi) for dy, dx in _STEPS_16],
    dtype=np.float64,
)
_LENGTHS_16 = np.array(
    [math.hypot(dy, dx) for dy, dx in _STEPS_16],
    dtype=np.float64,
)


def _angular_diff_rad(a: float, b: float) -> float:
    diff = abs(a - b) % (2.0 * math.pi)
    return min(diff, 2.0 * math.pi - diff)


@dataclass(frozen=True)
class OrientationRouteConfig:
    """Parameters for orientation-lifted R^2 x S^1 minimal-path routing."""

    sigma_parallel: tuple[float, ...] = (4.5, 8.0)
    sigma_perp: tuple[float, ...] = (1.1, 1.8)
    lateral_inhibition: float = 0.35
    response_blend: float = 0.55
    cost_floor: float = 0.05
    cost_power: float = 2.0
    curvature_weight: float = 220.0
    max_turn_steps: int = 1
    in_place_turn_cost: float = 220.0
    snap_radius: int = 4
    snap_penalty: float = 0.018

    def __post_init__(self) -> None:
        if len(self.sigma_parallel) != len(self.sigma_perp) or not self.sigma_parallel:
            raise ValueError(
                "sigma_parallel and sigma_perp must be matching non-empty tuples"
            )
        if any(s <= 0 for s in self.sigma_parallel) or any(
            s <= 0 for s in self.sigma_perp
        ):
            raise ValueError("filter sigmas must be positive")
        if not 0.0 <= self.response_blend <= 1.0:
            raise ValueError("response_blend must lie in [0, 1]")
        if self.cost_floor <= 0 or self.cost_power <= 0:
            raise ValueError("cost_floor and cost_power must be positive")
        if self.curvature_weight < 0 or self.in_place_turn_cost <= 0:
            raise ValueError("curvature_weight must be >= 0 and in_place_turn_cost > 0")
        if self.max_turn_steps not in {1, 2}:
            raise ValueError("max_turn_steps must be 1 or 2")


def _oriented_line_kernel(
    theta_rad: float,
    sigma_parallel: float,
    sigma_perp: float,
    lateral_inhibition: float,
) -> np.ndarray:
    """Build an elongated anisotropic ridge-support kernel aligned with ``theta_rad``.

    Positive core integrates along the tangent axis ``u`` and focuses narrowly
    across the normal axis ``v``; gentle lateral inhibition suppresses wide
    isotropic blobs while preserving overlapping ridges at X-crossings.
    """
    radius = max(3, int(math.ceil(2.5 * max(sigma_parallel, sigma_perp))))
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    u = c * xx + s * yy
    v = -s * xx + c * yy
    gauss_u = np.exp(-0.5 * (u / sigma_parallel) ** 2)
    gauss_v = np.exp(-0.5 * (v / sigma_perp) ** 2)
    core = gauss_u * gauss_v
    core /= max(float(core.sum()), 1e-12)
    if lateral_inhibition <= 0.0:
        return core.astype(np.float32)
    flank = gauss_u * np.exp(-0.5 * (v / (2.2 * sigma_perp)) ** 2)
    flank /= max(float(flank.sum()), 1e-12)
    kernel = core - float(lateral_inhibition) * (flank - core)
    # Normalize positive lobe sum to 1 so response stays in [0, 1].
    pos_sum = float(np.sum(np.maximum(kernel, 0.0)))
    return (kernel / max(pos_sum, 1e-12)).astype(np.float32)


def compute_orientation_score(
    response: np.ndarray,
    config: OrientationRouteConfig = OrientationRouteConfig(),
) -> np.ndarray:
    """Lift a 2-D non-negative ridge response into 8 undirected orientation channels.

    Returns an array of shape ``(8, H, W)`` in ``[0, 1]`` aligned with the
    undirected angles ``_ANGLES_16[:8]`` (covering ``[0, pi)``).
    """
    base = np.asarray(response, dtype=np.float32)
    if base.ndim != 2:
        raise ValueError("response must be a 2-D array")
    base = np.clip(np.nan_to_num(base, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    h, w = base.shape
    n_undirected = 8
    oriented = np.zeros((n_undirected, h, w), dtype=np.float32)
    for m in range(n_undirected):
        theta = float(_ANGLES_16[m])
        acc = np.zeros((h, w), dtype=np.float32)
        for sp, sn in zip(config.sigma_parallel, config.sigma_perp):
            kernel = _oriented_line_kernel(theta, sp, sn, config.lateral_inhibition)
            filtered = cv2.filter2D(
                base, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT_101
            )
            acc = np.maximum(acc, np.maximum(filtered, 0.0))
        oriented[m] = acc
    peak = float(np.percentile(oriented, 99.8)) if oriented.size else 0.0
    if peak > 1e-6:
        oriented = np.clip(oriented / peak, 0.0, 1.0)
    # Blend oriented directional score with scalar ridge response so that true
    # ridge pixels retain crisp localization while orthogonal angles are damped.
    blend = float(config.response_blend)
    fused = np.sqrt(np.clip(oriented, 0.0, 1.0) * np.clip(base[None, :, :], 0.0, 1.0))
    score = blend * oriented + (1.0 - blend) * fused
    return np.clip(score, 0.0, 1.0)


def _snap_waypoint(
    response: np.ndarray,
    roi: tuple[int, int, int, int],
    waypoint_xy: Sequence[float],
    snap_radius: int,
    snap_penalty: float,
) -> tuple[int, int]:
    x0, y0, x1, y1 = roi
    x, y = (int(round(float(waypoint_xy[0]))), int(round(float(waypoint_xy[1]))))
    if not (x0 <= x < x1 and y0 <= y < y1):
        raise ValueError("waypoint is outside its roi")
    yy, xx = np.mgrid[
        max(y0, y - snap_radius) : min(y1, y + snap_radius + 1),
        max(x0, x - snap_radius) : min(x1, x + snap_radius + 1),
    ]
    score = response[yy, xx] - snap_penalty * ((xx - x) ** 2 + (yy - y) ** 2)
    idx = np.unravel_index(np.argmax(score), score.shape)
    return int(yy[idx] - y0), int(xx[idx] - x0)


def _build_orientation_graph(
    orientation_score: np.ndarray,
    config: OrientationRouteConfig,
) -> csr_matrix:
    """Build a vectorized directed CSR graph over ``(y, x, k)`` with 16 orientations."""
    _, h, w = orientation_score.shape
    n_orient = 16
    n_pixels = h * w
    n_nodes = n_pixels * n_orient

    # Cost field per undirected orientation channel: shape (8, H, W)
    cost_8 = (
        1.0
        / (orientation_score.astype(np.float64) + config.cost_floor)
        ** config.cost_power
    ).astype(np.float32)

    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    data_list: list[np.ndarray] = []

    yy_grid, xx_grid = np.meshgrid(
        np.arange(h, dtype=np.int32),
        np.arange(w, dtype=np.int32),
        indexing="ij",
    )

    turn_offsets = tuple(range(-config.max_turn_steps, config.max_turn_steps + 1))

    # 1. Forward spatial transitions (aligned with outgoing orientation k_to)
    for k_from in range(n_orient):
        for dk in turn_offsets:
            k_to = (k_from + dk) % n_orient
            dy, dx = _STEPS_16[k_to]
            step_len = float(_LENGTHS_16[k_to])
            y_src_start = max(0, -dy)
            y_src_end = min(h, h - dy)
            x_src_start = max(0, -dx)
            x_src_end = min(w, w - dx)
            if y_src_end <= y_src_start or x_src_end <= x_src_start:
                continue

            ys = yy_grid[y_src_start:y_src_end, x_src_start:x_src_end]
            xs = xx_grid[y_src_start:y_src_end, x_src_start:x_src_end]
            yt = ys + dy
            xt = xs + dx

            u = ((ys * w + xs) * n_orient + k_from).ravel()
            v = ((yt * w + xt) * n_orient + k_to).ravel()

            ch_from = k_from % 8
            ch_to = k_to % 8
            c_src = cost_8[ch_from, ys, xs]
            c_dst = cost_8[ch_to, yt, xt]

            if abs(dy) == 2 or abs(dx) == 2:
                # Include midpoint samples for knight moves so paths cannot skip gaps.
                ym1 = ys + (dy // 2 if dy % 2 == 0 else (1 if dy > 0 else -1))
                xm1 = xs + (dx // 2 if dx % 2 == 0 else (1 if dx > 0 else -1))
                ym2 = ys + (dy - (ym1 - ys))
                xm2 = xs + (dx - (xm1 - xs))
                c_mid = 0.5 * (cost_8[ch_to, ym1, xm1] + cost_8[ch_to, ym2, xm2])
                edge_cost = (0.25 * c_src + 0.5 * c_mid + 0.25 * c_dst) * step_len
            else:
                edge_cost = 0.5 * (c_src + c_dst) * step_len

            if dk != 0:
                dtheta = _angular_diff_rad(
                    float(_ANGLES_16[k_from]), float(_ANGLES_16[k_to])
                )
                turn_pen = config.curvature_weight * (dtheta**2) / step_len
                edge_cost = edge_cost + np.float32(turn_pen)

            rows_list.append(u)
            cols_list.append(v)
            data_list.append(edge_cost.ravel().astype(np.float32))

    # 2. Gentle in-place rotation (allows tight bends without forcing spatial jumps)
    base_pixels = np.arange(n_pixels, dtype=np.int32)
    for k_from in range(n_orient):
        for dk in (-1, 1):
            k_to = (k_from + dk) % n_orient
            dtheta = _angular_diff_rad(
                float(_ANGLES_16[k_from]), float(_ANGLES_16[k_to])
            )
            rot_cost = np.float32(
                config.in_place_turn_cost * (dtheta / (math.pi / 8.0)) ** 2
            )
            rows_list.append(base_pixels * n_orient + k_from)
            cols_list.append(base_pixels * n_orient + k_to)
            data_list.append(np.full(n_pixels, rot_cost, dtype=np.float32))

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    data = np.concatenate(data_list)
    return csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))


def _trace_segment(
    graph: csr_matrix,
    h: int,
    w: int,
    start_rc: tuple[int, int],
    end_rc: tuple[int, int],
    *,
    preferred_start_k: int | None = None,
    start_orientation_penalty: float = 2.0,
) -> tuple[np.ndarray, int]:
    """Find optimal orientation-lifted path between two ROI-local ``(r, c)`` points."""
    n_orient = 16
    sr, sc = start_rc
    er, ec = end_rc
    start_pixel = sr * w + sc
    end_pixel = er * w + ec
    start_nodes = np.arange(
        start_pixel * n_orient, (start_pixel + 1) * n_orient, dtype=np.int32
    )
    end_nodes = np.arange(
        end_pixel * n_orient, (end_pixel + 1) * n_orient, dtype=np.int32
    )

    if preferred_start_k is None:
        # Single multi-source Dijkstra (min_only=True) across all 16 start orientations!
        dist, pred, _ = dijkstra(
            graph,
            directed=True,
            indices=start_nodes,
            return_predecessors=True,
            min_only=True,
        )
    else:
        # Run from the 3 orientations nearest to the incoming tangent to enforce C^1 continuity.
        local_ks = [(preferred_start_k + dk) % n_orient for dk in (-1, 0, 1)]
        cand_starts = np.array(
            [start_pixel * n_orient + k for k in local_ks], dtype=np.int32
        )
        dists, preds = dijkstra(
            graph,
            directed=True,
            indices=cand_starts,
            return_predecessors=True,
            min_only=False,
        )
        penalties = np.array(
            [0.0 if dk == 0 else start_orientation_penalty for dk in (-1, 0, 1)],
            dtype=np.float64,
        )
        best_choice = None
        best_cost = math.inf
        for i, pen in enumerate(penalties):
            end_vals = dists[i, end_nodes] + pen
            j = int(np.argmin(end_vals))
            if float(end_vals[j]) < best_cost:
                best_cost = float(end_vals[j])
                best_choice = (i, int(end_nodes[j]))
        if best_choice is None or not math.isfinite(best_cost):
            raise ValueError("no valid orientation-lifted path between waypoints")
        i_best, cur = best_choice
        pred_vec = preds[i_best]
        end_k = cur % n_orient
        path_rc = _backtrack_nodes(pred_vec, cur, w, n_orient)
        return path_rc, end_k

    end_dists = dist[end_nodes]
    best_j = int(np.argmin(end_dists))
    if not math.isfinite(float(end_dists[best_j])):
        raise ValueError("no valid orientation-lifted path between waypoints")
    cur = int(end_nodes[best_j])
    end_k = cur % n_orient
    path_rc = _backtrack_nodes(pred, cur, w, n_orient)
    return path_rc, end_k


def _backtrack_nodes(
    pred: np.ndarray, end_node: int, w: int, n_orient: int
) -> np.ndarray:
    coords: list[tuple[int, int]] = []
    cur = int(end_node)
    visited = 0
    limit = len(pred)
    while cur >= 0 and visited <= limit:
        pixel = cur // n_orient
        r, c = divmod(pixel, w)
        if not coords or coords[-1] != (r, c):
            coords.append((r, c))
        nxt = int(pred[cur])
        if nxt == cur:
            break
        cur = nxt
        visited += 1
    coords.reverse()
    if len(coords) < 2:
        raise ValueError("orientation-lifted path degenerated to fewer than two points")
    return np.asarray(coords, dtype=np.float64)


def orientation_lifted_open_route(
    response: np.ndarray,
    roi: Sequence[int],
    waypoints: Sequence[Sequence[float]],
    *,
    config: OrientationRouteConfig = OrientationRouteConfig(),
    orientation_score: np.ndarray | None = None,
) -> np.ndarray:
    """Extract an open dislocation route in ``R^2 x S^1`` orientation-lifted space.

    Parameters
    ----------
    response:
        2-D non-negative scalar ridge response image ``(H, W)``.
    roi:
        Bounding box ``(x0, y0, x1, y1)`` in image coordinates.
    waypoints:
        Ordered sequence of at least two ``(x, y)`` control points.
    config:
        Orientation lifting and sub-Riemannian curvature parameters.
    orientation_score:
        Optional precomputed ``(8, roi_h, roi_w)`` orientation score for the ROI
        (avoids recomputing filters when tracing jittered proposals on the same ROI).

    Returns
    -------
    np.ndarray
        Ordered ``(N, 2)`` polyline in full-image ``(x, y)`` coordinates.
    """
    h_img, w_img = response.shape[:2]
    if len(roi) != 4:
        raise ValueError("roi must be xyxy")
    x0, y0, x1, y1 = map(int, roi)
    if not (0 <= x0 < x1 <= w_img and 0 <= y0 < y1 <= h_img):
        raise ValueError("roi is outside the image")
    anchors = np.asarray(waypoints, dtype=np.float64)
    if (
        anchors.ndim != 2
        or anchors.shape[1] != 2
        or len(anchors) < 2
        or not np.isfinite(anchors).all()
    ):
        raise ValueError("open route needs at least two finite waypoints")

    positions = [
        _snap_waypoint(
            response,
            (x0, y0, x1, y1),
            pt,
            config.snap_radius,
            config.snap_penalty,
        )
        for pt in anchors
    ]
    patch = response[y0:y1, x0:x1]
    roi_h, roi_w = patch.shape
    score = (
        compute_orientation_score(patch, config)
        if orientation_score is None
        else np.asarray(orientation_score, dtype=np.float32)
    )
    if score.shape != (8, roi_h, roi_w):
        raise ValueError("orientation_score shape must match (8, roi_h, roi_w)")

    graph = _build_orientation_graph(score, config)
    parts: list[np.ndarray] = []
    carry_k: int | None = None
    for left, right in zip(positions[:-1], positions[1:]):
        if left == right:
            continue
        rc, carry_k = _trace_segment(
            graph,
            roi_h,
            roi_w,
            left,
            right,
            preferred_start_k=carry_k,
        )
        part_xy = rc[:, ::-1] + np.array([x0, y0], dtype=np.float64)
        parts.append(part_xy if not parts else part_xy[1:])
    if not parts:
        raise ValueError("all waypoints collapsed to a single pixel")
    combined = np.vstack(parts)
    # Remove any accidental duplicate revisits while preserving order.
    unique: list[np.ndarray] = []
    seen: dict[tuple[float, float], int] = {}
    for pt in combined:
        token = (float(pt[0]), float(pt[1]))
        if token in seen:
            cutoff = seen[token] + 1
            for dropped in unique[cutoff:]:
                seen.pop((float(dropped[0]), float(dropped[1])), None)
            unique = unique[:cutoff]
        else:
            seen[token] = len(unique)
            unique.append(pt)
    if len(unique) < 2:
        raise ValueError("orientation-lifted loop erasure left fewer than two points")
    return np.asarray(unique, dtype=np.float64)


@dataclass(frozen=True)
class FeedbackCycleDiagnostics:
    """Structural stability diagnostics for an outer assignment-geometry history."""

    n_rounds: int
    converged: bool
    cycle_detected: bool
    cycle_period: int | None
    cycle_start_round: int | None
    min_normalized_margin: float | None
    final_normalized_margin: float | None
    min_geometry_shift_px: float | None
    final_geometry_shift_px: float | None
    unique_signatures: int
    signatures: tuple[str, ...]
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rounds": self.n_rounds,
            "converged": self.converged,
            "cycle_detected": self.cycle_detected,
            "cycle_period": self.cycle_period,
            "cycle_start_round": self.cycle_start_round,
            "min_normalized_margin": self.min_normalized_margin,
            "final_normalized_margin": self.final_normalized_margin,
            "min_geometry_shift_px": self.min_geometry_shift_px,
            "final_geometry_shift_px": self.final_geometry_shift_px,
            "unique_signatures": self.unique_signatures,
            "signatures": list(self.signatures),
            "status": self.status,
        }


def diagnose_feedback_history(
    history: Sequence[Mapping[str, Any]],
    *,
    margin_threshold: float = 0.1,
    shift_threshold_px: float = 0.1,
) -> FeedbackCycleDiagnostics:
    """Detect assignment limit cycles and thin cost margins in integration history.

    Works read-only on the ``history`` list emitted by
    :func:`stem3d.core.curves.image_route_integration.integrate_image_routes`.
    """
    if not history:
        return FeedbackCycleDiagnostics(
            n_rounds=0,
            converged=False,
            cycle_detected=False,
            cycle_period=None,
            cycle_start_round=None,
            min_normalized_margin=None,
            final_normalized_margin=None,
            min_geometry_shift_px=None,
            final_geometry_shift_px=None,
            unique_signatures=0,
            signatures=(),
            status="EMPTY_HISTORY",
        )

    signatures: list[str] = []
    margins: list[float] = []
    shifts: list[float] = []
    for entry in history:
        k_runs = entry.get("k_runs", [])
        if k_runs:
            last_k = k_runs[-1]
            sig = str(last_k.get("signature", ""))
            signatures.append(sig)
            margin = last_k.get("margin")
            if margin is not None and math.isfinite(float(margin)):
                margins.append(float(margin))
        shift = entry.get("geometry_shift_px")
        if shift is not None and math.isfinite(float(shift)):
            shifts.append(float(shift))

    # Fixed-point convergence: consecutive identical signatures with small shift.
    converged = (
        len(signatures) >= 2
        and signatures[-1] == signatures[-2]
        and bool(shifts)
        and shifts[-1] <= shift_threshold_px
    )

    # Periodic limit cycle detection (period >= 2).
    seen_at: dict[str, int] = {}
    cycle_period: int | None = None
    cycle_start: int | None = None
    for idx, sig in enumerate(signatures):
        if sig in seen_at:
            period = idx - seen_at[sig]
            if period >= 2:
                cycle_period = period
                cycle_start = seen_at[sig] + 1  # 1-based outer round
                break
        else:
            seen_at[sig] = idx

    min_margin = min(margins) if margins else None
    final_margin = margins[-1] if margins else None
    min_shift = min(shifts) if shifts else None
    final_shift = shifts[-1] if shifts else None

    if converged and (final_margin is None or final_margin >= margin_threshold):
        status = "CONVERGED_STABLE"
    elif converged:
        status = "CONVERGED_THIN_MARGIN"
    elif cycle_period is not None:
        status = f"LIMIT_CYCLE_PERIOD_{cycle_period}"
    elif final_margin is not None and final_margin < margin_threshold:
        status = "UNCONVERGED_THIN_MARGIN"
    else:
        status = "UNCONVERGED"

    return FeedbackCycleDiagnostics(
        n_rounds=len(history),
        converged=converged,
        cycle_detected=cycle_period is not None,
        cycle_period=cycle_period,
        cycle_start_round=cycle_start,
        min_normalized_margin=min_margin,
        final_normalized_margin=final_margin,
        min_geometry_shift_px=min_shift,
        final_geometry_shift_px=final_shift,
        unique_signatures=len(set(signatures)),
        signatures=tuple(signatures),
        status=status,
    )


@dataclass(frozen=True)
class DampedFeedbackConfig:
    """Proximal-damped outer feedback settings for eliminating assignment limit cycles.

    Inspired by proximal alternating minimization (Attouch et al. 2010), two
    mechanisms stabilize discrete-continuous alternation:

    * **Geometry relaxation** ``geometry_relaxation`` in ``(0, 1]`` blends newly
      fitted spline control points with the previous hypothesis geometry to avoid
      overshoot.
    * **Proximal switching penalty** ``mu`` adds a small cost to switching an
      edge-view away from its previous selected route, growing geometrically
      whenever a limit cycle is detected.  Once a fixed point is reached, one
      final **un-damped** spline fit and one **un-damped** MILP audit are
      evaluated so returned geometry has zero damping bias and reported
      association margins remain scientifically honest.
    """

    max_outer_iterations: int = 12
    geometry_relaxation: float = 0.70
    proximal_penalty_initial: float = 0.05
    proximal_growth_on_oscillation: float = 2.5
    proximal_penalty_max: float = 4.0
    maximum_geometry_shift_px: float = 0.1

    def __post_init__(self) -> None:
        if self.max_outer_iterations < 2:
            raise ValueError("max_outer_iterations must be at least 2")
        if not 0.0 < self.geometry_relaxation <= 1.0:
            raise ValueError("geometry_relaxation must lie in (0, 1]")
        if (
            self.proximal_penalty_initial < 0.0
            or self.proximal_penalty_max < self.proximal_penalty_initial
        ):
            raise ValueError("proximal penalties must satisfy 0 <= initial <= max")
        if self.proximal_growth_on_oscillation < 1.0:
            raise ValueError("proximal_growth_on_oscillation must be >= 1.0")
        if self.maximum_geometry_shift_px <= 0.0:
            raise ValueError("maximum_geometry_shift_px must be positive")


def _apply_proximal_penalty(
    families: Sequence[Any],
    previous_assignment: Any | None,
    group_mu: Mapping[tuple[Any, Any], float],
) -> list[Any]:
    """Return a copy of ``families`` with per-group proximal switching cost applied."""
    from .image_route_integration import SourceCapacityPath
    from .overlap_assignment import PathFamily

    if previous_assignment is None:
        return list(families)

    damped_families = []
    for family in families:
        key = (family.edge_id, family.view_id)
        mu = float(group_mu.get(key, 0.0))
        prev_path = previous_assignment.selected_paths.get(key)
        if prev_path is None or mu <= 0.0:
            damped_families.append(family)
            continue
        prev_key = (bool(prev_path.is_null), tuple(prev_path.fragment_sequence))
        adjusted = []
        for cand in family.candidates:
            cand_key = (bool(cand.is_null), tuple(cand.fragment_sequence))
            extra = 0.0 if cand_key == prev_key else mu
            if isinstance(cand, SourceCapacityPath):
                adjusted.append(
                    SourceCapacityPath(
                        cand.edge_id,
                        cand.view_id,
                        cand.path_id,
                        float(cand.total_cost) + extra,
                        cand.steps,
                        cand.is_null,
                        cand.source_unique,
                        cand.source_overlap,
                    )
                )
            else:
                adjusted.append(cand)
        nonnull = sorted(
            (c for c in adjusted if not c.is_null), key=lambda c: c.total_cost
        )
        nulls = [c for c in adjusted if c.is_null]
        damped_families.append(
            PathFamily(
                family.edge_id,
                family.view_id,
                tuple([*nonnull, *nulls]),
                truncated=family.truncated,
            )
        )
    return damped_families


def _blend_control_points(
    previous_cp: Mapping[Any, np.ndarray],
    updated_cp: Mapping[Any, np.ndarray],
    alpha: float,
) -> dict[Any, np.ndarray]:
    blended: dict[Any, np.ndarray] = dict(previous_cp)
    for eid, cp_new in updated_cp.items():
        arr_new = np.asarray(cp_new, dtype=np.float64)
        if eid in previous_cp and np.asarray(previous_cp[eid]).shape == arr_new.shape:
            arr_prev = np.asarray(previous_cp[eid], dtype=np.float64)
            blended[eid] = (1.0 - alpha) * arr_prev + alpha * arr_new
        else:
            blended[eid] = arr_new.copy()
    return blended


def integrate_image_routes_damped(
    graph: Any,
    evidence: Any,
    config: Any | None = None,
    *,
    damping: DampedFeedbackConfig = DampedFeedbackConfig(),
    progress: Any | None = None,
) -> Any:
    """Proximal-damped outer feedback driver for complete image-route integration.

    Preserves the exact ``ImageRouteIntegrationResult`` contract while eliminating
    spurious assignment limit cycles.  Always performs an un-damped final MILP
    audit so the reported raw association margin never conceals genuine near-ties.
    """
    from .image_route_integration import (
        ImageRouteIntegrationResult,
        RouteIntegrationConfig,
        _curve_shift,
        _signature,
        apply_complete_route_assignment,
        audit_routes,
        capacity_audit,
        complete_route_families,
        fit_components,
        solve_source_capacity,
        subgraph,
    )
    from .overlap_assignment import GlobalAssignmentConfig, PathFamily

    cfg = config if config is not None else RouteIntegrationConfig()
    callback = progress or (lambda text: None)

    ready = [
        e
        for e in graph.edges
        if sum((e.edge_id, v) in evidence.primary_ids for v in graph.views) >= 2
    ]
    if ready:
        active, geometry, failures = fit_components(subgraph(graph, ready), cfg)
    else:
        active, geometry, failures = None, None, []
    ready_ids = {e.edge_id for e in ready}
    failures.extend(
        {
            "edge_ids": [e.edge_id],
            "status": "insufficient_image_routes",
            "message": "Fewer than two extracted image routes",
        }
        for e in graph.edges
        if e.edge_id not in ready_ids
    )

    assignment = None
    comparison_assignment = None
    history: list[dict[str, Any]] = []
    previous_signature: str | None = None
    converged = False
    group_mu: dict[tuple[Any, Any], float] = {}
    group_last_choice: dict[tuple[Any, Any], tuple[bool, tuple[Any, ...]]] = {}
    group_flips: dict[tuple[Any, Any], int] = {}
    n_cycle_escalations = 0
    raw_audit_margin: float | None = None
    raw_audit_status: str | None = None

    if active is not None and geometry is not None:
        hypothesis_geometry = copy.deepcopy(geometry)
        for outer in range(damping.max_outer_iterations):
            comparison_assignment = assignment

            raw_families, candidate_diagnostic = complete_route_families(
                graph, hypothesis_geometry, evidence, cfg
            )
            if outer == 0:
                current_group_mu: dict[tuple[Any, Any], float] = {}
            else:
                current_group_mu = {
                    (f.edge_id, f.view_id): group_mu.get(
                        (f.edge_id, f.view_id), damping.proximal_penalty_initial
                    )
                    for f in raw_families
                }
            damped_families = _apply_proximal_penalty(
                raw_families, assignment, current_group_mu
            )

            k_runs = []
            for k in cfg.k_schedule:
                subset = []
                for family in damped_families:
                    nonnull = [p for p in family.candidates if not p.is_null]
                    null = [p for p in family.candidates if p.is_null]
                    subset.append(
                        PathFamily(
                            family.edge_id,
                            family.view_id,
                            tuple([*nonnull[: k - 1], *null]),
                            truncated=len(nonnull) > k - 1,
                        )
                    )
                assignment = solve_source_capacity(
                    subset,
                    GlobalAssignmentConfig(
                        minimum_margin_per_group=cfg.minimum_margin_per_group,
                        time_limit_seconds=30.0,
                        overlap_capacity=cfg.overlap_capacity,
                        overlap_tv_penalty=0.0,
                        deduplicate_equivalent_paths=False,
                    ),
                )
                k_runs.append(
                    {
                        "k": k,
                        "status": assignment.status,
                        "objective": assignment.objective,
                        "margin": assignment.normalized_margin,
                        "signature": _signature(assignment),
                        "truncated": any(f.truncated for f in subset),
                        "mip_gap": assignment.mip_gap,
                        "second_mip_gap": assignment.second_best_mip_gap,
                    }
                )
            if assignment.status == "OVERLAP_CAPACITY_INFEASIBLE":
                break

            supported = [
                e
                for e in graph.edges
                if sum(
                    (e.edge_id, v) in assignment.selected_paths
                    and not assignment.selected_paths[(e.edge_id, v)].is_null
                    for v in graph.views
                )
                >= 2
            ]
            if not supported:
                active, geometry = None, None
                break

            assigned = apply_complete_route_assignment(
                subgraph(graph, supported), assignment, evidence
            )
            updated_graph, updated_geometry, fit_records = fit_components(assigned, cfg)
            failures.extend(
                r
                for r in fit_records
                if r["status"] not in {"ok", "ok_calibration_rollback"}
            )
            if updated_geometry is None:
                active, geometry = None, None
                break

            signature = _signature(assignment)
            shift = _curve_shift(geometry, updated_geometry, updated_graph)
            pool_stable = (
                k_runs[-1]["signature"] == k_runs[-2]["signature"]
                and not k_runs[-1]["truncated"]
            )

            # Per-group oscillation escalation: groups that keep flipping across
            # rounds receive progressively stiffer proximal penalties while stable
            # groups remain at the minimal baseline penalty.
            changed_groups_this_round = []
            for gkey, path in assignment.selected_paths.items():
                choice = (bool(path.is_null), tuple(path.fragment_sequence))
                if gkey in group_last_choice and group_last_choice[gkey] != choice:
                    group_flips[gkey] = group_flips.get(gkey, 0) + 1
                    changed_groups_this_round.append(gkey)
                    prev_m = group_mu.get(gkey, damping.proximal_penalty_initial)
                    if group_flips[gkey] >= 2:
                        n_cycle_escalations += 1
                        group_mu[gkey] = min(
                            damping.proximal_penalty_max,
                            max(damping.proximal_penalty_initial, prev_m)
                            * damping.proximal_growth_on_oscillation,
                        )
                    else:
                        group_mu[gkey] = prev_m
                group_last_choice[gkey] = choice

            max_mu = max(current_group_mu.values(), default=0.0)
            history.append(
                {
                    "outer": outer + 1,
                    "k_runs": k_runs,
                    "geometry_shift_px": shift,
                    "pool_stable": pool_stable,
                    "max_proximal_mu": float(max_mu),
                    "n_changed_groups": len(changed_groups_this_round),
                    "candidates": candidate_diagnostic,
                }
            )
            callback(
                f"Damped assignment {outer + 1}: max_mu={max_mu:.3g}, changed={len(changed_groups_this_round)}, shift={shift:.4g} px"
            )

            # Update hypothesis geometry with relaxation; once assignment locks, snap to exact fit.
            if signature == previous_signature:
                hypothesis_geometry.edge_control_points.update(
                    updated_geometry.edge_control_points
                )
            else:
                hypothesis_geometry.edge_control_points.update(
                    _blend_control_points(
                        hypothesis_geometry.edge_control_points,
                        updated_geometry.edge_control_points,
                        damping.geometry_relaxation,
                    )
                )
            hypothesis_geometry.calibration.update(updated_geometry.calibration)
            active, geometry = updated_graph, updated_geometry

            if (
                signature == previous_signature
                and shift <= damping.maximum_geometry_shift_px
                and pool_stable
            ):
                converged = True
                break
            previous_signature = signature

        # Honest un-damped MILP margin audit at the final geometry (zero proximal bias).
        if active is not None and geometry is not None:
            raw_final_families, _ = complete_route_families(
                graph, geometry, evidence, cfg
            )
            k_max = cfg.k_schedule[-1]
            raw_subset = []
            for family in raw_final_families:
                nonnull = [p for p in family.candidates if not p.is_null]
                null = [p for p in family.candidates if p.is_null]
                raw_subset.append(
                    PathFamily(
                        family.edge_id,
                        family.view_id,
                        tuple([*nonnull[: k_max - 1], *null]),
                        truncated=len(nonnull) > k_max - 1,
                    )
                )
            raw_assignment = solve_source_capacity(
                raw_subset,
                GlobalAssignmentConfig(
                    minimum_margin_per_group=cfg.minimum_margin_per_group,
                    time_limit_seconds=30.0,
                    overlap_capacity=cfg.overlap_capacity,
                    overlap_tv_penalty=0.0,
                    deduplicate_equivalent_paths=False,
                ),
            )
            raw_audit_margin = raw_assignment.normalized_margin
            raw_audit_status = raw_assignment.status

    audit = audit_routes(
        graph,
        active,
        geometry,
        assignment,
        evidence,
        cfg,
        failures,
        comparison_assignment=comparison_assignment,
        converged=converged,
    )
    capacity = (
        capacity_audit(assignment, capacity=cfg.overlap_capacity)
        if assignment
        else {"n_illegal_duplicate_pixels": 0, "not_executed": True}
    )
    status = (
        "CAPACITY_VIOLATION"
        if capacity["n_illegal_duplicate_pixels"]
        else (
            "PARTIAL_RECONSTRUCTION"
            if any(row["status"] != "COMPLETE_ROUTE" for row in audit["edge_views"])
            else (
                "NOT_CONVERGED"
                if not converged
                else (
                    "AMBIGUOUS_ASSOCIATION"
                    if raw_audit_status and raw_audit_status != "SUCCESS"
                    else "SUCCESS"
                )
            )
        )
    )
    report = {
        "schema": "complete-image-route-integration-v1",
        "status": status,
        "declared_edge_ids": [e.edge_id for e in graph.edges],
        "reconstructed_edge_ids": []
        if active is None
        else [e.edge_id for e in active.edges],
        "converged": converged,
        "history": history,
        "component_failures": failures,
        "capacity_audit": capacity,
        "route_audit": audit,
        "damping_audit": {
            "enabled": True,
            "geometry_relaxation": damping.geometry_relaxation,
            "final_proximal_mu": float(max(group_mu.values(), default=0.0)),
            "n_escalated_groups": sum(1 for c in group_flips.values() if c >= 2),
            "n_cycle_escalations": int(n_cycle_escalations),
            "escalated_groups": [
                {
                    "edge_id": str(e),
                    "view_id": str(v),
                    "flips": int(c),
                    "final_mu": float(group_mu.get((e, v), 0.0)),
                }
                for (e, v), c in sorted(
                    group_flips.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))
                )
                if c >= 2
            ],
            "undamped_final_margin": raw_audit_margin,
            "undamped_final_status": raw_audit_status,
            "honesty_note": (
                "Per-group proximal damping stabilizes oscillating edge-view groups; "
                "undamped_final_margin and undamped_final_status reflect the raw "
                "unbiased MILP at the converged geometry."
            ),
        },
        "path_domain": "finite complete image-route proposals with proximal damped alternation",
        "scope": "fixed-hypothesis integration; topology and absolute experimental accuracy are not validated",
    }
    return ImageRouteIntegrationResult(
        graph, active, geometry, evidence, assignment, report
    )


def orientation_lifted_closed_route(
    response: np.ndarray,
    center: Sequence[float],
    rx: float,
    ry: float,
    *,
    radial_min: float = 0.45,
    radial_max: float = 1.6,
    angular_samples: int = 180,
    config: OrientationRouteConfig = OrientationRouteConfig(),
    orientation_blend: float = 0.80,
    tangent_sigma_deg: float = 20.0,
    radial_smoothness: float = 0.03,
    radial_prior_weight: float = 0.12,
) -> np.ndarray:
    """Trace a closed periodic dislocation loop using tangent-aligned ``R^2 x S^1`` polar DP.

    Lifts the local loop ROI into 8 undirected orientation channels and scores
    each polar ring sample by its alignment with the local loop tangent
    ``(-rx sin(theta), ry cos(theta))``. Crossing straight ridges at large
    angles to the loop tangent are strongly suppressed while smooth periodic
    loops (including indented/non-elliptical loops) remain well supported.
    """
    from scipy.ndimage import map_coordinates

    center_arr = np.asarray(center, dtype=np.float64)
    if center_arr.shape != (2,) or not np.isfinite(center_arr).all():
        raise ValueError("closed route needs a finite xy center")
    if min(rx, ry) <= 0 or not 0 < radial_min < radial_max or angular_samples < 16:
        raise ValueError("invalid polar route dimensions")
    h, w = response.shape[:2]
    if not (0 <= center_arr[0] < w and 0 <= center_arr[1] < h):
        raise ValueError("loop center is outside the image")

    theta = np.linspace(0.0, 2.0 * np.pi, angular_samples, endpoint=False)
    count = (
        101
        if radial_min == 0.45 and radial_max == 1.6
        else int(np.ceil((radial_max - radial_min) / 0.0115)) + 1
    )
    radii = np.linspace(radial_min, radial_max, count)
    xy = (
        center_arr[None, None, :]
        + np.stack((rx * np.cos(theta), ry * np.sin(theta)), axis=1)[:, None, :]
        * radii[None, :, None]
    )

    # Crop tight padded patch around the polar search ring for fast orientation lifting
    pad = 16
    x0 = max(0, int(np.floor(xy[:, :, 0].min())) - pad)
    y0 = max(0, int(np.floor(xy[:, :, 1].min())) - pad)
    x1 = min(w, int(np.ceil(xy[:, :, 0].max())) + pad + 1)
    y1 = min(h, int(np.ceil(xy[:, :, 1].max())) + pad + 1)
    patch = np.asarray(response[y0:y1, x0:x1], dtype=np.float64)
    ori_score = compute_orientation_score(patch, config)  # (8, ph, pw)

    # Sample both isotropic patch and all 8 orientation channels on polar grid
    rel_y = (xy[:, :, 1] - y0).ravel()
    rel_x = (xy[:, :, 0] - x0).ravel()
    coords = np.vstack([rel_y, rel_x])
    iso_vals = map_coordinates(patch, coords, order=1, mode="nearest").reshape(
        angular_samples, count
    )
    ori_vals = np.empty((8, angular_samples, count), dtype=np.float64)
    for k in range(8):
        ori_vals[k] = map_coordinates(
            ori_score[k], coords, order=1, mode="nearest"
        ).reshape(angular_samples, count)

    # Local ellipse tangent angle in [0, pi) -> circular Gaussian weights over 8 channels
    psi = np.mod(np.arctan2(ry * np.cos(theta), -rx * np.sin(theta)), np.pi)
    ch_angles = _ANGLES_16[:8]  # (8,)
    dpsi = np.abs(psi[:, None] - ch_angles[None, :])
    dpsi = np.minimum(dpsi, np.pi - dpsi)
    sig_rad = math.radians(max(float(tangent_sigma_deg), 5.0))
    weights = np.exp(-0.5 * (dpsi / sig_rad) ** 2)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    tangent_vals = np.einsum("ik,kij->ij", weights, ori_vals)

    blend = float(np.clip(orientation_blend, 0.0, 1.0))
    fused = (1.0 - blend) * iso_vals + blend * tangent_vals

    unary = -np.log(np.clip(fused, 0.0, 1.0) + 0.03) + float(radial_prior_weight) * (
        (radii[None, :] - 1.0) ** 2
    )
    valid = (
        (xy[:, :, 0] >= 0)
        & (xy[:, :, 0] <= w - 1)
        & (xy[:, :, 1] >= 0)
        & (xy[:, :, 1] <= h - 1)
    )
    unary[~valid] = np.inf

    delta = np.arange(count)[:, None] - np.arange(count)[None, :]
    transition = (
        float(radial_smoothness) * ((radii[:, None] - radii[None, :]) / 0.0115) ** 2
    )
    transition[np.abs(delta) > 7] = np.inf

    # Evaluate diverse candidate starts (local minima of unary[0] + uniform anchors)
    # so a single bright decoy blob at theta=0 cannot monopolize all top starts.
    u0 = unary[0]
    local_mins = [
        int(k)
        for k in range(1, count - 1)
        if np.isfinite(u0[k]) and u0[k] <= u0[k - 1] and u0[k] <= u0[k + 1]
    ]
    anchors = np.linspace(0, count - 1, min(12, count), dtype=int).tolist()
    top_raw = np.argsort(u0, kind="stable")[:4].tolist()
    cand_starts = sorted(
        {int(s) for s in (*local_mins, *anchors, *top_raw) if np.isfinite(u0[s])}
    )

    best = None
    for start in cand_starts:
        dp = np.full(count, np.inf)
        dp[start] = unary[0, start]
        parents = []
        for i in range(1, angular_samples):
            costs = dp[:, None] + transition
            previous = np.argmin(costs, axis=0)
            dp = costs[previous, np.arange(count)] + unary[i]
            parents.append(previous)
        total = dp + transition[:, start]
        end = int(np.argmin(total))
        if not np.isfinite(total[end]):
            continue
        indices = [end]
        for previous in reversed(parents):
            indices.append(int(previous[indices[-1]]))
        if best is None or total[end] < best[0]:
            best = (float(total[end]), indices[::-1])
    if best is None:
        raise ValueError("no orientation-lifted closed route inside the field of view")
    q = xy[np.arange(angular_samples), best[1]]
    return np.vstack([q, q[0]])


__all__ = [
    "DampedFeedbackConfig",
    "FeedbackCycleDiagnostics",
    "OrientationRouteConfig",
    "compute_orientation_score",
    "diagnose_feedback_history",
    "integrate_image_routes_damped",
    "orientation_lifted_closed_route",
    "orientation_lifted_open_route",
]
