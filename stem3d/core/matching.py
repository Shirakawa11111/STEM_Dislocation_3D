"""Anchor matching: skeleton geodesic sampling (primary) and the
SIFT/ORB descriptor baseline, with fundamental-matrix RANSAC filtering.

The sampling route walks the largest skeleton component's principal
geodesic path and takes equal-arc-length anchors, pairing them by order.
This avoids descriptor drift along smooth dislocation lines.
"""

from __future__ import annotations

import cv2
import numpy as np


def neighbors_count(skel: np.ndarray, x: int, y: int) -> int:
    return int(np.count_nonzero(skel[x - 1 : x + 2, y - 1 : y + 2]) - 1)


def estimate_anchor_count(
    skeleton: np.ndarray, px_size: float, lambda_spacing: float, nmin: int, nmax: int
) -> int:
    coords = np.column_stack(np.nonzero(skeleton))
    if coords.size == 0:
        return nmin
    L = coords.shape[0] * px_size  # arc length approx.
    nb_branch = 0
    for x, y in coords:
        if 0 < x < skeleton.shape[0] - 1 and 0 < y < skeleton.shape[1] - 1:
            nb = neighbors_count(skeleton, x, y)
            if nb > 2:
                nb_branch += 1
    n_rec = int(np.clip(np.ceil(L / lambda_spacing) + nb_branch, nmin, nmax))
    return n_rec


def detect_keypoints(enhanced: np.ndarray, skeleton: np.ndarray, n_target: int):
    mask = (skeleton > 0).astype(np.uint8)
    sift = cv2.SIFT_create() if hasattr(cv2, "SIFT_create") else None
    if sift is None:
        detector = cv2.ORB_create(nfeatures=max(500, n_target * 4))
    else:
        detector = sift
    kp, des = detector.detectAndCompute(enhanced, mask)
    if des is None or len(kp) == 0:
        return [], None
    pairs = list(zip(kp, des))
    pairs.sort(key=lambda p: p[0].response, reverse=True)
    keep = max(n_target * 2, n_target + 4)
    pairs = pairs[:keep]
    kp_sorted = [p[0] for p in pairs]
    des_sorted = np.array([p[1] for p in pairs])
    return kp_sorted, des_sorted


def keypoints_to_array(kp: list[cv2.KeyPoint]) -> np.ndarray:
    return np.array([[k.pt[0], k.pt[1]] for k in kp], dtype=np.float32)


def match_descriptors(des1, des2, ratio: float, n_keep: int):
    if des1 is None or des2 is None:
        return []
    norm = cv2.NORM_L2 if des1.dtype == np.float32 else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm)
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good.append(m)
    good = sorted(good, key=lambda m: m.distance)
    return good[:n_keep]


def filter_matches_ransac(
    pts1: np.ndarray,
    pts2: np.ndarray,
    matches: list[tuple[int, int]],
    reproj_thresh: float = 1.0,
):
    """Filter matches using fundamental-matrix RANSAC; returns filtered matches and mask."""
    if len(matches) < 8:
        return matches, None
    src = np.float32([pts1[m[0]] for m in matches])
    dst = np.float32([pts2[m[1]] for m in matches])
    F, mask = cv2.findFundamentalMat(src, dst, cv2.FM_RANSAC, reproj_thresh, 0.99)
    if mask is None:
        return matches, None
    inlier_matches = [m for m, keep in zip(matches, mask.ravel().tolist()) if keep]
    return inlier_matches, mask


def _skeleton_neighbors(skel: np.ndarray, x: int, y: int):
    neighbors = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < skel.shape[0] and 0 <= ny < skel.shape[1] and skel[nx, ny]:
                neighbors.append((nx, ny))
    return neighbors


def _extract_components(skel: np.ndarray):
    coords = np.column_stack(np.nonzero(skel))
    if coords.size == 0:
        return []
    coords_list = sorted(map(tuple, coords), key=lambda p: (p[1], p[0]))
    coords_set = set(coords_list)
    visited = set()
    components = []
    for p in coords_list:
        if p in visited:
            continue
        stack = [p]
        comp = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            for nb in _skeleton_neighbors(skel, cur[0], cur[1]):
                if nb in coords_set and nb not in visited:
                    stack.append(nb)
        components.append(comp)
    return components


def _trace_path(start, adj, closed: bool):
    path = [start]
    visited = {start}
    prev = None
    cur = start
    while True:
        neighbors = adj.get(cur, [])
        candidates = [n for n in neighbors if n != prev]
        if not candidates:
            break
        unvisited = [n for n in candidates if n not in visited]
        if unvisited:
            candidates = unvisited
        if prev is None:
            next_pt = min(candidates, key=lambda p: (p[1], p[0]))
        else:
            v_prev = np.array([cur[0] - prev[0], cur[1] - prev[1]], dtype=np.float32)
            v_prev = v_prev / (np.linalg.norm(v_prev) + 1e-6)
            next_pt = candidates[0]
            best_score = -1e9
            for n in candidates:
                v = np.array([n[0] - cur[0], n[1] - cur[1]], dtype=np.float32)
                v = v / (np.linalg.norm(v) + 1e-6)
                score = float(np.dot(v_prev, v))
                if score > best_score:
                    best_score = score
                    next_pt = n
        if closed and next_pt == start:
            break
        if next_pt in visited:
            break
        path.append(next_pt)
        visited.add(next_pt)
        prev, cur = cur, next_pt
        if closed and len(visited) == len(adj) and start in adj.get(cur, []):
            break
    return path


def _order_component_path(skel: np.ndarray, component):
    comp_set = set(component)
    adj = {
        p: [nb for nb in _skeleton_neighbors(skel, p[0], p[1]) if nb in comp_set]
        for p in comp_set
    }
    degrees = {p: len(adj[p]) for p in comp_set}
    endpoints = [p for p in comp_set if degrees[p] == 1]
    closed = (len(endpoints) == 0) and (max(degrees.values(), default=0) <= 2)
    if endpoints:
        start = min(endpoints, key=lambda p: (p[1], p[0]))
    else:
        start = min(comp_set, key=lambda p: (p[1], p[0]))
    path = _trace_path(start, adj, closed)
    if len(path) < 2:
        path = sorted(component, key=lambda p: (p[1], p[0]))
        closed = False
    elif not closed and len(path) >= 3:
        steps = np.linalg.norm(
            np.diff(np.array(path, dtype=np.float32), axis=0), axis=1
        )
        mean_step = float(np.mean(steps)) if steps.size else 0.0
        if mean_step > 0.0:
            gap = float(
                np.linalg.norm(
                    np.array(path[0], dtype=np.float32)
                    - np.array(path[-1], dtype=np.float32)
                )
            )
            if gap <= 1.5 * mean_step:
                closed = True
    return np.array(path, dtype=np.float32), closed


def _resample_polyline_2d(
    points: np.ndarray, n_samples: int, closed: bool = False
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape[0] == 0 or n_samples <= 0:
        return np.empty((0, 2), dtype=np.float32)
    if closed:
        if not np.allclose(pts[0], pts[-1]):
            pts = np.vstack([pts, pts[0]])
    segs = np.diff(pts, axis=0)
    seg_lengths = np.linalg.norm(segs, axis=1)
    total = float(seg_lengths.sum())
    if total <= 1e-8:
        return np.repeat(pts[:1], n_samples, axis=0)
    s = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    if closed:
        t = np.linspace(0.0, total, n_samples, endpoint=False)
    else:
        t = np.linspace(0.0, total, n_samples)
    resampled = np.empty((n_samples, 2), dtype=np.float32)
    for i, ti in enumerate(t):
        idx = np.searchsorted(s, ti, side="right") - 1
        idx = np.clip(idx, 0, len(seg_lengths) - 1)
        seg_len = float(seg_lengths[idx]) if seg_lengths[idx] > 0 else 1.0
        alpha = (ti - s[idx]) / seg_len
        resampled[i] = pts[idx] * (1.0 - alpha) + pts[idx + 1] * alpha
    return resampled


def _align_open_paths(pts1: np.ndarray, pts2: np.ndarray):
    if pts1.shape[0] < 2 or pts2.shape[0] < 2:
        return pts1, pts2
    c1 = pts1.mean(axis=0)
    c2 = pts2.mean(axis=0)
    d1 = np.linalg.norm((pts1[0] - c1) - (pts2[0] - c2)) + np.linalg.norm(
        (pts1[-1] - c1) - (pts2[-1] - c2)
    )
    d2 = np.linalg.norm((pts1[0] - c1) - (pts2[-1] - c2)) + np.linalg.norm(
        (pts1[-1] - c1) - (pts2[0] - c2)
    )
    if d2 < d1:
        pts2 = pts2[::-1].copy()
    return pts1, pts2


def _best_cyclic_alignment(pts_ref: np.ndarray, pts_mov: np.ndarray):
    n = pts_ref.shape[0]
    if n == 0:
        return "forward", 0
    r = pts_ref - pts_ref.mean(axis=0)
    m = pts_mov - pts_mov.mean(axis=0)
    best_cost = float("inf")
    best_shift = 0
    for s in range(n):
        diff = r - np.roll(m, s, axis=0)
        cost = float(np.sum(diff * diff))
        if cost < best_cost:
            best_cost = cost
            best_shift = s
    m_rev = m[::-1]
    best_cost_rev = float("inf")
    best_shift_rev = 0
    for s in range(n):
        diff = r - np.roll(m_rev, s, axis=0)
        cost = float(np.sum(diff * diff))
        if cost < best_cost_rev:
            best_cost_rev = cost
            best_shift_rev = s
    if best_cost_rev < best_cost:
        return "reverse", best_shift_rev
    return "forward", best_shift


def _align_closed_loops(pts1: np.ndarray, pts2: np.ndarray, n_samples: int):
    if n_samples < 3:
        return pts1[:n_samples], pts2[:n_samples]
    ref = _resample_polyline_2d(pts1, n_samples, closed=True)
    mov = _resample_polyline_2d(pts2, n_samples, closed=True)
    orient, shift = _best_cyclic_alignment(ref, mov)
    if orient == "forward":
        mov = np.roll(mov, shift, axis=0)
    else:
        mov = np.roll(mov[::-1], shift, axis=0)
    return ref, mov


def sample_along_skeleton(
    skel: np.ndarray,
    step_px: int = 10,
    prefer_loop: bool = False,
    return_closed: bool = False,
):
    """Sample points along the dominant skeleton component at fixed pixel steps."""
    components = _extract_components(skel)
    if not components:
        if return_closed:
            return np.empty((0, 2), dtype=np.float32), False
        return np.empty((0, 2), dtype=np.float32)
    ordered = []
    for comp in components:
        path, closed = _order_component_path(skel, comp)
        if path.shape[0] >= 2:
            ordered.append((path, closed))
    if not ordered:
        if return_closed:
            return np.empty((0, 2), dtype=np.float32), False
        return np.empty((0, 2), dtype=np.float32)
    if prefer_loop:
        loops = [item for item in ordered if item[1]]
        if loops:
            path, closed = max(loops, key=lambda x: x[0].shape[0])
        else:
            path, closed = max(ordered, key=lambda x: x[0].shape[0])
    else:
        path, closed = max(ordered, key=lambda x: x[0].shape[0])
    sampled = []
    last = None
    for p in path:
        if last is None:
            sampled.append(p)
            last = p
        else:
            if np.hypot(p[0] - last[0], p[1] - last[1]) >= step_px:
                sampled.append(p)
                last = p
    pts = np.array(sampled, dtype=np.float32)
    if return_closed:
        return pts, closed
    return pts


def generate_matches_by_sampling(
    skel1: np.ndarray,
    skel2: np.ndarray,
    step_px: int = 10,
    max_pts: int = 200,
    prefer_loop: bool = False,
):
    pts1, closed1 = sample_along_skeleton(
        skel1, step_px, prefer_loop=prefer_loop, return_closed=True
    )
    pts2, closed2 = sample_along_skeleton(
        skel2, step_px, prefer_loop=prefer_loop, return_closed=True
    )
    n = min(len(pts1), len(pts2), max_pts)
    if n == 0:
        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            [],
        )
    if closed1 and closed2:
        pts1, pts2 = _align_closed_loops(pts1, pts2, n)
    else:
        pts1 = pts1[:n]
        pts2 = pts2[:n]
        pts1, pts2 = _align_open_paths(pts1, pts2)
    matches = [(i, i) for i in range(n)]
    return pts1, pts2, matches
