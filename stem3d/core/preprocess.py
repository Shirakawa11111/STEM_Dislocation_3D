"""Image preprocessing chain for dislocation extraction.

Default parameters: CLAHE clip 2.0 / tile 8x8,
Gaussian adaptive threshold block 21 / C 5, spur prune 6 px.

Pipeline::

    gray -> optional denoise (bm3d/nlm) -> CLAHE -> adaptive threshold
         -> border suppression -> skeletonize -> spur prune
         -> small-component removal

``suppress_border`` removes the edge/corner artifact band that the adaptive
threshold produces at image borders, and ``remove_small_components`` drops
speck-sized skeleton fragments.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def zhang_suen_thinning(bin_img: np.ndarray) -> np.ndarray:
    """Skeletonize a binary image (0/255) using Zhang-Suen thinning."""
    img = bin_img.copy() // 255
    changing1 = changing2 = True
    while changing1 or changing2:
        changing1 = []
        rows, cols = img.shape
        for x in range(1, rows - 1):
            for y in range(1, cols - 1):
                P = [
                    img[x, y],
                    img[x - 1, y],
                    img[x - 1, y + 1],
                    img[x, y + 1],
                    img[x + 1, y + 1],
                    img[x + 1, y],
                    img[x + 1, y - 1],
                    img[x, y - 1],
                    img[x - 1, y - 1],
                ]
                if P[0] != 1:
                    continue
                neighbors = sum(P[1:])
                transitions = sum(
                    (P[i] == 0 and P[i + 1] == 1) for i in range(1, 8)
                ) + (P[8] == 0 and P[1] == 1)
                if (
                    2 <= neighbors <= 6
                    and transitions == 1
                    and P[1] * P[3] * P[5] == 0
                    and P[3] * P[5] * P[7] == 0
                ):
                    changing1.append((x, y))
        for x, y in changing1:
            img[x, y] = 0

        changing2 = []
        for x in range(1, rows - 1):
            for y in range(1, cols - 1):
                P = [
                    img[x, y],
                    img[x - 1, y],
                    img[x - 1, y + 1],
                    img[x, y + 1],
                    img[x + 1, y + 1],
                    img[x + 1, y],
                    img[x + 1, y - 1],
                    img[x, y - 1],
                    img[x - 1, y - 1],
                ]
                if P[0] != 1:
                    continue
                neighbors = sum(P[1:])
                transitions = sum(
                    (P[i] == 0 and P[i + 1] == 1) for i in range(1, 8)
                ) + (P[8] == 0 and P[1] == 1)
                if (
                    2 <= neighbors <= 6
                    and transitions == 1
                    and P[1] * P[3] * P[7] == 0
                    and P[1] * P[5] * P[7] == 0
                ):
                    changing2.append((x, y))
        for x, y in changing2:
            img[x, y] = 0

    return (img * 255).astype(np.uint8)


def prune_skeleton(
    skel: np.ndarray, min_len: int = 5, max_iters: int = 60, max_pixels: int = 250000
) -> np.ndarray:
    """Prune short spurs from skeleton."""
    if min_len <= 0:
        return skel
    sk = skel.copy().astype(np.uint8)
    if np.count_nonzero(sk) > max_pixels:
        return sk
    changed = True
    iters = 0
    while changed:
        changed = False
        iters += 1
        if max_iters and iters > max_iters:
            break
        coords = np.column_stack(np.nonzero(sk))
        for x, y in coords:
            if sk[x, y] == 0:
                continue
            neigh = sk[x - 1 : x + 2, y - 1 : y + 2]
            degree = int(np.count_nonzero(neigh) - 1)
            if degree == 1:
                path = [(x, y)]
                cx, cy = x, y
                prev = None
                while len(path) < min_len:
                    neigh = sk[cx - 1 : cx + 2, cy - 1 : cy + 2]
                    nbrs = [
                        (cx + i - 1, cy + j - 1)
                        for i in range(3)
                        for j in range(3)
                        if neigh[i, j] and not (i == 1 and j == 1)
                    ]
                    # never walk back onto the pixel we came from (bounce = infinite loop)
                    nbrs = [
                        (nx, ny)
                        for nx, ny in nbrs
                        if sk[nx, ny] != 0 and (nx, ny) != prev
                    ]
                    if not nbrs:
                        break
                    nx, ny = nbrs[0]
                    path.append((nx, ny))
                    neigh2 = sk[nx - 1 : nx + 2, ny - 1 : ny + 2]
                    deg2 = int(np.count_nonzero(neigh2) - 1)
                    if deg2 != 2:
                        break
                    prev = (cx, cy)
                    cx, cy = nx, ny
                if len(path) < min_len:
                    for px, py in path:
                        sk[px, py] = 0
                    changed = True
    return sk


def denoise_gray(
    gray: np.ndarray, method: str = "none", sigma: float = 12.0
) -> np.ndarray:
    method = (method or "none").lower()
    if method == "none":
        return gray
    if method == "bm3d":
        try:
            from bm3d import BM3DStages, bm3d

            gray_f = gray.astype(np.float32) / 255.0
            sigma_f = float(sigma) / 255.0 if sigma > 1.0 else float(sigma)
            den = bm3d(
                gray_f, sigma_psd=max(1e-6, sigma_f), stage_arg=BM3DStages.ALL_STAGES
            )
            return np.clip(den * 255.0, 0.0, 255.0).astype(np.uint8)
        except Exception:
            method = "nlm"
    if method == "nlm":
        h = max(3, int(round(sigma)))
        return cv2.fastNlMeansDenoising(
            gray, None, h=h, templateWindowSize=7, searchWindowSize=21
        )
    return gray


def skeletonize_binary(binary: np.ndarray) -> np.ndarray:
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        try:
            return cv2.ximgproc.thinning(
                binary, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN
            )
        except Exception:
            return zhang_suen_thinning(binary)
    try:
        # Proper 1-px topological skeleton; preferred fallback when the
        # opencv contrib module is absent (plain opencv-python builds).
        from skimage.morphology import skeletonize as _sk_skeletonize

        return (_sk_skeletonize(binary > 0).astype(np.uint8)) * 255
    except ImportError:
        pass
    try:
        skel = np.zeros_like(binary)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        img = binary.copy()
        while True:
            eroded = cv2.erode(img, element)
            opened = cv2.dilate(eroded, element)
            temp = cv2.subtract(img, opened)
            skel = cv2.bitwise_or(skel, temp)
            img = eroded
            if cv2.countNonZero(img) == 0:
                break
        return skel
    except Exception:
        return zhang_suen_thinning(binary)


def suppress_border(mask: np.ndarray, margin: int) -> np.ndarray:
    """Zero out a band of ``margin`` pixels along every image border.

    Adaptive thresholding rings at image edges and FOV corners, producing
    spurious foreground there; suppressing the band before skeletonization
    removes those edge/corner artifacts at the source. ``margin <= 0``
    disables the step.
    """
    if margin <= 0:
        return mask
    out = mask.copy()
    m = int(margin)
    out[:m, :] = 0
    out[-m:, :] = 0
    out[:, :m] = 0
    out[:, -m:] = 0
    return out


def remove_small_components(skeleton: np.ndarray, min_px: int) -> np.ndarray:
    """Drop 8-connected skeleton components smaller than ``min_px`` pixels.

    Speck-sized fragments come from residual noise and thickness contrast,
    not from dislocations; removing them cleans both the display overlay and
    the downstream skeleton-sampling search space. ``min_px <= 0`` disables.
    """
    if min_px <= 0:
        return skeleton
    binary = (skeleton > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return skeleton
    out = np.zeros_like(skeleton)
    removed = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_px:
            keep = labels == i
            out[keep] = skeleton[keep]
        else:
            removed += 1
    if removed:
        logger.debug(
            "remove_small_components: dropped %d fragments < %d px", removed, min_px
        )
    return out


def preprocess(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
    block_size: int = 21,
    c_offset: int = 5,
    prune_len: int = 6,
    denoise_method: str = "none",
    denoise_sigma: float = 12.0,
    border_margin: int = 8,
    min_component_px: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply optional denoise -> CLAHE -> adaptive threshold -> border
    suppression -> skeleton -> spur prune -> small-component removal.

    Returns (enhanced, binary, skeleton)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = denoise_gray(gray, method=denoise_method, sigma=denoise_sigma)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    enhanced = clahe.apply(gray)
    block_size = block_size if block_size % 2 == 1 else block_size + 1
    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        c_offset,
    )
    binary = suppress_border(binary, border_margin)
    skeleton = skeletonize_binary(binary)
    if prune_len > 0:
        skeleton = prune_skeleton(skeleton, min_len=prune_len)
    skeleton = remove_small_components(skeleton, min_component_px)
    return enhanced, binary, skeleton
