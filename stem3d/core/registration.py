"""Image registration helpers: downscaling and phase-correlation alignment."""

from __future__ import annotations

import cv2
import numpy as np


def scale_images_max_dim(img1: np.ndarray, img2: np.ndarray, max_dim: int):
    if max_dim is None or max_dim <= 0:
        return img1, img2, 1.0
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    max_side = max(h1, w1, h2, w2)
    if max_side <= max_dim:
        return img1, img2, 1.0
    scale = float(max_dim) / float(max_side)
    new_w1 = max(1, int(round(w1 * scale)))
    new_h1 = max(1, int(round(h1 * scale)))
    new_w2 = max(1, int(round(w2 * scale)))
    new_h2 = max(1, int(round(h2 * scale)))
    img1_s = cv2.resize(img1, (new_w1, new_h1), interpolation=cv2.INTER_AREA)
    img2_s = cv2.resize(img2, (new_w2, new_h2), interpolation=cv2.INTER_AREA)
    return img1_s, img2_s, scale


def align_images(
    img_ref: np.ndarray, img_mov: np.ndarray
) -> tuple[np.ndarray, tuple[float, float]]:
    """Estimate translation using phase correlation and warp moving image."""
    gray_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_mov = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if gray_ref.shape != gray_mov.shape:
        h, w = gray_ref.shape
        interp = (
            cv2.INTER_AREA
            if gray_mov.shape[0] > h or gray_mov.shape[1] > w
            else cv2.INTER_CUBIC
        )
        img_mov = cv2.resize(img_mov, (w, h), interpolation=interp)
        gray_mov = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY).astype(np.float32)
    shift, _ = cv2.phaseCorrelate(gray_ref, gray_mov)
    dx, dy = shift  # cv2 returns the (x, y) displacement of mov relative to ref
    # apply the INVERSE displacement so the moving image lands on the reference
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    aligned = cv2.warpAffine(
        img_mov,
        M,
        (img_mov.shape[1], img_mov.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return aligned, (dx, dy)
