"""End-to-end stereo pair reconstruction — the ``import stem3d`` entry point.

Runs the full chain (align -> preprocess -> skeleton sampling -> RANSAC ->
orthographic triangulation -> reprojection metrics) as one library call,
without the GUI::

    import cv2, stem3d
    r = stem3d.reconstruct_pair(cv2.imread("left.jpg"),
                                cv2.imread("right.jpg"),
                                tilt_deg=10.0)
    r.pts3d          # (3, N) reconstructed anchors
    r.mean_abs_reproj # (|dx|, |dy|) in calibrated units
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np

from stem3d.core.geometry import triangulate_two_view
from stem3d.core.matching import filter_matches_ransac, generate_matches_by_sampling
from stem3d.core.metrics import compute_reproj_errors_ortho
from stem3d.core.preprocess import preprocess
from stem3d.core.registration import align_images

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class PairResult:
    """Everything one two-view reconstruction produced."""

    pts1: np.ndarray  # (N, 2) anchors in view 1
    pts2: np.ndarray  # (N, 2) anchors in view 2 (aligned frame)
    matches: list[tuple[int, int]]  # raw order-paired matches
    inliers: list[tuple[int, int]]  # RANSAC survivors used for 3D
    pts3d: np.ndarray  # (3, N_inlier) reconstructed anchors
    align_shift: tuple[float, float]  # measured (dx, dy) of view 2 vs view 1
    reproj_err1: np.ndarray  # (N_inlier, 2) offsets in view 1 (calibrated units)
    reproj_err2: np.ndarray  # (N_inlier, 2) offsets in view 2
    skeleton1: np.ndarray
    skeleton2: np.ndarray
    params: dict[str, object]

    @property
    def mean_abs_reproj(self) -> tuple[float, float]:
        """Mean |dx|, |dy| across both views (NaN-safe)."""
        allx = np.concatenate([self.reproj_err1[:, 0], self.reproj_err2[:, 0]])
        ally = np.concatenate([self.reproj_err1[:, 1], self.reproj_err2[:, 1]])
        return float(np.nanmean(np.abs(allx))), float(np.nanmean(np.abs(ally)))

    @property
    def s_match(self) -> float:
        """Inlier survival rate N_inlier / N_raw."""
        return (len(self.inliers) / len(self.matches)) if self.matches else 0.0


def reconstruct_pair(
    img1: np.ndarray,
    img2: np.ndarray,
    tilt_deg: float,
    tilt_axis_deg: float = 0.0,
    *,
    align: bool = True,
    step_px: int = 30,
    ransac_thresh: float = 1.0,
    pixel_size: float = 1.0,
    degenerate: str = "warn",
    preprocess_kwargs: dict[str, object] | None = None,
) -> PairResult:
    """Run the documented reconstruction chain on one BGR image pair.

    ``pixel_size`` (units/px) scales the reprojection errors; leave at 1.0
    for pixel units. ``preprocess_kwargs`` forwards to
    :func:`stem3d.core.preprocess.preprocess` (e.g. ``border_margin``).
    """
    pk = dict(preprocess_kwargs or {})
    shift = (0.0, 0.0)
    if align:
        img2, shift = align_images(img1, img2)
    _, _, skel1 = preprocess(img1, **pk)
    _, _, skel2 = preprocess(img2, **pk)
    pts1, pts2, matches = generate_matches_by_sampling(skel1, skel2, step_px=step_px)
    inliers, _ = filter_matches_ransac(pts1, pts2, matches, reproj_thresh=ransac_thresh)
    pts3d = triangulate_two_view(
        pts1, pts2, inliers, tilt_deg, tilt_axis_deg, degenerate=degenerate
    )
    if len(inliers):
        err1, err2 = compute_reproj_errors_ortho(
            pts1,
            pts2,
            pts3d,
            inliers,
            tilt_deg,
            tilt_axis_deg,
            skel1=skel1,
            skel2=skel2,
            pixel_size=pixel_size,
        )
    else:
        err1 = err2 = np.empty((0, 2), dtype=np.float32)
        logger.warning("reconstruct_pair: no inlier matches; empty reconstruction")
    return PairResult(
        pts1=pts1,
        pts2=pts2,
        matches=matches,
        inliers=inliers,
        pts3d=pts3d,
        align_shift=(float(shift[0]), float(shift[1])),
        reproj_err1=err1,
        reproj_err2=err2,
        skeleton1=skel1,
        skeleton2=skel2,
        params={
            "tilt_deg": tilt_deg,
            "tilt_axis_deg": tilt_axis_deg,
            "align": align,
            "step_px": step_px,
            "ransac_thresh": ransac_thresh,
            "pixel_size": pixel_size,
            **{f"preprocess.{k}": v for k, v in pk.items()},
        },
    )
