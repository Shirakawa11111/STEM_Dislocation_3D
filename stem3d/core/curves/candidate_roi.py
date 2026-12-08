"""Class-free ROI and corridor masks from frozen projected candidates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from skimage.draw import line as raster_line
from skimage.morphology import binary_dilation, disk


@dataclass(frozen=True)
class CandidateROIConfig:
    padding_px: float = 12.0
    corridor_radius_px: int = 8
    minimum_extent_px: int = 32

    def __post_init__(self):
        if not math.isfinite(self.padding_px) or self.padding_px < 0.0:
            raise ValueError("padding_px must be finite and nonnegative")
        if self.corridor_radius_px < 0:
            raise ValueError("corridor_radius_px must be nonnegative")
        if self.minimum_extent_px < 2:
            raise ValueError("minimum_extent_px must be at least two")


@dataclass(frozen=True)
class CandidateROIResult:
    candidate_id: str
    view_id: str
    status: str
    bounds_xyxy: tuple[int, int, int, int]
    local_polylines: tuple[np.ndarray, ...]
    mask: np.ndarray
    clipped_to_image: bool
    information_scope: str = "frozen_candidate_geometry_and_image_shape_only"

    def to_dict(self) -> dict[str, Any]:
        x0, y0, x1, y1 = self.bounds_xyxy
        return {
            "candidate_id": self.candidate_id,
            "view_id": self.view_id,
            "status": self.status,
            "bounds_xyxy": [x0, y0, x1, y1],
            "roi_shape": [y1 - y0, x1 - x0],
            "local_polylines": [points.tolist() for points in self.local_polylines],
            "mask_shape": list(self.mask.shape),
            "mask_pixel_count": int(np.count_nonzero(self.mask)),
            "clipped_to_image": self.clipped_to_image,
            "information_scope": self.information_scope,
            "class_or_truth_accessed": False,
            "image_intensity_accessed": False,
        }


def _validate_polylines(polylines: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
    output = []
    for index, raw in enumerate(polylines):
        points = np.asarray(raw, dtype=np.float64)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 2
            or not np.all(np.isfinite(points))
        ):
            raise ValueError(f"polyline {index} must be finite Nx2 with N>=2")
        output.append(points)
    if not output:
        raise ValueError("at least one projected candidate polyline is required")
    return tuple(output)


def _axis_bounds(low, high, limit, minimum_extent):
    start = int(math.floor(low))
    stop = int(math.ceil(high)) + 1
    extent = stop - start
    if extent < minimum_extent:
        extra = minimum_extent - extent
        start -= extra // 2
        stop += extra - extra // 2
    clipped = start < 0 or stop > limit
    if stop - start >= limit:
        return 0, limit, True
    if start < 0:
        stop -= start
        start = 0
    if stop > limit:
        start -= stop - limit
        stop = limit
    start = max(0, start)
    stop = min(limit, stop)
    return start, stop, clipped


def build_candidate_roi(
    polylines: Sequence[np.ndarray],
    image_shape: Sequence[int],
    *,
    candidate_id: str,
    view_id: str,
    config: CandidateROIConfig = CandidateROIConfig(),
) -> CandidateROIResult:
    """Build a deterministic ROI/mask without reading image pixels or class data."""

    points = _validate_polylines(polylines)
    if len(image_shape) != 2:
        raise ValueError("image_shape must be (height, width)")
    height, width = (int(image_shape[0]), int(image_shape[1]))
    if height < 2 or width < 2:
        raise ValueError("image dimensions must be at least two")
    stacked = np.vstack(points)
    if (
        np.min(stacked[:, 0]) < 0.0
        or np.max(stacked[:, 0]) > width - 1
        or np.min(stacked[:, 1]) < 0.0
        or np.max(stacked[:, 1]) > height - 1
    ):
        raise ValueError("projected candidate leaves the declared image")
    padding = float(config.padding_px)
    x0, x1, clipped_x = _axis_bounds(
        np.min(stacked[:, 0]) - padding,
        np.max(stacked[:, 0]) + padding,
        width,
        config.minimum_extent_px,
    )
    y0, y1, clipped_y = _axis_bounds(
        np.min(stacked[:, 1]) - padding,
        np.max(stacked[:, 1]) + padding,
        height,
        config.minimum_extent_px,
    )
    local = tuple(item - np.asarray([x0, y0], dtype=np.float64) for item in points)
    centerline = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for item in local:
        for start, end in zip(item[:-1], item[1:]):
            rr, cc = raster_line(
                int(np.rint(start[1])),
                int(np.rint(start[0])),
                int(np.rint(end[1])),
                int(np.rint(end[0])),
            )
            valid = (
                (rr >= 0)
                & (rr < centerline.shape[0])
                & (cc >= 0)
                & (cc < centerline.shape[1])
            )
            centerline[rr[valid], cc[valid]] = True
    if not np.any(centerline):
        raise ValueError("candidate ROI centerline rasterization is empty")
    mask = (
        binary_dilation(centerline, footprint=disk(config.corridor_radius_px))
        if config.corridor_radius_px > 0
        else centerline
    )
    clipped = bool(clipped_x or clipped_y)
    return CandidateROIResult(
        str(candidate_id),
        str(view_id),
        "CANDIDATE_ROI_CLIPPED_TO_IMAGE" if clipped else "CANDIDATE_ROI_READY",
        (x0, y0, x1, y1),
        local,
        np.asarray(mask, dtype=bool),
        clipped,
    )


__all__ = ["CandidateROIConfig", "CandidateROIResult", "build_candidate_roi"]
