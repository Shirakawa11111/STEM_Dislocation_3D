"""Reusable image-only complete route proposals.

Seeds are operator inputs, not expert truth. Proposal IDs and source capacity
are derived from image coordinates rather than physical edge labels.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from skimage.graph import route_through_array

from stem3d.parallel import parallel_map

from .image_evidence import RawImageEvidenceConfig, build_raw_image_evidence
from .overlap_assignment import Fragment, FragmentGraph


def arc_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def resample_route(points, spacing=1.0):
    q = np.asarray(points, dtype=float)
    if q.ndim != 2 or q.shape[1] != 2 or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("route must contain at least two finite xy points")
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("route spacing must be positive")
    cumulative = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if cumulative[-1] <= 1e-9:
        raise ValueError("route has zero length")
    target = np.linspace(
        0, cumulative[-1], max(2, int(np.ceil(cumulative[-1] / spacing)) + 1)
    )
    return np.column_stack([np.interp(target, cumulative, q[:, k]) for k in range(2)])


def sample_response(response, points):
    q = np.asarray(points, dtype=float)
    return map_coordinates(response, [q[:, 1], q[:, 0]], order=1, mode="nearest")


def erase_route_loops(points):
    """Erase chronological pixel revisits without concatenating remote pieces."""
    unique, positions = [], {}
    for point in np.asarray(points, float):
        token = tuple(point)
        if token in positions:
            cutoff = positions[token] + 1
            for removed in unique[cutoff:]:
                positions.pop(tuple(removed), None)
            unique = unique[:cutoff]
        else:
            positions[token] = len(unique)
            unique.append(point)
    if len(unique) < 2:
        raise ValueError("loop erasure left fewer than two points")
    return np.asarray(unique, float)


def open_image_route(
    response,
    roi,
    waypoints,
    *,
    snap_radius=4,
    snap_penalty=0.018,
    method="isotropic",
    orientation_config=None,
):
    if method == "orientation_lifted":
        from .orientation_routes import (
            OrientationRouteConfig,
            orientation_lifted_open_route,
        )

        cfg = (
            orientation_config
            if isinstance(orientation_config, OrientationRouteConfig)
            else OrientationRouteConfig(
                snap_radius=int(snap_radius),
                snap_penalty=float(snap_penalty),
                **(dict(orientation_config) if orientation_config else {}),
            )
        )
        return orientation_lifted_open_route(response, roi, waypoints, config=cfg)
    if method != "isotropic":
        raise ValueError(f"unsupported open route method: {method!r}")
    h, w = response.shape
    if len(roi) != 4:
        raise ValueError("roi must be xyxy")
    x0, y0, x1, y1 = map(int, roi)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("roi is outside the image")
    anchors = np.asarray(waypoints, dtype=float)
    if (
        anchors.ndim != 2
        or anchors.shape[1] != 2
        or len(anchors) < 2
        or not np.isfinite(anchors).all()
    ):
        raise ValueError("open route needs at least two finite waypoints")
    positions = []
    for x, y in np.rint(anchors).astype(int):
        if not (x0 <= x < x1 and y0 <= y < y1):
            raise ValueError("waypoint is outside its roi")
        yy, xx = np.mgrid[
            max(y0, y - snap_radius) : min(y1, y + snap_radius + 1),
            max(x0, x - snap_radius) : min(x1, x + snap_radius + 1),
        ]
        score = response[yy, xx] - snap_penalty * ((xx - x) ** 2 + (yy - y) ** 2)
        index = np.unravel_index(np.argmax(score), score.shape)
        positions.append((int(yy[index] - y0), int(xx[index] - x0)))
    cost = 1.0 / (response[y0:y1, x0:x1] + 0.05) ** 2
    parts = []
    for left, right in zip(positions[:-1], positions[1:]):
        rc, _ = route_through_array(
            cost, left, right, fully_connected=True, geometric=True
        )
        part = np.asarray(rc, float)[:, ::-1] + [x0, y0]
        parts.append(part if not parts else part[1:])
    return erase_route_loops(np.vstack(parts))


def closed_image_route(
    response,
    center,
    rx,
    ry,
    *,
    radial_min=0.45,
    radial_max=1.6,
    angular_samples=180,
    method: str = "isotropic",
    orientation_config: Mapping[str, Any] | None = None,
):
    if method == "orientation_lifted":
        from .orientation_routes import (
            OrientationRouteConfig,
            orientation_lifted_closed_route,
        )

        ori_cfg = (
            OrientationRouteConfig(**orientation_config)
            if isinstance(orientation_config, Mapping)
            else OrientationRouteConfig()
        )
        return orientation_lifted_closed_route(
            response,
            center,
            rx,
            ry,
            radial_min=radial_min,
            radial_max=radial_max,
            angular_samples=angular_samples,
            config=ori_cfg,
        )
    if method != "isotropic":
        raise ValueError(
            f"unsupported closed route method {method!r}; expected 'isotropic' or 'orientation_lifted'"
        )
    center = np.asarray(center, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("closed route needs a finite xy center")
    if min(rx, ry) <= 0 or not 0 < radial_min < radial_max or angular_samples < 16:
        raise ValueError("invalid polar route dimensions")
    if not (0 <= center[0] < response.shape[1] and 0 <= center[1] < response.shape[0]):
        raise ValueError("loop center is outside the image")
    theta = np.linspace(0, 2 * np.pi, angular_samples, endpoint=False)
    count = (
        101
        if radial_min == 0.45 and radial_max == 1.6
        else int(np.ceil((radial_max - radial_min) / 0.0115)) + 1
    )
    radii = np.linspace(radial_min, radial_max, count)
    xy = (
        center[None, None, :]
        + np.stack((rx * np.cos(theta), ry * np.sin(theta)), axis=1)[:, None, :]
        * radii[None, :, None]
    )
    values = sample_response(response, xy.reshape(-1, 2)).reshape(
        angular_samples, count
    )
    unary = -np.log(values + 0.03)
    valid = (
        (xy[:, :, 0] >= 0)
        & (xy[:, :, 0] <= response.shape[1] - 1)
        & (xy[:, :, 1] >= 0)
        & (xy[:, :, 1] <= response.shape[0] - 1)
    )
    unary[~valid] = np.inf
    delta = np.arange(count)[:, None] - np.arange(count)[None, :]
    transition = 0.015 * ((radii[:, None] - radii[None, :]) / 0.0115) ** 2
    transition[np.abs(delta) > 8] = np.inf
    best = None
    for start in np.argsort(unary[0], kind="stable")[:8]:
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
        raise ValueError("no closed image route inside the field of view")
    q = xy[np.arange(angular_samples), best[1]]
    return np.vstack([q, q[0]])


def route_responses(image, config: Mapping[str, Any]):
    evidence_cfg = {
        k: v
        for k, v in config.items()
        if k not in {"route_method", "orientation_config"}
    }
    evidence = build_raw_image_evidence(
        image, config=RawImageEvidenceConfig(**evidence_cfg)
    )
    raw = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raw = raw.astype(float)
    lo, hi = np.percentile(raw, [0.5, 99.5])
    normalized = np.clip((raw - lo) / max(hi - lo, 1e-9), 0, 1)
    smoothed = gaussian_filter(normalized, 1.5)
    residual = np.maximum(gaussian_filter(smoothed, 24) - smoothed, 0)
    positive = residual[residual > 0]
    scale = np.percentile(positive, 99.5) if len(positive) else 1.0
    return evidence.fused_response, np.clip(residual / max(scale, 1e-9), 0, 1)


def route_responses_roi(
    image: np.ndarray,
    roi: Sequence[int],
    config: Mapping[str, Any],
    *,
    pad_px: int = 32,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Compute ridge & dark-excess responses strictly on a padded ROI crop.

    Enables sub-20 ms interactive route previews on 2K×2K and 4K×4K STEM frames
    without filtering the entire full-resolution micrograph. Returns
    ``(ridge_crop, dark_crop, (x0, y0))`` where ``(x0, y0)`` is the top-left
    offset in full-image coordinates.
    """
    h, w = image.shape[:2]
    x0 = max(0, int(roi[0]) - int(pad_px))
    y0 = max(0, int(roi[1]) - int(pad_px))
    x1 = min(w, int(roi[2]) + int(pad_px))
    y1 = min(h, int(roi[3]) + int(pad_px))
    crop = image[y0:y1, x0:x1]
    ridge_crop, dark_crop = route_responses(crop, config)
    return ridge_crop, dark_crop, (x0, y0)


def source_pixels(points, shape):
    """Complete native-pixel footprint, including points between K-best samples."""
    q = np.rint(resample_route(points, 0.45)).astype(int)
    valid = (
        (q[:, 0] >= 0) & (q[:, 0] < shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < shape[0])
    )
    return frozenset((int(x), int(y)) for x, y in q[valid])


@dataclass(frozen=True)
class ImageRouteProposal:
    fragment_id: str
    points: np.ndarray
    response: np.ndarray
    closed: bool
    pixels: frozenset[tuple[int, int]]
    sigma_px: float = 1.0

    def fragment(self, family_id):
        return Fragment(
            self.fragment_id,
            self.points,
            confidence=np.clip(self.response, 0.05, 1.0),
            overlap_probability=0.05,
            sigma_normal_px=self.sigma_px,
            sigma_tangent_px=max(4.0, 4 * self.sigma_px),
            capacity_family_id=family_id,
        )


@dataclass
class ImageRouteEvidence:
    graphs: dict
    proposals: dict
    primary_ids: dict
    source_shapes: dict
    extraction_failures: list = field(default_factory=list)

    def metadata(self):
        return {
            "schema": "anonymous-complete-image-route-evidence-v1",
            "identity_policy": "fragment and capacity IDs derive only from image geometry",
            "source_shapes": {
                str(v): list(shape) for v, shape in self.source_shapes.items()
            },
            "fragments": [
                {
                    "view_id": v,
                    "fragment_id": fid,
                    "closed_proposal": p.closed,
                    "source_pixels_xy": [list(xy) for xy in sorted(p.pixels)],
                    "source_length_px": arc_length(p.points),
                    "capacity_family_id": self.graphs[v]
                    .fragments[fid]
                    .capacity_family_id,
                }
                for v, rows in self.proposals.items()
                for fid, p in rows.items()
            ],
            "initialization_provenance": [
                {"edge_id": e, "view_id": v, "fragment_id": fid}
                for (e, v), fid in self.primary_ids.items()
            ],
            "extraction_failures": self.extraction_failures,
        }


def _families(proposals, tolerance=1.5):
    ids = list(proposals)
    parent = list(range(len(ids)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    dense = [resample_route(proposals[fid].points, 1.0) for fid in ids]
    trees = [cKDTree(q) for q in dense]
    for i in range(len(ids)):
        for j in range(i):
            if (
                min(len(dense[i]), len(dense[j])) / max(len(dense[i]), len(dense[j]))
                < 0.75
            ):
                continue
            if (
                np.mean(trees[i].query(dense[j])[0] <= tolerance) >= 0.8
                and np.mean(trees[j].query(dense[i])[0] <= tolerance) >= 0.8
            ):
                parent[find(i)] = find(j)
    groups = {}
    for i, fid in enumerate(ids):
        groups.setdefault(find(i), []).append(fid)
    return {
        fid: "ridge-"
        + hashlib.sha256("|".join(sorted(group)).encode()).hexdigest()[:12]
        for group in groups.values()
        for fid in group
    }


def extract_complete_image_routes(
    images, seeds, image_config, *, jitters=((0, 0), (-1, 0), (1, 0))
):
    """Propose complete routes; physical labels are used only to record seeds.

    Views are processed independently (in parallel worker processes when
    available) and merged in the order of ``images``.
    """
    parts = parallel_map(
        _extract_routes_task,
        [({v: image}, seeds, image_config, jitters) for v, image in images.items()],
    )
    graphs, proposals, primary, shapes, failures = {}, {}, {}, {}, []
    for part in parts:
        graphs.update(part.graphs)
        proposals.update(part.proposals)
        primary.update(part.primary_ids)
        shapes.update(part.source_shapes)
        failures.extend(part.extraction_failures)
    return ImageRouteEvidence(graphs, proposals, primary, shapes, failures)


def _extract_routes_task(task):
    images, seeds, image_config, jitters = task
    return _extract_routes(images, seeds, image_config, jitters)


def _extract_routes(images, seeds, image_config, jitters):
    graphs, proposals, primary, failures = {}, {}, {}, []
    shapes = {}
    for view_id, image in images.items():
        shapes[view_id] = tuple(image.shape[:2])
        ridge, dark = route_responses(image, image_config)
        rows = {}
        for edge_id, by_view in seeds.items():
            seed = by_view.get(view_id)
            if seed is None:
                continue
            response = np.maximum(ridge, float(seed.get("dark_weight", 0.65)) * dark)
            for rank, jitter in enumerate(jitters):
                try:
                    shift = np.asarray(jitter, float)
                    if seed["kind"] == "closed":
                        points = closed_image_route(
                            response,
                            np.asarray(seed["center"]) + shift,
                            seed["rx"],
                            seed["ry"],
                            radial_min=seed.get("radial_min", 0.45),
                            method=str(
                                seed.get(
                                    "route_method",
                                    image_config.get("route_method", "isotropic"),
                                )
                            ),
                            orientation_config=seed.get(
                                "orientation_config",
                                image_config.get("orientation_config"),
                            ),
                        )
                    elif seed["kind"] == "open":
                        points = open_image_route(
                            response,
                            seed["roi"],
                            np.asarray(seed["waypoints"]) + shift,
                            snap_radius=int(seed.get("snap_radius", 4)),
                            method=str(
                                seed.get(
                                    "route_method",
                                    image_config.get("route_method", "isotropic"),
                                )
                            ),
                            orientation_config=seed.get(
                                "orientation_config",
                                image_config.get("orientation_config"),
                            ),
                        )
                    else:
                        raise ValueError("route kind must be open or closed")
                    points = resample_route(points, 1.0)
                    pixel_set = source_pixels(points, shapes[view_id])
                    # Pixel-footprint identity also removes reversed or repeated seeds.
                    token = repr(
                        (bool(seed["kind"] == "closed"), sorted(pixel_set))
                    ).encode()
                    fid = "route-" + hashlib.sha256(token).hexdigest()[:16]
                    rows.setdefault(
                        fid,
                        ImageRouteProposal(
                            fid,
                            points,
                            sample_response(response, points),
                            seed["kind"] == "closed",
                            pixel_set,
                            float(seed.get("sigma_px", 1.0)),
                        ),
                    )
                    if rank == 0:
                        primary[(edge_id, view_id)] = fid
                except (ValueError, IndexError) as exc:
                    failures.append(
                        {
                            "edge_id": edge_id,
                            "view_id": view_id,
                            "proposal_rank": rank,
                            "reason": str(exc),
                            "stage": "image_route_extraction",
                            "s_interval": [0.0, 1.0],
                            "bbox_xyxy": seed.get("roi"),
                        }
                    )
        proposals[view_id] = rows
        if rows:
            family = _families(rows)
            graphs[view_id] = FragmentGraph(
                view_id,
                {fid: p.fragment(family[fid]) for fid, p in rows.items()},
                field_of_view=(
                    0.0,
                    0.0,
                    float(image.shape[1] - 1),
                    float(image.shape[0] - 1),
                ),
            )
    return ImageRouteEvidence(graphs, proposals, primary, shapes, failures)
