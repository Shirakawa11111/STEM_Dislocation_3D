"""K-best association of anonymous image components across tilt views."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .continuous_curve_graph import GraphViewSpec, projection_matrix


@dataclass(frozen=True)
class ComponentObservation:
    view_id: Hashable
    tilt_deg: float
    component_id: Hashable
    centroid_xy: tuple[float, float]
    area_px: float
    skeleton_px: float
    mean_response: float
    polyline: np.ndarray

    def __post_init__(self) -> None:
        points = np.asarray(self.polyline, dtype=np.float64)
        object.__setattr__(self, "polyline", points)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError("component polyline must have shape (N>=2, 2)")
        if not np.all(np.isfinite(points)):
            raise ValueError("component polyline contains non-finite points")
        if self.area_px <= 0.0 or self.skeleton_px <= 0.0:
            raise ValueError("component sizes must be positive")
        if not 0.0 <= self.mean_response <= 1.0:
            raise ValueError("component mean response must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "tilt_deg": self.tilt_deg,
            "component_id": self.component_id,
            "centroid_xy": list(self.centroid_xy),
            "area_px": self.area_px,
            "skeleton_px": self.skeleton_px,
            "mean_response": self.mean_response,
            "polyline": self.polyline.tolist(),
        }


@dataclass(frozen=True)
class CrossViewAssociationConfig:
    k_best: int = 8
    beam_width: int = 256
    minimum_views: int = 5
    maximum_missing_views: int = 3
    maximum_step_px: float = 45.0
    missing_view_cost: float = 1.0
    distance_weight: float = 1.0
    area_weight: float = 0.18
    response_weight: float = 0.25
    acceleration_weight: float = 0.20
    reprojection_weight: float = 0.15

    def __post_init__(self) -> None:
        if self.k_best < 1 or self.beam_width < self.k_best:
            raise ValueError("invalid K-best/beam dimensions")
        if self.minimum_views < 2 or self.maximum_missing_views < 0:
            raise ValueError("invalid support limits")
        if self.maximum_step_px <= 0.0 or self.missing_view_cost < 0.0:
            raise ValueError("invalid transition limits")


@dataclass(frozen=True)
class ComponentTrack:
    rank: int
    observations: tuple[ComponentObservation | None, ...]
    view_ids: tuple[Hashable, ...]
    path_cost: float
    support_count: int
    missing_count: int
    point3d_px: tuple[float, float, float] | None
    projection_rank: int
    reprojection_rmse_px: float | None
    total_cost: float

    @property
    def signature(self) -> tuple[Any, ...]:
        return tuple(
            None if item is None else item.component_id for item in self.observations
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "view_ids": list(self.view_ids),
            "component_ids": list(self.signature),
            "path_cost": self.path_cost,
            "support_count": self.support_count,
            "missing_count": self.missing_count,
            "point3d_px": None if self.point3d_px is None else list(self.point3d_px),
            "projection_rank": self.projection_rank,
            "reprojection_rmse_px": self.reprojection_rmse_px,
            "total_cost": self.total_cost,
            "observations": [
                None if item is None else item.to_dict() for item in self.observations
            ],
        }


@dataclass(frozen=True)
class CrossViewAssociationResult:
    status: str
    view_ids: tuple[Hashable, ...]
    tracks: tuple[ComponentTrack, ...]
    normalized_margin: float | None
    gate_passed: bool
    diagnostics: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "view_ids": list(self.view_ids),
            "tracks": [track.to_dict() for track in self.tracks],
            "normalized_margin": self.normalized_margin,
            "gate_passed": self.gate_passed,
            "diagnostics": dict(self.diagnostics),
        }


def _triangulate_centroids(
    observations: Sequence[ComponentObservation | None],
    reference_tilt_deg: float,
) -> tuple[np.ndarray | None, int, float | None]:
    rows = []
    values = []
    for item in observations:
        if item is None:
            continue
        view = GraphViewSpec(view_id=item.view_id, tilt_deg=item.tilt_deg)
        rows.append(projection_matrix(view, reference_tilt_deg))
        values.append(np.asarray(item.centroid_xy, dtype=np.float64))
    if not rows:
        return None, 0, None
    matrix = np.vstack(rows)
    target = np.concatenate(values)
    rank = int(np.linalg.matrix_rank(matrix))
    point, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    residual = matrix @ point - target
    rmse = float(np.sqrt(np.mean(residual**2)))
    return point, rank, rmse


def _transition_cost(
    previous: ComponentObservation,
    current: ComponentObservation,
    gap: int,
    config: CrossViewAssociationConfig,
    before_previous: ComponentObservation | None,
) -> float | None:
    left = np.asarray(previous.centroid_xy, dtype=np.float64)
    right = np.asarray(current.centroid_xy, dtype=np.float64)
    distance = float(np.linalg.norm(right - left))
    allowed = config.maximum_step_px * max(gap, 1)
    if distance > allowed:
        return None
    cost = config.distance_weight * distance / allowed
    cost += config.area_weight * abs(math.log(current.area_px / previous.area_px))
    cost += config.response_weight * (1.0 - current.mean_response)
    if before_previous is not None:
        older = np.asarray(before_previous.centroid_xy, dtype=np.float64)
        velocity_left = (left - older) / max(gap, 1)
        velocity_right = (right - left) / max(gap, 1)
        cost += (
            config.acceleration_weight
            * float(np.linalg.norm(velocity_right - velocity_left))
            / config.maximum_step_px
        )
    return float(cost)


def associate_components_k_best(
    candidates_by_view: Mapping[Hashable, Sequence[ComponentObservation]],
    ordered_view_ids: Sequence[Hashable],
    *,
    reference_view_id: Hashable,
    config: CrossViewAssociationConfig = CrossViewAssociationConfig(),
    minimum_normalized_margin: float = 0.03,
    maximum_reprojection_rmse_px: float = 8.0,
) -> CrossViewAssociationResult:
    """Associate one optional anonymous component per ordered view."""

    view_ids = tuple(ordered_view_ids)
    if len(view_ids) < 2 or reference_view_id not in view_ids:
        raise ValueError("ordered views/reference view are invalid")
    reference_tilt = None
    for item in candidates_by_view.get(reference_view_id, ()):
        reference_tilt = item.tilt_deg
        break
    if reference_tilt is None:
        # The reference view may be missing; use its declared
        # location in the ordered tilt list only if another observation gives
        # enough information to infer the zero reference used by the caller.
        reference_tilt = 0.0

    # Beam entries are (path cost, observations, selected observations with
    # their view positions). A missing observation is kept as a ``None`` state.
    beam: list[
        tuple[
            float,
            tuple[ComponentObservation | None, ...],
            tuple[tuple[int, ComponentObservation], ...],
        ]
    ] = [(0.0, (), ())]
    for position, view_id in enumerate(view_ids):
        options: tuple[ComponentObservation | None, ...] = (
            None,
            *tuple(candidates_by_view.get(view_id, ())),
        )
        expanded = []
        for path_cost, path, selected in beam:
            for option in options:
                if option is None:
                    expanded.append(
                        (path_cost + config.missing_view_cost, path + (None,), selected)
                    )
                    continue
                cost = config.response_weight * (1.0 - option.mean_response)
                if selected:
                    previous_position, previous = selected[-1]
                    before_previous = selected[-2][1] if len(selected) >= 2 else None
                    transition = _transition_cost(
                        previous,
                        option,
                        position - previous_position,
                        config,
                        before_previous,
                    )
                    if transition is None:
                        continue
                    cost += transition
                expanded.append(
                    (
                        path_cost + cost,
                        path + (option,),
                        selected + ((position, option),),
                    )
                )
        expanded.sort(
            key=lambda item: (
                item[0],
                tuple("" if row is None else repr(row.component_id) for row in item[1]),
            )
        )
        beam = expanded[: config.beam_width]

    raw_tracks = []
    seen = set()
    for path_cost, observations, _ in beam:
        support = sum(item is not None for item in observations)
        missing = len(observations) - support
        signature = tuple(
            None if item is None else item.component_id for item in observations
        )
        if (
            signature in seen
            or support < config.minimum_views
            or missing > config.maximum_missing_views
        ):
            continue
        seen.add(signature)
        point, rank, rmse = _triangulate_centroids(observations, float(reference_tilt))
        total = path_cost + config.reprojection_weight * (
            rmse if rmse is not None else 1.0e6
        )
        raw_tracks.append(
            (total, path_cost, observations, support, missing, point, rank, rmse)
        )
    raw_tracks.sort(
        key=lambda item: (
            item[0],
            tuple("" if row is None else repr(row.component_id) for row in item[2]),
        )
    )
    tracks = tuple(
        ComponentTrack(
            rank=index + 1,
            observations=tuple(row[2]),
            view_ids=view_ids,
            total_cost=float(row[0]),
            path_cost=float(row[1]),
            support_count=int(row[3]),
            missing_count=int(row[4]),
            point3d_px=None
            if row[5] is None
            else tuple(float(value) for value in row[5]),
            projection_rank=int(row[6]),
            reprojection_rmse_px=None if row[7] is None else float(row[7]),
        )
        for index, row in enumerate(raw_tracks[: config.k_best])
    )
    if len(tracks) >= 2:
        margin = float(
            (tracks[1].total_cost - tracks[0].total_cost)
            / max(abs(tracks[0].total_cost), 1.0e-9)
        )
    else:
        margin = None
    best = tracks[0] if tracks else None
    gate = bool(
        best is not None
        and best.projection_rank == 3
        and best.reprojection_rmse_px is not None
        and best.reprojection_rmse_px <= maximum_reprojection_rmse_px
        and (margin is None or margin >= minimum_normalized_margin)
    )
    status = (
        "CROSS_VIEW_COMPONENT_ASSOCIATION_PASS"
        if gate
        else "CROSS_VIEW_COMPONENT_ASSOCIATION_AMBIGUOUS"
        if tracks
        else "CROSS_VIEW_COMPONENT_ASSOCIATION_INSUFFICIENT"
    )
    return CrossViewAssociationResult(
        status=status,
        view_ids=view_ids,
        tracks=tracks,
        normalized_margin=margin,
        gate_passed=gate,
        diagnostics={
            "minimum_views": config.minimum_views,
            "maximum_missing_views": config.maximum_missing_views,
            "minimum_normalized_margin": minimum_normalized_margin,
            "maximum_reprojection_rmse_px": maximum_reprojection_rmse_px,
            "candidate_counts": {
                str(view_id): len(candidates_by_view.get(view_id, ()))
                for view_id in view_ids
            },
            "identity_policy": "anonymous_component_track_only",
            "expert_truth_accessed": False,
            "topology_decided": False,
        },
    )


__all__ = [
    "ComponentObservation",
    "ComponentTrack",
    "CrossViewAssociationConfig",
    "CrossViewAssociationResult",
    "associate_components_k_best",
]
