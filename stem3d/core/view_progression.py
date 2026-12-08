"""Variable-view reconstruction diagnostics for two or more STEM views.

The continuous graph solver accepts an arbitrary view mapping.  This module
provides the corresponding *progression* audit: it builds a nested,
geometry-aware order of the enabled views and reports how depth uncertainty
and held-out reprojection loss change from 2 views through all available
views.

Adding a correctly calibrated observation adds a positive-semidefinite term
to the normal matrix, so the conditional covariance of a track cannot grow.
Measured reprojection/LOVO loss is reported separately because a
misregistered or wrongly associated new view can make the data less
consistent even while the formal covariance becomes smaller.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stem3d.core.geometry import rotation_matrix_from_axis, tilt_axis_vector
from stem3d.core.uncertainty import triangulate_anchor_multiview

ViewId = Hashable
TrackId = Hashable


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


@dataclass(frozen=True)
class ViewProgressionStep:
    """Diagnostics for one nested subset containing ``n_views`` views."""

    n_views: int
    view_ids: tuple[ViewId, ...]
    added_view_id: ViewId
    status: str
    n_reconstructed_tracks: int
    n_total_tracks: int
    median_sigma_z_px: float
    p95_sigma_z_px: float
    median_condition_number: float
    reprojection_rmse_px: float
    lovo_rmse_px: float
    common_track_uncertainty_reduction: float
    per_view_rmse_px: Mapping[ViewId, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_views": self.n_views,
            "view_ids": [str(item) for item in self.view_ids],
            "added_view_id": str(self.added_view_id),
            "status": self.status,
            "n_reconstructed_tracks": self.n_reconstructed_tracks,
            "n_total_tracks": self.n_total_tracks,
            "median_sigma_z_px": _finite_or_none(self.median_sigma_z_px),
            "p95_sigma_z_px": _finite_or_none(self.p95_sigma_z_px),
            "median_condition_number": _finite_or_none(self.median_condition_number),
            "reprojection_rmse_px": _finite_or_none(self.reprojection_rmse_px),
            "lovo_rmse_px": _finite_or_none(self.lovo_rmse_px),
            "common_track_uncertainty_reduction": _finite_or_none(
                self.common_track_uncertainty_reduction
            ),
            "per_view_rmse_px": {
                str(view_id): _finite_or_none(value)
                for view_id, value in self.per_view_rmse_px.items()
            },
        }


@dataclass(frozen=True)
class ViewProgressionReport:
    """Full 2..N view-progression audit and its interpretation limits."""

    status: str
    reference_view_id: ViewId
    ordered_view_ids: tuple[ViewId, ...]
    steps: tuple[ViewProgressionStep, ...]
    warnings: tuple[str, ...]
    claim_boundary: str = (
        "More independent, correctly calibrated views reduce conditional "
        "geometric uncertainty; they do not guarantee lower true 3-D error "
        "when registration, tilt, segmentation, or association is wrong."
    )

    @property
    def final_step(self) -> ViewProgressionStep | None:
        return self.steps[-1] if self.steps else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reference_view_id": str(self.reference_view_id),
            "ordered_view_ids": [str(item) for item in self.ordered_view_ids],
            "steps": [step.to_dict() for step in self.steps],
            "warnings": list(self.warnings),
            "claim_boundary": self.claim_boundary,
        }


def _rotations(
    ordered_ids: Sequence[ViewId],
    tilts_deg: Mapping[ViewId, float],
    *,
    reference_view_id: ViewId,
    tilt_axis_deg: float,
) -> list[np.ndarray]:
    reference_tilt = float(tilts_deg[reference_view_id])
    axis = tilt_axis_vector(float(tilt_axis_deg))
    return [
        rotation_matrix_from_axis(
            axis, math.radians(float(tilts_deg[view_id]) - reference_tilt)
        ).astype(np.float64)
        for view_id in ordered_ids
    ]


def _observability_score(rotations: Sequence[np.ndarray]) -> float:
    design = np.vstack([rotation[:2, :] for rotation in rotations])
    singular = np.linalg.svd(design, compute_uv=False)
    return float(singular[-1]) if len(singular) >= 3 else 0.0


def geometry_aware_view_order(
    tilts_deg: Mapping[ViewId, float],
    *,
    reference_view_id: ViewId | None = None,
    tilt_axis_deg: float = 0.0,
) -> tuple[ViewId, ...]:
    """Return a nested order that maximises the weakest observed 3-D mode.

    The reference view is fixed first.  Every following view is selected
    greedily by the smallest singular value of the stacked projection design.
    There is no maximum view count.
    """

    if len(tilts_deg) < 2:
        raise ValueError("at least two enabled views are required")
    cleaned = {}
    for view_id, tilt in tilts_deg.items():
        value = float(tilt)
        if not math.isfinite(value):
            raise ValueError(f"view {view_id!r}: tilt must be finite")
        cleaned[view_id] = value
    if reference_view_id is None:
        reference_view_id = min(
            cleaned, key=lambda item: (abs(cleaned[item]), repr(item))
        )
    if reference_view_id not in cleaned:
        raise ValueError(f"unknown reference view {reference_view_id!r}")

    selected = [reference_view_id]
    remaining = set(cleaned) - {reference_view_id}
    while remaining:
        best = None
        best_key = None
        for candidate in sorted(remaining, key=repr):
            proposal = selected + [candidate]
            rotations = _rotations(
                proposal,
                cleaned,
                reference_view_id=reference_view_id,
                tilt_axis_deg=tilt_axis_deg,
            )
            score = _observability_score(rotations)
            # A larger angular span is a deterministic secondary criterion.
            span = max(cleaned[item] for item in proposal) - min(
                cleaned[item] for item in proposal
            )
            key = (score, span, repr(candidate))
            if best_key is None or key > best_key:
                best = candidate
                best_key = key
        selected.append(best)
        remaining.remove(best)
    return tuple(selected)


def _rmse(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(np.sqrt(np.mean(array**2))) if array.size else math.nan


def analyze_view_progression(
    observations_by_track: Mapping[TrackId, Mapping[ViewId, Sequence[float]]],
    tilts_deg: Mapping[ViewId, float],
    *,
    tilt_axis_deg: float = 0.0,
    reference_view_id: ViewId | None = None,
    sigma_px_by_track: Mapping[TrackId, Mapping[ViewId, float]] | None = None,
    inconsistency_absolute_px: float = 0.25,
    inconsistency_relative_fraction: float = 0.20,
) -> ViewProgressionReport:
    """Audit reconstruction quality for nested subsets from 2 through N.

    Tracks may be absent from any view.  Each step uses every observation that
    exists in its current subset, and a track is reconstructed as soon as two
    geometrically observable observations are available.
    """

    order = geometry_aware_view_order(
        tilts_deg,
        reference_view_id=reference_view_id,
        tilt_axis_deg=tilt_axis_deg,
    )
    reference_view_id = order[0]
    steps = []
    warnings = []
    previous_sigma: dict[TrackId, float] = {}
    previous_rmse = math.nan

    for n_views in range(2, len(order) + 1):
        subset = order[:n_views]
        rotations = _rotations(
            subset,
            tilts_deg,
            reference_view_id=reference_view_id,
            tilt_axis_deg=tilt_axis_deg,
        )
        local_index = {view_id: index for index, view_id in enumerate(subset)}
        sigma_z_by_track: dict[TrackId, float] = {}
        conditions = []
        reprojection = []
        per_view: dict[ViewId, list[float]] = {view_id: [] for view_id in subset}
        lovo = []

        for track_id, raw_observations in observations_by_track.items():
            observations = []
            sigmas = [math.nan] * len(subset)
            for view_id in subset:
                if view_id not in raw_observations:
                    continue
                xy = np.asarray(raw_observations[view_id], dtype=np.float64)
                if xy.shape != (2,) or not np.all(np.isfinite(xy)):
                    continue
                observations.append((local_index[view_id], float(xy[0]), float(xy[1])))
                if sigma_px_by_track is not None:
                    value = sigma_px_by_track.get(track_id, {}).get(view_id, math.nan)
                    sigmas[local_index[view_id]] = float(value)
            if len(observations) < 2:
                continue
            point, covariance, diagnostics = triangulate_anchor_multiview(
                observations,
                rotations,
                sigmas,
                return_diagnostics=True,
            )
            if diagnostics.status != "ok" or not np.all(np.isfinite(point)):
                continue
            sigma_z = float(np.sqrt(max(float(covariance[2, 2]), 0.0)))
            sigma_z_by_track[track_id] = sigma_z
            conditions.append(float(diagnostics.condition_number))
            for local_view, x, y in observations:
                prediction = rotations[local_view][:2, :] @ point
                residual = float(np.linalg.norm(prediction - (x, y)))
                reprojection.append(residual)
                per_view[subset[local_view]].append(residual)

            if len(observations) >= 3:
                for held_index, (held_view, x, y) in enumerate(observations):
                    training = [
                        item
                        for index, item in enumerate(observations)
                        if index != held_index
                    ]
                    held_point, _, held_diagnostics = triangulate_anchor_multiview(
                        training,
                        rotations,
                        sigmas,
                        return_diagnostics=True,
                    )
                    if held_diagnostics.status != "ok":
                        continue
                    prediction = rotations[held_view][:2, :] @ held_point
                    lovo.append(float(np.linalg.norm(prediction - (x, y))))

        sigma_values = np.asarray(list(sigma_z_by_track.values()), dtype=np.float64)
        common_reductions = []
        for track_id, current in sigma_z_by_track.items():
            previous = previous_sigma.get(track_id)
            if previous is None or previous <= 0.0:
                continue
            common_reductions.append(1.0 - current / previous)
        reprojection_rmse = _rmse(reprojection)
        status = "OK"
        if not sigma_z_by_track:
            status = "UNOBSERVABLE"
        elif (
            math.isfinite(previous_rmse)
            and math.isfinite(reprojection_rmse)
            and reprojection_rmse > previous_rmse + inconsistency_absolute_px
            and reprojection_rmse
            > previous_rmse * (1.0 + inconsistency_relative_fraction)
        ):
            status = "INCONSISTENT_NEW_VIEW"
            warnings.append(
                f"adding view {subset[-1]!r} increased in-sample "
                f"reprojection RMSE from {previous_rmse:.3f} to "
                f"{reprojection_rmse:.3f} px"
            )

        steps.append(
            ViewProgressionStep(
                n_views=n_views,
                view_ids=tuple(subset),
                added_view_id=subset[-1],
                status=status,
                n_reconstructed_tracks=len(sigma_z_by_track),
                n_total_tracks=len(observations_by_track),
                median_sigma_z_px=(
                    float(np.median(sigma_values)) if sigma_values.size else math.nan
                ),
                p95_sigma_z_px=(
                    float(np.percentile(sigma_values, 95.0))
                    if sigma_values.size
                    else math.nan
                ),
                median_condition_number=(
                    float(np.median(conditions)) if conditions else math.nan
                ),
                reprojection_rmse_px=reprojection_rmse,
                lovo_rmse_px=_rmse(lovo),
                common_track_uncertainty_reduction=(
                    float(np.median(common_reductions))
                    if common_reductions
                    else math.nan
                ),
                per_view_rmse_px={
                    view_id: _rmse(values) for view_id, values in per_view.items()
                },
            )
        )
        previous_sigma = sigma_z_by_track
        previous_rmse = reprojection_rmse

    overall = "OK"
    if not steps or not any(step.n_reconstructed_tracks for step in steps):
        overall = "UNOBSERVABLE"
    elif any(step.status == "INCONSISTENT_NEW_VIEW" for step in steps):
        overall = "WARNING"
    return ViewProgressionReport(
        overall,
        reference_view_id,
        order,
        tuple(steps),
        tuple(warnings),
    )


__all__ = [
    "ViewProgressionReport",
    "ViewProgressionStep",
    "analyze_view_progression",
    "geometry_aware_view_order",
]
