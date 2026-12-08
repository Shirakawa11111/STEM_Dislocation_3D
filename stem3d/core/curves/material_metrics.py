"""Stable material-geometry metrics for reconstructed dislocation curves."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class CurvatureProfileMetrics:
    curvature_profile_mae_per_nm: float
    curvature_scale_normalized_mae: float
    integrated_curvature_abs_error: float
    reference_mean_curvature_per_nm: float
    predicted_mean_curvature_per_nm: float
    reference_rms_curvature_per_nm: float
    normalization_floor_per_nm: float
    mean_curvature_relative_error: float | None
    relative_error_reportable: bool
    alignment: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "curvature_profile_mae_per_nm": self.curvature_profile_mae_per_nm,
            "curvature_scale_normalized_mae": self.curvature_scale_normalized_mae,
            "integrated_curvature_abs_error": self.integrated_curvature_abs_error,
            "reference_mean_curvature_per_nm": self.reference_mean_curvature_per_nm,
            "predicted_mean_curvature_per_nm": self.predicted_mean_curvature_per_nm,
            "reference_rms_curvature_per_nm": self.reference_rms_curvature_per_nm,
            "normalization_floor_per_nm": self.normalization_floor_per_nm,
            "mean_curvature_relative_error": self.mean_curvature_relative_error,
            "relative_error_reportable": self.relative_error_reportable,
            "alignment": self.alignment,
        }


def _curve_length(points: np.ndarray, *, periodic: bool) -> float:
    value = np.asarray(points, dtype=np.float64)
    if periodic and np.linalg.norm(value[0] - value[-1]) > 1.0e-10:
        value = np.vstack((value, value[0]))
    return float(np.linalg.norm(np.diff(value, axis=0), axis=1).sum())


def resample_curve_arclength(
    points: Sequence[Sequence[float]],
    *,
    n_samples: int = 256,
    periodic: bool = False,
) -> np.ndarray:
    value = np.asarray(points, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 3 or len(value) < 4:
        raise ValueError("curve must have shape (N>=4,3)")
    if not np.all(np.isfinite(value)):
        raise ValueError("curve points must be finite")
    if n_samples < 32:
        raise ValueError("curvature metrics require at least 32 samples")
    if periodic and np.linalg.norm(value[0] - value[-1]) > 1.0e-10:
        value = np.vstack((value, value[0]))
    segment = np.linalg.norm(np.diff(value, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    keep = np.concatenate(([True], np.diff(cumulative) > 1.0e-12))
    value = value[keep]
    cumulative = cumulative[keep]
    if cumulative[-1] <= 1.0e-10 or len(value) < 4:
        raise ValueError("curve must span a non-zero arc length")
    target = np.linspace(
        0.0,
        cumulative[-1],
        n_samples,
        endpoint=not periodic,
    )
    interpolator = CubicSpline(
        cumulative,
        value,
        axis=0,
        bc_type="periodic" if periodic else "natural",
    )
    return np.asarray(interpolator(target), dtype=np.float64)


def _align_curves(
    reference: np.ndarray,
    predicted: np.ndarray,
    *,
    periodic: bool,
) -> tuple[np.ndarray, str]:
    if not periodic:
        forward = float(np.mean(np.linalg.norm(reference - predicted, axis=1)))
        reverse = float(np.mean(np.linalg.norm(reference - predicted[::-1], axis=1)))
        return (
            (predicted, "forward")
            if forward <= reverse
            else (predicted[::-1], "reversed")
        )

    def fractional_roll(points: np.ndarray, shift: float) -> np.ndarray:
        count = len(points)
        positions = (np.arange(count, dtype=float) - shift) % count
        support = np.arange(count + 1, dtype=float)
        extended = np.vstack((points, points[0]))
        return np.column_stack(
            [np.interp(positions, support, extended[:, axis]) for axis in range(3)]
        )

    candidates = []
    for label, oriented in (("forward", predicted), ("reversed", predicted[::-1])):
        for shift in range(len(oriented)):
            shifted = np.roll(oriented, shift, axis=0)
            cost = float(np.mean(np.linalg.norm(reference - shifted, axis=1)))
            candidates.append((cost, oriented, label, float(shift)))
    _, oriented, direction, coarse_shift = min(
        candidates,
        key=lambda item: item[0],
    )
    refined = []
    for shift in np.linspace(coarse_shift - 1.0, coarse_shift + 1.0, 81):
        shifted = fractional_roll(oriented, shift)
        cost = float(np.mean(np.linalg.norm(reference - shifted, axis=1)))
        refined.append((cost, shifted, shift))
    _, aligned, shift = min(refined, key=lambda item: item[0])
    return aligned, f"{direction}:shift={shift:.3f}"


def _curvature(points: np.ndarray, *, length: float, periodic: bool) -> np.ndarray:
    spacing = length / (len(points) if periodic else len(points) - 1)
    if periodic:
        first = (np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)) / (
            2.0 * spacing
        )
        second = (
            np.roll(points, -1, axis=0) - 2.0 * points + np.roll(points, 1, axis=0)
        ) / (spacing**2)
    else:
        first = np.gradient(points, spacing, axis=0, edge_order=2)
        second = np.gradient(first, spacing, axis=0, edge_order=2)
    numerator = np.linalg.norm(np.cross(first, second), axis=1)
    denominator = np.linalg.norm(first, axis=1) ** 3
    values = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1.0e-12,
    )
    return values if periodic else values[2:-2]


def curvature_profile_metrics(
    reference: Sequence[Sequence[float]],
    predicted: Sequence[Sequence[float]],
    *,
    periodic: bool = False,
    n_samples: int = 256,
) -> CurvatureProfileMetrics:
    """Compare curvature after orientation/seam-invariant arc-length alignment.

    The scale-normalized denominator has a natural ``1 / curve_length`` floor.
    Consequently a nearly straight line cannot create an arbitrarily large
    percentage solely because its mean reference curvature approaches zero.
    The mean-curvature relative error is reported only when the reference mean
    curvature reaches that floor.
    """

    reference_array = np.asarray(reference, dtype=np.float64)
    predicted_array = np.asarray(predicted, dtype=np.float64)
    reference_length = _curve_length(reference_array, periodic=periodic)
    predicted_length = _curve_length(predicted_array, periodic=periodic)
    if min(reference_length, predicted_length) <= 1.0e-10:
        raise ValueError("curvature metric requires non-zero curve lengths")
    reference_resampled = resample_curve_arclength(
        reference_array,
        n_samples=n_samples,
        periodic=periodic,
    )
    predicted_resampled = resample_curve_arclength(
        predicted_array,
        n_samples=n_samples,
        periodic=periodic,
    )
    predicted_aligned, alignment = _align_curves(
        reference_resampled,
        predicted_resampled,
        periodic=periodic,
    )
    reference_curvature = _curvature(
        reference_resampled,
        length=reference_length,
        periodic=periodic,
    )
    predicted_curvature = _curvature(
        predicted_aligned,
        length=predicted_length,
        periodic=periodic,
    )
    mae = float(np.mean(np.abs(predicted_curvature - reference_curvature)))
    reference_mean = float(np.mean(reference_curvature))
    predicted_mean = float(np.mean(predicted_curvature))
    reference_rms = float(np.sqrt(np.mean(reference_curvature**2)))
    floor = 1.0 / reference_length
    normalized = mae / max(reference_rms, floor)
    integrated_error = abs(
        predicted_mean * predicted_length - reference_mean * reference_length
    )
    relative_reportable = reference_mean >= floor
    relative = (
        abs(predicted_mean - reference_mean) / reference_mean
        if relative_reportable and reference_mean > 0.0
        else None
    )
    if not all(
        math.isfinite(value)
        for value in (
            mae,
            normalized,
            integrated_error,
            reference_mean,
            predicted_mean,
            reference_rms,
            floor,
        )
    ):
        raise ValueError("curvature metric produced a non-finite value")
    return CurvatureProfileMetrics(
        curvature_profile_mae_per_nm=mae,
        curvature_scale_normalized_mae=normalized,
        integrated_curvature_abs_error=integrated_error,
        reference_mean_curvature_per_nm=reference_mean,
        predicted_mean_curvature_per_nm=predicted_mean,
        reference_rms_curvature_per_nm=reference_rms,
        normalization_floor_per_nm=floor,
        mean_curvature_relative_error=relative,
        relative_error_reportable=relative_reportable,
        alignment=alignment,
    )


__all__ = [
    "CurvatureProfileMetrics",
    "curvature_profile_metrics",
    "resample_curve_arclength",
]
