"""Subpixel normal-profile refinement of already selected path evidence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EvidenceRefinementConfig:
    normal_radius_px: float = 3.0
    profile_step_px: float = 0.25
    minimum_profile_contrast: float = 3.0

    def __post_init__(self) -> None:
        if self.normal_radius_px <= 0.0 or self.profile_step_px <= 0.0:
            raise ValueError("normal radius and profile step must be positive")
        if self.minimum_profile_contrast < 0.0:
            raise ValueError("minimum profile contrast must be nonnegative")


def _bilinear(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    height, width = image.shape
    x = np.clip(points[:, 0], 0.0, width - 1.000001)
    y = np.clip(points[:, 1], 0.0, height - 1.000001)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    dx = x - x0
    dy = y - y0
    values = image.astype(np.float64, copy=False)
    return (
        (1.0 - dx) * (1.0 - dy) * values[y0, x0]
        + dx * (1.0 - dy) * values[y0, x1]
        + (1.0 - dx) * dy * values[y1, x0]
        + dx * dy * values[y1, x1]
    )


def _refine_polyline(
    image: np.ndarray,
    points: np.ndarray,
    config: EvidenceRefinementConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if image.ndim != 2:
        raise ValueError("evidence refinement requires grayscale images")
    if len(points) < 2:
        return points.copy(), np.zeros(len(points)), np.zeros(len(points), dtype=bool)
    tangent = np.gradient(points, axis=0)
    norms = np.linalg.norm(tangent, axis=1)
    tangent = tangent / np.maximum(norms[:, None], 1.0e-12)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    offsets = np.arange(
        -config.normal_radius_px,
        config.normal_radius_px + 0.5 * config.profile_step_px,
        config.profile_step_px,
    )
    refined = points.copy()
    shifts = np.zeros(len(points), dtype=np.float64)
    accepted = np.zeros(len(points), dtype=bool)
    height, width = image.shape
    for index, point in enumerate(points):
        samples = point[None, :] + offsets[:, None] * normal[index][None, :]
        if (
            np.min(samples[:, 0]) < 0.0
            or np.max(samples[:, 0]) >= width - 1
            or np.min(samples[:, 1]) < 0.0
            or np.max(samples[:, 1]) >= height - 1
        ):
            continue
        profile = _bilinear(image, samples)
        contrast = float(np.max(profile) - np.min(profile))
        if contrast < config.minimum_profile_contrast:
            continue
        smooth = np.convolve(profile, (0.25, 0.50, 0.25), mode="same")
        minimum_index = int(np.argmin(smooth[1:-1])) + 1
        if minimum_index <= 0 or minimum_index >= len(smooth) - 1:
            continue
        left, center, right = smooth[minimum_index - 1 : minimum_index + 2]
        denominator = float(left - 2.0 * center + right)
        correction = (
            0.0
            if abs(denominator) <= 1.0e-12
            else float(np.clip(0.5 * (left - right) / denominator, -1.0, 1.0))
        )
        shift = float(offsets[minimum_index] + correction * config.profile_step_px)
        shifts[index] = shift
        refined[index] = point + shift * normal[index]
        accepted[index] = True
    return refined, shifts, accepted


def refine_selected_assignment_evidence(
    images_by_view: Mapping[Any, np.ndarray],
    assignment: Any,
    *,
    config: EvidenceRefinementConfig = EvidenceRefinementConfig(),
) -> tuple[Any, dict[str, Any]]:
    """Refine selected xy coordinates without changing cells or ownership."""

    selected_paths = {}
    rows = []
    for key, path in assignment.selected_paths.items():
        edge_id, view_id = key
        image = images_by_view.get(view_id)
        evidence = path.evidence_steps
        if image is None or len(evidence) < 2:
            selected_paths[key] = path
            continue
        points = np.asarray([step.xy for step in evidence], dtype=np.float64)
        refined, shifts, accepted = _refine_polyline(image, points, config)
        by_identity = {id(step): refined[index] for index, step in enumerate(evidence)}
        steps = tuple(
            replace(step, xy=by_identity[id(step)]) if id(step) in by_identity else step
            for step in path.steps
        )
        selected_paths[key] = replace(path, steps=steps)
        rows.append(
            {
                "edge_id": str(edge_id),
                "view_id": str(view_id),
                "n_evidence_steps": len(evidence),
                "n_refined_steps": int(np.count_nonzero(accepted)),
                "mean_abs_normal_shift_px": float(np.mean(np.abs(shifts[accepted])))
                if np.any(accepted)
                else 0.0,
                "maximum_abs_normal_shift_px": float(np.max(np.abs(shifts[accepted])))
                if np.any(accepted)
                else 0.0,
            }
        )
    refined_assignment = replace(assignment, selected_paths=selected_paths)
    diagnostic = {
        "method": "selected-dark-ridge-parabolic-minimum-v1",
        "ownership_and_cells_unchanged": True,
        "config": dict(config.__dict__),
        "paths": rows,
        "n_refined_steps": sum(row["n_refined_steps"] for row in rows),
    }
    return refined_assignment, diagnostic


__all__ = [
    "EvidenceRefinementConfig",
    "refine_selected_assignment_evidence",
]
