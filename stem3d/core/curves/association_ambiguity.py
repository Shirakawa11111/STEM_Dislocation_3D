"""Explain the exact best/second-best difference in a global assignment."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .overlap_assignment import GlobalAssignmentResult, PathCandidate


@dataclass(frozen=True)
class PathAlternativeDifference:
    edge_id: str
    view_id: str
    classification: str
    primary_path_id: str
    second_path_id: str
    primary_cost: float
    second_cost: float
    primary_fragment_sequence: tuple[str, ...]
    second_fragment_sequence: tuple[str, ...]
    same_capacity_families: bool
    symmetric_evidence_distance_px: float | None
    n_exact_step_differences: int
    n_state_differences: int
    n_cell_differences: int
    n_fragment_differences: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "view_id": self.view_id,
            "classification": self.classification,
            "primary_path_id": self.primary_path_id,
            "second_path_id": self.second_path_id,
            "primary_cost": self.primary_cost,
            "second_cost": self.second_cost,
            "primary_fragment_sequence": list(self.primary_fragment_sequence),
            "second_fragment_sequence": list(self.second_fragment_sequence),
            "same_capacity_families": self.same_capacity_families,
            "symmetric_evidence_distance_px": self.symmetric_evidence_distance_px,
            "n_exact_step_differences": self.n_exact_step_differences,
            "n_state_differences": self.n_state_differences,
            "n_cell_differences": self.n_cell_differences,
            "n_fragment_differences": self.n_fragment_differences,
        }


def _step_signature(path: PathCandidate) -> tuple[tuple[Any, ...], ...]:
    return tuple(
        (
            step.state.value,
            repr(step.fragment_id),
            step.cell_index,
            int(step.direction),
        )
        for step in path.steps
    )


def assignment_signature_sha256(
    paths: Mapping[tuple[Any, Any], PathCandidate],
) -> str:
    """Hash physical discrete choices without using unstable path IDs."""

    signature = tuple(
        (
            repr(edge_id),
            repr(view_id),
            bool(path.is_null),
            _step_signature(path),
        )
        for (edge_id, view_id), path in sorted(
            paths.items(), key=lambda item: repr(item[0])
        )
    )
    return hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()


def _evidence_points(path: PathCandidate) -> np.ndarray:
    values = [
        np.asarray(step.xy, dtype=np.float64)
        for step in path.evidence_steps
        if step.xy is not None
    ]
    return np.asarray(values, dtype=np.float64).reshape(-1, 2)


def _symmetric_evidence_distance(
    primary: PathCandidate, second: PathCandidate
) -> float | None:
    left = _evidence_points(primary)
    right = _evidence_points(second)
    if len(left) == 0 or len(right) == 0:
        return None
    left_distance = cKDTree(right).query(left, k=1)[0]
    right_distance = cKDTree(left).query(right, k=1)[0]
    return float(0.5 * (np.mean(left_distance) + np.mean(right_distance)))


def compare_path_alternatives(
    primary: PathCandidate,
    second: PathCandidate,
    *,
    same_ridge_distance_px: float = 0.25,
) -> PathAlternativeDifference:
    """Classify whether two path variables encode duplicate or physical choices."""

    if (primary.edge_id, primary.view_id) != (second.edge_id, second.view_id):
        raise ValueError("path alternatives must belong to the same edge-view group")
    left = _step_signature(primary)
    right = _step_signature(second)
    n_common = min(len(left), len(right))
    exact = sum(left[index] != right[index] for index in range(n_common))
    exact += abs(len(left) - len(right))
    state = sum(left[index][0] != right[index][0] for index in range(n_common))
    state += abs(len(left) - len(right))
    fragment = sum(left[index][1] != right[index][1] for index in range(n_common))
    fragment += abs(len(left) - len(right))
    cell = sum(left[index][2] != right[index][2] for index in range(n_common))
    cell += abs(len(left) - len(right))
    distance = _symmetric_evidence_distance(primary, second)
    same_families = primary.capacity_families == second.capacity_families
    same_sequence = primary.fragment_sequence == second.fragment_sequence
    if primary.is_null != second.is_null:
        classification = "NULL_VS_EVIDENCE"
    elif left == right:
        classification = "EXACT_DUPLICATE_PATH_VARIABLE"
    elif same_sequence and distance is not None and distance <= same_ridge_distance_px:
        classification = (
            "STATE_DEGENERACY" if state > 0 else "CELL_DISCRETIZATION_DEGENERACY"
        )
    elif (
        same_families
        and distance is not None
        and distance <= same_ridge_distance_px
        and primary.capacity_families
    ):
        classification = "SAME_CAPACITY_FAMILY_ALTERNATIVE"
    else:
        classification = "PHYSICAL_ROUTE_OR_IDENTITY_CHANGE"
    return PathAlternativeDifference(
        edge_id=str(primary.edge_id),
        view_id=str(primary.view_id),
        classification=classification,
        primary_path_id=primary.path_id,
        second_path_id=second.path_id,
        primary_cost=float(primary.total_cost),
        second_cost=float(second.total_cost),
        primary_fragment_sequence=tuple(
            str(item) for item in primary.fragment_sequence
        ),
        second_fragment_sequence=tuple(str(item) for item in second.fragment_sequence),
        same_capacity_families=bool(same_families),
        symmetric_evidence_distance_px=(
            None if distance is None or not math.isfinite(distance) else distance
        ),
        n_exact_step_differences=exact,
        n_state_differences=state,
        n_cell_differences=cell,
        n_fragment_differences=fragment,
    )


def compare_assignment_alternatives(
    assignment: GlobalAssignmentResult,
    *,
    same_ridge_distance_px: float = 0.25,
) -> dict[str, Any]:
    """Return only edge-view groups that differ between best and second best."""

    if not assignment.second_best_solved:
        return {
            "status": "SECOND_BEST_UNAVAILABLE",
            "differences": [],
            "classification_counts": {},
        }
    differences = []
    for group, primary in sorted(
        assignment.selected_paths.items(), key=lambda item: repr(item[0])
    ):
        second = assignment.second_best_selected_paths.get(group)
        if second is None:
            continue
        difference = compare_path_alternatives(
            primary, second, same_ridge_distance_px=same_ridge_distance_px
        )
        if difference.n_exact_step_differences > 0 or primary.path_id != second.path_id:
            differences.append(difference)
    counts: dict[str, int] = {}
    for item in differences:
        counts[item.classification] = counts.get(item.classification, 0) + 1
    return {
        "status": "SUCCESS",
        "best_objective": assignment.objective,
        "second_best_objective": assignment.second_best_objective,
        "global_margin": assignment.global_margin,
        "normalized_margin": assignment.normalized_margin,
        "n_differing_groups": len(differences),
        "classification_counts": counts,
        "differences": [item.to_dict() for item in differences],
    }


__all__ = [
    "PathAlternativeDifference",
    "assignment_signature_sha256",
    "compare_assignment_alternatives",
    "compare_path_alternatives",
]
