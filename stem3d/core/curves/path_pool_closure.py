"""Adaptive K-best path-pool closure audit for confirmatory OSM-CGI runs.

The MILP is exact only for the supplied candidate pool.  This module therefore
reruns the complete discrete/continuous fit at increasing K and separates
ordinary ``SUCCESS`` from a stable but still truncated bounded-pool result.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .continuous_curve_graph import (
    GraphResult,
    GraphSpec,
    evaluate_edge,
    project_points,
)
from .overlap_assignment import (
    FragmentGraph,
    KBestPathConfig,
    OSMV1Config,
    OSMV1Result,
    PathFamily,
    fit_osm_cgi_v1,
    generate_k_best_monotone_paths,
)


@dataclass(frozen=True)
class PathPoolClosureConfig:
    k_schedule: tuple[int, ...] = (10, 20, 40, 80)
    partial_path_multiplier: int = 400
    maximum_control_shift_px: float = 0.05
    maximum_objective_relative_change: float = 1.0e-4
    maximum_normalized_margin_change: float = 1.0e-4
    maximum_mip_gap: float = 0.0
    warm_start_across_k: bool = True

    def __post_init__(self) -> None:
        if len(self.k_schedule) < 2:
            raise ValueError("path-pool closure requires at least two K values")
        if any(value < 2 for value in self.k_schedule):
            raise ValueError("every K must be at least two")
        if tuple(sorted(set(self.k_schedule))) != self.k_schedule:
            raise ValueError("k_schedule must be strictly increasing")
        if self.partial_path_multiplier < 1:
            raise ValueError("partial_path_multiplier must be positive")
        if (
            min(
                self.maximum_control_shift_px,
                self.maximum_objective_relative_change,
                self.maximum_normalized_margin_change,
                self.maximum_mip_gap,
            )
            < 0.0
        ):
            raise ValueError("closure tolerances must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "k_schedule": list(self.k_schedule),
            "partial_path_multiplier": self.partial_path_multiplier,
            "maximum_control_shift_px": self.maximum_control_shift_px,
            "maximum_objective_relative_change": (
                self.maximum_objective_relative_change
            ),
            "maximum_normalized_margin_change": (self.maximum_normalized_margin_change),
            "maximum_mip_gap": self.maximum_mip_gap,
            "warm_start_across_k": self.warm_start_across_k,
        }


@dataclass(frozen=True)
class PathPoolClosureStep:
    k_best: int
    max_partial_paths: int
    run_status: str
    converged: bool
    assignment_status: str | None
    selected_path_signature_sha256: str | None
    selected_paths_unchanged: bool | None
    maximum_control_shift_px: float | None
    objective: float | None
    objective_relative_change: float | None
    global_margin: float | None
    normalized_margin: float | None
    normalized_margin_change: float | None
    mip_gap: float | None
    solver_message: str | None
    second_best_solved: bool
    second_best_mip_gap: float | None
    second_best_solver_message: str | None
    final_iteration_truncated: bool
    any_iteration_truncated: bool
    n_candidates_final_iteration: int | None
    wall_time_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class PathPoolClosureResult:
    status: str
    closed: bool
    headline_eligible: bool
    steps: tuple[PathPoolClosureStep, ...]
    config: PathPoolClosureConfig
    final_result: OSMV1Result | None = field(default=None, repr=False)
    claim_boundary: str = (
        "SUCCESS establishes stability only across the frozen K schedule and "
        "tolerances. It is not a proof of global optimality over all possible "
        "fragment paths or topologies."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "osm-cgi-path-pool-closure-v1",
            "status": self.status,
            "closed": self.closed,
            "headline_eligible": self.headline_eligible,
            "config": self.config.to_dict(),
            "steps": [step.to_dict() for step in self.steps],
            "claim_boundary": self.claim_boundary,
        }


@dataclass(frozen=True)
class NestedPathPoolLevel:
    k_best: int
    max_partial_paths: int
    n_regenerated_families: int
    n_reused_exhaustive_families: int
    n_candidates: int
    n_truncated_families: int
    generation_seconds: float
    families: tuple[PathFamily, ...] = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "k_best": self.k_best,
            "max_partial_paths": self.max_partial_paths,
            "n_regenerated_families": self.n_regenerated_families,
            "n_reused_exhaustive_families": self.n_reused_exhaustive_families,
            "n_candidates": self.n_candidates,
            "n_truncated_families": self.n_truncated_families,
            "generation_seconds": self.generation_seconds,
        }


@dataclass(frozen=True)
class NestedPathPoolResult:
    levels: tuple[NestedPathPoolLevel, ...]
    k_schedule: tuple[int, ...]
    total_generation_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "osm-cgi-nested-path-pool-v1",
            "k_schedule": list(self.k_schedule),
            "total_generation_seconds": self.total_generation_seconds,
            "levels": [item.to_dict() for item in self.levels],
        }


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def _relative_change(previous: float | None, current: float | None) -> float | None:
    if previous is None or current is None:
        return None
    return float(abs(current - previous) / max(abs(previous), 1.0))


def _absolute_change(previous: float | None, current: float | None) -> float | None:
    if previous is None or current is None:
        return None
    return float(abs(current - previous))


def _selected_path_signature(result: OSMV1Result) -> tuple[Any, ...] | None:
    if result.assignment is None:
        return None
    groups = []
    for (edge_id, view_id), path in sorted(
        result.assignment.selected_paths.items(), key=lambda item: repr(item[0])
    ):
        steps = tuple(
            (
                step.state.value,
                repr(step.fragment_id),
                step.cell_index,
                int(step.direction),
            )
            for step in path.steps
        )
        groups.append((repr(edge_id), repr(view_id), bool(path.is_null), steps))
    return tuple(groups)


def _signature_hash(signature: tuple[Any, ...] | None) -> str | None:
    if signature is None:
        return None
    return hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()


def _maximum_control_shift(previous: OSMV1Result, current: OSMV1Result) -> float | None:
    left = previous.geometry.edge_control_points
    right = current.geometry.edge_control_points
    if set(left) != set(right):
        return None
    maximum = 0.0
    for edge_id in left:
        a = np.asarray(left[edge_id], dtype=np.float64)
        b = np.asarray(right[edge_id], dtype=np.float64)
        if a.shape != b.shape:
            return None
        maximum = max(maximum, float(np.max(np.linalg.norm(a - b, axis=1))))
    return maximum


def _predicted_edge_views(
    graph: GraphSpec,
    geometry: GraphResult,
    fragment_graphs: Mapping[Any, FragmentGraph],
    *,
    n_model_samples: int,
) -> dict[tuple[Any, Any], tuple[np.ndarray, bool]]:
    if geometry.status not in {"ok", "ok_calibration_rollback"}:
        raise ValueError("nested path generation requires successful geometry")
    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    output: dict[tuple[Any, Any], tuple[np.ndarray, bool]] = {}
    for edge in sorted(graph.edges, key=lambda item: repr(item.edge_id)):
        controls = geometry.edge_control_points.get(edge.edge_id)
        if controls is None:
            raise ValueError(f"geometry has no controls for edge {edge.edge_id!r}")
        model_s = np.linspace(0.0, 1.0, n_model_samples, endpoint=not edge.periodic)
        curve = evaluate_edge(controls, model_s, periodic=edge.periodic)
        for view_id in sorted(fragment_graphs, key=repr):
            calibration = geometry.calibration.get(view_id)
            output[(edge.edge_id, view_id)] = (
                project_points(
                    curve,
                    graph.views[view_id],
                    reference_tilt,
                    calibration,
                ),
                bool(edge.periodic),
            )
    return output


def generate_nested_path_pools(
    graph: GraphSpec,
    geometry: GraphResult,
    fragment_graphs: Mapping[Any, FragmentGraph],
    *,
    base_path_config: KBestPathConfig = KBestPathConfig(),
    closure_config: PathPoolClosureConfig = PathPoolClosureConfig(),
    progress_callback: Callable[[Sequence[NestedPathPoolLevel]], None] | None = None,
) -> NestedPathPoolResult:
    """Generate K levels while regenerating only previously truncated families.

    A non-truncated family has exhaustively enumerated its available routes and
    is safe to reuse at larger K.  A truncated family is regenerated with the
    larger K and partial-path cap.  Geometry is frozen for the complete nested
    schedule.
    """

    predicted = _predicted_edge_views(
        graph,
        geometry,
        fragment_graphs,
        n_model_samples=base_path_config.n_model_samples,
    )
    levels: list[NestedPathPoolLevel] = []
    previous: dict[tuple[Any, Any], PathFamily] = {}
    total_started = time.monotonic()
    for level_index, k_best in enumerate(closure_config.k_schedule):
        max_partial_paths = max(
            base_path_config.max_partial_paths,
            int(k_best * closure_config.partial_path_multiplier),
        )
        config = replace(
            base_path_config,
            k_best=int(k_best),
            max_partial_paths=max_partial_paths,
        )
        started = time.monotonic()
        current: dict[tuple[Any, Any], PathFamily] = {}
        regenerated = 0
        reused = 0
        for group in sorted(predicted, key=repr):
            prior = previous.get(group)
            if level_index > 0 and prior is not None and not prior.truncated:
                current[group] = prior
                reused += 1
                continue
            edge_id, view_id = group
            points, periodic = predicted[group]
            current[group] = generate_k_best_monotone_paths(
                edge_id,
                points,
                fragment_graphs[view_id],
                config=config,
                periodic=periodic,
            )
            regenerated += 1
        ordered = tuple(current[group] for group in sorted(current, key=repr))
        level = NestedPathPoolLevel(
            k_best=int(k_best),
            max_partial_paths=max_partial_paths,
            n_regenerated_families=regenerated,
            n_reused_exhaustive_families=reused,
            n_candidates=sum(len(item.candidates) for item in ordered),
            n_truncated_families=sum(item.truncated for item in ordered),
            generation_seconds=float(time.monotonic() - started),
            families=ordered,
        )
        levels.append(level)
        if progress_callback is not None:
            progress_callback(tuple(levels))
        previous = current
    return NestedPathPoolResult(
        levels=tuple(levels),
        k_schedule=closure_config.k_schedule,
        total_generation_seconds=float(time.monotonic() - total_started),
    )


def expand_truncated_path_families(
    graph: GraphSpec,
    geometry: GraphResult,
    fragment_graphs: Mapping[Any, FragmentGraph],
    prior_families: Sequence[PathFamily],
    *,
    path_config: KBestPathConfig,
) -> NestedPathPoolLevel:
    """Regenerate only truncated families at a larger partial-path cap."""

    predicted = _predicted_edge_views(
        graph,
        geometry,
        fragment_graphs,
        n_model_samples=path_config.n_model_samples,
    )
    previous = {(family.edge_id, family.view_id): family for family in prior_families}
    if set(previous) != set(predicted):
        raise ValueError("prior path families do not match graph edge-view groups")
    started = time.monotonic()
    current = {}
    regenerated = reused = 0
    for group in sorted(predicted, key=repr):
        prior = previous[group]
        if not prior.truncated:
            current[group] = prior
            reused += 1
            continue
        edge_id, view_id = group
        points, periodic = predicted[group]
        current[group] = generate_k_best_monotone_paths(
            edge_id,
            points,
            fragment_graphs[view_id],
            config=path_config,
            periodic=periodic,
        )
        regenerated += 1
    ordered = tuple(current[group] for group in sorted(current, key=repr))
    return NestedPathPoolLevel(
        k_best=path_config.k_best,
        max_partial_paths=path_config.max_partial_paths,
        n_regenerated_families=regenerated,
        n_reused_exhaustive_families=reused,
        n_candidates=sum(len(item.candidates) for item in ordered),
        n_truncated_families=sum(item.truncated for item in ordered),
        generation_seconds=float(time.monotonic() - started),
        families=ordered,
    )


def classify_path_pool_closure(
    steps: Sequence[PathPoolClosureStep],
    config: PathPoolClosureConfig,
) -> tuple[str, bool, bool]:
    """Return ``(status, closed, headline_eligible)`` for frozen steps."""

    if len(steps) < 2:
        return "PATH_POOL_NOT_CLOSED", False, False
    final = steps[-1]
    if not final.converged:
        return final.run_status, False, False
    if final.assignment_status == "AMBIGUOUS_ASSOCIATION":
        return "AMBIGUOUS_ASSOCIATION", False, False
    if final.assignment_status not in {"SUCCESS"}:
        return final.assignment_status or final.run_status, False, False
    stable = (
        final.selected_paths_unchanged is True
        and final.maximum_control_shift_px is not None
        and final.maximum_control_shift_px <= config.maximum_control_shift_px
        and final.objective_relative_change is not None
        and final.objective_relative_change <= config.maximum_objective_relative_change
        and final.normalized_margin_change is not None
        and final.normalized_margin_change <= config.maximum_normalized_margin_change
        and final.mip_gap is not None
        and final.mip_gap <= config.maximum_mip_gap
        and final.second_best_solved
        and final.second_best_mip_gap is not None
        and final.second_best_mip_gap <= config.maximum_mip_gap
    )
    if not stable:
        return "PATH_POOL_NOT_CLOSED", False, False
    if final.final_iteration_truncated:
        return "SUCCESS_BOUNDED_PATH_POOL", False, False
    return "SUCCESS", True, True


def audit_adaptive_path_pool(
    graph: GraphSpec,
    fragment_graphs: Mapping[Any, FragmentGraph],
    *,
    base_config: OSMV1Config = OSMV1Config(),
    closure_config: PathPoolClosureConfig = PathPoolClosureConfig(),
    solver_options: Mapping[str, Any] | None = None,
    progress_callback: Callable[[Sequence[PathPoolClosureStep]], None] | None = None,
) -> PathPoolClosureResult:
    """Run the complete OSM-CGI fit over the frozen increasing-K schedule."""

    steps: list[PathPoolClosureStep] = []
    previous_result: OSMV1Result | None = None
    previous_signature: tuple[Any, ...] | None = None
    previous_objective: float | None = None
    previous_normalized_margin: float | None = None
    final_result: OSMV1Result | None = None
    current_graph = graph
    for k_best in closure_config.k_schedule:
        max_partial_paths = max(
            base_config.path.max_partial_paths,
            int(k_best * closure_config.partial_path_multiplier),
        )
        path_config = replace(
            base_config.path,
            k_best=int(k_best),
            max_partial_paths=max_partial_paths,
        )
        run_config = replace(base_config, path=path_config)
        started = time.monotonic()
        result = fit_osm_cgi_v1(
            current_graph,
            fragment_graphs,
            config=run_config,
            solver_options=solver_options,
        )
        final_result = result
        signature = _selected_path_signature(result)
        assignment = result.assignment
        objective = (
            None if assignment is None else _finite_or_none(assignment.objective)
        )
        global_margin = (
            None if assignment is None else _finite_or_none(assignment.global_margin)
        )
        normalized_margin = (
            None
            if assignment is None
            else _finite_or_none(assignment.normalized_margin)
        )
        final_trace = dict(result.iterations[-1]) if result.iterations else {}
        step = PathPoolClosureStep(
            k_best=int(k_best),
            max_partial_paths=max_partial_paths,
            run_status=result.status,
            converged=bool(result.converged),
            assignment_status=None if assignment is None else assignment.status,
            selected_path_signature_sha256=_signature_hash(signature),
            selected_paths_unchanged=(
                None if previous_signature is None else signature == previous_signature
            ),
            maximum_control_shift_px=(
                None
                if previous_result is None
                else _maximum_control_shift(previous_result, result)
            ),
            objective=objective,
            objective_relative_change=_relative_change(previous_objective, objective),
            global_margin=global_margin,
            normalized_margin=normalized_margin,
            normalized_margin_change=_absolute_change(
                previous_normalized_margin, normalized_margin
            ),
            mip_gap=(
                None if assignment is None else _finite_or_none(assignment.mip_gap)
            ),
            solver_message=(None if assignment is None else assignment.solver_message),
            second_best_solved=bool(
                assignment is not None and assignment.second_best_solved
            ),
            second_best_mip_gap=(
                None
                if assignment is None
                else _finite_or_none(assignment.second_best_mip_gap)
            ),
            second_best_solver_message=(
                None if assignment is None else assignment.second_best_solver_message
            ),
            final_iteration_truncated=bool(
                final_trace.get("path_generation_truncated", False)
            ),
            any_iteration_truncated=any(
                bool(item.get("path_generation_truncated", False))
                for item in result.iterations
            ),
            n_candidates_final_iteration=(
                None
                if final_trace.get("n_candidates") is None
                else int(final_trace["n_candidates"])
            ),
            wall_time_seconds=float(time.monotonic() - started),
        )
        steps.append(step)
        if progress_callback is not None:
            progress_callback(tuple(steps))
        previous_result = result
        previous_signature = signature
        previous_objective = objective
        previous_normalized_margin = normalized_margin
        if closure_config.warm_start_across_k:
            current_graph = result.graph

    status, closed, headline = classify_path_pool_closure(steps, closure_config)
    return PathPoolClosureResult(
        status=status,
        closed=closed,
        headline_eligible=headline,
        steps=tuple(steps),
        config=closure_config,
        final_result=final_result,
    )


__all__ = [
    "NestedPathPoolLevel",
    "NestedPathPoolResult",
    "PathPoolClosureConfig",
    "PathPoolClosureResult",
    "PathPoolClosureStep",
    "audit_adaptive_path_pool",
    "classify_path_pool_closure",
    "expand_truncated_path_families",
    "generate_nested_path_pools",
]
