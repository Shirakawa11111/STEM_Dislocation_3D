"""OSM-CGI fragment routing and global overlap-capacity assignment.

This module is the discrete evidence layer in front of the fixed-topology
continuous curve-graph solver.  It keeps three concepts separate:

* a 2-D fragment graph is unassigned image evidence;
* a K-best path explains one projected 3-D edge in one view; and
* a global MILP selects one path per edge-view while enforcing cell capacity.

The continuous solver remains responsible for geometry, shared physical
nodes, restricted calibration and conditional curvature.  The alternating
driver at the bottom of this file closes the selected fragment paths with
that solver.
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import json
import math
import os
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack

from .continuous_curve_graph import (
    EdgeObservation,
    EdgeSpec,
    GraphResult,
    GraphSpec,
    evaluate_edge,
    fit_continuous_curve_graph,
    fit_continuous_curve_graph_componentwise,
    monotone_correspondence,
    project_points,
)

EdgeId = Hashable
ViewId = Hashable
FragmentId = Hashable
CellKey = tuple[ViewId, FragmentId, int]
CapacityFamilyKey = tuple[ViewId, Hashable]
_GEOMETRIC_STATES = frozenset(("U", "O"))
_SUCCESS_GEOMETRY = frozenset(("ok", "ok_calibration_rollback"))


def _finite_or_none(value: float) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _finite_or_none(float(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    return str(value)


def _point_attribute(value: Any, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(size, float(array), dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} must be scalar or have shape ({size},)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _resample_attribute(
    values: np.ndarray, cumulative: np.ndarray, target: np.ndarray
) -> np.ndarray:
    return np.interp(target, cumulative, values).astype(np.float64)


class EvidenceState(str, Enum):
    """Local interpretation of one projected model sample."""

    UNIQUE = "U"
    OVERLAP = "O"
    MISSING = "M"
    OUTSIDE_FOV = "F"


@dataclass(frozen=True)
class Fragment:
    """One unassigned 2-D centre-line fragment."""

    fragment_id: FragmentId
    polyline: np.ndarray
    confidence: Any = 1.0
    overlap_probability: Any = 0.05
    sigma_normal_px: Any = 1.0
    sigma_tangent_px: Any = 4.0
    capacity_family_id: Hashable | None = None

    def __post_init__(self) -> None:
        points = np.asarray(self.polyline, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError("fragment polyline must have shape (N>=2, 2)")
        if not np.all(np.isfinite(points)):
            raise ValueError("fragment polyline must be finite")
        object.__setattr__(self, "polyline", points)
        confidence = _point_attribute(self.confidence, len(points), "confidence")
        overlap = _point_attribute(
            self.overlap_probability, len(points), "overlap_probability"
        )
        sigma_normal = _point_attribute(
            self.sigma_normal_px, len(points), "sigma_normal_px"
        )
        sigma_tangent = _point_attribute(
            self.sigma_tangent_px, len(points), "sigma_tangent_px"
        )
        if np.any((confidence < 0.0) | (confidence > 1.0)):
            raise ValueError("fragment confidence must lie in [0,1]")
        if np.any((overlap < 0.0) | (overlap > 1.0)):
            raise ValueError("overlap_probability must lie in [0,1]")
        if np.any(sigma_normal <= 0.0) or np.any(sigma_tangent <= 0.0):
            raise ValueError("fragment localization sigmas must be positive")
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "overlap_probability", overlap)
        object.__setattr__(self, "sigma_normal_px", sigma_normal)
        object.__setattr__(self, "sigma_tangent_px", sigma_tangent)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fragment_id": self.fragment_id,
            "polyline": self.polyline.tolist(),
            "confidence": self.confidence.tolist(),
            "overlap_probability": self.overlap_probability.tolist(),
            "sigma_normal_px": self.sigma_normal_px.tolist(),
            "sigma_tangent_px": self.sigma_tangent_px.tolist(),
            "capacity_family_id": self.capacity_family_id,
        }


@dataclass(frozen=True)
class FragmentConnection:
    """An undirected admissible endpoint connection in a fragment graph."""

    left_fragment_id: FragmentId
    left_endpoint: str
    right_fragment_id: FragmentId
    right_endpoint: str
    transition_cost: float = 0.0
    apparent_node_id: Hashable | None = None

    def __post_init__(self) -> None:
        if self.left_endpoint not in {"start", "end"}:
            raise ValueError("left_endpoint must be 'start' or 'end'")
        if self.right_endpoint not in {"start", "end"}:
            raise ValueError("right_endpoint must be 'start' or 'end'")
        if not math.isfinite(float(self.transition_cost)):
            raise ValueError("connection transition_cost must be finite")
        if self.transition_cost < 0.0:
            raise ValueError("connection transition_cost must be nonnegative")
        if self.left_fragment_id == self.right_fragment_id:
            raise ValueError("a fragment connection must join two fragments")

    def to_dict(self) -> dict[str, Any]:
        return {
            "left_fragment_id": self.left_fragment_id,
            "left_endpoint": self.left_endpoint,
            "right_fragment_id": self.right_fragment_id,
            "right_endpoint": self.right_endpoint,
            "transition_cost": float(self.transition_cost),
            "apparent_node_id": self.apparent_node_id,
        }


@dataclass(frozen=True)
class FragmentGraph:
    """All unassigned line evidence for one image view."""

    view_id: ViewId
    fragments: Mapping[FragmentId, Fragment]
    connections: Sequence[FragmentConnection] = ()
    field_of_view: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        fragments = dict(self.fragments)
        if not fragments:
            raise ValueError("fragment graph must contain at least one fragment")
        for key, fragment in fragments.items():
            if key != fragment.fragment_id:
                raise ValueError(
                    f"fragment mapping key {key!r} != fragment_id "
                    f"{fragment.fragment_id!r}"
                )
        connections = tuple(self.connections)
        for connection in connections:
            unknown = {
                connection.left_fragment_id,
                connection.right_fragment_id,
            } - set(fragments)
            if unknown:
                raise ValueError(f"connection refers to unknown fragments {unknown}")
        connection_lookup = {}
        for connection in connections:
            direct = (
                connection.left_fragment_id,
                connection.left_endpoint,
                connection.right_fragment_id,
                connection.right_endpoint,
            )
            reverse = (
                connection.right_fragment_id,
                connection.right_endpoint,
                connection.left_fragment_id,
                connection.left_endpoint,
            )
            connection_lookup[direct] = float(connection.transition_cost)
            connection_lookup[reverse] = float(connection.transition_cost)
        fov = self.field_of_view
        if fov is not None:
            if len(fov) != 4:
                raise ValueError("field_of_view must be (xmin, ymin, xmax, ymax)")
            fov = tuple(float(value) for value in fov)
            if not all(math.isfinite(value) for value in fov):
                raise ValueError("field_of_view must be finite")
            if fov[2] <= fov[0] or fov[3] <= fov[1]:
                raise ValueError("field_of_view maxima must exceed minima")
        object.__setattr__(self, "fragments", fragments)
        object.__setattr__(self, "connections", connections)
        object.__setattr__(self, "_connection_cost_lookup", connection_lookup)
        object.__setattr__(self, "field_of_view", fov)

    def connection_cost(
        self,
        left_id: FragmentId,
        left_endpoint: str,
        right_id: FragmentId,
        right_endpoint: str,
    ) -> float | None:
        return self._connection_cost_lookup.get(
            (left_id, left_endpoint, right_id, right_endpoint)
        )

    def contains(self, xy: np.ndarray) -> bool:
        if self.field_of_view is None:
            return True
        xmin, ymin, xmax, ymax = self.field_of_view
        return bool(xmin <= xy[0] <= xmax and ymin <= xy[1] <= ymax)

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "field_of_view": (
                list(self.field_of_view) if self.field_of_view is not None else None
            ),
            "fragments": [
                self.fragments[key].to_dict()
                for key in sorted(self.fragments, key=repr)
            ],
            "connections": [item.to_dict() for item in self.connections],
        }


def save_fragment_graphs(
    path: str | os.PathLike[str],
    fragment_graphs: Mapping[ViewId, FragmentGraph],
) -> None:
    """Write the version-1 OSM-CGI fragment-graph JSON contract."""

    payload = {
        "schema": "osm-cgi-fragment-graphs",
        "version": 1,
        "views": [
            fragment_graphs[key].to_dict() for key in sorted(fragment_graphs, key=repr)
        ],
    }
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _coerce_known_id(value: Hashable, known: Sequence[Hashable] | None) -> Hashable:
    if known is None:
        return value
    if value in known:
        return value
    matches = [candidate for candidate in known if str(candidate) == str(value)]
    if len(matches) == 1:
        return matches[0]
    return value


def load_fragment_graphs(
    path: str | os.PathLike[str],
    *,
    expected_view_ids: Sequence[ViewId] | None = None,
) -> dict[ViewId, FragmentGraph]:
    """Load and validate a version-1 OSM-CGI fragment-graph JSON file."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "osm-cgi-fragment-graphs":
        raise ValueError("not an osm-cgi-fragment-graphs payload")
    if int(payload.get("version", 0)) != 1:
        raise ValueError("unsupported fragment-graph version")
    output: dict[ViewId, FragmentGraph] = {}
    for raw_view in payload.get("views", ()):
        view_id = _coerce_known_id(raw_view["view_id"], expected_view_ids)
        fragments: dict[FragmentId, Fragment] = {}
        for raw in raw_view.get("fragments", ()):
            fragment_id = raw["fragment_id"]
            if fragment_id in fragments:
                raise ValueError(
                    f"view {view_id!r}: duplicate fragment_id {fragment_id!r}"
                )
            fragments[fragment_id] = Fragment(
                fragment_id=fragment_id,
                polyline=np.asarray(raw["polyline"], dtype=np.float64),
                confidence=raw.get("confidence", 1.0),
                overlap_probability=raw.get("overlap_probability", 0.05),
                sigma_normal_px=raw.get("sigma_normal_px", 1.0),
                sigma_tangent_px=raw.get("sigma_tangent_px", 4.0),
                capacity_family_id=raw.get("capacity_family_id"),
            )
        connections = tuple(
            FragmentConnection(
                left_fragment_id=raw["left_fragment_id"],
                left_endpoint=str(raw["left_endpoint"]),
                right_fragment_id=raw["right_fragment_id"],
                right_endpoint=str(raw["right_endpoint"]),
                transition_cost=float(raw.get("transition_cost", 0.0)),
                apparent_node_id=raw.get("apparent_node_id"),
            )
            for raw in raw_view.get("connections", ())
        )
        graph = FragmentGraph(
            view_id=view_id,
            fragments=fragments,
            connections=connections,
            field_of_view=(
                tuple(raw_view["field_of_view"])
                if raw_view.get("field_of_view") is not None
                else None
            ),
        )
        if view_id in output:
            raise ValueError(f"duplicate fragment graph for view {view_id!r}")
        output[view_id] = graph
    if not output:
        raise ValueError("fragment-graph file contains no views")
    if expected_view_ids is not None:
        unknown = set(output) - set(expected_view_ids)
        if unknown:
            raise ValueError(f"fragment graphs use unknown views {unknown}")
    return output


def fragment_graphs_from_assigned_observations(
    graph: GraphSpec,
    *,
    endpoint_connection_tolerance_px: float = 3.0,
    default_overlap_probability: float = 0.05,
    field_of_view_by_view: Mapping[ViewId, tuple[float, float, float, float]]
    | None = None,
) -> dict[ViewId, FragmentGraph]:
    """Strip edge identities from traced polylines and build fragment graphs.

    Every traced polyline becomes an anonymous fragment, and close endpoints
    become admissible graph connections.  It does not inspect raw pixels or
    split a polyline at an untraced interior crossing; that is left to
    fragment extraction.
    """

    if endpoint_connection_tolerance_px < 0.0:
        raise ValueError("endpoint connection tolerance must be nonnegative")
    if not 0.0 <= default_overlap_probability <= 1.0:
        raise ValueError("default overlap probability must lie in [0,1]")
    fov_by_view = dict(field_of_view_by_view or {})
    output: dict[ViewId, FragmentGraph] = {}
    for view_id in sorted(graph.views, key=repr):
        fragments: dict[str, Fragment] = {}
        for index, edge in enumerate(
            sorted(graph.edges, key=lambda item: repr(item.edge_id))
        ):
            observation = edge.observations.get(view_id)
            if observation is None:
                continue
            fragment_id = f"fragment_{index:04d}"
            fragments[fragment_id] = Fragment(
                fragment_id=fragment_id,
                polyline=observation.polyline.copy(),
                confidence=observation.confidence,
                overlap_probability=default_overlap_probability,
                sigma_normal_px=observation.sigma_px,
                sigma_tangent_px=np.maximum(
                    4.0
                    * _point_attribute(
                        observation.sigma_px,
                        len(observation.polyline),
                        "sigma_px",
                    ),
                    1.0,
                ),
            )
        if not fragments:
            continue
        connections: list[FragmentConnection] = []
        fragment_ids = sorted(fragments, key=repr)
        endpoint_names = (("start", 0), ("end", -1))
        apparent_index = 0
        for left_position, left_id in enumerate(fragment_ids):
            for right_id in fragment_ids[left_position + 1 :]:
                for left_name, left_index in endpoint_names:
                    for right_name, right_index in endpoint_names:
                        distance = float(
                            np.linalg.norm(
                                fragments[left_id].polyline[left_index]
                                - fragments[right_id].polyline[right_index]
                            )
                        )
                        if distance > endpoint_connection_tolerance_px:
                            continue
                        connections.append(
                            FragmentConnection(
                                left_fragment_id=left_id,
                                left_endpoint=left_name,
                                right_fragment_id=right_id,
                                right_endpoint=right_name,
                                transition_cost=(
                                    distance
                                    / max(endpoint_connection_tolerance_px, 1.0)
                                ),
                                apparent_node_id=f"apparent_{apparent_index:04d}",
                            )
                        )
                        apparent_index += 1
        output[view_id] = FragmentGraph(
            view_id=view_id,
            fragments=fragments,
            connections=tuple(connections),
            field_of_view=fov_by_view.get(view_id),
        )
    if not output:
        raise ValueError("graph has no observations to convert into fragments")
    return output


@dataclass(frozen=True)
class KBestPathConfig:
    """Frozen costs and gates for the layered fragment-routing problem."""

    k_best: int = 10
    n_model_samples: int = 24
    cell_spacing_px: float = 2.0
    adaptive_short_edge_cells: bool = False
    minimum_cell_spacing_px: float = 0.75
    max_match_distance_px: float = 12.0
    max_cells_per_layer: int = 24
    huber_delta: float = 2.5
    association_sigma_floor_px: float = 2.5
    direct_path_distance_factor: float = 1.25
    tangent_weight: float = 0.5
    confidence_penalty: float = 0.5
    overlap_state_penalty: float = 0.75
    state_prior_weight: float = 0.25
    missing_penalty: float = 5.0
    outside_fov_penalty: float = 0.0
    state_switch_penalty: float = 0.15
    spacing_penalty: float = 0.05
    fragment_transition_penalty: float = 0.25
    missing_reentry_penalty: float = 1.0
    connection_endpoint_cells: int = 2
    minimum_evidence_fraction: float = 0.25
    minimum_evidence_samples: int = 4
    maximum_missing_run_fraction: float = 0.5
    null_path_penalty: float = 40.0
    max_partial_paths: int = 4000
    deduplicate_partial_paths: bool = False
    partial_equivalent_cell_tolerance: int = 1
    partial_equivalent_distance_px: float = 0.25
    exact_layered_k_shortest_dp: bool = True
    allow_overlap_state: bool = True
    canonicalize_complete_periodic_fragment: bool = False
    minimum_complete_periodic_cell_coverage_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.k_best < 2:
            raise ValueError("k_best must be at least two, including null")
        if self.n_model_samples < 4:
            raise ValueError("n_model_samples must be at least four")
        if (
            self.cell_spacing_px <= 0.0
            or self.minimum_cell_spacing_px <= 0.0
            or self.max_match_distance_px <= 0.0
        ):
            raise ValueError("cell spacing and match distance must be positive")
        if self.minimum_cell_spacing_px > self.cell_spacing_px:
            raise ValueError("minimum_cell_spacing_px cannot exceed cell_spacing_px")
        if self.max_cells_per_layer < 1:
            raise ValueError("max_cells_per_layer must be positive")
        if self.huber_delta <= 0.0 or self.association_sigma_floor_px <= 0.0:
            raise ValueError("huber delta and association sigma floor must be positive")
        if self.direct_path_distance_factor < 1.0:
            raise ValueError("direct_path_distance_factor must be at least one")
        nonnegative = (
            self.tangent_weight,
            self.confidence_penalty,
            self.overlap_state_penalty,
            self.state_prior_weight,
            self.missing_penalty,
            self.outside_fov_penalty,
            self.state_switch_penalty,
            self.spacing_penalty,
            self.fragment_transition_penalty,
            self.missing_reentry_penalty,
            self.null_path_penalty,
        )
        if any(value < 0.0 for value in nonnegative):
            raise ValueError("path costs must be nonnegative")
        if self.connection_endpoint_cells < 1:
            raise ValueError("connection_endpoint_cells must be positive")
        if not 0.0 <= self.minimum_evidence_fraction <= 1.0:
            raise ValueError("minimum_evidence_fraction must lie in [0,1]")
        if self.minimum_evidence_samples < 1:
            raise ValueError("minimum_evidence_samples must be positive")
        if not 0.0 <= self.maximum_missing_run_fraction <= 1.0:
            raise ValueError("maximum_missing_run_fraction must lie in [0,1]")
        if not 0.0 <= self.minimum_complete_periodic_cell_coverage_fraction <= 1.0:
            raise ValueError(
                "minimum complete periodic cell coverage must lie in [0,1]"
            )
        if self.max_partial_paths < self.k_best:
            raise ValueError("max_partial_paths must be at least k_best")
        if self.partial_equivalent_cell_tolerance < 0:
            raise ValueError("partial equivalent cell tolerance must be nonnegative")
        if self.partial_equivalent_distance_px < 0.0:
            raise ValueError("partial equivalent distance must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(self.__dict__)


@dataclass(frozen=True)
class _Cell:
    fragment_id: FragmentId
    cell_index: int
    xy: np.ndarray
    tangent: np.ndarray
    confidence: float
    overlap_probability: float
    sigma_normal_px: float
    sigma_tangent_px: float
    fragment_size: int
    capacity_family_id: Hashable | None


def _fragment_cells(fragment: Fragment, spacing_px: float) -> tuple[_Cell, ...]:
    points = fragment.polyline
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    if total <= 1.0e-12:
        target = np.linspace(0.0, 1.0, 2)
        sampled = np.repeat(points[:1], 2, axis=0)
        source_coordinate = np.linspace(0.0, 1.0, len(points))
    else:
        size = max(2, int(math.ceil(total / spacing_px)) + 1)
        target = np.linspace(0.0, total, size)
        sampled = np.column_stack(
            [np.interp(target, cumulative, points[:, axis]) for axis in range(2)]
        )
        source_coordinate = cumulative
    derivatives = np.gradient(sampled, axis=0)
    norms = np.linalg.norm(derivatives, axis=1)
    for index in np.flatnonzero(norms <= 1.0e-12):
        derivatives[index] = np.array([1.0, 0.0])
    tangents = derivatives / np.maximum(
        np.linalg.norm(derivatives, axis=1, keepdims=True), 1.0e-12
    )
    confidence = _resample_attribute(fragment.confidence, source_coordinate, target)
    overlap = _resample_attribute(
        fragment.overlap_probability, source_coordinate, target
    )
    sigma_normal = _resample_attribute(
        fragment.sigma_normal_px, source_coordinate, target
    )
    sigma_tangent = _resample_attribute(
        fragment.sigma_tangent_px, source_coordinate, target
    )
    return tuple(
        _Cell(
            fragment_id=fragment.fragment_id,
            cell_index=index,
            xy=sampled[index],
            tangent=tangents[index],
            confidence=float(confidence[index]),
            overlap_probability=float(overlap[index]),
            sigma_normal_px=float(sigma_normal[index]),
            sigma_tangent_px=float(sigma_tangent[index]),
            fragment_size=len(sampled),
            capacity_family_id=fragment.capacity_family_id,
        )
        for index in range(len(sampled))
    )


@dataclass(frozen=True)
class PathStep:
    model_index: int
    model_s: float
    state: EvidenceState
    node_cost: float
    fragment_id: FragmentId | None = None
    cell_index: int | None = None
    direction: int = 0
    xy: np.ndarray | None = None
    confidence: float = 0.0
    overlap_probability: float = 0.0
    sigma_normal_px: float = 1.0
    sigma_tangent_px: float = 4.0
    capacity_family_id: Hashable | None = None

    @property
    def is_geometric(self) -> bool:
        return self.state.value in _GEOMETRIC_STATES

    @property
    def cell_key(self) -> tuple[FragmentId, int] | None:
        if not self.is_geometric:
            return None
        return (self.fragment_id, int(self.cell_index))

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_index": int(self.model_index),
            "model_s": float(self.model_s),
            "state": self.state.value,
            "fragment_id": self.fragment_id,
            "cell_index": self.cell_index,
            "direction": int(self.direction),
            "xy": None if self.xy is None else np.asarray(self.xy).tolist(),
            "node_cost": float(self.node_cost),
            "confidence": float(self.confidence),
            "overlap_probability": float(self.overlap_probability),
            "sigma_normal_px": float(self.sigma_normal_px),
            "sigma_tangent_px": float(self.sigma_tangent_px),
            "capacity_family_id": self.capacity_family_id,
        }


@dataclass(frozen=True)
class PathCandidate:
    edge_id: EdgeId
    view_id: ViewId
    path_id: str
    total_cost: float
    steps: tuple[PathStep, ...]
    is_null: bool = False

    @property
    def unique_cells(self) -> frozenset[CellKey]:
        return frozenset(
            (self.view_id, step.fragment_id, int(step.cell_index))
            for step in self.steps
            if step.state is EvidenceState.UNIQUE
        )

    @property
    def overlap_cells(self) -> frozenset[CellKey]:
        return frozenset(
            (self.view_id, step.fragment_id, int(step.cell_index))
            for step in self.steps
            if step.state is EvidenceState.OVERLAP
        )

    @property
    def unique_capacity_families(self) -> frozenset[CapacityFamilyKey]:
        return frozenset(
            (self.view_id, step.capacity_family_id)
            for step in self.steps
            if step.state is EvidenceState.UNIQUE
            and step.capacity_family_id is not None
        )

    @property
    def overlap_capacity_families(self) -> frozenset[CapacityFamilyKey]:
        return frozenset(
            (self.view_id, step.capacity_family_id)
            for step in self.steps
            if step.state is EvidenceState.OVERLAP
            and step.capacity_family_id is not None
        )

    @property
    def capacity_families(self) -> frozenset[CapacityFamilyKey]:
        return self.unique_capacity_families | self.overlap_capacity_families

    @property
    def evidence_steps(self) -> tuple[PathStep, ...]:
        return tuple(step for step in self.steps if step.is_geometric)

    @property
    def fragment_sequence(self) -> tuple[FragmentId, ...]:
        output: list[FragmentId] = []
        for step in self.evidence_steps:
            if not output or step.fragment_id != output[-1]:
                output.append(step.fragment_id)
        return tuple(output)

    def to_dict(self, *, include_steps: bool = True) -> dict[str, Any]:
        output = {
            "edge_id": self.edge_id,
            "view_id": self.view_id,
            "path_id": self.path_id,
            "total_cost": float(self.total_cost),
            "is_null": bool(self.is_null),
            "n_evidence_steps": len(self.evidence_steps),
            "fragment_sequence": list(self.fragment_sequence),
            "unique_cells": [
                list(item) for item in sorted(self.unique_cells, key=repr)
            ],
            "overlap_cells": [
                list(item) for item in sorted(self.overlap_cells, key=repr)
            ],
            "capacity_families": [
                list(item) for item in sorted(self.capacity_families, key=repr)
            ],
        }
        if include_steps:
            output["steps"] = [step.to_dict() for step in self.steps]
        return output


@dataclass(frozen=True)
class PathFamily:
    edge_id: EdgeId
    view_id: ViewId
    candidates: tuple[PathCandidate, ...]
    truncated: bool = False

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError("path family must contain at least one candidate")
        if not any(candidate.is_null for candidate in self.candidates):
            raise ValueError("path family must contain an explicit null path")

    def to_dict(self, *, include_steps: bool = False) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "view_id": self.view_id,
            "truncated": bool(self.truncated),
            "candidates": [
                candidate.to_dict(include_steps=include_steps)
                for candidate in self.candidates
            ],
        }


def path_family_from_dict(payload: Mapping[str, Any]) -> PathFamily:
    candidates = []
    for raw_path in payload.get("candidates", ()):
        steps = []
        for raw_step in raw_path.get("steps", ()):
            steps.append(
                PathStep(
                    model_index=int(raw_step["model_index"]),
                    model_s=float(raw_step["model_s"]),
                    state=EvidenceState(str(raw_step["state"])),
                    fragment_id=raw_step.get("fragment_id"),
                    cell_index=(
                        None
                        if raw_step.get("cell_index") is None
                        else int(raw_step["cell_index"])
                    ),
                    direction=int(raw_step.get("direction", 1)),
                    xy=(
                        None
                        if raw_step.get("xy") is None
                        else np.asarray(raw_step["xy"], dtype=np.float64)
                    ),
                    node_cost=float(raw_step.get("node_cost", 0.0)),
                    confidence=float(raw_step.get("confidence", 1.0)),
                    overlap_probability=float(
                        raw_step.get("overlap_probability", 0.05)
                    ),
                    sigma_normal_px=float(raw_step.get("sigma_normal_px", 1.0)),
                    sigma_tangent_px=float(raw_step.get("sigma_tangent_px", 4.0)),
                    capacity_family_id=raw_step.get("capacity_family_id"),
                )
            )
        candidates.append(
            PathCandidate(
                edge_id=raw_path["edge_id"],
                view_id=raw_path["view_id"],
                path_id=str(raw_path["path_id"]),
                total_cost=float(raw_path["total_cost"]),
                steps=tuple(steps),
                is_null=bool(raw_path.get("is_null", False)),
            )
        )
    return PathFamily(
        edge_id=payload["edge_id"],
        view_id=payload["view_id"],
        candidates=tuple(candidates),
        truncated=bool(payload.get("truncated", False)),
    )


def save_path_families(
    path: str | os.PathLike[str],
    families: Sequence[PathFamily],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    Path(path).write_text(
        json.dumps(
            {
                "schema": "osm-cgi-path-families-v1",
                "metadata": _json_safe(dict(metadata or {})),
                "families": [item.to_dict(include_steps=True) for item in families],
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def load_path_families(
    path: str | os.PathLike[str],
) -> tuple[tuple[PathFamily, ...], Mapping[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "osm-cgi-path-families-v1":
        raise ValueError("not an osm-cgi-path-families-v1 payload")
    families = tuple(
        path_family_from_dict(item) for item in payload.get("families", ())
    )
    if not families:
        raise ValueError("path-family cache contains no families")
    return families, dict(payload.get("metadata", {}))


@dataclass(frozen=True)
class _LayerNode:
    step: PathStep
    cell: _Cell | None = None

    @property
    def key(self) -> tuple[Any, ...]:
        return (
            self.step.state.value,
            self.step.fragment_id,
            self.step.cell_index,
            self.step.direction,
        )


@dataclass(frozen=True)
class _PartialPath:
    nodes: tuple[_LayerNode, ...]
    total_cost: float
    used_cells: frozenset[tuple[FragmentId, int]]
    visited_fragments: frozenset[FragmentId]
    last_geometry: _LayerNode | None
    missing_run: int


def _huber(value: float, delta: float) -> float:
    absolute = abs(float(value))
    if absolute <= delta:
        return 0.5 * absolute * absolute
    return delta * (absolute - 0.5 * delta)


def _unit_tangents(points: np.ndarray, *, periodic: bool = False) -> np.ndarray:
    tangent = (
        np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
        if periodic
        else np.gradient(points, axis=0)
    )
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = tangent / np.maximum(norm, 1.0e-12)
    bad = np.linalg.norm(tangent, axis=1) <= 1.0e-10
    tangent[bad] = np.array([1.0, 0.0])
    return tangent


def _geometric_layer_node(
    model_index: int,
    model_s: float,
    predicted_xy: np.ndarray,
    predicted_tangent: np.ndarray,
    cell: _Cell,
    direction: int,
    state: EvidenceState,
    config: KBestPathConfig,
) -> _LayerNode:
    """Build one scored U/O node without applying the layer beam."""

    residual = predicted_xy - cell.xy
    tangent = direction * cell.tangent
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
    normal_distance = float(np.dot(residual, normal)) / max(
        cell.sigma_normal_px, config.association_sigma_floor_px
    )
    tangent_distance = float(np.dot(residual, tangent)) / max(
        cell.sigma_tangent_px, 2.0 * config.association_sigma_floor_px
    )
    standardized = math.sqrt(
        normal_distance * normal_distance + tangent_distance * tangent_distance
    )
    alignment = float(np.clip(np.dot(predicted_tangent, tangent), -1.0, 1.0))
    eps = 1.0e-8
    geometry_cost = (
        max(cell.confidence, eps) * _huber(standardized, config.huber_delta)
        + config.tangent_weight * (1.0 - alignment) ** 2
        - config.confidence_penalty * math.log(max(cell.confidence, eps))
    )
    p_overlap = float(np.clip(cell.overlap_probability, eps, 1.0 - eps))
    if state is EvidenceState.UNIQUE:
        node_cost = geometry_cost - config.state_prior_weight * math.log(
            1.0 - p_overlap
        )
    elif state is EvidenceState.OVERLAP:
        node_cost = (
            geometry_cost
            + config.overlap_state_penalty
            - config.state_prior_weight * math.log(p_overlap)
        )
    else:
        raise ValueError("geometric layer nodes require U or O state")
    step = PathStep(
        model_index=model_index,
        model_s=model_s,
        state=state,
        fragment_id=cell.fragment_id,
        cell_index=cell.cell_index,
        direction=direction,
        xy=cell.xy.copy(),
        node_cost=float(node_cost),
        confidence=cell.confidence,
        overlap_probability=cell.overlap_probability,
        sigma_normal_px=cell.sigma_normal_px,
        sigma_tangent_px=cell.sigma_tangent_px,
        capacity_family_id=cell.capacity_family_id,
    )
    return _LayerNode(step=step, cell=cell)


def _layer_nodes(
    model_index: int,
    model_s: float,
    predicted_xy: np.ndarray,
    predicted_tangent: np.ndarray,
    graph: FragmentGraph,
    cells: Sequence[_Cell],
    config: KBestPathConfig,
) -> tuple[_LayerNode, ...]:
    if not graph.contains(predicted_xy):
        step = PathStep(
            model_index=model_index,
            model_s=model_s,
            state=EvidenceState.OUTSIDE_FOV,
            node_cost=config.outside_fov_penalty,
        )
        return (_LayerNode(step),)

    missing = _LayerNode(
        PathStep(
            model_index=model_index,
            model_s=model_s,
            state=EvidenceState.MISSING,
            node_cost=config.missing_penalty,
        )
    )
    if not cells:
        return (missing,)
    distances = np.asarray(
        [np.linalg.norm(predicted_xy - cell.xy) for cell in cells],
        dtype=np.float64,
    )
    admissible = np.flatnonzero(distances <= config.max_match_distance_px)
    if len(admissible) == 0:
        return (missing,)
    order = admissible[np.argsort(distances[admissible], kind="stable")]
    order = order[: config.max_cells_per_layer]
    output: list[_LayerNode] = [missing]
    states = (
        (EvidenceState.UNIQUE, EvidenceState.OVERLAP)
        if config.allow_overlap_state
        else (EvidenceState.UNIQUE,)
    )
    for cell_index in order:
        cell = cells[int(cell_index)]
        for direction in (1, -1):
            for state in states:
                output.append(
                    _geometric_layer_node(
                        model_index,
                        model_s,
                        predicted_xy,
                        predicted_tangent,
                        cell,
                        direction,
                        state,
                        config,
                    )
                )
    return tuple(output)


def _entry_endpoint(direction: int) -> str:
    return "start" if direction > 0 else "end"


def _exit_endpoint(direction: int) -> str:
    return "end" if direction > 0 else "start"


def _near_endpoint(cell: _Cell, endpoint: str, margin: int) -> bool:
    if endpoint == "start":
        return cell.cell_index < margin
    return cell.cell_index >= cell.fragment_size - margin


def _geometry_transition_cost(
    previous: _LayerNode,
    current: _LayerNode,
    graph: FragmentGraph,
    config: KBestPathConfig,
) -> float | None:
    left = previous.cell
    right = current.cell
    if left is None or right is None:
        return None
    if left.fragment_id == right.fragment_id:
        if previous.step.direction != current.step.direction:
            return None
        delta = right.cell_index - left.cell_index
        if previous.step.direction * delta <= 0:
            return None
        model_delta = max(current.step.model_index - previous.step.model_index, 1)
        expected = (
            model_delta
            * max(left.fragment_size - 1, 1)
            / max(config.n_model_samples - 1, 1)
        )
        return config.spacing_penalty * abs(abs(delta) - expected)

    left_exit = _exit_endpoint(previous.step.direction)
    right_entry = _entry_endpoint(current.step.direction)
    if not _near_endpoint(left, left_exit, config.connection_endpoint_cells):
        return None
    if not _near_endpoint(right, right_entry, config.connection_endpoint_cells):
        return None
    connection = graph.connection_cost(
        left.fragment_id,
        left_exit,
        right.fragment_id,
        right_entry,
    )
    if connection is None:
        return None
    return config.fragment_transition_penalty + connection


def _extend_partial(
    partial: _PartialPath,
    current: _LayerNode,
    graph: FragmentGraph,
    config: KBestPathConfig,
) -> _PartialPath | None:
    previous = partial.nodes[-1]
    transition_cost = 0.0
    if previous.step.state is not current.step.state:
        transition_cost += config.state_switch_penalty
    used_cells = partial.used_cells
    visited = partial.visited_fragments
    last_geometry = partial.last_geometry
    missing_run = (
        partial.missing_run + 1 if current.step.state is EvidenceState.MISSING else 0
    )
    maximum_missing_run = int(
        math.ceil(config.maximum_missing_run_fraction * config.n_model_samples)
    )
    if missing_run > maximum_missing_run:
        return None
    if current.step.is_geometric:
        cell_key = (current.step.fragment_id, int(current.step.cell_index))
        if cell_key in used_cells:
            return None
        if last_geometry is not None:
            reappears_after_gap = previous.step.state in {
                EvidenceState.MISSING,
                EvidenceState.OUTSIDE_FOV,
            }
            changed_fragment = (
                last_geometry.step.fragment_id != current.step.fragment_id
            )
            geometry_cost = (
                config.missing_reentry_penalty
                if reappears_after_gap and changed_fragment
                else _geometry_transition_cost(last_geometry, current, graph, config)
            )
            if geometry_cost is None:
                return None
            transition_cost += geometry_cost
            last_fragment = last_geometry.step.fragment_id
            if (
                current.step.fragment_id != last_fragment
                and current.step.fragment_id in visited
            ):
                return None
        used_cells = used_cells | {cell_key}
        visited = visited | {current.step.fragment_id}
        last_geometry = current
    return _PartialPath(
        nodes=partial.nodes + (current,),
        total_cost=partial.total_cost + transition_cost + current.step.node_cost,
        used_cells=used_cells,
        visited_fragments=visited,
        last_geometry=last_geometry,
        missing_run=missing_run,
    )


def _partial_bucket_key(partial: _PartialPath) -> tuple[Any, ...]:
    current = partial.nodes[-1]
    last_geometry = partial.last_geometry
    last_key = None if last_geometry is None else last_geometry.key
    return (current.key, last_key, partial.visited_fragments)


def _exact_layered_state_key(partial: _PartialPath) -> tuple[Any, ...]:
    """Sufficient Markov state for an exact non-periodic layered DAG.

    Strict monotonicity makes the last geometric cell sufficient to prevent
    cell reuse within the current fragment. The visited-fragment set preserves
    the no-revisit rule after a fragment transition. Evidence count is retained
    because final path admissibility has a minimum-evidence gate; missing-run
    length is retained because it changes future feasibility.
    """

    current = partial.nodes[-1]
    last_geometry = partial.last_geometry
    return (
        current.key,
        None if last_geometry is None else last_geometry.key,
        partial.visited_fragments,
        int(partial.missing_run),
        sum(node.step.is_geometric for node in partial.nodes),
    )


def _exact_layered_k_shortest_partials(
    layers: Sequence[Sequence[_LayerNode]],
    graph: FragmentGraph,
    config: KBestPathConfig,
) -> list[_PartialPath]:
    """Return exact per-state K-shortest prefixes for a non-periodic DAG.

    All prefixes in one state have identical feasible future transitions and
    transition increments. K sorted predecessor lists can therefore be merged
    with a heap instead of explicitly expanding every prefix against every
    next-layer node. Retaining K paths per state is sufficient for the global
    K shortest terminal paths.
    """

    states: dict[tuple[Any, ...], list[_PartialPath]] = {}
    for node in layers[0]:
        geometric = node.step.is_geometric
        partial = _PartialPath(
            nodes=(node,),
            total_cost=node.step.node_cost,
            used_cells=(
                frozenset(((node.step.fragment_id, int(node.step.cell_index)),))
                if geometric
                else frozenset()
            ),
            visited_fragments=(
                frozenset((node.step.fragment_id,)) if geometric else frozenset()
            ),
            last_geometry=node if geometric else None,
            missing_run=(1 if node.step.state is EvidenceState.MISSING else 0),
        )
        states.setdefault(_exact_layered_state_key(partial), []).append(partial)

    for layer in layers[1:]:
        incoming: dict[
            tuple[Any, ...],
            list[tuple[tuple[Any, ...], _LayerNode, float]],
        ] = {}
        for predecessor_key, predecessor_paths in states.items():
            representative = predecessor_paths[0]
            for node in layer:
                extended = _extend_partial(representative, node, graph, config)
                if extended is None:
                    continue
                next_key = _exact_layered_state_key(extended)
                increment = extended.total_cost - representative.total_cost
                incoming.setdefault(next_key, []).append(
                    (predecessor_key, node, increment)
                )

        next_states: dict[tuple[Any, ...], list[_PartialPath]] = {}
        serial = 0
        for next_key, transitions in incoming.items():
            heap: list[
                tuple[
                    float,
                    int,
                    tuple[Any, ...],
                    _LayerNode,
                    float,
                    int,
                ]
            ] = []
            for predecessor_key, node, increment in transitions:
                predecessor_paths = states[predecessor_key]
                heapq.heappush(
                    heap,
                    (
                        predecessor_paths[0].total_cost + increment,
                        serial,
                        predecessor_key,
                        node,
                        increment,
                        0,
                    ),
                )
                serial += 1
            retained: list[_PartialPath] = []
            while heap and len(retained) < config.k_best:
                _, _, predecessor_key, node, increment, rank = heapq.heappop(heap)
                predecessor_paths = states[predecessor_key]
                extended = _extend_partial(predecessor_paths[rank], node, graph, config)
                if extended is None or _exact_layered_state_key(extended) != next_key:
                    raise RuntimeError("layered K-shortest state is not Markov")
                retained.append(extended)
                next_rank = rank + 1
                if next_rank < len(predecessor_paths):
                    heapq.heappush(
                        heap,
                        (
                            predecessor_paths[next_rank].total_cost + increment,
                            serial,
                            predecessor_key,
                            node,
                            increment,
                            next_rank,
                        ),
                    )
                    serial += 1
            next_states[next_key] = retained
        states = next_states
        if not states:
            break
    return [partial for paths in states.values() for partial in paths]


def _partial_structure_key(partial: _PartialPath) -> tuple[Any, ...]:
    return tuple(
        (
            int(node.step.model_index),
            node.step.state.value,
            repr(node.step.fragment_id),
            int(node.step.direction),
            repr(node.step.capacity_family_id),
        )
        for node in partial.nodes
    )


def _partial_paths_are_equivalent(
    left: _PartialPath,
    right: _PartialPath,
    *,
    cell_tolerance: int,
    distance_tolerance_px: float,
) -> bool:
    if _partial_structure_key(left) != _partial_structure_key(right):
        return False
    distances = []
    for left_node, right_node in zip(left.nodes, right.nodes):
        a = left_node.step
        b = right_node.step
        if a.cell_index is None or b.cell_index is None:
            if a.cell_index != b.cell_index:
                return False
        elif abs(int(a.cell_index) - int(b.cell_index)) > cell_tolerance:
            return False
        if a.xy is None or b.xy is None:
            if (a.xy is None) != (b.xy is None):
                return False
        else:
            distances.append(float(np.linalg.norm(np.asarray(a.xy) - np.asarray(b.xy))))
    return not distances or float(np.mean(distances)) <= distance_tolerance_px


def _canonicalize_partial_paths(
    partials: Sequence[_PartialPath],
    *,
    cell_tolerance: int,
    distance_tolerance_px: float,
) -> list[_PartialPath]:
    cell_stride = max(cell_tolerance + 1, 1)
    xy_stride = max(distance_tolerance_px, 1.0e-12)
    buckets: dict[tuple[Any, ...], list[_PartialPath]] = {}
    for partial in sorted(partials, key=lambda item: item.total_cost):
        quantized = tuple(
            (
                -1
                if node.step.cell_index is None
                else int(node.step.cell_index) // cell_stride,
                None
                if node.step.xy is None
                else tuple(
                    int(round(float(value) / xy_stride))
                    for value in np.asarray(node.step.xy)
                ),
            )
            for node in partial.nodes
        )
        key = (_partial_structure_key(partial), quantized)
        retained = buckets.setdefault(key, [])
        if any(
            _partial_paths_are_equivalent(
                canonical,
                partial,
                cell_tolerance=cell_tolerance,
                distance_tolerance_px=distance_tolerance_px,
            )
            for canonical in retained
        ):
            continue
        retained.append(partial)
    return [item for key in sorted(buckets, key=repr) for item in buckets[key]]


def _path_signature(candidate: PathCandidate) -> tuple[Any, ...]:
    return tuple(
        (
            step.state.value,
            step.fragment_id,
            step.cell_index,
            step.direction,
        )
        for step in candidate.steps
    )


def _select_diverse_paths(
    candidates: Sequence[PathCandidate], limit: int
) -> list[PathCandidate]:
    ordered = sorted(candidates, key=lambda item: (item.total_cost, item.path_id))
    selected: list[PathCandidate] = []
    signatures: set[tuple[Any, ...]] = set()

    def add(candidate: PathCandidate) -> None:
        signature = _path_signature(candidate)
        if signature not in signatures and len(selected) < limit:
            selected.append(candidate)
            signatures.add(signature)

    best_by_fragments: dict[tuple[FragmentId, ...], PathCandidate] = {}
    best_pure_overlap_by_fragments: dict[tuple[FragmentId, ...], PathCandidate] = {}
    for candidate in ordered:
        best_by_fragments.setdefault(candidate.fragment_sequence, candidate)
        if candidate.overlap_cells and not candidate.unique_cells:
            best_pure_overlap_by_fragments.setdefault(
                candidate.fragment_sequence, candidate
            )
    fragment_routes = sorted(
        best_by_fragments,
        key=lambda route: best_by_fragments[route].total_cost,
    )
    for route in fragment_routes:
        add(best_by_fragments[route])
        overlap_candidate = best_pure_overlap_by_fragments.get(route)
        if overlap_candidate is not None:
            add(overlap_candidate)
    for candidate in ordered:
        add(candidate)
    return sorted(selected, key=lambda item: (item.total_cost, item.path_id))


def _direct_fragment_path_candidates(
    edge_id: EdgeId,
    predicted: np.ndarray,
    model_s: np.ndarray,
    model_tangent: np.ndarray,
    fragment_graph: FragmentGraph,
    cells_by_fragment: Mapping[FragmentId, Sequence[_Cell]],
    config: KBestPathConfig,
    *,
    periodic: bool = False,
) -> list[PathCandidate]:
    """Protect complete long-fragment routes from bounded beam pruning.

    Long extracted ridge tracks are already continuous hypotheses.  Their exact
    strict monotone alignment can be solved independently in polynomial time;
    injecting those complete paths ensures a locally expensive endpoint does
    not cause the general mixed-fragment beam to discard an otherwise precise
    full-curve explanation.
    """

    model_length = float(np.linalg.norm(np.diff(predicted, axis=0), axis=1).sum())
    if periodic:
        model_length += float(np.linalg.norm(predicted[0] - predicted[-1]))
    output: list[PathCandidate] = []
    for fragment_id in sorted(cells_by_fragment, key=repr):
        cells = tuple(cells_by_fragment[fragment_id])
        if len(cells) < config.n_model_samples:
            continue
        cyclic_cells = cells
        if (
            periodic
            and len(cells) > config.n_model_samples
            and np.linalg.norm(cells[0].xy - cells[-1].xy)
            <= 0.75 * config.cell_spacing_px
        ):
            cyclic_cells = cells[:-1]
        observed = np.asarray([cell.xy for cell in cyclic_cells], dtype=np.float64)
        observed_length = float(np.linalg.norm(np.diff(observed, axis=0), axis=1).sum())
        if periodic:
            observed_length += float(np.linalg.norm(observed[0] - observed[-1]))
        if observed_length < 0.55 * model_length:
            continue
        confidence = np.asarray(
            [cell.confidence for cell in cyclic_cells], dtype=np.float64
        )
        alignments: list[tuple[float, int, np.ndarray, np.ndarray]] = []
        if periodic:
            for direction in (1, -1):
                base_order = (
                    np.arange(len(cyclic_cells), dtype=int)
                    if direction > 0
                    else np.arange(len(cyclic_cells) - 1, -1, -1, dtype=int)
                )
                first_distances = np.linalg.norm(
                    observed[base_order] - predicted[0], axis=1
                )
                seam_positions = np.argsort(first_distances, kind="stable")
                if not config.canonicalize_complete_periodic_fragment:
                    seam_positions = seam_positions[: min(12, len(base_order))]
                for seam_position in seam_positions:
                    order = np.roll(base_order, -int(seam_position))
                    try:
                        correspondence = monotone_correspondence(
                            predicted,
                            observed[order],
                            confidence[order],
                            allow_reverse=False,
                        )
                    except ValueError:
                        continue
                    original_indices = order[correspondence.observed_indices]
                    matched = observed[original_indices]
                    distances = np.linalg.norm(predicted - matched, axis=1)
                    if float(np.max(distances)) > (
                        config.direct_path_distance_factor
                        * config.max_match_distance_px
                    ):
                        continue
                    alignments.append(
                        (
                            float(np.mean(distances**2)),
                            direction,
                            original_indices,
                            correspondence.observed_indices,
                        )
                    )
            unique_alignments = {}
            for alignment in sorted(alignments, key=lambda item: item[0]):
                signature = tuple(int(value) for value in alignment[2])
                unique_alignments.setdefault(signature, alignment)
            alignments = list(unique_alignments.values())[
                : (1 if config.canonicalize_complete_periodic_fragment else 4)
            ]
        else:
            try:
                correspondence = monotone_correspondence(
                    predicted, observed, confidence, allow_reverse=True
                )
            except ValueError:
                continue
            distances = np.linalg.norm(
                predicted - correspondence.matched_points, axis=1
            )
            if float(np.max(distances)) > (
                config.direct_path_distance_factor * config.max_match_distance_px
            ):
                continue
            alignments = [
                (
                    float(np.mean(distances**2)),
                    -1 if correspondence.reversed else 1,
                    correspondence.observed_indices,
                    correspondence.observed_indices,
                )
            ]

        for alignment_rank, (_, direction, indices, ordered_indices) in enumerate(
            alignments
        ):
            if (
                periodic
                and config.minimum_complete_periodic_cell_coverage_fraction > 0.0
            ):
                ordered_unique = np.sort(np.unique(indices.astype(int)))
                if len(ordered_unique) < 2:
                    continue
                circular_gaps = np.diff(
                    np.concatenate(
                        (
                            ordered_unique,
                            ordered_unique[:1] + len(cyclic_cells),
                        )
                    )
                )
                cell_coverage = 1.0 - float(np.max(circular_gaps)) / len(cyclic_cells)
                if (
                    cell_coverage
                    < config.minimum_complete_periodic_cell_coverage_fraction
                ):
                    continue
            states = (
                (EvidenceState.UNIQUE, EvidenceState.OVERLAP)
                if config.allow_overlap_state
                else (EvidenceState.UNIQUE,)
            )
            for state in states:
                nodes: list[_LayerNode] = []
                for model_index, observed_index in enumerate(indices):
                    cell = cyclic_cells[int(observed_index)]
                    nodes.append(
                        _geometric_layer_node(
                            model_index,
                            float(model_s[model_index]),
                            predicted[model_index],
                            model_tangent[model_index],
                            cell,
                            direction,
                            state,
                            config,
                        )
                    )
                if periodic:
                    expected = len(cyclic_cells) / max(config.n_model_samples, 1)
                    spacing_cost = config.spacing_penalty * float(
                        np.sum(np.abs(np.diff(ordered_indices) - expected))
                    )
                    output.append(
                        PathCandidate(
                            edge_id=edge_id,
                            view_id=fragment_graph.view_id,
                            path_id=(
                                f"direct-cyclic-{fragment_id}-"
                                f"{alignment_rank}-{state.value}"
                            ),
                            total_cost=float(
                                sum(node.step.node_cost for node in nodes)
                                + spacing_cost
                            ),
                            steps=tuple(node.step for node in nodes),
                        )
                    )
                    continue
                feasible = True
                first = nodes[0]
                partial = _PartialPath(
                    nodes=(first,),
                    total_cost=first.step.node_cost,
                    used_cells=frozenset(((fragment_id, int(first.step.cell_index)),)),
                    visited_fragments=frozenset((fragment_id,)),
                    last_geometry=first,
                    missing_run=0,
                )
                for node in nodes[1:]:
                    extended = _extend_partial(partial, node, fragment_graph, config)
                    if extended is None:
                        feasible = False
                        break
                    partial = extended
                if feasible:
                    output.append(
                        PathCandidate(
                            edge_id=edge_id,
                            view_id=fragment_graph.view_id,
                            path_id=f"direct-{fragment_id}-{state.value}",
                            total_cost=float(partial.total_cost),
                            steps=tuple(node.step for node in partial.nodes),
                        )
                    )
    return output


def _complete_periodic_cell_coverage(
    path: PathCandidate,
    cells_by_fragment: Mapping[FragmentId, Sequence[_Cell]],
) -> float | None:
    sequence = path.fragment_sequence
    if len(sequence) != 1:
        return None
    fragment_id = sequence[0]
    cells = tuple(cells_by_fragment.get(fragment_id, ()))
    if len(cells) < 2:
        return None
    cell_count = len(cells)
    if np.linalg.norm(cells[0].xy - cells[-1].xy) <= 0.75 * max(
        np.linalg.norm(cells[1].xy - cells[0].xy),
        1.0e-12,
    ):
        cell_count -= 1
    indices = sorted(
        {
            int(step.cell_index) % cell_count
            for step in path.evidence_steps
            if step.cell_index is not None
        }
    )
    if len(indices) < 2 or cell_count < 2:
        return 0.0
    values = np.asarray(indices, dtype=int)
    gaps = np.diff(np.concatenate((values, values[:1] + cell_count)))
    return 1.0 - float(np.max(gaps)) / cell_count


def _effective_path_config(
    predicted: np.ndarray,
    config: KBestPathConfig,
) -> KBestPathConfig:
    if not config.adaptive_short_edge_cells:
        return config
    predicted_length = float(np.linalg.norm(np.diff(predicted, axis=0), axis=1).sum())
    density_spacing = predicted_length / max(config.n_model_samples + 2, 1)
    effective_spacing = max(
        config.minimum_cell_spacing_px,
        min(config.cell_spacing_px, density_spacing),
    )
    return (
        replace(config, cell_spacing_px=effective_spacing)
        if effective_spacing < config.cell_spacing_px
        else config
    )


def generate_k_best_monotone_paths(
    edge_id: EdgeId,
    predicted_xy: np.ndarray,
    fragment_graph: FragmentGraph,
    *,
    config: KBestPathConfig = KBestPathConfig(),
    periodic: bool = False,
) -> PathFamily:
    """Generate diverse K-best monotone fragment paths for one edge-view.

    The dynamic program is exact on the retained layer states.  A deterministic
    global cap protects interactive runs; ``PathFamily.truncated`` records when
    that cap made the returned list a bounded approximation.
    """

    predicted = np.asarray(predicted_xy, dtype=np.float64)
    if predicted.shape != (config.n_model_samples, 2):
        raise ValueError(f"predicted_xy must have shape ({config.n_model_samples}, 2)")
    if not np.all(np.isfinite(predicted)):
        raise ValueError("predicted_xy must be finite")
    config = _effective_path_config(predicted, config)
    model_s = np.linspace(0.0, 1.0, config.n_model_samples, endpoint=not periodic)
    model_tangent = _unit_tangents(predicted, periodic=periodic)
    cells_by_fragment = {
        fragment_id: _fragment_cells(fragment, config.cell_spacing_px)
        for fragment_id, fragment in fragment_graph.fragments.items()
    }
    cells = tuple(
        cell
        for fragment_id in sorted(cells_by_fragment, key=repr)
        for cell in cells_by_fragment[fragment_id]
    )
    layers = tuple(
        _layer_nodes(
            index,
            float(model_s[index]),
            predicted[index],
            model_tangent[index],
            fragment_graph,
            cells,
            config,
        )
        for index in range(config.n_model_samples)
    )
    direct_paths = _direct_fragment_path_candidates(
        edge_id,
        predicted,
        model_s,
        model_tangent,
        fragment_graph,
        cells_by_fragment,
        config,
        periodic=periodic,
    )

    periodic_canonical = bool(
        config.canonicalize_complete_periodic_fragment
        and periodic
        and len(cells_by_fragment) == 1
        and direct_paths
    )
    if periodic_canonical:
        # Seam and traversal direction are parameterization symmetries of one
        # complete anonymous closed fragment. The direct solver evaluates every
        # seam in both directions and retains the best canonical alignment;
        # U and O remain distinct physical evidence states.
        partials = []
        truncated = False
    elif config.exact_layered_k_shortest_dp and not periodic:
        partials = _exact_layered_k_shortest_partials(layers, fragment_graph, config)
        truncated = False
    else:
        partials: list[_PartialPath] = []
        for node in layers[0]:
            geometric = node.step.is_geometric
            cell_key = (
                frozenset(((node.step.fragment_id, int(node.step.cell_index)),))
                if geometric
                else frozenset()
            )
            fragments = (
                frozenset((node.step.fragment_id,)) if geometric else frozenset()
            )
            partials.append(
                _PartialPath(
                    nodes=(node,),
                    total_cost=node.step.node_cost,
                    used_cells=cell_key,
                    visited_fragments=fragments,
                    last_geometry=node if geometric else None,
                    missing_run=(1 if node.step.state is EvidenceState.MISSING else 0),
                )
            )

        truncated = False
        for layer in layers[1:]:
            buckets: dict[tuple[Any, ...], list[_PartialPath]] = {}
            for partial in partials:
                for node in layer:
                    extended = _extend_partial(partial, node, fragment_graph, config)
                    if extended is None:
                        continue
                    bucket = buckets.setdefault(_partial_bucket_key(extended), [])
                    bucket.append(extended)
            partials = []
            for bucket in buckets.values():
                bucket.sort(key=lambda item: item.total_cost)
                partials.extend(bucket[: config.k_best])
            if config.deduplicate_partial_paths:
                partials = _canonicalize_partial_paths(
                    partials,
                    cell_tolerance=config.partial_equivalent_cell_tolerance,
                    distance_tolerance_px=config.partial_equivalent_distance_px,
                )
            if len(partials) > config.max_partial_paths:
                partials.sort(key=lambda item: item.total_cost)
                partials = partials[: config.max_partial_paths]
                truncated = True
            if not partials:
                break

    in_fov_count = sum(fragment_graph.contains(point) for point in predicted)
    minimum_evidence = min(
        in_fov_count,
        max(
            config.minimum_evidence_samples,
            int(math.ceil(config.minimum_evidence_fraction * in_fov_count)),
        ),
    )
    paths: list[PathCandidate] = []
    for index, partial in enumerate(sorted(partials, key=lambda item: item.total_cost)):
        steps = tuple(node.step for node in partial.nodes)
        evidence_count = sum(step.is_geometric for step in steps)
        if evidence_count == 0 or evidence_count < minimum_evidence:
            continue
        paths.append(
            PathCandidate(
                edge_id=edge_id,
                view_id=fragment_graph.view_id,
                path_id=f"candidate-{index}",
                total_cost=float(partial.total_cost),
                steps=steps,
            )
        )

    null_steps = tuple(
        PathStep(
            model_index=index,
            model_s=float(model_s[index]),
            state=(
                EvidenceState.MISSING
                if fragment_graph.contains(predicted[index])
                else EvidenceState.OUTSIDE_FOV
            ),
            node_cost=(
                config.missing_penalty
                if fragment_graph.contains(predicted[index])
                else config.outside_fov_penalty
            ),
        )
        for index in range(config.n_model_samples)
    )
    null_cost = config.null_path_penalty + sum(step.node_cost for step in null_steps)
    null_path = PathCandidate(
        edge_id=edge_id,
        view_id=fragment_graph.view_id,
        path_id="null",
        total_cost=float(null_cost),
        steps=null_steps,
        is_null=True,
    )
    candidate_paths = [*direct_paths, *paths]
    if periodic and config.minimum_complete_periodic_cell_coverage_fraction > 0.0:
        candidate_paths = [
            path
            for path in candidate_paths
            if (
                (_complete_periodic_cell_coverage(path, cells_by_fragment) or 0.0)
                >= config.minimum_complete_periodic_cell_coverage_fraction
            )
        ]
    selected = _select_diverse_paths(candidate_paths, config.k_best - 1)
    selected.append(null_path)
    selected.sort(key=lambda item: (item.total_cost, item.is_null, item.path_id))
    selected = [
        replace(candidate, path_id=f"p{index}")
        for index, candidate in enumerate(selected)
    ]
    return PathFamily(
        edge_id=edge_id,
        view_id=fragment_graph.view_id,
        candidates=tuple(selected),
        truncated=truncated,
    )


def rescore_path_candidate(
    candidate: PathCandidate,
    predicted_xy: np.ndarray,
    fragment_graph: FragmentGraph,
    *,
    config: KBestPathConfig = KBestPathConfig(),
    periodic: bool = False,
) -> PathCandidate | None:
    """Re-score one previous path under a new projected geometry.

    Fragment identity and U/O state are retained. Cells are re-mapped to the
    current deterministic fragment discretization, and every ordinary
    coverage, missing-run, transition and distance gate is re-applied.
    """

    predicted = np.asarray(predicted_xy, dtype=np.float64)
    if predicted.shape != (config.n_model_samples, 2):
        raise ValueError("predicted_xy must match the path model sample count")
    if candidate.view_id != fragment_graph.view_id:
        raise ValueError("candidate and fragment graph view IDs differ")
    config = _effective_path_config(predicted, config)
    model_s = np.linspace(0.0, 1.0, config.n_model_samples, endpoint=not periodic)
    model_tangent = _unit_tangents(predicted, periodic=periodic)
    cells_by_fragment = {
        fragment_id: _fragment_cells(fragment, config.cell_spacing_px)
        for fragment_id, fragment in fragment_graph.fragments.items()
    }
    if candidate.is_null:
        steps = tuple(
            PathStep(
                model_index=index,
                model_s=float(model_s[index]),
                state=(
                    EvidenceState.MISSING
                    if fragment_graph.contains(predicted[index])
                    else EvidenceState.OUTSIDE_FOV
                ),
                node_cost=(
                    config.missing_penalty
                    if fragment_graph.contains(predicted[index])
                    else config.outside_fov_penalty
                ),
            )
            for index in range(config.n_model_samples)
        )
        return PathCandidate(
            candidate.edge_id,
            candidate.view_id,
            f"continued-{candidate.path_id}",
            float(config.null_path_penalty + sum(step.node_cost for step in steps)),
            steps,
            is_null=True,
        )

    previous_by_model = {int(step.model_index): step for step in candidate.steps}
    nodes = []
    for model_index in range(config.n_model_samples):
        previous = previous_by_model.get(model_index)
        if previous is None:
            return None
        if previous.is_geometric:
            fragment_cells = cells_by_fragment.get(previous.fragment_id)
            if not fragment_cells or previous.xy is None:
                return None
            old_xy = np.asarray(previous.xy, dtype=np.float64)
            distances = np.asarray(
                [np.linalg.norm(cell.xy - old_xy) for cell in fragment_cells]
            )
            cell = fragment_cells[int(np.argmin(distances))]
            if float(np.linalg.norm(predicted[model_index] - cell.xy)) > (
                config.direct_path_distance_factor * config.max_match_distance_px
            ):
                return None
            nodes.append(
                _geometric_layer_node(
                    model_index,
                    float(model_s[model_index]),
                    predicted[model_index],
                    model_tangent[model_index],
                    cell,
                    int(previous.direction),
                    previous.state,
                    config,
                )
            )
        else:
            outside = not fragment_graph.contains(predicted[model_index])
            state = EvidenceState.OUTSIDE_FOV if outside else EvidenceState.MISSING
            nodes.append(
                _LayerNode(
                    PathStep(
                        model_index=model_index,
                        model_s=float(model_s[model_index]),
                        state=state,
                        node_cost=(
                            config.outside_fov_penalty
                            if outside
                            else config.missing_penalty
                        ),
                    )
                )
            )

    in_fov_count = sum(fragment_graph.contains(point) for point in predicted)
    minimum_evidence = min(
        in_fov_count,
        max(
            config.minimum_evidence_samples,
            int(math.ceil(config.minimum_evidence_fraction * in_fov_count)),
        ),
    )
    evidence_count = sum(node.step.is_geometric for node in nodes)
    if evidence_count < minimum_evidence:
        return None

    if periodic:
        if evidence_count != config.n_model_samples:
            return None
        fragments = {node.step.fragment_id for node in nodes}
        directions = {int(node.step.direction) for node in nodes}
        states = {node.step.state for node in nodes}
        if len(fragments) != 1 or len(directions) != 1 or len(states) != 1:
            return None
        fragment_id = next(iter(fragments))
        cell_count = len(cells_by_fragment[fragment_id])
        if cell_count < 2:
            return None
        direction = next(iter(directions))
        raw_indices = [int(node.step.cell_index) for node in nodes]
        if len(set(raw_indices)) != len(raw_indices):
            return None
        unwrapped = [raw_indices[0]]
        for raw_index in raw_indices[1:]:
            value = raw_index
            if direction > 0:
                while value <= unwrapped[-1]:
                    value += cell_count
            else:
                while value >= unwrapped[-1]:
                    value -= cell_count
            unwrapped.append(value)
        expected = cell_count / max(config.n_model_samples, 1)
        spacing_cost = config.spacing_penalty * float(
            np.sum(np.abs(np.diff(unwrapped) - direction * expected))
        )
        path = PathCandidate(
            candidate.edge_id,
            candidate.view_id,
            f"continued-{candidate.path_id}",
            float(sum(node.step.node_cost for node in nodes) + spacing_cost),
            tuple(node.step for node in nodes),
        )
        if config.minimum_complete_periodic_cell_coverage_fraction > 0.0:
            coverage = _complete_periodic_cell_coverage(path, cells_by_fragment) or 0.0
            if coverage < config.minimum_complete_periodic_cell_coverage_fraction:
                return None
        return path

    first = nodes[0]
    partial = _PartialPath(
        nodes=(first,),
        total_cost=first.step.node_cost,
        used_cells=(
            frozenset(((first.step.fragment_id, int(first.step.cell_index)),))
            if first.step.is_geometric
            else frozenset()
        ),
        visited_fragments=(
            frozenset((first.step.fragment_id,))
            if first.step.is_geometric
            else frozenset()
        ),
        last_geometry=first if first.step.is_geometric else None,
        missing_run=(1 if first.step.state is EvidenceState.MISSING else 0),
    )
    for node in nodes[1:]:
        extended = _extend_partial(partial, node, fragment_graph, config)
        if extended is None:
            return None
        partial = extended
    return PathCandidate(
        candidate.edge_id,
        candidate.view_id,
        f"continued-{candidate.path_id}",
        float(partial.total_cost),
        tuple(node.step for node in partial.nodes),
    )


def inject_continued_path_candidate(
    family: PathFamily,
    candidate: PathCandidate,
    *,
    k_best: int,
) -> tuple[PathFamily, bool]:
    """Retain one feasible continuation within a fixed K-sized family."""

    if (candidate.edge_id, candidate.view_id) != (family.edge_id, family.view_id):
        raise ValueError("continued candidate belongs to another family")
    if k_best < 2:
        raise ValueError("continued family K must be at least two")
    for current in family.candidates:
        if _paths_are_discretization_equivalent(
            current,
            candidate,
            cell_tolerance=0,
            distance_tolerance_px=1.0e-10,
        ):
            return family, False
    nulls = [item for item in family.candidates if item.is_null]
    nonnull = [item for item in family.candidates if not item.is_null]
    if candidate.is_null:
        nulls = [candidate]
    else:
        nonnull.append(candidate)
    nonnull = sorted(
        nonnull,
        key=lambda item: (
            item is not candidate,
            item.total_cost,
            item.path_id,
        ),
    )[: max(k_best - 1, 1)]
    retained = sorted(
        [*nonnull, *(nulls[:1])],
        key=lambda item: (item.total_cost, item.is_null, item.path_id),
    )
    retained = [
        replace(item, path_id=f"p{index}") for index, item in enumerate(retained)
    ]
    return PathFamily(
        family.edge_id,
        family.view_id,
        tuple(retained),
        truncated=family.truncated,
    ), True


def generate_path_families(
    graph: GraphSpec,
    geometry: GraphResult,
    fragment_graphs: Mapping[ViewId, FragmentGraph],
    *,
    config: KBestPathConfig = KBestPathConfig(),
) -> tuple[PathFamily, ...]:
    """Project every fitted edge and generate its per-view path family."""

    if geometry.status not in _SUCCESS_GEOMETRY:
        raise ValueError("K-best path generation requires a successful geometry fit")
    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    families: list[PathFamily] = []
    for edge in sorted(graph.edges, key=lambda item: repr(item.edge_id)):
        controls = geometry.edge_control_points.get(edge.edge_id)
        if controls is None:
            raise ValueError(f"geometry has no controls for edge {edge.edge_id!r}")
        model_s = np.linspace(
            0.0,
            1.0,
            config.n_model_samples,
            endpoint=not edge.periodic,
        )
        curve = evaluate_edge(controls, model_s, periodic=edge.periodic)
        for view_id in sorted(fragment_graphs, key=repr):
            if view_id not in graph.views:
                raise ValueError(f"fragment graph uses unknown view {view_id!r}")
            calibration = geometry.calibration.get(view_id)
            predicted = project_points(
                curve,
                graph.views[view_id],
                reference_tilt,
                calibration,
            )
            families.append(
                generate_k_best_monotone_paths(
                    edge.edge_id,
                    predicted,
                    fragment_graphs[view_id],
                    config=config,
                    periodic=edge.periodic,
                )
            )
    return tuple(families)


@dataclass(frozen=True)
class GlobalAssignmentConfig:
    """MILP capacity, overlap-prior and ambiguity settings."""

    overlap_capacity: int = 2
    overlap_base_penalty: float = 1.0
    overlap_prior_weight: float = 1.0
    overlap_tv_penalty: float = 0.25
    minimum_margin_per_group: float = 0.25
    time_limit_seconds: float = 30.0
    mip_relative_gap: float = 0.0
    deduplicate_equivalent_paths: bool = False
    equivalent_path_cell_tolerance: int = 1
    equivalent_path_distance_px: float = 0.25

    def __post_init__(self) -> None:
        if self.overlap_capacity < 2:
            raise ValueError("overlap_capacity must be at least two")
        if self.overlap_base_penalty < 0.0:
            raise ValueError("overlap_base_penalty must be nonnegative")
        if self.overlap_prior_weight < 0.0 or self.overlap_tv_penalty < 0.0:
            raise ValueError("overlap prior and TV weights must be nonnegative")
        if self.minimum_margin_per_group < 0.0:
            raise ValueError("minimum_margin_per_group must be nonnegative")
        if self.time_limit_seconds <= 0.0:
            raise ValueError("time_limit_seconds must be positive")
        if self.mip_relative_gap < 0.0:
            raise ValueError("mip_relative_gap must be nonnegative")
        if self.equivalent_path_cell_tolerance < 0:
            raise ValueError("equivalent path cell tolerance must be nonnegative")
        if self.equivalent_path_distance_px < 0.0:
            raise ValueError("equivalent path distance must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(self.__dict__)


@dataclass(frozen=True)
class GlobalAssignmentResult:
    status: str
    objective: float
    selected_paths: Mapping[tuple[EdgeId, ViewId], PathCandidate]
    overlap_cells: frozenset[CellKey]
    occupancy: Mapping[CellKey, tuple[Mapping[str, Any], ...]]
    overlap_capacity_families: frozenset[CapacityFamilyKey] = frozenset()
    capacity_family_occupancy: Mapping[
        CapacityFamilyKey, tuple[Mapping[str, Any], ...]
    ] = field(default_factory=dict)
    second_best_selected_paths: Mapping[tuple[EdgeId, ViewId], PathCandidate] = field(
        default_factory=dict
    )
    second_best_objective: float = math.inf
    global_margin: float = math.inf
    normalized_margin: float = math.inf
    solver_message: str = ""
    mip_gap: float = math.nan
    second_best_solver_message: str = ""
    second_best_mip_gap: float = math.nan
    second_best_solved: bool = False
    n_input_candidates: int = 0
    n_canonical_candidates: int = 0
    equivalent_path_groups: tuple[Mapping[str, Any], ...] = ()
    overlap_domain_size: int = 0
    overlap_domain_sha256: str = ""
    fixed_overlap_domain: bool = False
    n_binary_variables: int = 0
    n_constraints: int = 0

    def to_dict(self, *, include_steps: bool = True) -> dict[str, Any]:
        return {
            "status": self.status,
            "objective": _finite_or_none(self.objective),
            "second_best_objective": _finite_or_none(self.second_best_objective),
            "global_margin": _finite_or_none(self.global_margin),
            "normalized_margin": _finite_or_none(self.normalized_margin),
            "solver_message": self.solver_message,
            "mip_gap": _finite_or_none(self.mip_gap),
            "second_best_solver_message": self.second_best_solver_message,
            "second_best_mip_gap": _finite_or_none(self.second_best_mip_gap),
            "second_best_solved": bool(self.second_best_solved),
            "n_input_candidates": int(self.n_input_candidates),
            "n_canonical_candidates": int(self.n_canonical_candidates),
            "n_deduplicated_candidates": int(
                self.n_input_candidates - self.n_canonical_candidates
            ),
            "equivalent_path_groups": [
                _json_safe(item) for item in self.equivalent_path_groups
            ],
            "overlap_domain_size": int(self.overlap_domain_size),
            "overlap_domain_sha256": self.overlap_domain_sha256,
            "fixed_overlap_domain": bool(self.fixed_overlap_domain),
            "n_binary_variables": int(self.n_binary_variables),
            "n_constraints": int(self.n_constraints),
            "overlap_cells": [
                list(item) for item in sorted(self.overlap_cells, key=repr)
            ],
            "overlap_capacity_families": [
                list(item) for item in sorted(self.overlap_capacity_families, key=repr)
            ],
            "selected_paths": [
                path.to_dict(include_steps=include_steps)
                for _, path in sorted(
                    self.selected_paths.items(), key=lambda item: repr(item[0])
                )
            ],
            "second_best_selected_paths": [
                path.to_dict(include_steps=include_steps)
                for _, path in sorted(
                    self.second_best_selected_paths.items(),
                    key=lambda item: repr(item[0]),
                )
            ],
            "occupancy": [
                {
                    "cell": list(cell),
                    "uses": [_json_safe(use) for use in uses],
                }
                for cell, uses in sorted(
                    self.occupancy.items(), key=lambda item: repr(item[0])
                )
            ],
            "capacity_family_occupancy": [
                {
                    "capacity_family": list(family),
                    "uses": [_json_safe(use) for use in uses],
                }
                for family, uses in sorted(
                    self.capacity_family_occupancy.items(),
                    key=lambda item: repr(item[0]),
                )
            ],
        }


@dataclass(frozen=True)
class _MilpModel:
    objective: np.ndarray
    integrality: np.ndarray
    bounds: Bounds
    constraints: LinearConstraint
    path_variables: tuple[tuple[int, PathCandidate], ...]
    overlap_variables: Mapping[CellKey, int]
    group_indices: Mapping[tuple[EdgeId, ViewId], tuple[int, ...]]
    n_constraints: int


def _build_assignment_milp(
    families: Sequence[PathFamily],
    config: GlobalAssignmentConfig,
    *,
    fixed_overlap_cell_probabilities: Mapping[CellKey, float] | None = None,
) -> _MilpModel:
    if not families:
        raise ValueError("global assignment needs at least one path family")
    group_keys = [(family.edge_id, family.view_id) for family in families]
    if len(set(group_keys)) != len(group_keys):
        raise ValueError("path families must be unique per edge-view")

    path_variables: list[tuple[int, PathCandidate]] = []
    group_indices: dict[tuple[EdgeId, ViewId], tuple[int, ...]] = {}
    cell_probability: dict[CellKey, list[float]] = {}
    capacity_families: set[CapacityFamilyKey] = set()
    for family in families:
        indices: list[int] = []
        for candidate in family.candidates:
            variable = len(path_variables)
            path_variables.append((variable, candidate))
            indices.append(variable)
            for step in candidate.evidence_steps:
                key = (candidate.view_id, step.fragment_id, int(step.cell_index))
                cell_probability.setdefault(key, []).append(
                    float(step.overlap_probability)
                )
            capacity_families.update(candidate.capacity_families)
        group_indices[(family.edge_id, family.view_id)] = tuple(indices)

    if fixed_overlap_cell_probabilities is not None:
        fixed = {
            cell: float(probability)
            for cell, probability in fixed_overlap_cell_probabilities.items()
        }
        unknown = set(cell_probability) - set(fixed)
        if unknown:
            raise ValueError(
                "fixed overlap domain omits candidate cells: "
                f"{sorted(unknown, key=repr)[:5]}"
            )
        cell_probability = {cell: [probability] for cell, probability in fixed.items()}
    cells = sorted(cell_probability, key=repr)
    overlap_variables = {
        cell: len(path_variables) + index for index, cell in enumerate(cells)
    }
    adjacency: list[tuple[CellKey, CellKey]] = []
    by_fragment: dict[tuple[ViewId, FragmentId], list[CellKey]] = {}
    for cell in cells:
        by_fragment.setdefault((cell[0], cell[1]), []).append(cell)
    for fragment_cells in by_fragment.values():
        fragment_cells.sort(key=lambda item: item[2])
        for left, right in zip(fragment_cells[:-1], fragment_cells[1:]):
            if right[2] == left[2] + 1:
                adjacency.append((left, right))
    tv_offset = len(path_variables) + len(cells)
    tv_variables = {pair: tv_offset + index for index, pair in enumerate(adjacency)}
    n_variables = tv_offset + len(adjacency)
    objective = np.zeros(n_variables, dtype=np.float64)
    integrality = np.zeros(n_variables, dtype=int)
    lower_bounds = np.zeros(n_variables, dtype=np.float64)
    upper_bounds = np.ones(n_variables, dtype=np.float64)
    for index, candidate in path_variables:
        objective[index] = candidate.total_cost
        integrality[index] = 1
    eps = 1.0e-8
    for cell, index in overlap_variables.items():
        probability = float(np.mean(cell_probability[cell]))
        probability = float(np.clip(probability, eps, 1.0 - eps))
        objective[index] = config.overlap_base_penalty - config.overlap_prior_weight * (
            math.log(probability) - math.log(1.0 - probability)
        )
        integrality[index] = 1
    for index in tv_variables.values():
        objective[index] = config.overlap_tv_penalty

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    lower: list[float] = []
    upper: list[float] = []

    def add_constraint(coefficients: Mapping[int, float], lo: float, hi: float) -> None:
        row = len(lower)
        for column, value in coefficients.items():
            if value != 0.0:
                rows.append(row)
                columns.append(column)
                values.append(float(value))
        lower.append(float(lo))
        upper.append(float(hi))

    for indices in group_indices.values():
        add_constraint({index: 1.0 for index in indices}, 1.0, 1.0)

    for cell in cells:
        unique: dict[int, float] = {}
        overlap: dict[int, float] = {}
        total: dict[int, float] = {}
        for index, candidate in path_variables:
            if cell in candidate.unique_cells:
                unique[index] = 1.0
                total[index] = 1.0
            if cell in candidate.overlap_cells:
                overlap[index] = 1.0
                total[index] = 1.0
        overlap_index = overlap_variables[cell]
        # nu_U <= 1 - o
        add_constraint({**unique, overlap_index: 1.0}, -math.inf, 1.0)
        # nu_U + nu_O <= 1 + (Cmax - 1) o
        capacity_coefficients = dict(total)
        capacity_coefficients[overlap_index] = -(config.overlap_capacity - 1.0)
        add_constraint(capacity_coefficients, -math.inf, 1.0)
        # Any O use must activate o; an unused cell cannot activate o.
        overlap_activation = dict(overlap)
        overlap_activation[overlap_index] = -float(config.overlap_capacity)
        add_constraint(overlap_activation, -math.inf, 0.0)
        used_activation = {index: -value for index, value in total.items()}
        used_activation[overlap_index] = 1.0
        add_constraint(used_activation, -math.inf, 0.0)

    # Alternative centre-lines generated from the same anonymous image ridge
    # share one evidence family.  Counting each path once (rather than once
    # per sample) prevents two physical edges from evading capacity by choosing
    # different lateral hypotheses of the same ridge.  A family may be shared
    # only when every selected user marks it as overlap evidence.
    for family in sorted(capacity_families, key=repr):
        unique: dict[int, float] = {}
        total: dict[int, float] = {}
        for index, candidate in path_variables:
            if family in candidate.capacity_families:
                total[index] = 1.0
            if family in candidate.unique_capacity_families:
                unique[index] = 1.0
        add_constraint(total, -math.inf, float(config.overlap_capacity))
        family_capacity = dict(total)
        for index, value in unique.items():
            family_capacity[index] = (
                family_capacity.get(index, 0.0)
                + (config.overlap_capacity - 1.0) * value
            )
        add_constraint(
            family_capacity,
            -math.inf,
            float(config.overlap_capacity),
        )

    for pair, tv_index in tv_variables.items():
        left_index = overlap_variables[pair[0]]
        right_index = overlap_variables[pair[1]]
        add_constraint(
            {left_index: 1.0, right_index: -1.0, tv_index: -1.0},
            -math.inf,
            0.0,
        )
        add_constraint(
            {left_index: -1.0, right_index: 1.0, tv_index: -1.0},
            -math.inf,
            0.0,
        )

    matrix = coo_matrix(
        (values, (rows, columns)),
        shape=(len(lower), n_variables),
        dtype=np.float64,
    ).tocsr()
    return _MilpModel(
        objective=objective,
        integrality=integrality,
        bounds=Bounds(lower_bounds, upper_bounds),
        constraints=LinearConstraint(matrix, np.asarray(lower), np.asarray(upper)),
        path_variables=tuple(path_variables),
        overlap_variables=overlap_variables,
        group_indices=group_indices,
        n_constraints=len(lower),
    )


def _solve_milp(
    model: _MilpModel,
    config: GlobalAssignmentConfig,
    *,
    exclude_path_indices: Sequence[int] | None = None,
):
    constraints = model.constraints
    if exclude_path_indices:
        row = coo_matrix(
            (
                np.ones(len(exclude_path_indices), dtype=np.float64),
                (
                    np.zeros(len(exclude_path_indices), dtype=int),
                    np.asarray(exclude_path_indices, dtype=int),
                ),
            ),
            shape=(1, len(model.objective)),
        ).tocsr()
        matrix = vstack((constraints.A, row), format="csr")
        constraints = LinearConstraint(
            matrix,
            np.concatenate((np.asarray(constraints.lb), [-math.inf])),
            np.concatenate(
                (
                    np.asarray(constraints.ub),
                    [float(len(exclude_path_indices) - 1)],
                )
            ),
        )
    return milp(
        model.objective,
        integrality=model.integrality,
        bounds=model.bounds,
        constraints=constraints,
        options={
            "time_limit": float(config.time_limit_seconds),
            "mip_rel_gap": float(config.mip_relative_gap),
            "presolve": True,
        },
    )


def _equivalent_path_structure(path: PathCandidate) -> tuple[Any, ...]:
    return (
        bool(path.is_null),
        tuple(
            (
                int(step.model_index),
                step.state.value,
                repr(step.fragment_id),
                int(step.direction),
                repr(step.capacity_family_id),
            )
            for step in path.steps
        ),
    )


def _paths_are_discretization_equivalent(
    left: PathCandidate,
    right: PathCandidate,
    *,
    cell_tolerance: int,
    distance_tolerance_px: float,
) -> bool:
    if _equivalent_path_structure(left) != _equivalent_path_structure(right):
        return False
    distances = []
    for left_step, right_step in zip(left.steps, right.steps):
        if left_step.cell_index is None or right_step.cell_index is None:
            if left_step.cell_index != right_step.cell_index:
                return False
        elif (
            abs(int(left_step.cell_index) - int(right_step.cell_index)) > cell_tolerance
        ):
            return False
        if left_step.xy is None or right_step.xy is None:
            if (left_step.xy is None) != (right_step.xy is None):
                return False
        else:
            distances.append(
                float(
                    np.linalg.norm(np.asarray(left_step.xy) - np.asarray(right_step.xy))
                )
            )
    return not distances or float(np.mean(distances)) <= distance_tolerance_px


def canonicalize_equivalent_path_families(
    families: Sequence[PathFamily],
    *,
    cell_tolerance: int = 1,
    distance_tolerance_px: float = 0.25,
) -> tuple[tuple[PathFamily, ...], tuple[Mapping[str, Any], ...]]:
    """Drop only same-structure candidates differing by sub-cell sampling.

    U/O/M/F state, fragment identity, direction, capacity family and model
    index must be identical, so this cannot merge physical route,
    identity or state alternatives.
    """

    output = []
    groups: list[Mapping[str, Any]] = []
    for family in families:
        retained: list[PathCandidate] = []
        for candidate in sorted(
            family.candidates, key=lambda item: (item.total_cost, item.path_id)
        ):
            canonical = next(
                (
                    item
                    for item in retained
                    if _paths_are_discretization_equivalent(
                        item,
                        candidate,
                        cell_tolerance=cell_tolerance,
                        distance_tolerance_px=distance_tolerance_px,
                    )
                ),
                None,
            )
            if canonical is None:
                retained.append(candidate)
                continue
            groups.append(
                {
                    "edge_id": family.edge_id,
                    "view_id": family.view_id,
                    "kept_path_id": canonical.path_id,
                    "removed_path_id": candidate.path_id,
                    "kept_cost": float(canonical.total_cost),
                    "removed_cost": float(candidate.total_cost),
                }
            )
        output.append(
            PathFamily(
                edge_id=family.edge_id,
                view_id=family.view_id,
                candidates=tuple(retained),
                truncated=family.truncated,
            )
        )
    return tuple(output), tuple(groups)


def collect_overlap_cell_probabilities(
    families: Sequence[PathFamily],
) -> dict[CellKey, float]:
    """Return a deterministic cell prior domain for cross-K objectives."""

    values: dict[CellKey, list[float]] = {}
    for family in families:
        for candidate in family.candidates:
            for step in candidate.evidence_steps:
                key = (
                    candidate.view_id,
                    step.fragment_id,
                    int(step.cell_index),
                )
                values.setdefault(key, []).append(float(step.overlap_probability))
    return {key: float(np.mean(probabilities)) for key, probabilities in values.items()}


def _overlap_domain_sha256(probabilities: Mapping[CellKey, float]) -> str:
    payload = tuple(
        (repr(cell), float(probability))
        for cell, probability in sorted(
            probabilities.items(), key=lambda item: repr(item[0])
        )
    )
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def solve_global_capacity_assignment(
    families: Sequence[PathFamily],
    *,
    config: GlobalAssignmentConfig = GlobalAssignmentConfig(),
    fixed_overlap_cell_probabilities: Mapping[CellKey, float] | None = None,
) -> GlobalAssignmentResult:
    """Select one path per edge-view under exact U/O cell-capacity rules."""

    input_candidate_count = sum(len(item.candidates) for item in families)
    equivalent_groups: tuple[Mapping[str, Any], ...] = ()
    if config.deduplicate_equivalent_paths:
        families, equivalent_groups = canonicalize_equivalent_path_families(
            families,
            cell_tolerance=config.equivalent_path_cell_tolerance,
            distance_tolerance_px=config.equivalent_path_distance_px,
        )
    canonical_candidate_count = sum(len(item.candidates) for item in families)
    overlap_domain = (
        collect_overlap_cell_probabilities(families)
        if fixed_overlap_cell_probabilities is None
        else {
            key: float(value) for key, value in fixed_overlap_cell_probabilities.items()
        }
    )
    domain_sha256 = _overlap_domain_sha256(overlap_domain)
    model = _build_assignment_milp(
        families,
        config,
        fixed_overlap_cell_probabilities=overlap_domain,
    )
    solution = _solve_milp(model, config)
    if not solution.success or solution.x is None:
        return GlobalAssignmentResult(
            status="OVERLAP_CAPACITY_INFEASIBLE",
            objective=math.inf,
            selected_paths={},
            overlap_cells=frozenset(),
            occupancy={},
            overlap_capacity_families=frozenset(),
            capacity_family_occupancy={},
            solver_message=str(solution.message),
            mip_gap=float(getattr(solution, "mip_gap", math.nan)),
            n_binary_variables=int(np.sum(model.integrality > 0)),
            n_constraints=model.n_constraints,
            n_input_candidates=input_candidate_count,
            n_canonical_candidates=canonical_candidate_count,
            equivalent_path_groups=equivalent_groups,
            overlap_domain_size=len(overlap_domain),
            overlap_domain_sha256=domain_sha256,
            fixed_overlap_domain=(fixed_overlap_cell_probabilities is not None),
        )

    selected_paths: dict[tuple[EdgeId, ViewId], PathCandidate] = {}
    selected_indices: list[int] = []
    for group, indices in model.group_indices.items():
        selected_index = max(indices, key=lambda index: solution.x[index])
        if solution.x[selected_index] < 0.5:
            raise RuntimeError("MILP returned a group without a selected path")
        selected_indices.append(selected_index)
        selected_paths[group] = next(
            candidate
            for index, candidate in model.path_variables
            if index == selected_index
        )
    overlap_cells = frozenset(
        cell
        for cell, index in model.overlap_variables.items()
        if solution.x[index] >= 0.5
    )
    occupancy_lists: dict[CellKey, list[Mapping[str, Any]]] = {}
    for group, candidate in selected_paths.items():
        for state, cells in (
            (EvidenceState.UNIQUE.value, candidate.unique_cells),
            (EvidenceState.OVERLAP.value, candidate.overlap_cells),
        ):
            for cell in cells:
                occupancy_lists.setdefault(cell, []).append(
                    {
                        "edge_id": group[0],
                        "view_id": group[1],
                        "path_id": candidate.path_id,
                        "state": state,
                    }
                )
    occupancy = {key: tuple(value) for key, value in occupancy_lists.items()}
    capacity_family_occupancy_lists: dict[
        CapacityFamilyKey, list[Mapping[str, Any]]
    ] = {}
    for group, candidate in selected_paths.items():
        for state, capacity_families_for_state in (
            (EvidenceState.UNIQUE.value, candidate.unique_capacity_families),
            (EvidenceState.OVERLAP.value, candidate.overlap_capacity_families),
        ):
            for family in capacity_families_for_state:
                capacity_family_occupancy_lists.setdefault(family, []).append(
                    {
                        "edge_id": group[0],
                        "view_id": group[1],
                        "path_id": candidate.path_id,
                        "state": state,
                    }
                )
    capacity_family_occupancy = {
        key: tuple(value) for key, value in capacity_family_occupancy_lists.items()
    }
    overlap_capacity_families = frozenset(
        key
        for key, uses in capacity_family_occupancy.items()
        if len({use["edge_id"] for use in uses}) > 1
    )

    second = _solve_milp(
        model,
        config,
        exclude_path_indices=selected_indices,
    )
    second_objective = (
        float(second.fun) if second.success and second.fun is not None else math.inf
    )
    second_best_selected_paths: dict[tuple[EdgeId, ViewId], PathCandidate] = {}
    if second.success and second.x is not None:
        for group, indices in model.group_indices.items():
            selected_index = max(indices, key=lambda index: second.x[index])
            if second.x[selected_index] < 0.5:
                continue
            second_best_selected_paths[group] = next(
                candidate
                for index, candidate in model.path_variables
                if index == selected_index
            )
    objective = float(solution.fun)
    margin = second_objective - objective
    normalized = margin / max(len(model.group_indices), 1)
    status = (
        "AMBIGUOUS_ASSOCIATION"
        if math.isfinite(normalized) and normalized < config.minimum_margin_per_group
        else "SUCCESS"
    )
    return GlobalAssignmentResult(
        status=status,
        objective=objective,
        selected_paths=selected_paths,
        overlap_cells=overlap_cells,
        occupancy=occupancy,
        overlap_capacity_families=overlap_capacity_families,
        capacity_family_occupancy=capacity_family_occupancy,
        second_best_selected_paths=second_best_selected_paths,
        second_best_objective=second_objective,
        global_margin=margin,
        normalized_margin=normalized,
        solver_message=str(solution.message),
        mip_gap=(
            math.nan
            if getattr(solution, "mip_gap", None) is None
            else float(solution.mip_gap)
        ),
        second_best_solver_message=str(second.message),
        second_best_mip_gap=(
            math.nan
            if getattr(second, "mip_gap", None) is None
            else float(second.mip_gap)
        ),
        second_best_solved=bool(second.success and second.x is not None),
        n_input_candidates=input_candidate_count,
        n_canonical_candidates=canonical_candidate_count,
        equivalent_path_groups=equivalent_groups,
        overlap_domain_size=len(overlap_domain),
        overlap_domain_sha256=domain_sha256,
        fixed_overlap_domain=(fixed_overlap_cell_probabilities is not None),
        n_binary_variables=int(np.sum(model.integrality > 0)),
        n_constraints=model.n_constraints,
    )


def _visible_intervals_from_steps(
    steps: Sequence[PathStep], n_samples: int
) -> tuple[tuple[float, float], ...]:
    indices = [step.model_index for step in steps if step.is_geometric]
    if not indices:
        return ()
    runs: list[tuple[int, int]] = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index > previous + 1:
            runs.append((start, previous))
            start = index
        previous = index
    runs.append((start, previous))
    denominator = max(n_samples - 1, 1)
    pad = 0.5 / denominator
    return tuple(
        (
            max(0.0, lo / denominator - pad),
            min(1.0, hi / denominator + pad),
        )
        for lo, hi in runs
    )


def apply_assignment_to_graph(
    graph: GraphSpec,
    assignment: GlobalAssignmentResult,
    *,
    fragment_graphs: Mapping[ViewId, FragmentGraph] | None = None,
    use_selected_cells_only: bool = False,
    restrict_source_to_selected_span: bool = False,
) -> GraphSpec:
    """Return a graph whose per-edge observations are the selected paths."""

    if assignment.status == "OVERLAP_CAPACITY_INFEASIBLE":
        raise ValueError("cannot apply an infeasible global assignment")
    if use_selected_cells_only and restrict_source_to_selected_span:
        raise ValueError(
            "selected-cells and selected-span refit modes are mutually exclusive"
        )
    edges: list[EdgeSpec] = []
    for edge in graph.edges:
        observations = copy.deepcopy(edge.observations)
        for (edge_id, view_id), path in assignment.selected_paths.items():
            if edge_id != edge.edge_id:
                continue
            if path.is_null:
                observations.pop(view_id, None)
                continue
            evidence = path.evidence_steps
            if len(evidence) < 2:
                observations.pop(view_id, None)
                continue
            source_graph = (
                None if fragment_graphs is None else fragment_graphs.get(view_id)
            )
            if source_graph is None or use_selected_cells_only:
                polyline = np.asarray([step.xy for step in evidence], dtype=np.float64)
                confidence = np.asarray(
                    [step.confidence for step in evidence], dtype=np.float64
                )
                sigma = np.asarray(
                    [step.sigma_normal_px for step in evidence], dtype=np.float64
                )
            else:
                polyline, confidence, sigma = _path_source_polyline(
                    path,
                    source_graph,
                    restrict_to_selected_span=restrict_source_to_selected_span,
                    align_to_selected_seam=edge.periodic,
                )
            if edge.periodic and np.linalg.norm(polyline[0] - polyline[-1]) > 1.0e-8:
                polyline = np.vstack((polyline, polyline[0]))
                confidence = np.concatenate((confidence, confidence[:1]))
                sigma = np.concatenate((sigma, sigma[:1]))
            observations[view_id] = EdgeObservation(
                polyline=polyline,
                confidence=confidence,
                sigma_px=sigma,
                presence_score=np.ones(len(polyline), dtype=np.float64),
                visible_intervals=((0.0, 1.0),),
                visibility_prior_intervals=_visible_intervals_from_steps(
                    path.steps, len(path.steps)
                ),
            )
        if len(observations) < 2:
            raise ValueError(
                f"edge {edge.edge_id!r} has fewer than two non-null assigned views"
            )
        edges.append(
            EdgeSpec(
                edge_id=edge.edge_id,
                start_node_id=edge.start_node_id,
                end_node_id=edge.end_node_id,
                observations=observations,
                periodic=edge.periodic,
                n_control_points=edge.n_control_points,
            )
        )
    return GraphSpec(
        views=copy.deepcopy(graph.views),
        nodes=copy.deepcopy(graph.nodes),
        edges=edges,
        reference_view_id=graph.reference_view_id,
        topology_version=graph.topology_version,
    )


def _path_source_polyline(
    path: PathCandidate,
    fragment_graph: FragmentGraph,
    *,
    restrict_to_selected_span: bool = False,
    align_to_selected_seam: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate full selected fragments for the continuous refit."""

    route: list[tuple[FragmentId, int, list[PathStep]]] = []
    for step in path.evidence_steps:
        key = (step.fragment_id, step.direction)
        if not route or key != route[-1][:2]:
            route.append((step.fragment_id, step.direction, [step]))
        else:
            route[-1][2].append(step)
    points: list[np.ndarray] = []
    confidence: list[np.ndarray] = []
    sigma: list[np.ndarray] = []
    for fragment_id, direction, selected_steps in route:
        fragment = fragment_graph.fragments[fragment_id]
        if restrict_to_selected_span:
            selected_xy = np.asarray(
                [step.xy for step in selected_steps], dtype=np.float64
            )
            start_index = int(
                np.argmin(np.linalg.norm(fragment.polyline - selected_xy[0], axis=1))
            )
            end_index = int(
                np.argmin(np.linalg.norm(fragment.polyline - selected_xy[-1], axis=1))
            )
            if (direction > 0 and end_index >= start_index) or (
                direction < 0 and end_index <= start_index
            ):
                stop = end_index + (1 if direction > 0 else -1)
                index = np.arange(start_index, stop, direction, dtype=int)
                fragment_points = fragment.polyline[index]
                fragment_confidence = fragment.confidence[index]
                fragment_sigma = fragment.sigma_normal_px[index]
            else:
                # Nearest original samples violate the selected traversal
                # direction (usually a seam/tie). Preserve path order instead
                # of reintroducing an unselected fragment tail.
                fragment_points = selected_xy
                fragment_confidence = np.asarray(
                    [step.confidence for step in selected_steps]
                )
                fragment_sigma = np.asarray(
                    [step.sigma_normal_px for step in selected_steps]
                )
        else:
            closed = bool(
                len(fragment.polyline) >= 3
                and np.linalg.norm(fragment.polyline[0] - fragment.polyline[-1])
                <= 1.0e-8
            )
            if align_to_selected_seam and closed:
                # The K-path already chose a cyclic seam and direction. Keep
                # every dense source sample, but rotate the arbitrary extractor
                # seam to the first selected cell so cross-view periodic
                # parameterization is not silently discarded before refit.
                base_points = fragment.polyline[:-1]
                base_confidence = fragment.confidence[:-1]
                base_sigma = fragment.sigma_normal_px[:-1]
                if direction < 0:
                    base_points = base_points[::-1]
                    base_confidence = base_confidence[::-1]
                    base_sigma = base_sigma[::-1]
                seam_xy = np.asarray(selected_steps[0].xy, dtype=np.float64)
                seam_index = int(
                    np.argmin(np.linalg.norm(base_points - seam_xy[None, :], axis=1))
                )
                base_points = np.roll(base_points, -seam_index, axis=0)
                base_confidence = np.roll(base_confidence, -seam_index)
                base_sigma = np.roll(base_sigma, -seam_index)
                fragment_points = np.vstack((base_points, base_points[0]))
                fragment_confidence = np.concatenate(
                    (base_confidence, base_confidence[:1])
                )
                fragment_sigma = np.concatenate((base_sigma, base_sigma[:1]))
            else:
                order = slice(None) if direction > 0 else slice(None, None, -1)
                fragment_points = fragment.polyline[order]
                fragment_confidence = fragment.confidence[order]
                fragment_sigma = fragment.sigma_normal_px[order]
        if points and np.linalg.norm(points[-1][-1] - fragment_points[0]) <= 1.0e-8:
            fragment_points = fragment_points[1:]
            fragment_confidence = fragment_confidence[1:]
            fragment_sigma = fragment_sigma[1:]
        if len(fragment_points) == 0:
            continue
        points.append(fragment_points)
        confidence.append(fragment_confidence)
        sigma.append(fragment_sigma)
    if not points or sum(len(item) for item in points) < 2:
        raise ValueError(
            f"selected path {path.path_id!r} does not form a two-point polyline"
        )
    return (
        np.concatenate(points, axis=0),
        np.concatenate(confidence),
        np.concatenate(sigma),
    )


@dataclass(frozen=True)
class OSMV1Config:
    path: KBestPathConfig = field(default_factory=KBestPathConfig)
    assignment: GlobalAssignmentConfig = field(default_factory=GlobalAssignmentConfig)
    max_assignment_iterations: int = 3
    stable_iterations: int = 1
    selected_cells_only_for_refit: bool = False
    restrict_source_to_selected_span_for_refit: bool = False

    def __post_init__(self) -> None:
        if self.max_assignment_iterations < 1:
            raise ValueError("max_assignment_iterations must be positive")
        if self.stable_iterations < 1:
            raise ValueError("stable_iterations must be positive")
        if (
            self.selected_cells_only_for_refit
            and self.restrict_source_to_selected_span_for_refit
        ):
            raise ValueError("OSM refit evidence modes are mutually exclusive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path.to_dict(),
            "assignment": self.assignment.to_dict(),
            "max_assignment_iterations": self.max_assignment_iterations,
            "stable_iterations": self.stable_iterations,
            "selected_cells_only_for_refit": self.selected_cells_only_for_refit,
            "restrict_source_to_selected_span_for_refit": (
                self.restrict_source_to_selected_span_for_refit
            ),
        }


@dataclass(frozen=True)
class OSMV1Result:
    graph: GraphSpec
    geometry: GraphResult
    assignment: GlobalAssignmentResult | None
    status: str
    converged: bool
    iterations: tuple[Mapping[str, Any], ...]
    config: OSMV1Config

    def to_dict(self, *, include_steps: bool = True) -> dict[str, Any]:
        return {
            "method": "OSM-CGI-V1-fixed-topology-overlap-assignment",
            "status": self.status,
            "converged": bool(self.converged),
            "geometry_status": self.geometry.status,
            "config": self.config.to_dict(),
            "iterations": [_json_safe(item) for item in self.iterations],
            "assignment": (
                None
                if self.assignment is None
                else self.assignment.to_dict(include_steps=include_steps)
            ),
        }


def _assignment_signature(
    assignment: GlobalAssignmentResult,
) -> tuple[tuple[str, str, tuple[Any, ...]], ...]:
    return tuple(
        sorted(
            (
                repr(edge_id),
                repr(view_id),
                _path_signature(path),
            )
            for (edge_id, view_id), path in assignment.selected_paths.items()
        )
    )


def fit_osm_cgi_v1(
    graph: GraphSpec,
    fragment_graphs: Mapping[ViewId, FragmentGraph],
    *,
    config: OSMV1Config = OSMV1Config(),
    solver_options: Mapping[str, Any] | None = None,
) -> OSMV1Result:
    """Alternate K-best/global assignment with continuous geometry updates."""

    if set(fragment_graphs) - set(graph.views):
        raise ValueError("fragment graphs contain views absent from GraphSpec")
    solver_kwargs = dict(solver_options or {})
    componentwise_geometry = bool(solver_kwargs.pop("componentwise", False))
    geometry_fitter = (
        fit_continuous_curve_graph_componentwise
        if componentwise_geometry
        else fit_continuous_curve_graph
    )
    current_graph = copy.deepcopy(graph)
    geometry = geometry_fitter(current_graph, **solver_kwargs)
    if geometry.status not in _SUCCESS_GEOMETRY:
        return OSMV1Result(
            graph=current_graph,
            geometry=geometry,
            assignment=None,
            status=f"INITIAL_GEOMETRY_{geometry.status.upper()}",
            converged=False,
            iterations=(),
            config=config,
        )

    history: list[Mapping[str, Any]] = []
    previous_signature: tuple[tuple[str, str, tuple[Any, ...]], ...] | None = None
    stable_count = 0
    final_assignment: GlobalAssignmentResult | None = None
    for iteration in range(config.max_assignment_iterations):
        families = generate_path_families(
            current_graph,
            geometry,
            fragment_graphs,
            config=config.path,
        )
        assignment = solve_global_capacity_assignment(
            families, config=config.assignment
        )
        final_assignment = assignment
        trace: dict[str, Any] = {
            "iteration": iteration + 1,
            "assignment_status": assignment.status,
            "objective": _finite_or_none(assignment.objective),
            "global_margin": _finite_or_none(assignment.global_margin),
            "normalized_margin": _finite_or_none(assignment.normalized_margin),
            "n_path_families": len(families),
            "n_candidates": sum(len(family.candidates) for family in families),
            "n_overlap_cells": len(assignment.overlap_cells),
            "path_generation_truncated": any(family.truncated for family in families),
        }
        if assignment.status == "OVERLAP_CAPACITY_INFEASIBLE":
            history.append(trace)
            return OSMV1Result(
                graph=current_graph,
                geometry=geometry,
                assignment=assignment,
                status=assignment.status,
                converged=False,
                iterations=tuple(history),
                config=config,
            )
        try:
            assigned_graph = apply_assignment_to_graph(
                current_graph,
                assignment,
                fragment_graphs=fragment_graphs,
                use_selected_cells_only=config.selected_cells_only_for_refit,
                restrict_source_to_selected_span=(
                    config.restrict_source_to_selected_span_for_refit
                ),
            )
        except ValueError as exc:
            trace["closure_error"] = str(exc)
            history.append(trace)
            return OSMV1Result(
                graph=current_graph,
                geometry=geometry,
                assignment=assignment,
                status="INSUFFICIENT_UNIQUE_VIEWS",
                converged=False,
                iterations=tuple(history),
                config=config,
            )
        updated_geometry = geometry_fitter(assigned_graph, **solver_kwargs)
        trace["geometry_status"] = updated_geometry.status
        trace["geometry_objective"] = _finite_or_none(
            updated_geometry.diagnostics.get("weighted_objective", math.nan)
        )
        history.append(trace)
        if updated_geometry.status not in _SUCCESS_GEOMETRY:
            return OSMV1Result(
                graph=assigned_graph,
                geometry=updated_geometry,
                assignment=assignment,
                status=f"GEOMETRY_{updated_geometry.status.upper()}",
                converged=False,
                iterations=tuple(history),
                config=config,
            )
        signature = _assignment_signature(assignment)
        if signature == previous_signature:
            stable_count += 1
        else:
            stable_count = 0
        current_graph = assigned_graph
        geometry = updated_geometry
        previous_signature = signature
        if stable_count >= config.stable_iterations:
            return OSMV1Result(
                graph=current_graph,
                geometry=geometry,
                assignment=assignment,
                status=assignment.status,
                converged=True,
                iterations=tuple(history),
                config=config,
            )
    return OSMV1Result(
        graph=current_graph,
        geometry=geometry,
        assignment=final_assignment,
        status="NOT_CONVERGED",
        converged=False,
        iterations=tuple(history),
        config=config,
    )
