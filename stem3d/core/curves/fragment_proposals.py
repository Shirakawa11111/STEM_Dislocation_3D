"""Propose physical-curve hypotheses from an anonymous 2-D fragment graph.

The fragment extractor assigns no physical identity or topology.  This module
connects that anonymous evidence to the multi-view OSM-CGI solver.  It joins
only unambiguous degree-two
continuations, carries degree-three contacts forward as *provisional* branch
anchors, and records alternative four-arm crossing pairings for later LOVO
selection.

All proposals remain hypotheses until they obtain multi-view support.  In
particular, a branch anchor inferred in one projection is not by itself a
physical 3-D junction.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .fragment_extraction import ApparentNode, FragmentExtractionResult
from .overlap_assignment import Fragment, FragmentGraph

EndpointToken = tuple[Hashable, str]


@dataclass(frozen=True)
class FragmentProposalConfig:
    """Controls conservative fragment-to-curve proposal generation."""

    min_curve_length_px: float = 36.0
    min_branch_edge_length_px: float = 24.0
    min_mean_confidence: float = 0.07
    max_gap_transition_cost: float = 2.8
    duplicate_distance_px: float = 10.0
    duplicate_coverage_fraction: float = 0.68
    resample_spacing_px: float = 3.0
    loop_closure_distance_px: float = 10.0
    max_proposals: int | None = 40

    def __post_init__(self) -> None:
        if (
            min(
                self.min_curve_length_px,
                self.min_branch_edge_length_px,
                self.resample_spacing_px,
            )
            <= 0.0
        ):
            raise ValueError("proposal length and spacing limits must be positive")
        if not 0.0 <= self.min_mean_confidence <= 1.0:
            raise ValueError("min_mean_confidence must lie in [0,1]")
        if self.max_gap_transition_cost < 0.0:
            raise ValueError("max_gap_transition_cost must be nonnegative")
        if self.duplicate_distance_px < 0.0:
            raise ValueError("duplicate_distance_px must be nonnegative")
        if not 0.0 <= self.duplicate_coverage_fraction <= 1.0:
            raise ValueError("duplicate_coverage_fraction must lie in [0,1]")
        if self.loop_closure_distance_px < 0.0:
            raise ValueError("loop closure distance must be nonnegative")
        if self.max_proposals is not None and self.max_proposals < 1:
            raise ValueError("max_proposals must be positive or None")


@dataclass(frozen=True)
class CrossingPairingCandidate:
    """One possible opposite-arm pairing at an apparent four-arm contact."""

    apparent_node_id: Hashable
    pairs: tuple[tuple[EndpointToken, EndpointToken], ...]
    turn_cost: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "apparent_node_id": self.apparent_node_id,
            "pairs": [
                [[str(left[0]), left[1]], [str(right[0]), right[1]]]
                for left, right in self.pairs
            ],
            "turn_cost": float(self.turn_cost),
            "rank": int(self.rank),
        }


@dataclass(frozen=True)
class CurveProposal:
    """One reference-view curve hypothesis assembled from ridge fragments."""

    proposal_id: str
    polyline: np.ndarray
    source_fragment_ids: tuple[Hashable, ...]
    start_anchor_id: str
    end_anchor_id: str
    start_anchor_kind: str
    end_anchor_kind: str
    topology_role: str
    mean_confidence: float
    length_px: float
    existing_coverage_fraction: float
    periodic: bool = False
    crossed_apparent_node_ids: tuple[Hashable, ...] = ()

    def __post_init__(self) -> None:
        points = np.asarray(self.polyline, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError("proposal polyline must have shape (N>=2,2)")
        if not np.all(np.isfinite(points)):
            raise ValueError("proposal polyline must be finite")
        object.__setattr__(self, "polyline", points)

    @property
    def score(self) -> float:
        novelty = max(0.02, 1.0 - self.existing_coverage_fraction)
        branch_bonus = 1.15 if self.topology_role == "branch_edge" else 1.0
        return float(self.length_px * self.mean_confidence * novelty * branch_bonus)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "polyline": self.polyline.tolist(),
            "source_fragment_ids": [str(item) for item in self.source_fragment_ids],
            "start_anchor_id": self.start_anchor_id,
            "end_anchor_id": self.end_anchor_id,
            "start_anchor_kind": self.start_anchor_kind,
            "end_anchor_kind": self.end_anchor_kind,
            "topology_role": self.topology_role,
            "mean_confidence": float(self.mean_confidence),
            "length_px": float(self.length_px),
            "existing_coverage_fraction": float(self.existing_coverage_fraction),
            "periodic": bool(self.periodic),
            "crossed_apparent_node_ids": [
                str(item) for item in self.crossed_apparent_node_ids
            ],
            "score": self.score,
        }


@dataclass(frozen=True)
class FragmentProposalResult:
    proposals: tuple[CurveProposal, ...]
    crossing_pairings: tuple[CrossingPairingCandidate, ...]
    branch_anchor_ids: tuple[str, ...]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposals": [item.to_dict() for item in self.proposals],
            "crossing_pairings": [item.to_dict() for item in self.crossing_pairings],
            "branch_anchor_ids": list(self.branch_anchor_ids),
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True)
class BranchSupport:
    """Cross-view persistence score for one reference-view branch contact."""

    apparent_node_id: Hashable
    reference_xy: tuple[float, float]
    supporting_view_ids: tuple[Hashable, ...]
    nearest_distance_px_by_view: Mapping[Hashable, float]
    stable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "apparent_node_id": str(self.apparent_node_id),
            "reference_xy": list(self.reference_xy),
            "supporting_view_ids": [str(item) for item in self.supporting_view_ids],
            "nearest_distance_px_by_view": {
                str(key): float(value)
                for key, value in self.nearest_distance_px_by_view.items()
            },
            "n_supporting_views": len(self.supporting_view_ids),
            "stable": bool(self.stable),
        }


def _arc_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _resample(points: np.ndarray, spacing_px: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] <= 1.0e-12:
        return points[[0, -1]].copy()
    count = max(2, int(math.ceil(cumulative[-1] / spacing_px)) + 1)
    target = np.linspace(0.0, cumulative[-1], count)
    return np.column_stack(
        [np.interp(target, cumulative, points[:, axis]) for axis in range(2)]
    )


def _endpoint_tangent(fragment: Fragment, endpoint: str) -> np.ndarray:
    points = fragment.polyline
    vector = points[1] - points[0] if endpoint == "start" else points[-2] - points[-1]
    return vector / max(float(np.linalg.norm(vector)), 1.0e-12)


def _endpoint_for_node(fragment: Fragment, xy: np.ndarray) -> str:
    start = float(np.linalg.norm(fragment.polyline[0] - xy))
    end = float(np.linalg.norm(fragment.polyline[-1] - xy))
    return "start" if start <= end else "end"


def _pair_cost(
    graph: FragmentGraph, left: EndpointToken, right: EndpointToken
) -> float:
    left_tangent = _endpoint_tangent(graph.fragments[left[0]], left[1])
    right_tangent = _endpoint_tangent(graph.fragments[right[0]], right[1])
    return float(max(0.0, 1.0 + np.dot(left_tangent, right_tangent)))


def _perfect_pairings(
    graph: FragmentGraph, tokens: Sequence[EndpointToken]
) -> list[tuple[float, tuple[tuple[EndpointToken, EndpointToken], ...]]]:
    """Enumerate the three perfect pairings of four apparent arms."""

    if len(tokens) != 4:
        return []
    a, b, c, d = tokens
    pairings = (
        ((a, b), (c, d)),
        ((a, c), (b, d)),
        ((a, d), (b, c)),
    )
    scored = [
        (sum(_pair_cost(graph, left, right) for left, right in pairing), pairing)
        for pairing in pairings
    ]
    return sorted(scored, key=lambda item: item[0])


def _node_tokens(graph: FragmentGraph, node: ApparentNode) -> tuple[EndpointToken, ...]:
    xy = np.asarray(node.xy, dtype=np.float64)
    output = []
    for fragment_id in node.incident_fragment_ids:
        if fragment_id not in graph.fragments:
            continue
        output.append(
            (fragment_id, _endpoint_for_node(graph.fragments[fragment_id], xy))
        )
    return tuple(dict.fromkeys(output))


def _existing_coverage(
    points: np.ndarray,
    existing_trees: Sequence[cKDTree],
    distance_px: float,
) -> float:
    if not existing_trees or distance_px <= 0.0:
        return 0.0
    nearest = np.minimum.reduce([tree.query(points, k=1)[0] for tree in existing_trees])
    return float(np.mean(nearest <= distance_px))


def _oriented_fragment(
    fragment: Fragment, entry_endpoint: str
) -> tuple[np.ndarray, str]:
    if entry_endpoint == "start":
        return fragment.polyline, "end"
    return fragment.polyline[::-1], "start"


def score_branch_support_multiview(
    reference: FragmentExtractionResult,
    results_by_view: Mapping[Hashable, FragmentExtractionResult],
    *,
    translations_moving_relative_to_reference: Mapping[Hashable, Sequence[float]]
    | None = None,
    match_radius_px: float = 24.0,
    minimum_supporting_views: int = 4,
) -> tuple[BranchSupport, ...]:
    """Measure whether an apparent branch contact persists across views.

    A projection crossing often separates when the specimen is tilted, while
    a physical junction usually remains a contact.  This is only a screening
    score: stable contacts are still subjected to the 3-D fit and LOVO audit.
    The optional translations map moving-view raster coordinates back to the
    reference frame before nearest-neighbour matching.
    """

    if match_radius_px <= 0.0:
        raise ValueError("match_radius_px must be positive")
    if minimum_supporting_views < 2:
        raise ValueError("minimum_supporting_views must be at least two")
    translations = translations_moving_relative_to_reference or {}
    branch_xy_by_view: dict[Hashable, np.ndarray] = {}
    for view_id, result in results_by_view.items():
        points = [
            node.xy for node in result.apparent_nodes if node.kind == "branch_candidate"
        ]
        xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        shift = np.asarray(translations.get(view_id, (0.0, 0.0)), dtype=np.float64)
        if shift.shape != (2,):
            raise ValueError("each registration translation must have shape (2,)")
        branch_xy_by_view[view_id] = xy - shift[None, :]

    output = []
    for node in reference.apparent_nodes:
        if node.kind != "branch_candidate":
            continue
        xy = np.asarray(node.xy, dtype=np.float64)
        supporting = []
        distances = {}
        for view_id, candidates in branch_xy_by_view.items():
            if len(candidates) == 0:
                continue
            distance = float(np.linalg.norm(candidates - xy[None, :], axis=1).min())
            distances[view_id] = distance
            if distance <= match_radius_px:
                supporting.append(view_id)
        output.append(
            BranchSupport(
                apparent_node_id=node.node_id,
                reference_xy=tuple(float(value) for value in node.xy),
                supporting_view_ids=tuple(sorted(supporting, key=repr)),
                nearest_distance_px_by_view=distances,
                stable=len(supporting) >= minimum_supporting_views,
            )
        )
    return tuple(output)


def propose_curves_from_fragments(
    extraction: FragmentExtractionResult,
    *,
    existing_polylines: Sequence[np.ndarray] = (),
    verified_branch_node_ids: Sequence[Hashable] | None = None,
    config: FragmentProposalConfig = FragmentProposalConfig(),
) -> FragmentProposalResult:
    """Build conservative curve hypotheses from one reference-view graph.

    Existing polylines are used only for duplicate suppression.  The returned
    branch anchors and crossing alternatives remain provisional and must be
    tested with independent views before physical interpretation.
    """

    graph = extraction.fragment_graph
    if graph is None:
        return FragmentProposalResult(
            (),
            (),
            (),
            {"status": "NO_FRAGMENT_GRAPH", "n_input_fragments": 0},
        )

    token_node: dict[EndpointToken, ApparentNode] = {}
    continuation: dict[EndpointToken, EndpointToken] = {}
    crossing_node_by_transition: dict[frozenset[EndpointToken], Hashable] = {}
    crossing_pairings: list[CrossingPairingCandidate] = []
    branch_nodes: dict[str, ApparentNode] = {}
    verified_branch_ids = (
        None if verified_branch_node_ids is None else set(verified_branch_node_ids)
    )

    for node in extraction.apparent_nodes:
        tokens = _node_tokens(graph, node)
        for token in tokens:
            token_node[token] = node
        if node.kind == "continuation_candidate" and len(tokens) == 2:
            left, right = tokens
            continuation[left] = right
            continuation[right] = left
        elif node.kind == "four_arm_crossing_candidate" and len(tokens) == 4:
            alternatives = _perfect_pairings(graph, tokens)
            for rank, (cost, pairs) in enumerate(alternatives, start=1):
                crossing_pairings.append(
                    CrossingPairingCandidate(node.node_id, tuple(pairs), cost, rank)
                )
            if alternatives:
                for left, right in alternatives[0][1]:
                    continuation[left] = right
                    continuation[right] = left
                    crossing_node_by_transition[frozenset((left, right))] = node.node_id
        elif (
            node.kind == "branch_candidate"
            and len(tokens) >= 3
            and (verified_branch_ids is None or node.node_id in verified_branch_ids)
        ):
            branch_nodes[f"auto-junction-{node.node_id}"] = node

    # Short ridge gaps may be joined only when neither endpoint already has a
    # contact interpretation and the extractor's transition cost does not
    # exceed ``max_gap_transition_cost``.  Branch/crossing contacts take precedence.
    for connection in sorted(
        graph.connections, key=lambda item: float(item.transition_cost)
    ):
        if not str(connection.apparent_node_id).startswith(
            f"v{extraction.view_id}_gap_"
        ):
            continue
        left = (connection.left_fragment_id, connection.left_endpoint)
        right = (connection.right_fragment_id, connection.right_endpoint)
        if (
            connection.transition_cost <= config.max_gap_transition_cost
            and left not in continuation
            and right not in continuation
            and left not in token_node
            and right not in token_node
        ):
            continuation[left] = right
            continuation[right] = left

    existing_trees = [
        cKDTree(
            _resample(
                np.asarray(points, dtype=np.float64),
                max(
                    0.5,
                    min(
                        config.resample_spacing_px,
                        max(config.duplicate_distance_px * 0.5, 0.5),
                    ),
                ),
            )
        )
        for points in existing_polylines
        if np.asarray(points).ndim == 2 and len(points) >= 2
    ]
    used_fragments: set[Hashable] = set()
    raw: list[CurveProposal] = []

    def anchor(token: EndpointToken, serial: int) -> tuple[str, str]:
        node = token_node.get(token)
        if node is None:
            return f"auto-endpoint-{serial:04d}-{token[1]}", "endpoint"
        if node.kind == "branch_candidate" and (
            verified_branch_ids is None or node.node_id in verified_branch_ids
        ):
            return f"auto-junction-{node.node_id}", "branch_candidate"
        if node.kind == "branch_candidate":
            return (
                f"auto-unverified-{serial:04d}-{token[0]}-{token[1]}",
                "unverified_branch_contact",
            )
        return f"auto-endpoint-{serial:04d}-{token[1]}", node.kind

    # Boundary tokens start chains.  Closed all-continuation components are
    # handled in the second pass.
    all_tokens = [
        (fragment_id, endpoint)
        for fragment_id in graph.fragments
        for endpoint in ("start", "end")
    ]
    starts = [token for token in all_tokens if token not in continuation]
    starts.extend(token for token in all_tokens if token in continuation)

    for start_token in starts:
        if start_token[0] in used_fragments:
            continue
        points_parts: list[np.ndarray] = []
        confidence_parts: list[np.ndarray] = []
        source_ids: list[Hashable] = []
        crossed: list[Hashable] = []
        closed_component = False
        current = start_token
        visited_tokens: set[EndpointToken] = set()
        final_token = start_token
        while current not in visited_tokens:
            visited_tokens.add(current)
            fragment_id, entry = current
            if fragment_id in used_fragments:
                break
            fragment = graph.fragments[fragment_id]
            oriented, exit_endpoint = _oriented_fragment(fragment, entry)
            confidence = (
                fragment.confidence if entry == "start" else fragment.confidence[::-1]
            )
            if points_parts and np.allclose(points_parts[-1][-1], oriented[0]):
                oriented = oriented[1:]
                confidence = confidence[1:]
            points_parts.append(oriented)
            confidence_parts.append(confidence)
            source_ids.append(fragment_id)
            used_fragments.add(fragment_id)
            exit_token = (fragment_id, exit_endpoint)
            final_token = exit_token
            next_token = continuation.get(exit_token)
            if next_token is None:
                break
            if next_token[0] in used_fragments:
                closed_component = next_token[0] == start_token[0]
                break
            crossing_id = crossing_node_by_transition.get(
                frozenset((exit_token, next_token))
            )
            if crossing_id is not None:
                crossed.append(crossing_id)
            current = next_token

        if not points_parts:
            continue
        points = _resample(np.vstack(points_parts), config.resample_spacing_px)
        confidence_values = np.concatenate(confidence_parts)
        length = _arc_length(points)
        mean_confidence = float(np.mean(confidence_values))
        start_id, start_kind = anchor(start_token, len(raw))
        end_id, end_kind = anchor(final_token, len(raw))
        branch_edge = "branch_candidate" in {start_kind, end_kind}
        minimum_length = (
            config.min_branch_edge_length_px
            if branch_edge
            else config.min_curve_length_px
        )
        if length < minimum_length or mean_confidence < config.min_mean_confidence:
            continue
        coverage = _existing_coverage(
            points, existing_trees, config.duplicate_distance_px
        )
        if coverage >= config.duplicate_coverage_fraction:
            continue
        endpoint_gap = float(np.linalg.norm(points[0] - points[-1]))
        periodic = bool(
            (closed_component or len(source_ids) == 1)
            and endpoint_gap
            <= min(
                config.loop_closure_distance_px,
                0.15 * max(length, 1.0e-12),
            )
        )
        if periodic:
            end_id = start_id
            start_kind = end_kind = "loop_candidate"
        raw.append(
            CurveProposal(
                proposal_id=f"auto-curve-{len(raw):03d}",
                polyline=points,
                source_fragment_ids=tuple(source_ids),
                start_anchor_id=start_id,
                end_anchor_id=end_id,
                start_anchor_kind=start_kind,
                end_anchor_kind=end_kind,
                topology_role=(
                    "loop_candidate"
                    if periodic
                    else "branch_edge"
                    if branch_edge
                    else "independent_curve"
                ),
                mean_confidence=mean_confidence,
                length_px=length,
                existing_coverage_fraction=coverage,
                periodic=periodic,
                crossed_apparent_node_ids=tuple(dict.fromkeys(crossed)),
            )
        )

    ranked = sorted(raw, key=lambda item: (-item.score, item.proposal_id))
    if config.max_proposals is not None:
        ranked = ranked[: config.max_proposals]
    # Stable IDs after ranking make the audit order meaningful.
    proposals = tuple(
        CurveProposal(
            proposal_id=f"auto-curve-{index:03d}",
            polyline=item.polyline,
            source_fragment_ids=item.source_fragment_ids,
            start_anchor_id=item.start_anchor_id,
            end_anchor_id=item.end_anchor_id,
            start_anchor_kind=item.start_anchor_kind,
            end_anchor_kind=item.end_anchor_kind,
            topology_role=item.topology_role,
            mean_confidence=item.mean_confidence,
            length_px=item.length_px,
            existing_coverage_fraction=item.existing_coverage_fraction,
            periodic=item.periodic,
            crossed_apparent_node_ids=item.crossed_apparent_node_ids,
        )
        for index, item in enumerate(ranked)
    )
    retained_branch_anchors = sorted(
        {
            anchor_id
            for proposal in proposals
            for anchor_id, kind in (
                (proposal.start_anchor_id, proposal.start_anchor_kind),
                (proposal.end_anchor_id, proposal.end_anchor_kind),
            )
            if kind == "branch_candidate"
        }
    )
    diagnostics = {
        "status": "SUCCESS",
        "identity_policy": "provisional_until_multiview_support",
        "n_input_fragments": len(graph.fragments),
        "n_input_apparent_nodes": len(extraction.apparent_nodes),
        "n_raw_curve_proposals": len(raw),
        "n_retained_curve_proposals": len(proposals),
        "n_branch_anchors": len(retained_branch_anchors),
        "n_verified_reference_branch_nodes": (
            len(branch_nodes) if verified_branch_ids is not None else None
        ),
        "n_crossing_pairing_hypotheses": len(crossing_pairings),
        "n_used_source_fragments": len(
            {
                fragment_id
                for proposal in proposals
                for fragment_id in proposal.source_fragment_ids
            }
        ),
        "n_unpromoted_source_fragments": len(graph.fragments)
        - len(
            {
                fragment_id
                for proposal in proposals
                for fragment_id in proposal.source_fragment_ids
            }
        ),
    }
    return FragmentProposalResult(
        proposals,
        tuple(crossing_pairings),
        tuple(retained_branch_anchors),
        diagnostics,
    )
