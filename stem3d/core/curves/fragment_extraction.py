"""Automatic STEM ridge evidence extraction for OSM-CGI.

The extractor stops at an *anonymous* 2-D fragment graph.  It does not
assign a ridge to a physical dislocation and it does not decide
whether an apparent four-arm contact is a junction or a projection crossing.
Those decisions belong to the K-best/global-capacity and topology-selection
layers respectively.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from skimage import filters, morphology

from .overlap_assignment import Fragment, FragmentConnection, FragmentGraph

Pixel = tuple[int, int]  # row, column


@dataclass(frozen=True)
class FragmentExtractionConfig:
    """Deterministic ridge-to-fragment parameters.

    ``polarity='both'`` is the safe BF/ADF default: bright and dark ridge
    responses compete locally.  The overlap prior is soft.
    """

    polarity: str = "both"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    ridge_sigmas_px: tuple[float, ...] = (1.0, 1.6, 2.4, 3.4)
    ridge_quantile: float = 0.995
    otsu_scale: float = 0.85
    hysteresis_low_ratio: float = 0.80
    guidance_corridor_radius_px: float = 24.0
    guidance_ridge_quantile: float = 0.78
    guidance_hysteresis_low_ratio: float = 0.42
    guidance_skeleton_completion: bool = False
    guided_track_candidates: int = 3
    guided_track_search_radius_px: float = 14.0
    guided_track_offset_step_px: float = 1.0
    guided_track_smoothness: float = 0.08
    guided_track_anchor_weight: float = 0.20
    guided_track_diversity_penalty: float = 0.35
    guided_track_diversity_radius_px: float = 2.5
    guided_track_max_step_px: float = 3.0
    guided_track_min_mean_response: float = 0.12
    guided_track_dedup_radius_px: float = 2.5
    guided_track_dedup_fraction: float = 0.85
    guided_evidence_merge_radius_px: float = 2.5
    guided_evidence_merge_fraction: float = 0.80
    min_component_px: int = 35
    min_fragment_length_px: float = 8.0
    simplify_tolerance_px: float = 0.75
    resample_spacing_px: float = 2.0
    border_margin_px: int = 3
    closing_radius_px: int = 1
    transition_turn_weight: float = 0.6
    apparent_node_merge_radius_px: float = 4.0
    gap_connection_radius_px: float = 7.0
    gap_distance_weight: float = 0.25
    base_overlap_probability: float = 0.04
    width_overlap_weight: float = 0.45
    node_overlap_weight: float = 0.18

    def __post_init__(self) -> None:
        if self.polarity not in {"bright", "dark", "both"}:
            raise ValueError("polarity must be bright, dark or both")
        if not self.ridge_sigmas_px or min(self.ridge_sigmas_px) <= 0.0:
            raise ValueError("ridge sigmas must be positive")
        if not 0.5 < self.ridge_quantile < 1.0:
            raise ValueError("ridge_quantile must lie in (0.5, 1)")
        if self.otsu_scale <= 0.0:
            raise ValueError("otsu_scale must be positive")
        if not 0.0 < self.hysteresis_low_ratio <= 1.0:
            raise ValueError("hysteresis_low_ratio must lie in (0, 1]")
        if self.guidance_corridor_radius_px < 0.0:
            raise ValueError("guidance corridor radius must be nonnegative")
        if not 0.5 < self.guidance_ridge_quantile < 1.0:
            raise ValueError("guidance_ridge_quantile must lie in (0.5, 1)")
        if not 0.0 < self.guidance_hysteresis_low_ratio <= 1.0:
            raise ValueError("guidance low ratio must lie in (0, 1]")
        if self.guided_track_candidates < 0:
            raise ValueError("guided_track_candidates must be nonnegative")
        if self.guided_track_search_radius_px < 0.0:
            raise ValueError("guided track search radius must be nonnegative")
        if self.guided_track_offset_step_px <= 0.0:
            raise ValueError("guided track offset step must be positive")
        if (
            min(
                self.guided_track_smoothness,
                self.guided_track_anchor_weight,
                self.guided_track_diversity_penalty,
                self.guided_track_diversity_radius_px,
                self.guided_track_max_step_px,
                self.guided_track_min_mean_response,
                self.guided_track_dedup_radius_px,
                self.guided_evidence_merge_radius_px,
            )
            < 0.0
        ):
            raise ValueError("guided track costs and limits must be nonnegative")
        if not 0.0 <= self.guided_track_dedup_fraction <= 1.0:
            raise ValueError("guided track dedup fraction must lie in [0,1]")
        if not 0.0 <= self.guided_evidence_merge_fraction <= 1.0:
            raise ValueError("guided evidence merge fraction must lie in [0,1]")
        if self.min_component_px < 2:
            raise ValueError("min_component_px must be at least two")
        if self.min_fragment_length_px <= 0.0:
            raise ValueError("minimum fragment length must be positive")
        if self.resample_spacing_px <= 0.0:
            raise ValueError("resample spacing must be positive")
        if self.apparent_node_merge_radius_px < 0.0:
            raise ValueError("apparent node merge radius must be nonnegative")
        if self.gap_connection_radius_px < 0.0 or self.gap_distance_weight < 0.0:
            raise ValueError("gap connection parameters must be nonnegative")


@dataclass(frozen=True)
class ApparentNode:
    """One image-plane endpoint or contact, not a physical topology decision."""

    node_id: str
    xy: tuple[float, float]
    incident_fragment_ids: tuple[str, ...]
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "xy": list(self.xy),
            "incident_fragment_ids": list(self.incident_fragment_ids),
            "degree": len(self.incident_fragment_ids),
            "kind": self.kind,
        }


@dataclass
class FragmentExtractionResult:
    view_id: Hashable
    fragment_graph: FragmentGraph | None
    status: str
    message: str
    normalized: np.ndarray
    ridge_response: np.ndarray
    mask: np.ndarray
    skeleton: np.ndarray
    apparent_nodes: tuple[ApparentNode, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "status": self.status,
            "message": self.message,
            "fragment_graph": (
                None if self.fragment_graph is None else self.fragment_graph.to_dict()
            ),
            "apparent_nodes": [node.to_dict() for node in self.apparent_nodes],
            "diagnostics": _json_safe(self.diagnostics),
        }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    return str(value)


def _as_gray_u8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[2] == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
        else:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    if array.ndim != 2:
        raise ValueError("STEM image must be a 2-D gray or 3-channel array")
    values = np.asarray(array, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("STEM image has no finite pixels")
    lo, hi = np.percentile(finite, (0.5, 99.5))
    if hi <= lo + 1.0e-12:
        return np.zeros(values.shape, dtype=np.uint8)
    values = np.nan_to_num(values, nan=lo, posinf=hi, neginf=lo)
    return np.clip((values - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _ridge_map(
    gray: np.ndarray, config: FragmentExtractionConfig
) -> tuple[np.ndarray, np.ndarray]:
    clahe = cv2.createCLAHE(
        clipLimit=float(config.clahe_clip_limit),
        tileGridSize=(int(config.clahe_tile_grid), int(config.clahe_tile_grid)),
    ).apply(gray)
    normalized = clahe.astype(np.float64) / 255.0
    responses = []
    if config.polarity in {"bright", "both"}:
        responses.append(
            filters.sato(
                normalized,
                sigmas=config.ridge_sigmas_px,
                black_ridges=False,
                mode="reflect",
            )
        )
    if config.polarity in {"dark", "both"}:
        responses.append(
            filters.sato(
                normalized,
                sigmas=config.ridge_sigmas_px,
                black_ridges=True,
                mode="reflect",
            )
        )
    ridge = np.maximum.reduce(responses)
    ridge = np.nan_to_num(ridge, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.percentile(ridge, 99.9))
    if peak > 0.0:
        ridge = np.clip(ridge / peak, 0.0, 1.0)
    return normalized, ridge


def _guidance_mask(
    shape: tuple[int, int],
    polylines: Sequence[np.ndarray] | None,
    radius: float,
) -> np.ndarray | None:
    if not polylines or radius <= 0.0:
        return None
    mask = np.zeros(shape, dtype=np.uint8)
    for raw in polylines:
        points = np.asarray(raw, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            continue
        contour = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            mask, [contour], False, 1, max(1, int(round(2.0 * radius))), cv2.LINE_AA
        )
    return mask.astype(bool) if np.any(mask) else None


def _ridge_mask(
    ridge: np.ndarray,
    config: FragmentExtractionConfig,
    guidance: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float | None]:
    positive = ridge[ridge > 0.0]
    if positive.size < 8:
        return np.zeros(ridge.shape, dtype=bool), math.inf, None
    quantile = float(np.quantile(positive, config.ridge_quantile))
    try:
        otsu = float(filters.threshold_otsu(positive))
    except ValueError:
        otsu = quantile
    threshold = max(quantile, config.otsu_scale * otsu)
    mask = filters.apply_hysteresis_threshold(
        ridge,
        threshold * config.hysteresis_low_ratio,
        threshold,
    )
    guidance_threshold = None
    if (
        config.guidance_skeleton_completion
        and guidance is not None
        and np.any(guidance)
    ):
        guided_positive = ridge[guidance & (ridge > 0.0)]
        if guided_positive.size >= 8:
            guidance_threshold = float(
                np.quantile(guided_positive, config.guidance_ridge_quantile)
            )
            guided_values = np.where(guidance, ridge, 0.0)
            guided = filters.apply_hysteresis_threshold(
                guided_values,
                guidance_threshold * config.guidance_hysteresis_low_ratio,
                guidance_threshold,
            )
            mask |= guided & guidance
    if config.closing_radius_px > 0:
        mask = morphology.binary_closing(
            mask, morphology.disk(int(config.closing_radius_px))
        )
    mask = morphology.remove_small_objects(
        mask, min_size=int(config.min_component_px), connectivity=2
    )
    margin = int(config.border_margin_px)
    if margin > 0 and min(mask.shape) > 2 * margin:
        mask[:margin] = False
        mask[-margin:] = False
        mask[:, :margin] = False
        mask[:, -margin:] = False
    return mask, threshold, guidance_threshold


_OFFSETS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def _pixel_neighbors(pixel: Pixel, pixels: set[Pixel]) -> list[Pixel]:
    """Return an 8-neighbour graph without diagonal corner triangles."""

    row, col = pixel
    output = []
    for dr, dc in _OFFSETS:
        candidate = (row + dr, col + dc)
        if candidate not in pixels:
            continue
        if dr and dc:
            if (row + dr, col) in pixels or (row, col + dc) in pixels:
                continue
        output.append(candidate)
    return output


def _connected_groups(subset: set[Pixel], all_pixels: set[Pixel]) -> list[set[Pixel]]:
    remaining = set(subset)
    groups = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        group = {seed}
        stack = [seed]
        while stack:
            pixel = stack.pop()
            for neighbour in _pixel_neighbors(pixel, all_pixels):
                if neighbour in remaining and neighbour in subset:
                    remaining.remove(neighbour)
                    group.add(neighbour)
                    stack.append(neighbour)
        groups.append(group)
    return groups


def _arc_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _resample_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if len(points) <= 2:
        return points.copy()
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(distances)))
    if cumulative[-1] <= 1.0e-9:
        return points[[0, -1]].copy()
    count = max(2, int(math.ceil(cumulative[-1] / spacing)) + 1)
    target = np.linspace(0.0, cumulative[-1], count)
    return np.column_stack(
        [np.interp(target, cumulative, points[:, axis]) for axis in range(2)]
    )


def _simplify(points: np.ndarray, tolerance: float, spacing: float) -> np.ndarray:
    contour = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if tolerance > 0.0 and len(points) > 2:
        contour = cv2.approxPolyDP(contour, float(tolerance), False)
    simplified = contour.reshape(-1, 2).astype(np.float64)
    if len(simplified) < 2:
        simplified = np.asarray(points, dtype=np.float64)[[0, -1]]
    return _resample_polyline(simplified, spacing)


def _merge_nearby_groups(groups: list[set[Pixel]], radius: float) -> list[set[Pixel]]:
    if radius <= 0.0 or len(groups) < 2:
        return groups
    parents = list(range(len(groups)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parents[max(a, b)] = min(a, b)

    centres = [np.mean(np.asarray(list(group)), axis=0) for group in groups]
    for left in range(len(groups)):
        for right in range(left + 1, len(groups)):
            if float(np.linalg.norm(centres[left] - centres[right])) <= radius:
                union(left, right)
    merged: dict[int, set[Pixel]] = {}
    for index, group in enumerate(groups):
        merged.setdefault(find(index), set()).update(group)
    return [merged[key] for key in sorted(merged)]


def _trace_pixel_graph(
    skeleton: np.ndarray, *, node_merge_radius_px: float = 0.0
) -> tuple[list[dict[str, Any]], list[set[Pixel]]]:
    pixels = {tuple(item) for item in np.argwhere(skeleton)}
    if not pixels:
        return [], []
    adjacency = {pixel: _pixel_neighbors(pixel, pixels) for pixel in pixels}
    special = {pixel for pixel, neighbours in adjacency.items() if len(neighbours) != 2}
    node_groups = _merge_nearby_groups(
        _connected_groups(special, pixels), node_merge_radius_px
    )
    pixel_to_node = {
        pixel: index for index, group in enumerate(node_groups) for pixel in group
    }
    visited_edges: set[frozenset[Pixel]] = set()
    traces: list[dict[str, Any]] = []

    def walk(start: Pixel, nxt: Pixel, start_node: int | None) -> dict[str, Any]:
        path = [start, nxt]
        previous, current = start, nxt
        visited_edges.add(frozenset((start, nxt)))
        end_node = pixel_to_node.get(current)
        guard = 0
        while end_node is None and guard <= len(pixels):
            guard += 1
            candidates = [item for item in adjacency[current] if item != previous]
            if not candidates:
                break
            unvisited = [
                item
                for item in candidates
                if frozenset((current, item)) not in visited_edges
            ]
            if not unvisited:
                break
            following = min(unvisited)
            visited_edges.add(frozenset((current, following)))
            path.append(following)
            previous, current = current, following
            end_node = pixel_to_node.get(current)
            if current == start:
                break
        return {"pixels": path, "start_node": start_node, "end_node": end_node}

    for node_index, group in enumerate(node_groups):
        for pixel in sorted(group):
            for neighbour in adjacency[pixel]:
                if neighbour in group:
                    visited_edges.add(frozenset((pixel, neighbour)))
                    continue
                token = frozenset((pixel, neighbour))
                if token not in visited_edges:
                    traces.append(walk(pixel, neighbour, node_index))

    # Components made only of degree-two pixels are closed loops.
    for pixel in sorted(pixels):
        for neighbour in adjacency[pixel]:
            token = frozenset((pixel, neighbour))
            if token in visited_edges:
                continue
            trace = walk(pixel, neighbour, None)
            if trace["pixels"][-1] != trace["pixels"][0]:
                trace["pixels"].append(trace["pixels"][0])
            traces.append(trace)
    return traces, node_groups


def _sample_map(values: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    x = np.clip(np.rint(points_xy[:, 0]).astype(int), 0, values.shape[1] - 1)
    y = np.clip(np.rint(points_xy[:, 1]).astype(int), 0, values.shape[0] - 1)
    return np.asarray(values[y, x], dtype=np.float64)


def _sample_map_bilinear(values: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    """Bilinearly sample an image at floating-point ``(x, y)`` positions."""

    points = np.asarray(points_xy, dtype=np.float64)
    return np.asarray(
        map_coordinates(
            np.asarray(values, dtype=np.float64),
            [points[:, 1], points[:, 0]],
            order=1,
            mode="nearest",
        ),
        dtype=np.float64,
    )


def _mutual_curve_overlap_fraction(
    left: np.ndarray, right: np.ndarray, radius: float
) -> float:
    """Return the weaker directed coverage of two sampled image curves."""

    if radius <= 0.0 or len(left) < 2 or len(right) < 2:
        return 0.0
    left_distance = cKDTree(np.asarray(right)).query(np.asarray(left), k=1)[0]
    right_distance = cKDTree(np.asarray(left)).query(np.asarray(right), k=1)[0]
    return float(
        min(
            np.mean(left_distance <= radius),
            np.mean(right_distance <= radius),
        )
    )


def _deduplicate_guided_track_proposals(
    proposals: Sequence[dict[str, Any]],
    config: FragmentExtractionConfig,
) -> tuple[list[dict[str, Any]], int]:
    """Make coincident multi-edge proposals share one capacity identity."""

    ordered = sorted(
        proposals,
        key=lambda item: (
            -float(item["mean_response"]),
            int(item["candidate_rank"]),
            int(item["guidance_index"]),
        ),
    )
    kept: list[dict[str, Any]] = []
    removed = 0
    for proposal in ordered:
        duplicate = None
        for existing in kept:
            overlap = _mutual_curve_overlap_fraction(
                proposal["polyline"],
                existing["polyline"],
                config.guided_track_dedup_radius_px,
            )
            if overlap >= config.guided_track_dedup_fraction:
                duplicate = existing
                break
        if duplicate is None:
            proposal["merged_guidance_count"] = 1
            kept.append(proposal)
        else:
            duplicate["merged_guidance_count"] += 1
            removed += 1
    kept.sort(
        key=lambda item: (int(item["guidance_index"]), int(item["candidate_rank"]))
    )
    return kept, removed


def _guidance_capacity_families(
    guidance_polylines: Sequence[np.ndarray],
    config: FragmentExtractionConfig,
) -> dict[int, int]:
    """Cluster coincident rough traces without retaining physical identities.

    Every alternative track from one rough trace belongs to one anonymous
    evidence family.  Near-identical rough traces also share that family, so
    two projected 3-D edges cannot consume parallel hypotheses of one STEM
    ridge as if they were independent measurements.
    """

    sampled: dict[int, np.ndarray] = {}
    for index, raw in enumerate(guidance_polylines):
        points = np.asarray(raw, dtype=np.float64)
        if points.ndim == 2 and points.shape[1] == 2 and len(points) >= 2:
            sampled[index] = _resample_polyline(points, config.resample_spacing_px)
    parent = {index: index for index in sampled}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    indices = sorted(sampled)
    for position, left in enumerate(indices):
        for right in indices[position + 1 :]:
            overlap = _mutual_curve_overlap_fraction(
                sampled[left],
                sampled[right],
                config.guided_track_dedup_radius_px,
            )
            if overlap >= config.guided_track_dedup_fraction:
                union(left, right)
    roots = sorted({find(index) for index in indices})
    ordinal = {root: family for family, root in enumerate(roots)}
    return {index: ordinal[find(index)] for index in indices}


def _guided_track_proposals(
    ridge: np.ndarray,
    guidance_polylines: Sequence[np.ndarray] | None,
    config: FragmentExtractionConfig,
) -> list[dict[str, Any]]:
    """Snap rough traces to several continuous image-ridge hypotheses.

    The proposal remains anonymous image evidence: the originating rough
    trace is not copied into the fragment identifier and is not used as a
    topology or identity decision.  A small dynamic program chooses a
    lateral offset at every arc-length sample.  Repulsion from earlier
    solutions yields distinct alternatives for K-best/global assignment
    instead of hundreds of short threshold fragments.
    """

    if (
        not guidance_polylines
        or config.guided_track_candidates == 0
        or config.guided_track_search_radius_px <= 0.0
    ):
        return []
    radius = float(config.guided_track_search_radius_px)
    step = float(config.guided_track_offset_step_px)
    offsets = np.arange(-radius, radius + 0.5 * step, step, dtype=np.float64)
    delta = offsets[:, None] - offsets[None, :]
    transition = config.guided_track_smoothness * delta * delta
    transition[np.abs(delta) > config.guided_track_max_step_px] = np.inf
    proposals: list[dict[str, Any]] = []
    capacity_families = _guidance_capacity_families(guidance_polylines, config)

    for guidance_index, raw in enumerate(guidance_polylines):
        points = np.asarray(raw, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            continue
        guide = _resample_polyline(points, config.resample_spacing_px)
        if len(guide) < 4:
            continue
        input_length = _arc_length(points)
        closed = bool(
            np.linalg.norm(points[0] - points[-1]) <= max(3.0, 0.03 * input_length)
        )
        if closed:
            guide[-1] = guide[0]
            core = guide[:-1]
            core_tangent = np.roll(core, -1, axis=0) - np.roll(core, 1, axis=0)
            tangent = np.vstack((core_tangent, core_tangent[0]))
        else:
            tangent = np.gradient(guide, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1.0e-9)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        lattice = guide[:, None, :] + offsets[None, :, None] * normal[:, None, :]
        flat_lattice = lattice.reshape(-1, 2)
        evidence = _sample_map_bilinear(ridge, flat_lattice).reshape(
            len(guide), len(offsets)
        )
        scale = max(float(np.quantile(evidence, 0.95)), 0.05)
        normalized_evidence = np.clip(evidence / scale, 0.0, 1.0)
        anchor = config.guided_track_anchor_weight * (offsets / radius) ** 2
        repulsion = np.zeros_like(normalized_evidence)
        selected_offsets: list[np.ndarray] = []
        primary_response: float | None = None

        for rank in range(config.guided_track_candidates):
            unary = -normalized_evidence + anchor[None, :] + repulsion
            costs = unary[0].copy()
            back = np.zeros((len(guide), len(offsets)), dtype=np.int32)
            for sample_index in range(1, len(guide)):
                candidates = costs[:, None] + transition
                best_previous = np.argmin(candidates, axis=0)
                costs = (
                    unary[sample_index]
                    + candidates[best_previous, np.arange(len(offsets))]
                )
                back[sample_index] = best_previous
            indices = np.empty(len(guide), dtype=np.int32)
            indices[-1] = int(np.argmin(costs))
            for sample_index in range(len(guide) - 1, 0, -1):
                indices[sample_index - 1] = back[sample_index, indices[sample_index]]
            chosen_offsets = offsets[indices]
            if len(chosen_offsets) >= 5:
                if closed:
                    smooth_core = gaussian_filter1d(
                        chosen_offsets[:-1], sigma=0.8, mode="wrap"
                    )
                    chosen_offsets = np.concatenate((smooth_core, smooth_core[:1]))
                else:
                    chosen_offsets = gaussian_filter1d(
                        chosen_offsets, sigma=0.8, mode="nearest"
                    )
            if any(
                float(np.sqrt(np.mean((chosen_offsets - prior) ** 2))) < 0.75 * step
                for prior in selected_offsets
            ):
                break
            track = guide + chosen_offsets[:, None] * normal
            track[:, 0] = np.clip(track[:, 0], 0.0, ridge.shape[1] - 1.0)
            track[:, 1] = np.clip(track[:, 1], 0.0, ridge.shape[0] - 1.0)
            if closed:
                track[-1] = track[0]
            track_response = _sample_map_bilinear(ridge, track)
            mean_response = float(np.mean(track_response))
            if rank == 0 and mean_response < config.guided_track_min_mean_response:
                break
            if rank > 0 and mean_response < max(
                config.guided_track_min_mean_response,
                0.55 * float(primary_response),
            ):
                break
            if primary_response is None:
                primary_response = mean_response
            selected_offsets.append(chosen_offsets)
            proposals.append(
                {
                    "polyline": track,
                    "ridge_response": track_response,
                    "mean_response": mean_response,
                    "mean_abs_offset_px": float(np.mean(np.abs(chosen_offsets))),
                    "max_abs_offset_px": float(np.max(np.abs(chosen_offsets))),
                    "candidate_rank": rank,
                    "guidance_index": guidance_index,
                    "capacity_family_index": capacity_families[guidance_index],
                    "closed_candidate": closed,
                }
            )
            repulsion += config.guided_track_diversity_penalty * np.exp(
                -0.5
                * (
                    (offsets[None, :] - chosen_offsets[:, None])
                    / max(config.guided_track_diversity_radius_px, 1.0e-6)
                )
                ** 2
            )
    deduplicated, removed = _deduplicate_guided_track_proposals(proposals, config)
    for proposal in deduplicated:
        proposal["deduplicated_proposal_count"] = removed
    return deduplicated


def _endpoint_tangent(fragment: Fragment, endpoint: str) -> np.ndarray:
    points = fragment.polyline
    vector = points[1] - points[0] if endpoint == "start" else points[-2] - points[-1]
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1.0e-12)


def extract_fragment_graph(
    image: np.ndarray,
    view_id: Hashable,
    *,
    config: FragmentExtractionConfig = FragmentExtractionConfig(),
    guidance_polylines: Sequence[np.ndarray] | None = None,
    exclusion_mask: np.ndarray | None = None,
) -> FragmentExtractionResult:
    """Extract anonymous centre-line fragments and apparent contacts.

    ``exclusion_mask`` marks non-specimen pixels such as embedded angle labels,
    scale bars or detector annotations.  Excluded pixels are removed before
    skeletonization and cannot become fragment evidence.  The mask is metadata,
    not a physical visibility decision.
    """

    gray = _as_gray_u8(image)
    normalized, ridge = _ridge_map(gray, config)
    excluded = np.zeros(gray.shape, dtype=bool)
    if exclusion_mask is not None:
        excluded = np.asarray(exclusion_mask, dtype=bool)
        if excluded.shape != gray.shape:
            raise ValueError(
                "exclusion_mask must have the same height and width as image"
            )
        ridge = np.where(excluded, 0.0, ridge)
    guidance = _guidance_mask(
        gray.shape,
        guidance_polylines,
        config.guidance_corridor_radius_px,
    )
    if guidance is not None:
        guidance &= ~excluded
    mask, threshold, guidance_threshold = _ridge_mask(ridge, config, guidance)
    mask &= ~excluded
    skeleton = morphology.skeletonize(mask)
    skeleton = morphology.remove_small_objects(
        skeleton, min_size=int(config.min_component_px), connectivity=2
    )
    traces, node_groups = _trace_pixel_graph(
        skeleton,
        node_merge_radius_px=config.apparent_node_merge_radius_px,
    )
    guided_tracks = _guided_track_proposals(ridge, guidance_polylines, config)

    node_centres = {
        index: np.mean(
            np.asarray([(col, row) for row, col in group], dtype=np.float64),
            axis=0,
        )
        for index, group in enumerate(node_groups)
    }
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    skeleton_width = 2.0 * distance[skeleton]
    median_width = float(np.median(skeleton_width)) if skeleton_width.size else 1.0
    fragments: dict[str, Fragment] = {}
    endpoints_by_node: dict[int, list[tuple[str, str]]] = {}
    kept_traces = []
    for trace in traces:
        rc = trace["pixels"]
        points = np.asarray([(col, row) for row, col in rc], dtype=np.float64)
        start_node = trace["start_node"]
        end_node = trace["end_node"]
        if start_node is not None:
            points[0] = node_centres[start_node]
        if end_node is not None:
            points[-1] = node_centres[end_node]
        if _arc_length(points) < config.min_fragment_length_px:
            continue
        points = _simplify(
            points, config.simplify_tolerance_px, config.resample_spacing_px
        )
        fragment_id = f"v{view_id}_fragment_{len(fragments):04d}"
        local_ridge = _sample_map(ridge, points)
        confidence = np.clip(
            (local_ridge - threshold) / max(1.0 - threshold, 1.0e-6),
            0.05,
            1.0,
        )
        width = np.maximum(1.0, 2.0 * _sample_map(distance, points))
        width_anomaly = np.clip(width / max(median_width, 1.0) - 1.0, 0.0, 1.5)
        overlap = np.clip(
            config.base_overlap_probability
            + config.width_overlap_weight * width_anomaly,
            0.01,
            0.90,
        )
        sigma_normal = np.clip(0.45 + 0.22 * width, 0.65, 3.0)
        sigma_tangent = np.maximum(3.0, 4.0 * sigma_normal)
        fragments[fragment_id] = Fragment(
            fragment_id,
            points,
            confidence=confidence,
            overlap_probability=overlap,
            sigma_normal_px=sigma_normal,
            sigma_tangent_px=sigma_tangent,
        )
        kept_traces.append((fragment_id, start_node, end_node))
        if start_node is not None:
            endpoints_by_node.setdefault(start_node, []).append((fragment_id, "start"))
        if end_node is not None:
            endpoints_by_node.setdefault(end_node, []).append((fragment_id, "end"))

    n_skeleton_fragments_before_merge = len(fragments)
    suppressed_skeleton_fragment_ids: list[str] = []
    if guided_tracks and config.guided_evidence_merge_radius_px > 0.0:
        guided_trees = [
            cKDTree(np.asarray(item["polyline"], dtype=np.float64))
            for item in guided_tracks
        ]
        for fragment_id, fragment in list(fragments.items()):
            nearest = np.minimum.reduce(
                [tree.query(fragment.polyline, k=1)[0] for tree in guided_trees]
            )
            covered = float(np.mean(nearest <= config.guided_evidence_merge_radius_px))
            if covered >= config.guided_evidence_merge_fraction:
                suppressed_skeleton_fragment_ids.append(fragment_id)
                del fragments[fragment_id]
        if suppressed_skeleton_fragment_ids:
            retained = set(fragments)
            endpoints_by_node = {
                node: [item for item in incident if item[0] in retained]
                for node, incident in endpoints_by_node.items()
            }
            endpoints_by_node = {
                node: incident
                for node, incident in endpoints_by_node.items()
                if incident
            }
    n_skeleton_fragments = len(fragments)
    guided_track_fragment_ids = []
    for proposal in guided_tracks:
        points = np.asarray(proposal["polyline"], dtype=np.float64)
        local_ridge = np.asarray(proposal["ridge_response"], dtype=np.float64)
        fragment_id = (
            f"v{view_id}_fragment_"
            f"{n_skeleton_fragments_before_merge + len(guided_track_fragment_ids):04d}"
        )
        confidence = np.clip(0.35 + 0.65 * local_ridge, 0.25, 1.0)
        sigma_normal = np.clip(0.65 + 1.65 * (1.0 - local_ridge), 0.65, 2.30)
        sigma_tangent = np.maximum(3.0, 4.0 * sigma_normal)
        overlap = np.clip(
            config.base_overlap_probability + 0.10 * (1.0 - local_ridge),
            0.01,
            0.35,
        )
        fragments[fragment_id] = Fragment(
            fragment_id,
            points,
            confidence=confidence,
            overlap_probability=overlap,
            sigma_normal_px=sigma_normal,
            sigma_tangent_px=sigma_tangent,
            capacity_family_id=(
                f"v{view_id}_evidence_family_"
                f"{int(proposal['capacity_family_index']):04d}"
            ),
        )
        proposal["fragment_id"] = fragment_id
        guided_track_fragment_ids.append(fragment_id)

    if not fragments:
        return FragmentExtractionResult(
            view_id=view_id,
            fragment_graph=None,
            status="NO_RIDGE_EVIDENCE",
            message="all ridge chains were shorter than the fragment limit",
            normalized=normalized,
            ridge_response=ridge,
            mask=mask,
            skeleton=skeleton,
            diagnostics={
                "ridge_threshold": threshold,
                "guidance_threshold": guidance_threshold,
                "guidance_used": guidance is not None,
                "n_skeleton_fragments": n_skeleton_fragments,
                "n_skeleton_fragments_before_guided_merge": (
                    n_skeleton_fragments_before_merge
                ),
                "n_suppressed_duplicate_skeleton_fragments": len(
                    suppressed_skeleton_fragment_ids
                ),
                "n_guided_track_fragments": len(guided_track_fragment_ids),
                "n_fragments": 0,
            },
        )

    connections: list[FragmentConnection] = []
    apparent_nodes: list[ApparentNode] = []
    for node_index, incident in sorted(endpoints_by_node.items()):
        unique_incident = list(dict.fromkeys(incident))
        degree = len(unique_incident)
        if degree <= 1:
            kind = "endpoint"
        elif degree == 4:
            kind = "four_arm_crossing_candidate"
        elif degree >= 3:
            kind = "branch_candidate"
        else:
            kind = "continuation_candidate"
        node_id = f"v{view_id}_apparent_node_{node_index:04d}"
        apparent_nodes.append(
            ApparentNode(
                node_id=node_id,
                xy=tuple(float(x) for x in node_centres[node_index]),
                incident_fragment_ids=tuple(item[0] for item in unique_incident),
                kind=kind,
            )
        )
        if degree >= 3:
            for fragment_id, _ in unique_incident:
                fragment = fragments[fragment_id]
                boost = config.node_overlap_weight * min(1.0, (degree - 2) / 2.0)
                object.__setattr__(
                    fragment,
                    "overlap_probability",
                    np.clip(fragment.overlap_probability + boost, 0.01, 0.95),
                )
        for left_index, (left_id, left_endpoint) in enumerate(unique_incident):
            for right_id, right_endpoint in unique_incident[left_index + 1 :]:
                if left_id == right_id:
                    continue
                dot = float(
                    np.dot(
                        _endpoint_tangent(fragments[left_id], left_endpoint),
                        _endpoint_tangent(fragments[right_id], right_endpoint),
                    )
                )
                cost = config.transition_turn_weight * max(0.0, 1.0 + dot)
                connections.append(
                    FragmentConnection(
                        left_id,
                        left_endpoint,
                        right_id,
                        right_endpoint,
                        transition_cost=cost,
                        apparent_node_id=node_id,
                    )
                )

    # Ridge thresholding commonly leaves a short low-contrast gap.  Add only
    # local endpoint-to-endpoint proposals; their distance/turn cost is passed
    # to K-best, so a bridged gap remains penalized.
    connected_tokens = {
        frozenset(
            (
                (item.left_fragment_id, item.left_endpoint),
                (item.right_fragment_id, item.right_endpoint),
            )
        )
        for item in connections
    }
    endpoints = []
    for fragment_id, fragment in fragments.items():
        endpoints.extend(
            (
                (fragment_id, "start", fragment.polyline[0]),
                (fragment_id, "end", fragment.polyline[-1]),
            )
        )
    gap_connections = 0
    endpoint_xy = np.asarray([item[2] for item in endpoints], dtype=np.float64)
    nearby_pairs = (
        sorted(cKDTree(endpoint_xy).query_pairs(config.gap_connection_radius_px))
        if len(endpoints) > 1 and config.gap_connection_radius_px > 0.0
        else []
    )
    for left_index, right_index in nearby_pairs:
        left_id, left_endpoint, left_xy = endpoints[left_index]
        right_id, right_endpoint, right_xy = endpoints[right_index]
        if left_id == right_id:
            continue
        token = frozenset(((left_id, left_endpoint), (right_id, right_endpoint)))
        if token in connected_tokens:
            continue
        gap = float(np.linalg.norm(left_xy - right_xy))
        if gap > config.gap_connection_radius_px:
            continue
        dot = float(
            np.dot(
                _endpoint_tangent(fragments[left_id], left_endpoint),
                _endpoint_tangent(fragments[right_id], right_endpoint),
            )
        )
        turn_cost = config.transition_turn_weight * max(0.0, 1.0 + dot)
        connections.append(
            FragmentConnection(
                left_id,
                left_endpoint,
                right_id,
                right_endpoint,
                transition_cost=config.gap_distance_weight * gap + turn_cost,
                apparent_node_id=f"v{view_id}_gap_{gap_connections:04d}",
            )
        )
        connected_tokens.add(token)
        gap_connections += 1

    graph = FragmentGraph(
        view_id=view_id,
        fragments=fragments,
        connections=tuple(connections),
        field_of_view=(0.0, 0.0, float(gray.shape[1] - 1), float(gray.shape[0] - 1)),
    )
    counts = {
        kind: 0
        for kind in (
            "endpoint",
            "continuation_candidate",
            "branch_candidate",
            "four_arm_crossing_candidate",
        )
    }
    for node in apparent_nodes:
        counts[node.kind] = counts.get(node.kind, 0) + 1
    return FragmentExtractionResult(
        view_id=view_id,
        fragment_graph=graph,
        status="SUCCESS",
        message="anonymous ridge fragments extracted; topology remains unresolved",
        normalized=normalized,
        ridge_response=ridge,
        mask=mask,
        skeleton=skeleton,
        apparent_nodes=tuple(apparent_nodes),
        diagnostics={
            "ridge_threshold": threshold,
            "guidance_threshold": guidance_threshold,
            "guidance_used": guidance is not None,
            "extraction_mode": (
                "global_skeleton_plus_continuous_guided_tracks"
                if guidance is not None
                else "global_only"
            ),
            "guidance_skeleton_completion": config.guidance_skeleton_completion,
            "n_mask_pixels": int(np.count_nonzero(mask)),
            "n_skeleton_pixels": int(np.count_nonzero(skeleton)),
            "n_excluded_pixels": int(np.count_nonzero(excluded)),
            "exclusion_mask_used": bool(np.any(excluded)),
            "n_fragments": len(fragments),
            "n_skeleton_fragments": n_skeleton_fragments,
            "n_skeleton_fragments_before_guided_merge": (
                n_skeleton_fragments_before_merge
            ),
            "n_suppressed_duplicate_skeleton_fragments": len(
                suppressed_skeleton_fragment_ids
            ),
            "n_guided_track_fragments": len(guided_track_fragment_ids),
            "guided_track_fragment_ids": guided_track_fragment_ids,
            "guided_track_diagnostics": [
                {
                    key: value
                    for key, value in item.items()
                    if key not in {"polyline", "ridge_response", "guidance_index"}
                }
                for item in guided_tracks
            ],
            "n_connections": len(connections),
            "n_gap_connections": gap_connections,
            "median_ridge_width_px": median_width,
            "apparent_node_counts": counts,
            "identity_policy": "anonymous_evidence_only",
            "guided_track_policy": (
                "image-snapped proposal only; does not independently support "
                "physical identity or topology discovery"
            ),
            "topology_policy": "defer_to_kbest_capacity_and_v2",
            "global_discovery_claim": (
                "only globally thresholded fragments support discovery outside guidance corridors"
            ),
        },
    )


def extract_fragment_graphs(
    images_by_view: Mapping[Hashable, np.ndarray],
    *,
    config: FragmentExtractionConfig = FragmentExtractionConfig(),
    guidance_by_view: Mapping[Hashable, Sequence[np.ndarray]] | None = None,
    exclusion_masks_by_view: Mapping[Hashable, np.ndarray] | None = None,
) -> tuple[dict[Hashable, FragmentGraph], dict[Hashable, FragmentExtractionResult]]:
    """Extract all views and retain per-view failures in diagnostics."""

    graphs = {}
    results = {}
    for view_id in sorted(images_by_view, key=repr):
        result = extract_fragment_graph(
            images_by_view[view_id],
            view_id,
            config=config,
            guidance_polylines=(guidance_by_view or {}).get(view_id),
            exclusion_mask=(exclusion_masks_by_view or {}).get(view_id),
        )
        results[view_id] = result
        if result.fragment_graph is not None:
            graphs[view_id] = result.fragment_graph
    return graphs, results


def render_extraction_overlay(
    image: np.ndarray,
    result: FragmentExtractionResult,
) -> np.ndarray:
    """Return a white, review-oriented extraction overlay (BGR uint8)."""

    gray = _as_gray_u8(image)
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    canvas = cv2.addWeighted(canvas, 0.42, np.full_like(canvas, 255), 0.58, 0.0)
    if result.fragment_graph is not None:
        guided_ids = set(result.diagnostics.get("guided_track_fragment_ids", ()))
        for fragment_id, fragment in result.fragment_graph.fragments.items():
            points = np.rint(fragment.polyline).astype(np.int32).reshape(-1, 1, 2)
            color = (255, 145, 48) if fragment_id in guided_ids else (66, 167, 245)
            thickness = 3 if fragment_id in guided_ids else 1
            cv2.polylines(canvas, [points], False, color, thickness, cv2.LINE_AA)
        for node in result.apparent_nodes:
            xy = tuple(np.rint(node.xy).astype(int))
            color = (67, 160, 69) if node.kind == "endpoint" else (48, 130, 245)
            radius = 4 if node.kind == "endpoint" else 6
            cv2.circle(canvas, xy, radius, color, -1, cv2.LINE_AA)
    title = f"V3 view {result.view_id}: {result.status}"
    cv2.putText(
        canvas,
        title,
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    return canvas


def save_extraction_diagnostics(
    directory: str | Path,
    images_by_view: Mapping[Hashable, np.ndarray],
    results: Mapping[Hashable, FragmentExtractionResult],
) -> None:
    """Write ridge, skeleton and overlay images for visual audit."""

    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    for view_id, result in results.items():
        stem = f"view_{view_id}"
        cv2.imwrite(
            str(output / f"{stem}_ridge.png"),
            np.clip(result.ridge_response * 255, 0, 255).astype(np.uint8),
        )
        cv2.imwrite(
            str(output / f"{stem}_skeleton.png"), result.skeleton.astype(np.uint8) * 255
        )
        cv2.imwrite(
            str(output / f"{stem}_overlay.png"),
            render_extraction_overlay(images_by_view[view_id], result),
        )
