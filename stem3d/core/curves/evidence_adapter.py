"""Consume raw-image evidence with the anonymous fragment graph.

This adapter combines a precomputed evidence map with the graph data
structures and tracing primitives of ``fragment_extraction``.  The output
remains anonymous and is suitable for the K-best/capacity stages.
"""

from __future__ import annotations

from collections.abc import Hashable

import cv2
import numpy as np
from skimage import morphology

from .fragment_extraction import (
    ApparentNode,
    FragmentExtractionConfig,
    FragmentExtractionResult,
    _arc_length,
    _as_gray_u8,
    _endpoint_tangent,
    _sample_map,
    _simplify,
    _trace_pixel_graph,
)
from .image_evidence import RawImageEvidenceResult
from .overlap_assignment import Fragment, FragmentConnection, FragmentGraph


def extract_fragment_graph_from_evidence(
    image: np.ndarray,
    view_id: Hashable,
    evidence: RawImageEvidenceResult,
    *,
    config: FragmentExtractionConfig = FragmentExtractionConfig(),
    exclusion_mask: np.ndarray | None = None,
) -> FragmentExtractionResult:
    """Create an anonymous fragment graph from a precomputed evidence mask."""

    gray = _as_gray_u8(image)
    if evidence.normalized.shape != gray.shape:
        raise ValueError("evidence maps must have the same image shape")
    mask = evidence.candidate_mask.copy()
    excluded = np.zeros(gray.shape, dtype=bool)
    if exclusion_mask is not None:
        excluded = np.asarray(exclusion_mask, dtype=bool)
        if excluded.shape != gray.shape:
            raise ValueError("exclusion_mask must have the same image shape")
        mask &= ~excluded
    skeleton = morphology.skeletonize(mask)
    skeleton = morphology.remove_small_objects(
        skeleton, min_size=int(config.min_component_px), connectivity=2
    )
    traces, node_groups = _trace_pixel_graph(
        skeleton, node_merge_radius_px=config.apparent_node_merge_radius_px
    )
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
    threshold = float(evidence.diagnostics.get("global_high_threshold", 0.0))
    fragments: dict[str, Fragment] = {}
    endpoints_by_node: dict[int, list[tuple[str, str]]] = {}
    for trace in traces:
        points = np.asarray(
            [(col, row) for row, col in trace["pixels"]], dtype=np.float64
        )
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
        local_ridge = _sample_map(evidence.fused_response, points)
        confidence = np.clip(
            (local_ridge - threshold) / max(1.0 - threshold, 1.0e-6), 0.05, 1.0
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
        fragment_id = f"v{view_id}_evidence_fragment_{len(fragments):04d}"
        fragments[fragment_id] = Fragment(
            fragment_id,
            points,
            confidence=confidence,
            overlap_probability=overlap,
            sigma_normal_px=sigma_normal,
            sigma_tangent_px=sigma_tangent,
        )
        if start_node is not None:
            endpoints_by_node.setdefault(start_node, []).append((fragment_id, "start"))
        if end_node is not None:
            endpoints_by_node.setdefault(end_node, []).append((fragment_id, "end"))

    if not fragments:
        return FragmentExtractionResult(
            view_id=view_id,
            fragment_graph=None,
            status="NO_RIDGE_EVIDENCE",
            message="raw-image evidence mask produced no eligible anonymous fragments",
            normalized=evidence.normalized,
            ridge_response=evidence.fused_response,
            mask=mask,
            skeleton=skeleton,
            diagnostics={
                "evidence_backend": evidence.diagnostics.get("backend"),
                "n_evidence_components": evidence.n_components,
                "n_fragments": 0,
                "identity_policy": "anonymous_evidence_only",
            },
        )

    connections: list[FragmentConnection] = []
    apparent_nodes: list[ApparentNode] = []
    for node_index, incident in sorted(endpoints_by_node.items()):
        unique_incident = list(dict.fromkeys(incident))
        degree = len(unique_incident)
        kind = (
            "endpoint"
            if degree <= 1
            else "four_arm_crossing_candidate"
            if degree == 4
            else "branch_candidate"
            if degree >= 3
            else "continuation_candidate"
        )
        node_id = f"v{view_id}_evidence_apparent_node_{node_index:04d}"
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
                boost = config.node_overlap_weight * min(1.0, (degree - 2) / 2.0)
                object.__setattr__(
                    fragments[fragment_id],
                    "overlap_probability",
                    np.clip(
                        fragments[fragment_id].overlap_probability + boost, 0.01, 0.95
                    ),
                )
        for left_index, (left_id, left_endpoint) in enumerate(unique_incident):
            for right_id, right_endpoint in unique_incident[left_index + 1 :]:
                dot = float(
                    np.dot(
                        _endpoint_tangent(fragments[left_id], left_endpoint),
                        _endpoint_tangent(fragments[right_id], right_endpoint),
                    )
                )
                connections.append(
                    FragmentConnection(
                        left_id,
                        left_endpoint,
                        right_id,
                        right_endpoint,
                        transition_cost=config.transition_turn_weight
                        * max(0.0, 1.0 + dot),
                        apparent_node_id=node_id,
                    )
                )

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
        message="raw-image evidence consumed as anonymous ridge fragments",
        normalized=evidence.normalized,
        ridge_response=evidence.fused_response,
        mask=mask,
        skeleton=skeleton,
        apparent_nodes=tuple(apparent_nodes),
        diagnostics={
            "evidence_backend": evidence.diagnostics.get("backend"),
            "n_evidence_components": evidence.n_components,
            "n_mask_pixels": int(np.count_nonzero(mask)),
            "n_skeleton_pixels": int(np.count_nonzero(skeleton)),
            "n_excluded_pixels": int(np.count_nonzero(excluded)),
            "exclusion_mask_used": bool(np.any(excluded)),
            "n_fragments": len(fragments),
            "n_connections": len(connections),
            "median_ridge_width_px": median_width,
            "apparent_node_counts": counts,
            "identity_policy": "anonymous_evidence_only",
            "topology_policy": "defer_to_kbest_capacity_and_v2",
            "evidence_policy": "high-recall image candidate; no physical identity claim",
        },
    )


__all__ = ["extract_fragment_graph_from_evidence"]
