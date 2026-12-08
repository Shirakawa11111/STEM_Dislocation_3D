"""Class-free image-to-fragment adapter for blind reconstruction inputs.

The adapter works on the image side only: it creates per-view anonymous
``FragmentGraph`` objects and does not assign edges, infer physical nodes,
read a defect class, or receive guidance/truth.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .fragment_extraction import (
    FragmentExtractionConfig,
    FragmentExtractionResult,
    extract_fragment_graphs,
)
from .overlap_assignment import FragmentGraph


@dataclass(frozen=True)
class AnonymousFragmentDetectorResult:
    """Anonymous extraction output with per-view failures retained."""

    fragment_graphs: Mapping[Hashable, FragmentGraph]
    view_results: Mapping[Hashable, FragmentExtractionResult]
    input_view_ids: tuple[Hashable, ...]
    config: FragmentExtractionConfig
    truth_accessed: bool = False
    class_accessed: bool = False
    guidance_used: bool = False

    def __post_init__(self) -> None:
        if tuple(self.input_view_ids) != tuple(self.view_results):
            raise ValueError("input_view_ids must preserve detector result view order")
        if set(self.fragment_graphs) - set(self.input_view_ids):
            raise ValueError("fragment graph output contains an unknown view")
        if self.truth_accessed or self.class_accessed or self.guidance_used:
            raise ValueError("anonymous detector output reports forbidden access")

    @property
    def n_successful_views(self) -> int:
        return len(self.fragment_graphs)

    @property
    def n_fragments(self) -> int:
        return sum(len(graph.fragments) for graph in self.fragment_graphs.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "osm-cgi-anonymous-fragment-detector-result-v1",
            "input_view_ids": list(self.input_view_ids),
            "n_input_views": len(self.input_view_ids),
            "n_successful_views": self.n_successful_views,
            "n_fragments": self.n_fragments,
            "fragment_graphs": [
                self.fragment_graphs[key].to_dict()
                for key in sorted(self.fragment_graphs, key=repr)
            ],
            "view_results": [
                self.view_results[key].to_dict()
                for key in sorted(self.view_results, key=repr)
            ],
            "config": _config_to_dict(self.config),
            "truth_accessed": False,
            "class_accessed": False,
            "guidance_used": False,
            "information_scope": "grayscale_image_pixels_and_fixed_extraction_config_only",
        }


def _config_to_dict(config: FragmentExtractionConfig) -> dict[str, Any]:
    output = {}
    for key, value in config.__dict__.items():
        if isinstance(value, tuple):
            output[key] = list(value)
        elif isinstance(value, (int, float, str, bool)) or value is None:
            output[key] = value
        else:
            output[key] = str(value)
    return output


def _validate_images(
    images_by_view: Mapping[Hashable, Any],
) -> dict[Hashable, np.ndarray]:
    if not images_by_view:
        raise ValueError("at least one anonymous detector view is required")
    output: dict[Hashable, np.ndarray] = {}
    shapes = set()
    for view_id, raw in images_by_view.items():
        image = np.asarray(raw)
        if image.ndim not in (2, 3):
            raise ValueError(f"view {view_id!r} image must be 2-D or 3-D color array")
        if image.ndim == 3 and image.shape[2] not in (3, 4):
            raise ValueError(f"view {view_id!r} color image must have 3 or 4 channels")
        if image.shape[0] < 8 or image.shape[1] < 8:
            raise ValueError(f"view {view_id!r} image is too small")
        if not np.all(np.isfinite(image)):
            raise ValueError(f"view {view_id!r} image contains non-finite pixels")
        output[view_id] = image
        shapes.add(tuple(image.shape[:2]))
    if len(shapes) != 1:
        raise ValueError("anonymous detector requires equal image-plane shapes")
    return output


def extract_anonymous_fragments(
    images_by_view: Mapping[Hashable, Any],
    *,
    config: FragmentExtractionConfig = FragmentExtractionConfig(),
) -> AnonymousFragmentDetectorResult:
    """Extract anonymous fragment graphs from images without topology guidance."""

    images = _validate_images(images_by_view)
    # No guidance argument is exposed: a blind detector does not use
    # candidate geometry, labels, truth or an already selected path.
    graphs, results = extract_fragment_graphs(
        images,
        config=config,
        guidance_by_view=None,
        exclusion_masks_by_view=None,
    )
    return AnonymousFragmentDetectorResult(
        fragment_graphs=graphs,
        view_results=results,
        input_view_ids=tuple(images),
        config=config,
    )


__all__ = [
    "AnonymousFragmentDetectorResult",
    "extract_anonymous_fragments",
]
