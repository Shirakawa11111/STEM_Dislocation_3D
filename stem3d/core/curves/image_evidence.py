"""Raw-image evidence extraction for Mo BF-STEM.

The anonymous fragment extractor in :mod:`fragment_extraction` is conservative
and uses a global Sato threshold, which can under-recall broad, low-contrast
dislocation traces in the Mo frames.  This module adds an opt-in image-domain
front end:

* robust percentile normalization and a small Gaussian prefilter suppress the
  atomic-lattice texture without changing the native pixel grid;
* a broad multi-scale Frangi response captures line-like dark contrast;
* a locally normalized dark residual recovers traces whose contrast changes
  across the field of view;
* tile-wise hysteresis and a line-support component filter preserve connected
  candidates while rejecting isolated texture specks.

The result is anonymous image evidence.  It does not assign a physical
dislocation, a Burgers vector, or a topology.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage import filters, measure, morphology


@dataclass(frozen=True)
class RawImageEvidenceConfig:
    """Configuration for the Mo raw-image evidence front end."""

    polarity: str = "dark"
    prefilter_sigma_px: float = 1.2
    background_sigma_px: float = 24.0
    noise_sigma_px: float = 18.0
    ridge_sigmas_px: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
    global_quantile: float = 0.985
    tile_quantile: float = 0.985
    tile_size_px: int = 128
    tile_stride_px: int = 64
    hysteresis_low_ratio: float = 0.52
    local_response_weight: float = 0.35
    min_component_area_px: int = 24
    min_skeleton_px: int = 10
    minimum_mean_response: float = 0.18
    closing_radius_px: int = 1
    border_margin_px: int = 4

    def __post_init__(self) -> None:
        if self.polarity not in {"dark", "bright", "both"}:
            raise ValueError("polarity must be dark, bright or both")
        if self.prefilter_sigma_px < 0.0:
            raise ValueError("prefilter sigma must be nonnegative")
        if self.background_sigma_px <= 2.0:
            raise ValueError("background sigma must exceed two pixels")
        if self.noise_sigma_px <= 0.0:
            raise ValueError("noise sigma must be positive")
        if not self.ridge_sigmas_px or min(self.ridge_sigmas_px) <= 0.0:
            raise ValueError("ridge sigmas must be positive")
        for name, value in (
            ("global_quantile", self.global_quantile),
            ("tile_quantile", self.tile_quantile),
        ):
            if not 0.5 < value < 1.0:
                raise ValueError(f"{name} must lie in (0.5, 1)")
        if self.tile_size_px < 16 or self.tile_stride_px < 1:
            raise ValueError("tile dimensions are too small")
        if not 0.0 < self.hysteresis_low_ratio <= 1.0:
            raise ValueError("hysteresis_low_ratio must lie in (0, 1]")
        if self.local_response_weight < 0.0:
            raise ValueError("local response weight must be nonnegative")
        if self.min_component_area_px < 2 or self.min_skeleton_px < 2:
            raise ValueError("component limits must be at least two")
        if self.minimum_mean_response < 0.0:
            raise ValueError("minimum mean response must be nonnegative")
        if self.closing_radius_px < 0 or self.border_margin_px < 0:
            raise ValueError("morphology margins must be nonnegative")


@dataclass(frozen=True)
class EvidenceComponent:
    """A connected image candidate without an assigned physical identity."""

    component_id: int
    bbox_xyxy: tuple[int, int, int, int]
    area_px: int
    skeleton_px: int
    mean_response: float
    max_response: float
    line_support: float
    touches_border: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "component_id": self.component_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "area_px": self.area_px,
            "skeleton_px": self.skeleton_px,
            "mean_response": self.mean_response,
            "max_response": self.max_response,
            "line_support": self.line_support,
            "touches_border": self.touches_border,
        }


@dataclass
class RawImageEvidenceResult:
    """Native-grid image evidence and review diagnostics."""

    normalized: np.ndarray
    background: np.ndarray
    local_dark_response: np.ndarray
    ridge_response: np.ndarray
    fused_response: np.ndarray
    candidate_mask: np.ndarray
    components: tuple[EvidenceComponent, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shape = self.normalized.shape
        arrays = (
            self.background,
            self.local_dark_response,
            self.ridge_response,
            self.fused_response,
            self.candidate_mask,
        )
        if any(array.shape != shape for array in arrays):
            raise ValueError("all evidence maps must share the image shape")
        if self.candidate_mask.dtype != bool:
            raise ValueError("candidate_mask must be boolean")

    @property
    def n_components(self) -> int:
        return len(self.components)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "osm-cgi-raw-image-evidence-result-v1",
            "shape": list(self.normalized.shape),
            "n_candidate_pixels": int(np.count_nonzero(self.candidate_mask)),
            "n_components": self.n_components,
            "components": [item.to_dict() for item in self.components],
            "diagnostics": _json_safe(self.diagnostics),
            "information_scope": "native_grayscale_pixels_and_fixed_image_evidence_config_only",
            "identity_policy": "anonymous_evidence_only",
        }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    return str(value)


def _gray_normalized(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[2] == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
        elif array.shape[2] == 3:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("color image must have three or four channels")
    if array.ndim != 2:
        raise ValueError("STEM image must be a 2-D gray or color array")
    values = np.asarray(array, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("image has no finite pixels")
    lo, hi = np.percentile(finite, (0.5, 99.5))
    if hi <= lo + 1.0e-12:
        return np.zeros(values.shape, dtype=np.float64)
    values = np.nan_to_num(values, nan=lo, posinf=hi, neginf=lo)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _normalize_positive(values: np.ndarray) -> np.ndarray:
    response = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0)
    response = np.maximum(response, 0.0)
    positive = response[response > 0.0]
    if positive.size == 0:
        return np.zeros_like(response)
    scale = float(np.percentile(positive, 99.5))
    if scale <= 1.0e-12:
        scale = float(np.max(positive))
    return np.clip(response / max(scale, 1.0e-12), 0.0, 1.0)


def _frangi(normalized: np.ndarray, config: RawImageEvidenceConfig) -> np.ndarray:
    responses = []
    polarities = (
        ("dark",)
        if config.polarity == "dark"
        else ("bright",)
        if config.polarity == "bright"
        else ("dark", "bright")
    )
    for polarity in polarities:
        try:
            response = filters.frangi(
                normalized,
                sigmas=config.ridge_sigmas_px,
                black_ridges=polarity == "dark",
                mode="reflect",
            )
        except TypeError:  # older scikit-image without ``mode``
            response = filters.frangi(
                normalized,
                sigmas=config.ridge_sigmas_px,
                black_ridges=polarity == "dark",
            )
        responses.append(_normalize_positive(response))
    return np.maximum.reduce(responses)


def _local_polarity_response(
    smoothed: np.ndarray,
    background: np.ndarray,
    config: RawImageEvidenceConfig,
) -> np.ndarray:
    noise = np.sqrt(
        np.maximum(
            gaussian_filter((smoothed - background) ** 2, config.noise_sigma_px),
            1.0e-8,
        )
    )
    signed = (background - smoothed) / (noise + 0.01)
    responses = []
    if config.polarity in {"dark", "both"}:
        responses.append(np.maximum(signed, 0.0))
    if config.polarity in {"bright", "both"}:
        responses.append(np.maximum(-signed, 0.0))
    return _normalize_positive(np.maximum.reduce(responses))


def _tile_hysteresis_mask(
    fused: np.ndarray, config: RawImageEvidenceConfig
) -> tuple[np.ndarray, float, float]:
    positive = fused[fused > 0.0]
    if positive.size < 8:
        return np.zeros(fused.shape, dtype=bool), math.inf, math.inf
    global_high = float(np.quantile(positive, config.global_quantile))
    global_low = global_high * config.hysteresis_low_ratio
    high_map = np.full(fused.shape, global_high, dtype=np.float64)
    low_map = np.full(fused.shape, global_low, dtype=np.float64)
    size = int(config.tile_size_px)
    stride = int(config.tile_stride_px)
    height, width = fused.shape
    for y in range(0, height, stride):
        for x in range(0, width, stride):
            patch = fused[y : min(y + size, height), x : min(x + size, width)]
            tile_positive = patch[patch > 0.0]
            if tile_positive.size < 8:
                continue
            tile_high = float(np.quantile(tile_positive, config.tile_quantile))
            # Local adaptation may lower the global threshold, but never to a
            # value that would turn the atomic texture into a foreground mask.
            tile_high = max(tile_high, 0.70 * global_high)
            tile_low = tile_high * config.hysteresis_low_ratio
            high_map[y : min(y + size, height), x : min(x + size, width)] = np.minimum(
                high_map[y : min(y + size, height), x : min(x + size, width)],
                tile_high,
            )
            low_map[y : min(y + size, height), x : min(x + size, width)] = np.minimum(
                low_map[y : min(y + size, height), x : min(x + size, width)],
                tile_low,
            )
    high = fused >= high_map
    low = fused >= low_map
    # Hysteresis keeps weak pixels only when connected to a high-confidence
    # ridge seed.  This bridges contrast changes without inventing a line.
    if np.any(high):
        mask = (
            morphology.reconstruction(
                high.astype(np.uint8), low.astype(np.uint8), method="dilation"
            )
            > 0
        )
    else:
        mask = np.zeros(fused.shape, dtype=bool)
    return mask, global_high, global_low


def _filter_line_components(
    mask: np.ndarray,
    fused: np.ndarray,
    config: RawImageEvidenceConfig,
) -> tuple[np.ndarray, tuple[EvidenceComponent, ...]]:
    labels = measure.label(mask, connectivity=2)
    keep = np.zeros(mask.shape, dtype=bool)
    components: list[EvidenceComponent] = []
    height, width = mask.shape
    for region in measure.regionprops(labels, intensity_image=fused):
        component_mask = labels[region.slice] == region.label
        skeleton = morphology.skeletonize(component_mask)
        area = int(region.area)
        skeleton_px = int(np.count_nonzero(skeleton))
        values = fused[region.slice][component_mask]
        mean_response = float(np.mean(values)) if values.size else 0.0
        max_response = float(np.max(values)) if values.size else 0.0
        line_support = (
            float(np.mean(values >= config.minimum_mean_response))
            if values.size
            else 0.0
        )
        min_row, min_col, max_row, max_col = region.bbox
        touches_border = (
            min_row == 0 or min_col == 0 or max_row == height or max_col == width
        )
        item = EvidenceComponent(
            component_id=int(region.label),
            bbox_xyxy=(int(min_col), int(min_row), int(max_col), int(max_row)),
            area_px=area,
            skeleton_px=skeleton_px,
            mean_response=mean_response,
            max_response=max_response,
            line_support=line_support,
            touches_border=touches_border,
        )
        # A loop can be compact, so use skeleton length rather than an
        # elongation-only test. Border candidates are retained for review but
        # are not given special physical meaning.
        accepted = (
            area >= config.min_component_area_px
            and skeleton_px >= config.min_skeleton_px
            and mean_response >= config.minimum_mean_response
        )
        if accepted:
            keep[region.slice] |= component_mask
            components.append(item)
    components.sort(key=lambda item: (-item.skeleton_px, item.component_id))
    return keep, tuple(components)


def build_raw_image_evidence(
    image: np.ndarray,
    *,
    config: RawImageEvidenceConfig = RawImageEvidenceConfig(),
) -> RawImageEvidenceResult:
    """Build native-pixel anonymous evidence maps for a raw STEM image."""

    normalized = _gray_normalized(image)
    smoothed = (
        gaussian_filter(normalized, config.prefilter_sigma_px)
        if config.prefilter_sigma_px > 0.0
        else normalized
    )
    background = gaussian_filter(smoothed, config.background_sigma_px)
    local_dark = _local_polarity_response(smoothed, background, config)
    ridge = _frangi(smoothed, config)
    fused = np.maximum(ridge, config.local_response_weight * local_dark)
    fused = np.clip(fused, 0.0, 1.0)
    mask, global_high, global_low = _tile_hysteresis_mask(fused, config)
    if config.closing_radius_px > 0:
        mask = morphology.binary_closing(
            mask, morphology.disk(int(config.closing_radius_px))
        )
    if config.border_margin_px > 0 and min(mask.shape) > 2 * config.border_margin_px:
        margin = int(config.border_margin_px)
        mask[:margin] = False
        mask[-margin:] = False
        mask[:, :margin] = False
        mask[:, -margin:] = False
    mask = morphology.remove_small_objects(
        mask, min_size=int(config.min_component_area_px), connectivity=2
    )
    filtered, components = _filter_line_components(mask, fused, config)
    diagnostics = {
        "backend": "frangi_local_tile_hysteresis_v1",
        "polarity": config.polarity,
        "global_high_threshold": global_high,
        "global_low_threshold": global_low,
        "n_candidate_pixels_before_component_filter": int(np.count_nonzero(mask)),
        "n_candidate_pixels": int(np.count_nonzero(filtered)),
        "n_components": len(components),
        "config": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in config.__dict__.items()
        },
        "claim_boundary": (
            "Image-domain candidates only; no physical identity, topology or "
            "3-D reconstruction claim is made by this stage."
        ),
    }
    return RawImageEvidenceResult(
        normalized=normalized,
        background=background,
        local_dark_response=local_dark,
        ridge_response=ridge,
        fused_response=fused,
        candidate_mask=filtered,
        components=components,
        diagnostics=diagnostics,
    )


__all__ = [
    "EvidenceComponent",
    "RawImageEvidenceConfig",
    "RawImageEvidenceResult",
    "build_raw_image_evidence",
]
