"""Validation tools for fixed-topology continuous dislocation-curve graphs.

The module separates *rendering truth* from *fitting evidence*.  Synthetic
3-D graphs are first rendered as noisy grayscale TEM/STEM-like images.  The
reconstruction methods receive only centre-lines extracted from those images,
not the noise-free projected truth arrays.

The module provides:

* fixed-topology Y, T, tree and periodic-loop phantoms;
* orthographic limited-tilt rendering with dark Gaussian lines, background
  texture, noise and optional local invisibility;
* blind image-level centre-line extraction;
* B2 fixed-index, an E1-style tilt-axis relative-arc reproduction, C-N matched
  no-sharing, C-V fixed-visibility and full latent-visibility/shared-node
  reconstruction interfaces;
* node, edge symmetric-distance, HD95, length and junction-gap metrics;
* strict leave-one-view-out scoring with a data-access audit; and
* conditional Gaussian plug-in 68/95 % Monte-Carlo coverage.

The full/C-N/C-V methods use :mod:`continuous_curve_graph` when it is
available.  A deterministic local fallback allows the isolation and metric
logic to be exercised independently of the production solver.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import statistics
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from pathlib import Path
from typing import (
    Any,
)

import cv2
import numpy as np

try:
    from skimage.morphology import remove_small_objects, skeletonize
except Exception:  # pragma: no cover - exercised only in minimal installations
    remove_small_objects = None
    skeletonize = None


Array = np.ndarray
Interval = tuple[float, float]


# ---------------------------------------------------------------------------
# Geometry and data contracts
# ---------------------------------------------------------------------------


def make_rotation_matrix(tilt_deg: float, phi_deg: float = 0.0) -> Array:
    """Return the world-to-view Rodrigues rotation for an in-plane tilt axis."""
    theta = math.radians(float(tilt_deg))
    phi = math.radians(float(phi_deg))
    axis = np.array([math.cos(phi), math.sin(phi), 0.0], dtype=np.float64)
    K = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    eye = np.eye(3, dtype=np.float64)
    return eye + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def project_orthographic(
    points3d: Array,
    tilt_deg: float,
    phi_deg: float = 0.0,
    affine: Array | None = None,
    translation: Array | None = None,
) -> Array:
    """Project ``(N,3)`` points into centred image coordinates."""
    pts = np.asarray(points3d, dtype=np.float64)
    R = make_rotation_matrix(tilt_deg, phi_deg)
    xy = (R @ pts.T).T[:, :2]
    F = (
        np.eye(2, dtype=np.float64)
        if affine is None
        else np.asarray(affine, dtype=np.float64)
    )
    t = (
        np.zeros(2, dtype=np.float64)
        if translation is None
        else np.asarray(translation, dtype=np.float64)
    )
    return (F @ xy.T).T + t


@dataclass(frozen=True)
class TruthNode:
    node_id: str
    xyz: Array
    kind: str = "endpoint"


@dataclass(frozen=True)
class TruthEdge:
    edge_id: str
    start_node_id: str
    end_node_id: str
    points3d: Array
    periodic: bool = False


@dataclass(frozen=True)
class TruthGraph:
    nodes: Mapping[str, TruthNode]
    edges: Mapping[str, TruthEdge]
    topology_kind: str
    reference_view_id: int = 0
    topology_version: str = "1.0-fixed"


@dataclass
class ValidationView:
    """One rendered view.

    ``tilt_deg``/``phi_deg`` are the nominal metadata available to fitting.
    ``true_*`` and ``true_affine``/``true_translation`` are used only by the
    renderer and truth-side diagnostics and are not passed to fitting methods.
    """

    view_id: int
    tilt_deg: float
    phi_deg: float
    image: Array
    image_center_xy: Array
    pixel_scale: float = 1.0
    true_tilt_deg: float | None = None
    true_phi_deg: float | None = None
    true_affine: Array = field(default_factory=lambda: np.eye(2, dtype=np.float64))
    true_translation: Array = field(
        default_factory=lambda: np.zeros(2, dtype=np.float64)
    )
    missing_intervals_by_edge: Mapping[str, tuple[Interval, ...]] = field(
        default_factory=dict
    )
    external_calibration_observations: tuple[ExternalCalibrationObservation, ...] = ()

    def pixels_to_observation(self, xy_pixels: Array) -> Array:
        xy = np.asarray(xy_pixels, dtype=np.float64)
        return (xy - self.image_center_xy[None, :]) / float(self.pixel_scale)

    def observation_to_pixels(self, xy: Array) -> Array:
        arr = np.asarray(xy, dtype=np.float64)
        return self.image_center_xy[None, :] + float(self.pixel_scale) * arr


@dataclass(frozen=True)
class FitViewMetadata:
    """Sanitised fitting interface with no pixels or renderer truth fields."""

    view_id: int
    tilt_deg: float
    phi_deg: float
    image_center_xy: Array
    pixel_scale: float = 1.0
    external_calibration_observations: tuple[ExternalCalibrationObservation, ...] = ()

    def pixels_to_observation(self, xy_pixels: Array) -> Array:
        xy = np.asarray(xy_pixels, dtype=np.float64)
        return (xy - self.image_center_xy[None, :]) / float(self.pixel_scale)


@dataclass(frozen=True)
class ExtractionConfig:
    response_sigma_px: float = 5.0
    threshold_mad: float = 2.25
    close_radius_px: int = 3
    min_component_px: int = 10
    min_branch_length_px: int = 8
    smoothing_window: int = 5
    output_points: int = 48
    presence_response_low_ratio: float = 0.45
    presence_response_high_ratio: float = 1.0


@dataclass
class ExtractedView:
    view_id: int
    polylines_by_edge: dict[str, Array]
    visible_intervals_by_edge: dict[str, tuple[Interval, ...]]
    confidence_by_edge: dict[str, float]
    presence_by_edge: dict[str, Array]
    threshold: float
    source: str = "blind_grayscale_extraction"


@dataclass(frozen=True)
class ExternalCalibrationObservation:
    """Known reference-frame fiducial, independent of the target network."""

    point3d: Array
    xy: Array
    sigma_px: float = 0.15
    confidence: float = 1.0


def _sanitised_fit_views(
    views: Mapping[int, ValidationView],
    training_view_ids: Sequence[int],
) -> dict[int, FitViewMetadata]:
    """Expose nominal metadata and training-only external fiducials."""

    training = {int(view_id) for view_id in training_view_ids}
    return {
        int(view_id): FitViewMetadata(
            view_id=int(view.view_id),
            tilt_deg=float(view.tilt_deg),
            phi_deg=float(view.phi_deg),
            image_center_xy=np.asarray(view.image_center_xy, dtype=np.float64).copy(),
            pixel_scale=float(view.pixel_scale),
            external_calibration_observations=(
                tuple(view.external_calibration_observations)
                if int(view_id) in training
                else ()
            ),
        )
        for view_id, view in views.items()
    }


@dataclass
class BlindImageCase:
    """A rendered case with lazy, auditable extraction of view evidence."""

    case_id: str
    truth: TruthGraph
    views: dict[int, ValidationView]
    extraction_config: ExtractionConfig = field(default_factory=ExtractionConfig)
    render_condition: Mapping[str, Any] = field(default_factory=dict)
    access_log: list[dict[str, Any]] = field(default_factory=list)
    _extraction_cache: dict[int, ExtractedView] = field(
        default_factory=dict, repr=False
    )

    def observations(
        self,
        view_ids: Iterable[int],
        *,
        stage: str,
        use_cache: bool = True,
    ) -> dict[int, ExtractedView]:
        """Extract requested views and record exactly when each image was read."""
        out: dict[int, ExtractedView] = {}
        for view_id in view_ids:
            vid = int(view_id)
            if vid not in self.views:
                raise KeyError(f"unknown view_id {vid}")
            self.access_log.append({"stage": stage, "view_id": vid})
            if use_cache and vid in self._extraction_cache:
                out[vid] = self._extraction_cache[vid]
                continue
            extracted = extract_centerlines_from_image(
                self.views[vid].image,
                topology_kind=self.truth.topology_kind,
                edge_ids=tuple(self.truth.edges),
                config=self.extraction_config,
            )
            extracted.view_id = vid
            if use_cache:
                self._extraction_cache[vid] = extracted
            out[vid] = extracted
        return out


@dataclass(frozen=True)
class ReconstructionConfig:
    n_curve_samples: int = 36
    observation_sigma_px: float = 0.75
    # The edge-view data term is a fixed-envelope average.  This is the
    # normalized equivalent of 0.08 on an unnormalised 32-sample loss.
    smoothness: float = 2.5e-3
    huber_delta: float = 2.0
    max_outer_iterations: int = 8
    correspondence_samples: int = 32
    infer_visibility: bool = True
    visibility_occlusion_penalty: float = 3.0
    visibility_prior_penalty: float = 1.0
    visibility_switch_penalty: float = 0.15
    visibility_min_fraction: float = 0.25
    visibility_min_samples: int = 4
    condition_threshold: float = 1.0e10
    calibrate: bool = False
    allow_target_driven_calibration: bool = False
    calibration_max_directional_prior_fraction: float = 0.5
    calibration_correspondence_stability_tol: float = 0.02
    prefer_production_solver: bool = True
    random_seed: int = 0

    def frozen_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class ReconstructionResult:
    method: str
    nodes3d: dict[str, Array]
    edges3d: dict[str, Array]
    edge_covariances: dict[str, Array]
    node_covariances: dict[str, Array]
    train_view_ids: tuple[int, ...]
    reference_view_id: int
    calibration: dict[int, dict[str, Any]] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"


@dataclass(frozen=True)
class FixedTopology:
    """Topology-only fitting contract; it contains no truth coordinates."""

    node_kinds: Mapping[str, str]
    edge_nodes: Mapping[str, tuple[str, str]]
    periodic_edges: tuple[str, ...]
    topology_kind: str
    reference_view_id: int
    topology_version: str = "1.0-fixed"


def topology_only(truth: TruthGraph) -> FixedTopology:
    return FixedTopology(
        node_kinds={nid: node.kind for nid, node in truth.nodes.items()},
        edge_nodes={
            eid: (edge.start_node_id, edge.end_node_id)
            for eid, edge in truth.edges.items()
        },
        periodic_edges=tuple(eid for eid, edge in truth.edges.items() if edge.periodic),
        topology_kind=truth.topology_kind,
        reference_view_id=truth.reference_view_id,
        topology_version=truth.topology_version,
    )


@dataclass(frozen=True)
class LeaveOneViewOutAudit:
    held_out_view_id: int
    # Backward-compatible name for image/evidence-bearing fit views.
    fit_view_ids: tuple[int, ...]
    metadata_view_ids: tuple[int, ...]
    calibration_view_ids: tuple[int, ...]
    external_calibration_view_ids: tuple[int, ...]
    target_driven_calibration_view_ids: tuple[int, ...]
    calibration_view_ids_definition: str
    hyperparameter_view_ids: tuple[int, ...]
    config_hash_before_holdout_access: str
    fit_contract_hash_before_holdout_access: str
    fit_contract_components: Mapping[str, Any]
    access_log: tuple[tuple[str, int], ...]
    held_out_truth_access_stage: str
    pre_call_held_out_access_detected: bool
    isolation_scope: str


@dataclass
class LeaveOneViewOutResult:
    reconstruction: ReconstructionResult
    held_out_metrics: dict[str, Any]
    audit: LeaveOneViewOutAudit


# ---------------------------------------------------------------------------
# Fixed-topology 3-D truth
# ---------------------------------------------------------------------------


def _curved_segment(p0: Array, p1: Array, bend: Array, n: int) -> Array:
    """Quadratic Bezier segment with exact endpoints."""
    t = np.linspace(0.0, 1.0, int(n), dtype=np.float64)
    control = 0.5 * (np.asarray(p0) + np.asarray(p1)) + np.asarray(bend)
    return (
        ((1.0 - t) ** 2)[:, None] * p0[None, :]
        + (2.0 * (1.0 - t) * t)[:, None] * control[None, :]
        + (t**2)[:, None] * p1[None, :]
    )


def generate_truth_graph(
    topology: str = "y",
    *,
    n_points_per_edge: int = 80,
    reference_view_id: int = 0,
) -> TruthGraph:
    """Generate a deterministic Y, T, two-junction tree or periodic loop."""
    kind = topology.lower().replace("-", "_")
    n = max(16, int(n_points_per_edge))

    if kind in {"y", "t"}:
        junction = np.array([0.0, 0.0, 4.0])
        if kind == "y":
            # Edge IDs follow increasing image-plane polar angle at 0 degrees:
            # e0=up, e1=down-right, e2=down-left.  This gives the blind
            # extractor a geometry-free, deterministic identity convention.
            endpoints = [
                np.array([0.0, -35.0, 18.0]),
                np.array([34.0, 27.0, 10.0]),
                np.array([-34.0, 27.0, -8.0]),
            ]
            bends = [
                np.array([5.0, -2.0, 4.0]),
                np.array([0.0, 5.0, -5.0]),
                np.array([0.0, 5.0, 5.0]),
            ]
        else:
            endpoints = [
                np.array([0.0, -36.0, 15.0]),
                np.array([36.0, 1.0, 8.0]),
                np.array([-36.0, 1.0, -7.0]),
            ]
            bends = [
                np.array([4.0, 0.0, 2.0]),
                np.array([0.0, 4.0, -4.0]),
                np.array([0.0, -4.0, 4.0]),
            ]
        nodes: dict[str, TruthNode] = {
            "j0": TruthNode("j0", junction, "junction"),
        }
        edges: dict[str, TruthEdge] = {}
        for idx, (endpoint, bend) in enumerate(zip(endpoints, bends)):
            nid = f"n{idx}"
            eid = f"e{idx}"
            nodes[nid] = TruthNode(nid, endpoint, "endpoint")
            edges[eid] = TruthEdge(
                eid, "j0", nid, _curved_segment(junction, endpoint, bend, n)
            )
        return TruthGraph(nodes, edges, kind, reference_view_id)

    if kind == "tree":
        xyz = {
            "j0": np.array([0.0, -12.0, 1.0]),
            "j1": np.array([0.0, 15.0, 7.0]),
            "n0": np.array([0.0, -42.0, 16.0]),
            "n1": np.array([-36.0, -7.0, -8.0]),
            "n2": np.array([36.0, 13.0, 14.0]),
            "n3": np.array([0.0, 43.0, -5.0]),
        }
        nodes = {
            nid: TruthNode(nid, pos, "junction" if nid.startswith("j") else "endpoint")
            for nid, pos in xyz.items()
        }
        specs = [
            ("e0", "j0", "n0", np.array([4.0, 0.0, 3.0])),
            ("e1", "j0", "n1", np.array([-2.0, 5.0, 4.0])),
            ("e2", "j0", "j1", np.array([5.0, 0.0, -3.0])),
            ("e3", "j1", "n2", np.array([1.0, -4.0, -5.0])),
            ("e4", "j1", "n3", np.array([-5.0, 0.0, 4.0])),
        ]
        edges = {
            eid: TruthEdge(
                eid, start, end, _curved_segment(xyz[start], xyz[end], bend, n)
            )
            for eid, start, end, bend in specs
        }
        return TruthGraph(nodes, edges, kind, reference_view_id)

    if kind in {"loop", "ring"}:
        t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        points = np.column_stack(
            [
                31.0 * np.cos(t),
                24.0 * np.sin(t),
                7.0 * np.sin(2.0 * t) + 3.0 * np.cos(t),
            ]
        )
        # Close explicitly for metric/rendering convenience.
        points = np.vstack([points, points[0]])
        seam = points[0].copy()
        nodes = {"s0": TruthNode("s0", seam, "virtual_seam")}
        edges = {"e0": TruthEdge("e0", "s0", "s0", points, periodic=True)}
        return TruthGraph(nodes, edges, "loop", reference_view_id)

    raise ValueError(f"unsupported topology {topology!r}; choose y, t, tree or loop")


# ---------------------------------------------------------------------------
# Image rendering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RenderConfig:
    image_shape: tuple[int, int] = (128, 128)
    pixel_scale: float = 1.0
    line_sigma_px: float = 1.35
    line_depth: float = 85.0
    background_level: float = 190.0
    gradient_amplitude: float = 9.0
    texture_amplitude: float = 4.0
    noise_sigma: float = 2.5
    line_sample_step_px: float = 0.45


def _normalise_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    cleaned: list[Interval] = []
    for lo, hi in intervals:
        a = max(0.0, min(1.0, float(lo)))
        b = max(0.0, min(1.0, float(hi)))
        if b < a:
            a, b = b, a
        if b - a > 1.0e-9:
            cleaned.append((a, b))
    return tuple(sorted(cleaned))


def _visible_at(s: float, missing: Sequence[Interval]) -> bool:
    return not any(lo <= s <= hi for lo, hi in missing)


def render_truth_graph_views(
    truth: TruthGraph,
    tilts_deg: Sequence[float],
    *,
    phi_deg: float = 0.0,
    config: RenderConfig = RenderConfig(),
    seed: int = 0,
    missing_by_view_edge: Mapping[int, Mapping[str, Sequence[Interval]]] | None = None,
    tilt_error_deg_by_view: Mapping[int, float] | None = None,
    phi_error_deg_by_view: Mapping[int, float] | None = None,
    affine_by_view: Mapping[int, Array] | None = None,
    translation_by_view: Mapping[int, Array] | None = None,
    calibration_fiducial_points3d: Array | None = None,
    calibration_fiducial_sigma_px: float = 0.15,
) -> dict[int, ValidationView]:
    """Render noisy grayscale images and retain no projected-truth polylines."""
    rng = np.random.default_rng(int(seed))
    h, w = config.image_shape
    centre = np.array([(w - 1.0) / 2.0, (h - 1.0) / 2.0], dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    views: dict[int, ValidationView] = {}
    if truth.reference_view_id < 0 or truth.reference_view_id >= len(tilts_deg):
        raise ValueError("truth.reference_view_id is not present in tilts_deg")
    reference_true_tilt = float(tilts_deg[truth.reference_view_id]) + float(
        (tilt_error_deg_by_view or {}).get(truth.reference_view_id, 0.0)
    )
    fiducial_points = np.asarray(
        (
            np.empty((0, 3), dtype=np.float64)
            if calibration_fiducial_points3d is None
            else calibration_fiducial_points3d
        ),
        dtype=np.float64,
    )
    if fiducial_points.ndim != 2 or fiducial_points.shape[1] != 3:
        raise ValueError("calibration_fiducial_points3d must have shape (N,3)")
    if calibration_fiducial_sigma_px <= 0.0:
        raise ValueError("calibration_fiducial_sigma_px must be positive")

    for vid, nominal_tilt in enumerate(tilts_deg):
        true_tilt = float(nominal_tilt) + float(
            (tilt_error_deg_by_view or {}).get(vid, 0.0)
        )
        true_phi = float(phi_deg) + float((phi_error_deg_by_view or {}).get(vid, 0.0))
        F = np.asarray(
            (affine_by_view or {}).get(vid, np.eye(2)), dtype=np.float64
        ).reshape(2, 2)
        trans = np.asarray(
            (translation_by_view or {}).get(vid, np.zeros(2)), dtype=np.float64
        ).reshape(2)
        missing_map = {
            eid: _normalise_intervals(intervals)
            for eid, intervals in (missing_by_view_edge or {}).get(vid, {}).items()
        }

        # Slow background variation plus correlated texture.
        angle = rng.uniform(0.0, 2.0 * math.pi)
        gradient = math.cos(angle) * (xx - centre[0]) / max(w, 1) + math.sin(angle) * (
            yy - centre[1]
        ) / max(h, 1)
        coarse = rng.normal(0.0, 1.0, size=(h, w))
        texture = cv2.GaussianBlur(coarse, (0, 0), 7.0)
        texture /= max(float(np.std(texture)), 1.0e-12)
        image = (
            config.background_level
            + config.gradient_amplitude * gradient
            + config.texture_amplitude * texture
        )

        line_impulse = np.zeros((h, w), dtype=np.float32)
        for edge_id, edge in truth.edges.items():
            xy = project_orthographic(
                edge.points3d,
                true_tilt - reference_true_tilt,
                true_phi,
                affine=F,
                translation=trans,
            )
            xy_px = centre[None, :] + config.pixel_scale * xy
            missing = missing_map.get(edge_id, ())
            denom = max(len(xy_px) - 1, 1)
            for idx in range(len(xy_px) - 1):
                s_mid = (idx + 0.5) / denom
                if not _visible_at(s_mid, missing):
                    continue
                p0 = tuple(np.rint(xy_px[idx]).astype(int))
                p1 = tuple(np.rint(xy_px[idx + 1]).astype(int))
                cv2.line(line_impulse, p0, p1, 1.0, 1, lineType=cv2.LINE_AA)

        ridge = cv2.GaussianBlur(
            line_impulse,
            (0, 0),
            float(config.line_sigma_px),
            borderType=cv2.BORDER_REPLICATE,
        )
        if float(np.max(ridge)) > 0.0:
            ridge /= float(np.max(ridge))
        image -= config.line_depth * ridge
        image += rng.normal(0.0, config.noise_sigma, size=(h, w))
        image = np.clip(image, 0.0, 255.0).astype(np.float32)
        external_calibration: list[ExternalCalibrationObservation] = []
        if len(fiducial_points):
            fiducial_xy = project_orthographic(
                fiducial_points,
                true_tilt - reference_true_tilt,
                true_phi,
                affine=F,
                translation=trans,
            )
            fiducial_xy += rng.normal(
                0.0,
                float(calibration_fiducial_sigma_px),
                size=fiducial_xy.shape,
            )
            external_calibration = [
                ExternalCalibrationObservation(
                    point3d=point.copy(),
                    xy=xy.copy(),
                    sigma_px=float(calibration_fiducial_sigma_px),
                )
                for point, xy in zip(fiducial_points, fiducial_xy)
            ]

        views[vid] = ValidationView(
            view_id=vid,
            tilt_deg=float(nominal_tilt),
            phi_deg=float(phi_deg),
            image=image,
            image_center_xy=centre.copy(),
            pixel_scale=float(config.pixel_scale),
            true_tilt_deg=true_tilt,
            true_phi_deg=true_phi,
            true_affine=F.copy(),
            true_translation=trans.copy(),
            missing_intervals_by_edge=missing_map,
            external_calibration_observations=tuple(external_calibration),
        )
    return views


def make_blind_image_case(
    *,
    topology: str = "y",
    tilts_deg: Sequence[float] = (-18.0, -9.0, 0.0, 9.0, 18.0),
    phi_deg: float = 0.0,
    seed: int = 0,
    render_config: RenderConfig = RenderConfig(),
    extraction_config: ExtractionConfig = ExtractionConfig(),
    missing_by_view_edge: Mapping[int, Mapping[str, Sequence[Interval]]] | None = None,
    tilt_error_deg_by_view: Mapping[int, float] | None = None,
    phi_error_deg_by_view: Mapping[int, float] | None = None,
    affine_by_view: Mapping[int, Array] | None = None,
    translation_by_view: Mapping[int, Array] | None = None,
    calibration_fiducial_points3d: Array | None = None,
    calibration_fiducial_sigma_px: float = 0.15,
) -> BlindImageCase:
    if not tilts_deg:
        raise ValueError("tilts_deg must contain at least one view")
    reference_view_id = min(
        range(len(tilts_deg)), key=lambda idx: abs(float(tilts_deg[idx]))
    )
    truth = generate_truth_graph(topology, reference_view_id=reference_view_id)
    views = render_truth_graph_views(
        truth,
        tilts_deg,
        phi_deg=phi_deg,
        config=render_config,
        seed=seed,
        missing_by_view_edge=missing_by_view_edge,
        tilt_error_deg_by_view=tilt_error_deg_by_view,
        phi_error_deg_by_view=phi_error_deg_by_view,
        affine_by_view=affine_by_view,
        translation_by_view=translation_by_view,
        calibration_fiducial_points3d=calibration_fiducial_points3d,
        calibration_fiducial_sigma_px=calibration_fiducial_sigma_px,
    )
    return BlindImageCase(
        case_id=f"{topology}-seed-{seed}",
        truth=truth,
        views=views,
        extraction_config=extraction_config,
        render_condition={
            "render_config": asdict(render_config),
            "calibration_fiducial_sigma_px": float(calibration_fiducial_sigma_px),
        },
    )


# ---------------------------------------------------------------------------
# Blind centre-line extraction
# ---------------------------------------------------------------------------


_NEIGHBOURS_8 = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def _fallback_skeletonize(mask: Array) -> Array:
    """OpenCV morphological skeleton fallback (used only without skimage)."""
    image = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8) * 255
    skel = np.zeros_like(image)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(image) > 0:
        eroded = cv2.erode(image, element)
        opened = cv2.dilate(eroded, element)
        skel = cv2.bitwise_or(skel, cv2.subtract(image, opened))
        image = eroded
    return skel > 0


def _line_response(image: Array, sigma: float) -> Array:
    img = np.asarray(image, dtype=np.float64)
    background = cv2.GaussianBlur(img, (0, 0), float(sigma))
    response = background - img
    response -= float(np.median(response))
    return response


def _prepare_skeleton(
    image: Array, config: ExtractionConfig
) -> tuple[Array, Array, float]:
    response = _line_response(image, config.response_sigma_px)
    mad = 1.4826 * float(np.median(np.abs(response - np.median(response))))
    robust_threshold = float(np.median(response)) + config.threshold_mad * max(
        mad, 1e-6
    )

    scaled = response - float(np.min(response))
    if float(np.max(scaled)) > 0:
        scaled = 255.0 * scaled / float(np.max(scaled))
    otsu_value, _ = cv2.threshold(
        scaled.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    otsu_threshold = float(np.min(response)) + (otsu_value / 255.0) * (
        float(np.max(response)) - float(np.min(response))
    )
    # The robust cut protects against Otsu selecting broad background texture.
    threshold = max(robust_threshold, 0.72 * otsu_threshold)
    mask = response > threshold

    radius = max(0, int(config.close_radius_px))
    if radius:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
        )
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(
            bool
        )
    if remove_small_objects is not None:
        mask = remove_small_objects(mask, min_size=max(2, config.min_component_px))
    else:  # pragma: no cover
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8)
        )
        kept = np.zeros_like(mask)
        for lab in range(1, count):
            if stats[lab, cv2.CC_STAT_AREA] >= config.min_component_px:
                kept |= labels == lab
        mask = kept
    if skeletonize is not None:
        skel = skeletonize(mask)
    else:  # pragma: no cover
        skel = _fallback_skeletonize(mask)
    return response, skel.astype(bool), float(threshold)


def _pixel_neighbours(pixel: tuple[int, int], pixels: set) -> list[tuple[int, int]]:
    y, x = pixel
    return [(y + dy, x + dx) for dy, dx in _NEIGHBOURS_8 if (y + dy, x + dx) in pixels]


def _shortest_path_pixels(
    pixels: set,
    starts: Iterable[tuple[int, int]],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    queue: deque = deque()
    parent: dict[tuple[int, int], tuple[int, int] | None] = {}
    for start in starts:
        if start in pixels and start not in parent:
            parent[start] = None
            queue.append(start)
    while queue:
        current = queue.popleft()
        if current == goal:
            path = [current]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])  # type: ignore[arg-type]
            path.reverse()
            return path
        for nxt in _pixel_neighbours(current, pixels):
            if nxt not in parent:
                parent[nxt] = current
                queue.append(nxt)
    return []


def _resample_polyline(
    polyline: Array, n: int, parameter: Array | None = None
) -> Array:
    pts = np.asarray(polyline, dtype=np.float64)
    n = max(2, int(n))
    if len(pts) == 0:
        return np.full((n, 2), np.nan, dtype=np.float64)
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)
    if parameter is None:
        increments = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        parameter = np.r_[0.0, np.cumsum(increments)]
    else:
        parameter = np.asarray(parameter, dtype=np.float64)
    # Remove zero-parameter duplicates before interpolation.
    keep = np.r_[True, np.diff(parameter) > 1.0e-9]
    pts = pts[keep]
    parameter = parameter[keep]
    if len(pts) == 1 or parameter[-1] <= parameter[0] + 1.0e-12:
        return np.repeat(pts[:1], n, axis=0)
    target = np.linspace(parameter[0], parameter[-1], n)
    return np.column_stack(
        [np.interp(target, parameter, pts[:, dim]) for dim in range(pts.shape[1])]
    )


def _smooth_polyline(polyline: Array, window: int) -> Array:
    pts = np.asarray(polyline, dtype=np.float64)
    w = max(1, int(window))
    if len(pts) < 3 or w <= 1:
        return pts.copy()
    w = min(w, len(pts) if len(pts) % 2 else len(pts) - 1)
    if w < 3:
        return pts.copy()
    kernel = np.ones(w, dtype=np.float64) / w
    padded = np.pad(pts, ((w // 2, w // 2), (0, 0)), mode="edge")
    smoothed = np.column_stack(
        [np.convolve(padded[:, dim], kernel, mode="valid") for dim in range(2)]
    )
    smoothed[0] = pts[0]
    smoothed[-1] = pts[-1]
    return smoothed


def _visible_intervals_from_response(
    polyline: Array,
    response: Array,
    threshold: float,
) -> tuple[Interval, ...]:
    pts = np.rint(np.asarray(polyline)).astype(int)
    h, w = response.shape
    values = np.array(
        [response[min(max(y, 0), h - 1), min(max(x, 0), w - 1)] for x, y in pts],
        dtype=np.float64,
    )
    visible = values > 0.60 * threshold
    if not np.any(visible):
        return ()
    intervals: list[Interval] = []
    start: int | None = None
    denom = max(len(visible) - 1, 1)
    for idx, value in enumerate(np.r_[visible, False]):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            intervals.append((start / denom, (idx - 1) / denom))
            start = None
    return tuple(intervals)


def _extract_radial_three_branch(
    skeleton: Array,
    edge_ids: Sequence[str],
    config: ExtractionConfig,
) -> dict[str, Array]:
    pixels = set(map(tuple, np.argwhere(skeleton)))
    if not pixels:
        return {}
    degrees = {p: len(_pixel_neighbours(p, pixels)) for p in pixels}
    endpoints = [p for p, degree in degrees.items() if degree == 1]
    junction_pixels = {p for p, degree in degrees.items() if degree >= 3}

    if junction_pixels:
        # Pick the junction-cluster medoid.  Starting BFS from the entire
        # cluster avoids pixel-scale ambiguity at a thick skeleton junction.
        centre_yx = np.mean(np.asarray(list(junction_pixels)), axis=0)
        junction = min(
            junction_pixels,
            key=lambda p: float(np.linalg.norm(np.asarray(p) - centre_yx)),
        )
        starts = junction_pixels
    else:
        # Degraded extraction: choose the skeleton point closest to image
        # centre.  This is still image-only and is marked in confidence.
        centre_yx = 0.5 * (np.asarray(skeleton.shape, dtype=float) - 1.0)
        junction = min(
            pixels, key=lambda p: float(np.linalg.norm(np.asarray(p) - centre_yx))
        )
        starts = {junction}

    candidates: list[tuple[float, float, list[tuple[int, int]]]] = []
    for endpoint in endpoints:
        path = _shortest_path_pixels(pixels, starts, endpoint)
        if len(path) < config.min_branch_length_px:
            continue
        dy = endpoint[0] - junction[0]
        dx = endpoint[1] - junction[1]
        angle = math.atan2(float(dy), float(dx))
        candidates.append((float(len(path)), angle, path))

    # Keep the longest endpoint for each angular sector to suppress short
    # skeleton spurs.  Then apply the fixed image-coordinate polar convention.
    candidates.sort(reverse=True, key=lambda item: item[0])
    selected: list[tuple[float, float, list[tuple[int, int]]]] = []
    for candidate in candidates:
        if all(
            abs(
                math.atan2(
                    math.sin(candidate[1] - old[1]),
                    math.cos(candidate[1] - old[1]),
                )
            )
            > 0.42
            for old in selected
        ):
            selected.append(candidate)
        if len(selected) == len(edge_ids):
            break
    if len(selected) < len(edge_ids):
        return {}
    # Canonical fixed-topology identity for the bundled Y/T phantoms:
    # e0 is the upper branch, e1 the right branch and e2 the left branch.
    # Unlike raw polar sorting, this does not jump at the -pi/pi seam when a
    # near-horizontal branch moves by one pixel under tilt.
    upper = min(
        selected,
        key=lambda item: item[2][-1][0] - junction[0],
    )
    lateral = [item for item in selected if item is not upper]
    lateral.sort(
        key=lambda item: item[2][-1][1] - junction[1],
        reverse=True,
    )
    selected = [upper] + lateral

    output: dict[str, Array] = {}
    for edge_id, (_, _, path) in zip(edge_ids, selected):
        path = _extend_path_across_local_gap(
            path, skeleton, junction, config.min_branch_length_px
        )
        # path is y,x; public coordinates are x,y.
        xy = np.asarray([(x, y) for y, x in path], dtype=np.float64)
        xy = _smooth_polyline(xy, config.smoothing_window)
        output[str(edge_id)] = _resample_polyline(xy, config.output_points)
    return output


def _extend_path_across_local_gap(
    path: list[tuple[int, int]],
    skeleton: Array,
    junction: tuple[int, int],
    min_component_length: int,
) -> list[tuple[int, int]]:
    """Bridge one disconnected, collinear skeleton component.

    The bridge is inferred only from image skeleton geometry.  It allows a
    branch tracker to retain the complete edge parameter domain while the
    subsequent intensity check marks the bridged portion locally invisible.
    """
    if len(path) < 3:
        return path
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        skeleton.astype(np.uint8), connectivity=8
    )
    end = np.asarray(path[-1], dtype=np.float64)
    origin = np.asarray(junction, dtype=np.float64)
    direction = end - origin
    radial = float(np.linalg.norm(direction))
    if radial <= 1.0e-9:
        return path
    direction /= radial
    main_label = int(labels[path[0]])
    best: (
        tuple[float, list[tuple[int, int]], tuple[int, int], tuple[int, int]] | None
    ) = None
    for label in range(1, count):
        if label == main_label or stats[label, cv2.CC_STAT_AREA] < min_component_length:
            continue
        component = set(map(tuple, np.argwhere(labels == label)))
        endpoints = [
            pixel
            for pixel in component
            if len(_pixel_neighbours(pixel, component)) <= 1
        ]
        if len(endpoints) < 2:
            continue
        near = min(
            endpoints,
            key=lambda pixel: float(np.linalg.norm(np.asarray(pixel) - end)),
        )
        far = max(
            endpoints,
            key=lambda pixel: float(np.dot(np.asarray(pixel) - origin, direction)),
        )
        near_vec = np.asarray(near, dtype=float) - origin
        far_vec = np.asarray(far, dtype=float) - origin
        far_progress = float(np.dot(far_vec, direction))
        near_perp = float(
            np.linalg.norm(near_vec - np.dot(near_vec, direction) * direction)
        )
        far_perp = float(
            np.linalg.norm(far_vec - np.dot(far_vec, direction) * direction)
        )
        gap = float(np.linalg.norm(np.asarray(near, dtype=float) - end))
        if (
            far_progress <= radial + 4.0
            or near_perp > 9.0
            or far_perp > 11.0
            or gap > 28.0
        ):
            continue
        component_path = _shortest_path_pixels(component, [near], far)
        if len(component_path) < min_component_length:
            continue
        score = gap + 0.5 * near_perp + 0.25 * far_perp
        candidate = (score, component_path, near, far)
        if best is None or score < best[0]:
            best = candidate
    if best is None:
        return path
    _, component_path, near, _ = best
    bridge_count = max(
        2, int(math.ceil(np.linalg.norm(np.asarray(near, dtype=float) - end)))
    )
    bridge = [
        tuple(np.rint(value).astype(int))
        for value in np.linspace(end, np.asarray(near, dtype=float), bridge_count)
    ]
    combined = path + bridge[1:-1] + component_path
    # Remove consecutive duplicates introduced by integer bridge rounding.
    deduplicated = [combined[0]]
    for pixel in combined[1:]:
        if pixel != deduplicated[-1]:
            deduplicated.append(pixel)
    return deduplicated


def _trace_loop(
    skeleton: Array, edge_id: str, config: ExtractionConfig
) -> dict[str, Array]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        skeleton.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return {}
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pixels = set(map(tuple, np.argwhere(labels == label)))
    if len(pixels) < config.min_component_px:
        return {}
    start = min(pixels, key=lambda p: (p[0], p[1]))
    neighbours = _pixel_neighbours(start, pixels)
    if not neighbours:
        return {}
    # Clockwise canonical direction: prefer the neighbour to the right.
    current = max(neighbours, key=lambda p: (p[1] - start[1], p[0] - start[0]))
    path = [start, current]
    previous = start
    for _ in range(len(pixels) + 8):
        choices = [p for p in _pixel_neighbours(current, pixels) if p != previous]
        if not choices:
            break
        if start in choices and len(path) > 8:
            path.append(start)
            break
        incoming = np.asarray(current, dtype=float) - np.asarray(previous, dtype=float)

        # Called only within this loop iteration.
        def turn_cost(p: tuple[int, int]) -> float:
            outgoing = np.asarray(p, dtype=float) - np.asarray(current, dtype=float)  # noqa: B023
            return -float(np.dot(incoming, outgoing))  # noqa: B023

        nxt = min(choices, key=turn_cost)
        previous, current = current, nxt
        if current in path[-6:]:
            break
        path.append(current)
    if len(path) < config.min_branch_length_px:
        return {}
    xy = np.asarray([(x, y) for y, x in path], dtype=np.float64)
    if np.linalg.norm(xy[0] - xy[-1]) > 2.5:
        xy = np.vstack([xy, xy[0]])
    xy = _smooth_polyline(xy, config.smoothing_window)
    return {str(edge_id): _resample_polyline(xy, config.output_points)}


def extract_centerlines_from_image(
    image: Array,
    *,
    topology_kind: str,
    edge_ids: Sequence[str],
    config: ExtractionConfig = ExtractionConfig(),
) -> ExtractedView:
    """Extract centre-lines using only a grayscale image and fixed topology.

    The edge identity convention is deterministic image-space angular order;
    no noise-free projected curve, 3-D point or truth-side seed is accepted by
    this function.
    """
    response, skel, threshold = _prepare_skeleton(image, config)
    kind = topology_kind.lower()
    if kind in {"y", "t"}:
        polylines = _extract_radial_three_branch(skel, edge_ids, config)
    elif kind in {"loop", "ring"}:
        polylines = _trace_loop(skel, str(edge_ids[0]), config)
    elif kind == "tree":
        # The two-junction extractor is conservative.  It uses contour paths
        # split at junction pixels, then orders the five longest paths by
        # endpoint polar angle.  Difficult tree images fail rather than
        # receive projected-truth guidance.
        polylines = _extract_tree_paths(skel, edge_ids, config)
    else:
        raise ValueError(f"unsupported topology kind {topology_kind!r}")

    intervals: dict[str, tuple[Interval, ...]] = {}
    confidence: dict[str, float] = {}
    presence: dict[str, Array] = {}
    for edge_id, polyline in polylines.items():
        intervals[edge_id] = _visible_intervals_from_response(
            polyline, response, threshold
        )
        rounded = np.rint(polyline).astype(int)
        h, w = response.shape
        vals = np.array(
            [response[min(max(y, 0), h - 1), min(max(x, 0), w - 1)] for x, y in rounded]
        )
        confidence[edge_id] = float(
            np.clip(np.median(vals) / max(threshold, 1e-9), 0.0, 2.0) / 2.0
        )
        low = float(config.presence_response_low_ratio) * max(threshold, 1e-9)
        high = float(config.presence_response_high_ratio) * max(threshold, 1e-9)
        if high <= low:
            raise ValueError(
                "presence_response_high_ratio must exceed presence_response_low_ratio"
            )
        presence[edge_id] = np.clip((vals - low) / (high - low), 0.01, 0.99)

    return ExtractedView(
        view_id=-1,
        polylines_by_edge=polylines,
        visible_intervals_by_edge=intervals,
        confidence_by_edge=confidence,
        presence_by_edge=presence,
        threshold=threshold,
    )


def _extract_tree_paths(
    skeleton: Array,
    edge_ids: Sequence[str],
    config: ExtractionConfig,
) -> dict[str, Array]:
    """Blind reduced-skeleton tracing for the deterministic two-junction tree."""
    pixels = set(map(tuple, np.argwhere(skeleton)))
    if not pixels:
        return {}
    degrees = {p: len(_pixel_neighbours(p, pixels)) for p in pixels}
    junction_mask = np.zeros_like(skeleton, dtype=np.uint8)
    for p, degree in degrees.items():
        if degree >= 3:
            junction_mask[p] = 1
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        junction_mask, connectivity=8
    )
    if count < 3:
        return {}
    labels_kept = sorted(
        range(1, count), key=lambda lab: stats[lab, cv2.CC_STAT_AREA], reverse=True
    )[:2]
    junction_sets = [set(map(tuple, np.argwhere(labels == lab))) for lab in labels_kept]
    junction_sets.sort(key=lambda s: float(np.mean([p[0] for p in s])))
    j0, j1 = junction_sets

    endpoints = [p for p, degree in degrees.items() if degree == 1]
    paths: list[tuple[str, float, Array]] = []
    # Direct j0-j1 path.
    p_mid = _shortest_path_pixels(pixels, j0, min(j1, key=lambda p: p[0]))
    if p_mid:
        xy = np.asarray([(x, y) for y, x in p_mid], dtype=float)
        paths.append(("middle", 0.0, xy))
    # Endpoint paths assigned to the nearest junction by geodesic length.
    for endpoint in endpoints:
        p0 = _shortest_path_pixels(pixels, j0, endpoint)
        p1 = _shortest_path_pixels(pixels, j1, endpoint)
        valid = [(0, p0), (1, p1)]
        valid = [(idx, p) for idx, p in valid if len(p) >= config.min_branch_length_px]
        if not valid:
            continue
        which, path = min(valid, key=lambda item: len(item[1]))
        centre = np.mean(np.asarray(list(j0 if which == 0 else j1)), axis=0)
        angle = math.atan2(endpoint[0] - centre[0], endpoint[1] - centre[1])
        xy = np.asarray([(x, y) for y, x in path], dtype=float)
        paths.append((f"j{which}", angle, xy))
    at_j0 = sorted([p for p in paths if p[0] == "j0"], key=lambda p: p[1])
    at_j1 = sorted([p for p in paths if p[0] == "j1"], key=lambda p: p[1])
    middle = [p for p in paths if p[0] == "middle"]
    ordered = at_j0[:2] + middle[:1] + at_j1[:2]
    if len(ordered) < len(edge_ids):
        return {}
    result: dict[str, Array] = {}
    for edge_id, (_, _, path) in zip(edge_ids, ordered):
        smoothed = _smooth_polyline(path, config.smoothing_window)
        result[str(edge_id)] = _resample_polyline(smoothed, config.output_points)
    return result


# ---------------------------------------------------------------------------
# Seven runnable reconstruction interfaces
# ---------------------------------------------------------------------------


METHOD_B2 = "B2-fixed-index"
METHOD_E1 = "E1-style-relative-tilt-axis-arc"
METHOD_B3 = "B3-postfit-spline-shared-nodes"
METHOD_B3N = "B3-N-postfit-spline-independent-edges"
METHOD_CN = "C-N-no-sharing"
METHOD_CV = "C-V-fixed-visibility"
METHOD_FULL = "full-graph"
VALIDATION_METHODS = (
    METHOD_B2,
    METHOD_E1,
    METHOD_B3,
    METHOD_B3N,
    METHOD_CN,
    METHOD_CV,
    METHOD_FULL,
)
VISIBILITY_CAPABLE_METHODS = frozenset((METHOD_CN, METHOD_CV, METHOD_FULL))


def _canonical_method_name(name: str) -> str:
    key = name.strip().lower().replace("_", "-")
    aliases = {
        "b2": METHOD_B2,
        "b2-fixed": METHOD_B2,
        METHOD_B2.lower(): METHOD_B2,
        "e1": METHOD_E1,
        "e1-y-arc": METHOD_E1,
        "e1-relative-tilt-axis-arc": METHOD_E1,
        METHOD_E1.lower(): METHOD_E1,
        "b3": METHOD_B3,
        "b3-shared": METHOD_B3,
        METHOD_B3.lower(): METHOD_B3,
        "b3-n": METHOD_B3N,
        "b3n": METHOD_B3N,
        "b3-independent": METHOD_B3N,
        METHOD_B3N.lower(): METHOD_B3N,
        "c-n": METHOD_CN,
        "cn": METHOD_CN,
        "no-sharing": METHOD_CN,
        METHOD_CN.lower(): METHOD_CN,
        "c-v": METHOD_CV,
        "cv": METHOD_CV,
        "fixed-visibility": METHOD_CV,
        METHOD_CV.lower(): METHOD_CV,
        "full": METHOD_FULL,
        "graph": METHOD_FULL,
        METHOD_FULL.lower(): METHOD_FULL,
    }
    if key not in aliases:
        raise ValueError(f"unknown method {name!r}; choose one of {VALIDATION_METHODS}")
    return aliases[key]


def _view_projection_matrix(
    view: ValidationView,
    reference_view: ValidationView,
    calibration: Mapping[str, Any] | None = None,
) -> tuple[Array, Array]:
    """Return nominal/calibrated ``xy = P @ X + t`` without truth parameters."""
    calibration = calibration or {}
    tilt = float(view.tilt_deg) + float(
        calibration.get("tilt_correction_deg", calibration.get("tilt_offset_deg", 0.0))
    )
    ref_tilt = float(reference_view.tilt_deg) + float(
        calibration.get("reference_tilt_offset_deg", 0.0)
    )
    phi = float(view.phi_deg) + float(calibration.get("phi_offset_deg", 0.0))
    R = make_rotation_matrix(tilt - ref_tilt, phi)
    affine = np.asarray(calibration.get("affine", np.eye(2)), dtype=np.float64)
    translation = np.asarray(
        calibration.get("translation_px", calibration.get("translation", np.zeros(2))),
        dtype=np.float64,
    )
    return affine @ R[:2, :], translation.reshape(2)


def _relative_tilt_axis_parameter(polyline: Array, phi_deg: float) -> Array:
    """E1-style relative arc based on the tilt-axis invariant.

    The primary increment is absolute progress along the image-plane tilt
    axis.  A small ordinary-arc term regularises flat/turn-back regions while
    retaining the invariant-axis correspondence interpretation.  Because of
    the 0.02 regulariser, this reproduction baseline does not match the
    published implementation term for term.
    """
    pts = np.asarray(polyline, dtype=np.float64)
    phi = math.radians(float(phi_deg))
    axis = np.array([math.cos(phi), math.sin(phi)], dtype=np.float64)
    eta = pts @ axis
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    deta = np.abs(np.diff(eta))
    increments = deta + 0.02 * ds
    return np.r_[0.0, np.cumsum(increments)]


def _triangulate_edge_tracks(
    tracks_by_view: Mapping[int, Array],
    views: Mapping[int, ValidationView],
    reference_view_id: int,
    sigma_observation: float,
) -> tuple[Array, Array, dict[str, Any]]:
    view_ids = sorted(tracks_by_view)
    if len(view_ids) < 2:
        raise ValueError("an edge needs extracted observations in at least two views")
    n = min(len(tracks_by_view[vid]) for vid in view_ids)
    points = np.full((n, 3), np.nan, dtype=np.float64)
    covariance = np.full((n, 3, 3), np.nan, dtype=np.float64)
    condition_numbers: list[float] = []
    ref_view = views[reference_view_id]

    projection = {
        vid: _view_projection_matrix(views[vid], ref_view)[0] for vid in view_ids
    }
    variance = max(float(sigma_observation) ** 2, 1.0e-12)
    for idx in range(n):
        rows: list[Array] = []
        values: list[float] = []
        for vid in view_ids:
            xy = np.asarray(tracks_by_view[vid][idx], dtype=np.float64)
            if xy.shape != (2,) or not np.all(np.isfinite(xy)):
                continue
            rows.extend([projection[vid][0], projection[vid][1]])
            values.extend([float(xy[0]), float(xy[1])])
        if len(rows) < 4:
            continue
        A = np.asarray(rows, dtype=np.float64)
        b = np.asarray(values, dtype=np.float64)
        singular = np.linalg.svd(A, compute_uv=False)
        if singular[-1] <= 1.0e-12:
            continue
        condition_numbers.append(float(singular[0] / singular[-1]))
        points[idx] = np.linalg.lstsq(A, b, rcond=None)[0]
        covariance[idx] = variance * np.linalg.pinv(A.T @ A)
    return (
        points,
        covariance,
        {
            "max_design_condition": max(condition_numbers, default=math.inf),
            "n_valid_points": int(np.sum(np.all(np.isfinite(points), axis=1))),
        },
    )


def _derive_nodes_from_edges(
    topology: FixedTopology,
    edges3d: Mapping[str, Array],
    edge_covariances: Mapping[str, Array],
    *,
    share: bool,
) -> tuple[dict[str, Array], dict[str, Array], dict[str, list[Array]]]:
    endpoints_by_node: dict[str, list[Array]] = {nid: [] for nid in topology.node_kinds}
    cov_by_node: dict[str, list[Array]] = {nid: [] for nid in topology.node_kinds}
    for edge_id, (start, end) in topology.edge_nodes.items():
        if edge_id not in edges3d or len(edges3d[edge_id]) == 0:
            continue
        curve = np.asarray(edges3d[edge_id], dtype=np.float64)
        cov = edge_covariances.get(edge_id)
        endpoints_by_node[start].append(curve[0].copy())
        endpoints_by_node[end].append(curve[-1].copy())
        if cov is not None and len(cov) == len(curve):
            cov_by_node[start].append(np.asarray(cov[0], dtype=np.float64))
            cov_by_node[end].append(np.asarray(cov[-1], dtype=np.float64))
    nodes: dict[str, Array] = {}
    node_cov: dict[str, Array] = {}
    for node_id, endpoint_values in endpoints_by_node.items():
        finite = [p for p in endpoint_values if np.all(np.isfinite(p))]
        if not finite:
            nodes[node_id] = np.full(3, np.nan)
            node_cov[node_id] = np.full((3, 3), np.nan)
            continue
        nodes[node_id] = np.mean(finite, axis=0)
        finite_cov = [c for c in cov_by_node[node_id] if np.all(np.isfinite(c))]
        if finite_cov:
            # Covariance of an unweighted endpoint mean.  For a shared hard
            # node the production solver may replace this with its constrained
            # covariance; in this fallback it is an approximation.
            node_cov[node_id] = np.sum(finite_cov, axis=0) / (len(finite_cov) ** 2)
        else:
            node_cov[node_id] = np.full((3, 3), np.nan)
    return nodes, node_cov, endpoints_by_node


def _enforce_shared_nodes(
    topology: FixedTopology,
    edges3d: dict[str, Array],
    edge_covariances: dict[str, Array],
) -> tuple[dict[str, Array], dict[str, Array], dict[str, Array]]:
    nodes, node_cov, _ = _derive_nodes_from_edges(
        topology, edges3d, edge_covariances, share=True
    )
    adjusted = {
        eid: np.asarray(curve, dtype=np.float64).copy()
        for eid, curve in edges3d.items()
    }
    for edge_id, (start, end) in topology.edge_nodes.items():
        if edge_id not in adjusted:
            continue
        curve = adjusted[edge_id]
        if len(curve) < 2:
            continue
        blend = min(4, max(1, len(curve) // 5))
        delta0 = nodes[start] - curve[0]
        delta1 = nodes[end] - curve[-1]
        for idx in range(blend):
            weight = 1.0 - idx / blend
            curve[idx] += weight * delta0
            curve[-1 - idx] += weight * delta1
        curve[0] = nodes[start]
        curve[-1] = nodes[end]
        adjusted[edge_id] = curve
    return adjusted, nodes, node_cov


def _smooth_3d_curve(points: Array, strength: float, periodic: bool = False) -> Array:
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 4 or strength <= 0.0:
        return pts.copy()
    D = np.zeros((n - 2, n), dtype=np.float64)
    for idx in range(n - 2):
        D[idx, idx : idx + 3] = (1.0, -2.0, 1.0)
    if periodic:
        Dp = np.zeros((2, n), dtype=np.float64)
        Dp[0, [-1, 0, 1]] = (1.0, -2.0, 1.0)
        Dp[1, [-2, -1, 0]] = (1.0, -2.0, 1.0)
        D = np.vstack([D, Dp])
    matrix = np.eye(n) + float(strength) * (D.T @ D)
    return np.column_stack([np.linalg.solve(matrix, pts[:, dim]) for dim in range(3)])


B3_POSTFIT_SPLINE_STRENGTH = 0.25


def _b3_postfit_spline(
    points: Array,
    covariance: Array,
    *,
    periodic: bool,
) -> tuple[Array, Array]:
    """Apply the frozen B3 linear smoother and propagate marginal covariance.

    Pointwise WLS estimates are treated as independent before post-fit
    smoothing. The returned per-sample covariance is therefore a conditional
    linear-propagation diagnostic, not a calibrated joint posterior.
    """
    pts = np.asarray(points, dtype=np.float64)
    cov = np.asarray(covariance, dtype=np.float64)
    n = len(pts)
    if n < 4:
        return pts.copy(), cov.copy()
    D = np.zeros((n - 2, n), dtype=np.float64)
    for idx in range(n - 2):
        D[idx, idx : idx + 3] = (1.0, -2.0, 1.0)
    if periodic:
        Dp = np.zeros((2, n), dtype=np.float64)
        Dp[0, [-1, 0, 1]] = (1.0, -2.0, 1.0)
        Dp[1, [-2, -1, 0]] = (1.0, -2.0, 1.0)
        D = np.vstack([D, Dp])
    smoother = np.linalg.solve(
        np.eye(n) + B3_POSTFIT_SPLINE_STRENGTH * (D.T @ D),
        np.eye(n),
    )
    smoothed = smoother @ pts
    propagated = np.full_like(cov, np.nan)
    if cov.shape == (n, 3, 3):
        for target in range(n):
            weights_sq = smoother[target] ** 2
            finite = np.all(np.isfinite(cov), axis=(1, 2))
            if np.any(finite):
                propagated[target] = np.tensordot(
                    weights_sq[finite], cov[finite], axes=(0, 0)
                )
    return smoothed, propagated


def _monotone_match(predicted_xy: Array, observed_xy: Array) -> Array:
    """First-order dynamic program for nondecreasing curve correspondence."""
    pred = np.asarray(predicted_xy, dtype=np.float64)
    obs = np.asarray(observed_xy, dtype=np.float64)
    n, m = len(pred), len(obs)
    if n == 0 or m == 0:
        return np.full_like(pred, np.nan)
    cost = np.sum((pred[:, None, :] - obs[None, :, :]) ** 2, axis=2)
    dp = np.full((n, m), np.inf, dtype=np.float64)
    parent = np.full((n, m), -1, dtype=np.int32)
    dp[0] = cost[0]
    for i in range(1, n):
        # Enforce progress while allowing modest local compression/stretch.
        running_best = np.inf
        running_idx = 0
        for j in range(m):
            candidate = dp[i - 1, j]
            if candidate < running_best:
                running_best = candidate
                running_idx = j
            slope_penalty = 0.02 * ((j / max(m - 1, 1)) - (i / max(n - 1, 1))) ** 2
            dp[i, j] = cost[i, j] + running_best + slope_penalty
            parent[i, j] = running_idx
    j = int(np.argmin(dp[-1]))
    indices = [j]
    for i in range(n - 1, 0, -1):
        j = int(parent[i, j])
        indices.append(j)
    indices.reverse()
    return obs[np.asarray(indices, dtype=int)]


def _fit_pointwise_method(
    method: str,
    topology: FixedTopology,
    views: Mapping[int, ValidationView],
    observations: Mapping[int, ExtractedView],
    config: ReconstructionConfig,
) -> ReconstructionResult:
    edge_curves: dict[str, Array] = {}
    edge_cov: dict[str, Array] = {}
    edge_diagnostics: dict[str, Any] = {}
    insufficient_edge_views: dict[str, tuple[int, ...]] = {}
    ref_id = topology.reference_view_id
    if ref_id not in views:
        # A strict LOVO fold may hold out the global reference image.  The
        # coordinate frame remains defined by its metadata, which the case
        # stores separately and run_reconstruction_method supplies in ``views``.
        raise ValueError("global reference view metadata must remain available")

    for edge_id in topology.edge_nodes:
        tracks: dict[int, Array] = {}
        for vid, extracted in observations.items():
            if edge_id not in extracted.polylines_by_edge:
                continue
            poly_pixels = extracted.polylines_by_edge[edge_id]
            poly_obs = views[vid].pixels_to_observation(poly_pixels)
            if method == METHOD_E1:
                param = _relative_tilt_axis_parameter(poly_obs, views[vid].phi_deg)
                tracks[vid] = _resample_polyline(
                    poly_obs, config.n_curve_samples, parameter=param
                )
            else:
                tracks[vid] = _resample_polyline(poly_obs, config.n_curve_samples)
        if len(tracks) < 2:
            insufficient_edge_views[edge_id] = tuple(sorted(tracks))
            continue
        points, covariance, diag = _triangulate_edge_tracks(
            tracks,
            views,
            ref_id,
            config.observation_sigma_px / views[next(iter(tracks))].pixel_scale,
        )
        edge_curves[edge_id] = points
        edge_cov[edge_id] = covariance
        edge_diagnostics[edge_id] = diag

    if method in {METHOD_B3, METHOD_B3N}:
        for edge_id in list(edge_curves):
            curve, covariance = _b3_postfit_spline(
                edge_curves[edge_id],
                edge_cov[edge_id],
                periodic=edge_id in topology.periodic_edges,
            )
            edge_curves[edge_id] = curve
            edge_cov[edge_id] = covariance

    if method == METHOD_B3:
        edge_curves, nodes, node_cov = _enforce_shared_nodes(
            topology, edge_curves, edge_cov
        )
        for edge_id, (start, end) in topology.edge_nodes.items():
            if edge_id in edge_cov and len(edge_cov[edge_id]):
                edge_cov[edge_id][0] = node_cov[start]
                edge_cov[edge_id][-1] = node_cov[end]
    else:
        nodes, node_cov, _ = _derive_nodes_from_edges(
            topology, edge_curves, edge_cov, share=False
        )
    complete_edges = set(edge_curves) == set(topology.edge_nodes) and all(
        len(curve) >= 2 and np.all(np.isfinite(curve)) for curve in edge_curves.values()
    )
    return ReconstructionResult(
        method=method,
        nodes3d=nodes,
        edges3d=edge_curves,
        edge_covariances=edge_cov,
        node_covariances=node_cov,
        train_view_ids=tuple(sorted(observations)),
        reference_view_id=ref_id,
        diagnostics={
            "edge": edge_diagnostics,
            "solver": (
                "pointwise-linear-wls+frozen-postfit-spline"
                if method in {METHOD_B3, METHOD_B3N}
                else "pointwise-linear-wls"
            ),
            "postfit_spline_strength": (
                B3_POSTFIT_SPLINE_STRENGTH
                if method in {METHOD_B3, METHOD_B3N}
                else None
            ),
            "shared_nodes": method == METHOD_B3,
            "postfit_covariance_contract": (
                "conditional marginal propagation through the frozen linear "
                "smoother under independent pointwise-WLS inputs"
                if method in {METHOD_B3, METHOD_B3N}
                else None
            ),
            "topology_complete": bool(complete_edges),
            "insufficient_edge_views": insufficient_edge_views,
        },
        status=("ok" if complete_edges else "failed-incomplete-fixed-topology"),
    )


def _fit_local_continuous_fallback(
    method: str,
    topology: FixedTopology,
    views: Mapping[int, ValidationView],
    observations: Mapping[int, ExtractedView],
    config: ReconstructionConfig,
) -> ReconstructionResult:
    """Deterministic continuous-curve fallback with monotone image matching."""
    initial = _fit_pointwise_method(METHOD_E1, topology, views, observations, config)
    curves = {eid: curve.copy() for eid, curve in initial.edges3d.items()}
    covariances = {
        eid: covariance.copy() for eid, covariance in initial.edge_covariances.items()
    }
    ref_view = views[topology.reference_view_id]

    for _ in range(max(1, config.max_outer_iterations)):
        updated: dict[str, Array] = {}
        updated_cov: dict[str, Array] = {}
        for edge_id, curve in curves.items():
            matched_by_view: dict[int, Array] = {}
            for vid, extracted in observations.items():
                if edge_id not in extracted.polylines_by_edge:
                    continue
                observed = views[vid].pixels_to_observation(
                    extracted.polylines_by_edge[edge_id]
                )
                P, t = _view_projection_matrix(views[vid], ref_view)
                predicted = (P @ curve.T).T + t
                matched_by_view[vid] = _monotone_match(predicted, observed)
            if len(matched_by_view) < 2:
                updated[edge_id] = curve
                updated_cov[edge_id] = covariances[edge_id]
                continue
            points, covariance, _ = _triangulate_edge_tracks(
                matched_by_view,
                views,
                topology.reference_view_id,
                config.observation_sigma_px,
            )
            periodic = edge_id in topology.periodic_edges
            updated[edge_id] = _smooth_3d_curve(
                points, config.smoothness, periodic=periodic
            )
            updated_cov[edge_id] = covariance
        curves, covariances = updated, updated_cov

    if method in {METHOD_FULL, METHOD_CV}:
        curves, nodes, node_cov = _enforce_shared_nodes(topology, curves, covariances)
    else:
        nodes, node_cov, _ = _derive_nodes_from_edges(
            topology, curves, covariances, share=False
        )
    complete_edges = set(curves) == set(topology.edge_nodes) and all(
        len(curve) >= 2 and np.all(np.isfinite(curve)) for curve in curves.values()
    )
    return ReconstructionResult(
        method=method,
        nodes3d=nodes,
        edges3d=curves,
        edge_covariances=covariances,
        node_covariances=node_cov,
        train_view_ids=tuple(sorted(observations)),
        reference_view_id=topology.reference_view_id,
        diagnostics={
            "solver": "validation-local-continuous-fallback",
            "production_solver_available": False,
            "uncertainty": "pointwise linearized covariance; smoothing covariance approximate",
            "topology_complete": bool(complete_edges),
        },
        status=("ok" if complete_edges else "failed-incomplete-fixed-topology"),
    )


def _production_solver_available() -> bool:
    try:
        from stem3d.core.curves import continuous_curve_graph  # noqa: F401
    except ImportError:
        return False
    return True


def _fit_production_continuous(
    method: str,
    topology: FixedTopology,
    views: Mapping[int, ValidationView],
    observations: Mapping[int, ExtractedView],
    config: ReconstructionConfig,
) -> ReconstructionResult:
    """Adapt extracted evidence to the production graph-solver contract."""
    from stem3d.core.curves import continuous_curve_graph as ccg

    insufficient = {
        edge_id: tuple(
            sorted(
                vid
                for vid, extracted in observations.items()
                if edge_id in extracted.polylines_by_edge
            )
        )
        for edge_id in topology.edge_nodes
    }
    insufficient = {
        edge_id: view_ids
        for edge_id, view_ids in insufficient.items()
        if len(view_ids) < 2
    }
    if insufficient:
        return ReconstructionResult(
            method=method,
            nodes3d={},
            edges3d={},
            edge_covariances={},
            node_covariances={},
            train_view_ids=tuple(sorted(observations)),
            reference_view_id=topology.reference_view_id,
            diagnostics={
                "solver": "continuous_curve_graph.fit_continuous_curve_graph",
                "failure": "each fixed-topology edge needs blind extraction in >=2 views",
                "insufficient_edges": insufficient,
            },
            status="failed-insufficient-edge-views",
        )

    graph_views: dict[int, Any] = {}
    for vid in sorted(views):
        view = views[vid]
        calibration_observations = (
            tuple(
                ccg.CalibrationObservation(
                    point3d=observation.point3d,
                    xy=observation.xy,
                    sigma_px=observation.sigma_px,
                    confidence=observation.confidence,
                )
                for observation in view.external_calibration_observations
            )
            if config.calibrate and vid in observations
            else ()
        )
        calibration_evidence_available = bool(
            calibration_observations or config.allow_target_driven_calibration
        )
        graph_views[vid] = ccg.GraphViewSpec(
            view_id=vid,
            tilt_deg=float(view.tilt_deg),
            phi_deg=float(view.phi_deg),
            refine_translation=(
                config.calibrate
                and calibration_evidence_available
                and vid in observations
                and vid != topology.reference_view_id
            ),
            refine_tilt=(
                config.calibrate
                and calibration_evidence_available
                and vid in observations
                and vid != topology.reference_view_id
            ),
            calibration_observations=calibration_observations,
            allow_target_driven_calibration=bool(
                config.calibrate
                and config.allow_target_driven_calibration
                and vid in observations
            ),
        )

    graph_nodes = {
        node_id: ccg.NodeSpec(node_id=node_id, kind=kind)
        for node_id, kind in topology.node_kinds.items()
    }
    graph_edges: list[Any] = []
    for edge_id, (start, end) in topology.edge_nodes.items():
        edge_observations: dict[int, Any] = {}
        for vid, extracted in observations.items():
            if edge_id not in extracted.polylines_by_edge:
                continue
            edge_observations[vid] = ccg.EdgeObservation(
                polyline=views[vid].pixels_to_observation(
                    extracted.polylines_by_edge[edge_id]
                ),
                confidence=float(extracted.confidence_by_edge.get(edge_id, 1.0)),
                presence_score=extracted.presence_by_edge.get(edge_id, 1.0),
                # Extracted intervals live on the ordered 2-D trace, not on
                # the unknown physical spline parameter.  The latent method
                # therefore consumes only observed-index presence evidence;
                # it does not mislabel trace fractions as model-s priors.
                visibility_prior_intervals=None,
                visible_intervals=(
                    extracted.visible_intervals_by_edge.get(edge_id, ((0.0, 1.0),))
                    if method == METHOD_CV or not config.infer_visibility
                    else ((0.0, 1.0),)
                ),
                sigma_px=float(config.observation_sigma_px / views[vid].pixel_scale),
            )
        graph_edges.append(
            ccg.EdgeSpec(
                edge_id=edge_id,
                start_node_id=start,
                end_node_id=end,
                observations=edge_observations,
                periodic=edge_id in topology.periodic_edges,
            )
        )

    graph = ccg.GraphSpec(
        views=graph_views,
        nodes=graph_nodes,
        edges=graph_edges,
        reference_view_id=topology.reference_view_id,
        topology_version=topology.topology_version,
    )
    fitted = ccg.fit_continuous_curve_graph(
        graph,
        max_outer_iterations=config.max_outer_iterations,
        huber_delta=config.huber_delta,
        smoothness=config.smoothness,
        condition_threshold=config.condition_threshold,
        correspondence_samples=config.correspondence_samples,
        share_nodes=method != METHOD_CN,
        infer_visibility=(config.infer_visibility and method != METHOD_CV),
        visibility_occlusion_penalty=(config.visibility_occlusion_penalty),
        visibility_prior_penalty=config.visibility_prior_penalty,
        visibility_switch_penalty=(config.visibility_switch_penalty),
        visibility_min_fraction=config.visibility_min_fraction,
        visibility_min_samples=config.visibility_min_samples,
        calibrate=config.calibrate,
        calibration_max_directional_prior_fraction=(
            config.calibration_max_directional_prior_fraction
        ),
        calibration_correspondence_stability_tol=(
            config.calibration_correspondence_stability_tol
        ),
    )
    edges3d: dict[str, Array] = {}
    edge_cov: dict[str, Array] = {}
    variable_slices = fitted.diagnostics.get("variable_slices", {})
    for edge_id, control in fitted.edge_control_points.items():
        parameter = np.linspace(0.0, 1.0, config.n_curve_samples)
        edges3d[edge_id] = np.asarray(
            ccg.evaluate_edge(
                control,
                parameter,
                periodic=edge_id in topology.periodic_edges,
            ),
            dtype=np.float64,
        )
        key = f"edge:{edge_id}"
        sampled_cov = np.full((config.n_curve_samples, 3, 3), np.nan, dtype=np.float64)
        if key in variable_slices and fitted.covariance.size:
            start, stop = variable_slices[key]
            block = np.asarray(fitted.covariance[start:stop, start:stop])
            basis = ccg.spline_basis(
                parameter,
                len(control),
                periodic=edge_id in topology.periodic_edges,
            )
            # Control points are flattened as [c0x,c0y,c0z,c1x,...].
            for sample_index, weights in enumerate(basis):
                jacobian = np.kron(weights[None, :], np.eye(3))
                sampled_cov[sample_index] = jacobian @ block @ jacobian.T
        edge_cov[edge_id] = sampled_cov
    nodes = {
        str(node_id): np.asarray(xyz, dtype=np.float64)
        for node_id, xyz in fitted.nodes3d.items()
    }
    node_cov: dict[str, Array] = {}
    for node_id in topology.node_kinds:
        key = f"node:{node_id}"
        if key in variable_slices and fitted.covariance.size:
            start, stop = variable_slices[key]
            node_cov[node_id] = np.asarray(
                fitted.covariance[start:stop, start:stop], dtype=np.float64
            )
        else:
            node_cov[node_id] = np.full((3, 3), np.nan)
    if method == METHOD_CN:
        # C-N has no node variables.  Score its physical node as the
        # mean of incident edge endpoints and propagate the sampled endpoint
        # covariance approximation.
        nodes, node_cov, _ = _derive_nodes_from_edges(
            topology, edges3d, edge_cov, share=False
        )
    calibration = {
        int(vid): _json_safe(value)
        for vid, value in getattr(fitted, "calibration", {}).items()
    }
    return ReconstructionResult(
        method=method,
        nodes3d=nodes,
        edges3d=edges3d,
        edge_covariances=edge_cov,
        node_covariances=node_cov,
        train_view_ids=tuple(sorted(observations)),
        reference_view_id=topology.reference_view_id,
        calibration=calibration,
        diagnostics={
            "solver": "continuous_curve_graph.fit_continuous_curve_graph",
            "graph_diagnostics": _json_safe(getattr(fitted, "diagnostics", {})),
            "visibility_evidence_contract": (
                "C-V pilot approximation: image-trace visibility fraction "
                "is frozen as a model-s hard envelope; valid only for the "
                "deterministically oriented bundled phantoms"
                if method == METHOD_CV
                else "latent path uses presence on observed indices and a full "
                "physical-s hard envelope; no 2-D trace interval is treated "
                "as a model-s prior"
            ),
        },
        status=str(getattr(fitted, "status", "ok")),
    )


def fit_reconstruction_method(
    method: str,
    *,
    topology: FixedTopology,
    views: Mapping[int, ValidationView],
    observations: Mapping[int, ExtractedView],
    config: ReconstructionConfig = ReconstructionConfig(),
) -> ReconstructionResult:
    """Fit one of the seven validation methods to extracted views."""
    canonical = _canonical_method_name(method)
    if len(observations) < 2:
        raise ValueError("reconstruction requires at least two training views")
    if topology.reference_view_id not in views:
        raise ValueError("views must retain global reference metadata")
    if canonical in {METHOD_B2, METHOD_E1, METHOD_B3, METHOD_B3N}:
        return _fit_pointwise_method(canonical, topology, views, observations, config)
    if config.prefer_production_solver and _production_solver_available():
        return _fit_production_continuous(
            canonical, topology, views, observations, config
        )
    return _fit_local_continuous_fallback(
        canonical, topology, views, observations, config
    )


def run_reconstruction_method(
    case: BlindImageCase,
    method: str,
    *,
    train_view_ids: Sequence[int] | None = None,
    config: ReconstructionConfig = ReconstructionConfig(),
    stage: str = "fit",
) -> ReconstructionResult:
    """Blind image-level reconstruction entry point."""
    ids = tuple(sorted(case.views if train_view_ids is None else train_view_ids))
    observations = case.observations(ids, stage=stage)
    fit_views = _sanitised_fit_views(case.views, ids)
    return fit_reconstruction_method(
        method,
        topology=topology_only(case.truth),
        # Only nominal metadata remain available for every view.  Pixels,
        # renderer truth, missing intervals and true calibration fields are
        # absent from this interface; external fiducials are retained only for
        # views whose images belong to the training fold.
        views=fit_views,
        observations=observations,
        config=config,
    )


# ---------------------------------------------------------------------------
# Node/edge metrics
# ---------------------------------------------------------------------------


def _curve_length(points: Array) -> float:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]
    if len(pts) < 2:
        return math.nan
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _nearest_distances(a: Array, b: Array) -> Array:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    aa = aa[np.all(np.isfinite(aa), axis=1)]
    bb = bb[np.all(np.isfinite(bb), axis=1)]
    if len(aa) == 0 or len(bb) == 0:
        return np.array([math.nan], dtype=np.float64)
    # Validation curves are small; a direct implementation avoids hiding
    # metric behaviour behind an optional nearest-neighbour dependency.
    squared = np.sum((aa[:, None, :] - bb[None, :, :]) ** 2, axis=2)
    return np.sqrt(np.min(squared, axis=1))


def _point_to_polyline_distances(points: Array, polyline: Array) -> Array:
    """Exact Euclidean distance from each point to a piecewise-linear curve."""

    query = np.asarray(points, dtype=np.float64)
    curve = np.asarray(polyline, dtype=np.float64)
    query = query[np.all(np.isfinite(query), axis=1)]
    curve = curve[np.all(np.isfinite(curve), axis=1)]
    if len(query) == 0 or len(curve) == 0:
        return np.array([math.nan], dtype=np.float64)
    if len(curve) == 1:
        return np.linalg.norm(query - curve[0], axis=1)
    starts = curve[:-1]
    vectors = curve[1:] - starts
    squared_lengths = np.sum(vectors * vectors, axis=1)
    nondegenerate = squared_lengths > 1.0e-18
    starts = starts[nondegenerate]
    vectors = vectors[nondegenerate]
    squared_lengths = squared_lengths[nondegenerate]
    if len(starts) == 0:
        return np.linalg.norm(query - curve[0], axis=1)
    offsets = query[:, None, :] - starts[None, :, :]
    fractions = np.sum(offsets * vectors[None, :, :], axis=2) / squared_lengths[None, :]
    fractions = np.clip(fractions, 0.0, 1.0)
    closest = starts[None, :, :] + fractions[:, :, None] * vectors[None, :, :]
    distances = np.linalg.norm(query[:, None, :] - closest, axis=2)
    return np.min(distances, axis=1)


_EDGE_DISTANCE_ARCLENGTH_SAMPLES = 2048


def _global_arclength_midpoint_samples(
    polyline: Array,
    n_samples: int = _EDGE_DISTANCE_ARCLENGTH_SAMPLES,
) -> Array:
    """Sample a polyline on one global equal-arc-length midpoint grid.

    The grid is defined from total cumulative length rather than per-segment
    quadrature nodes.  Adding or removing collinear interior vertices
    therefore leaves the samples unchanged up to floating-point round-off.
    Midpoints also avoid counting a duplicated periodic seam endpoint twice.
    """

    curve = np.asarray(polyline, dtype=np.float64)
    curve = curve[np.all(np.isfinite(curve), axis=1)]
    if len(curve) == 0:
        dimension = (
            int(np.asarray(polyline).shape[1]) if np.asarray(polyline).ndim == 2 else 2
        )
        return np.empty((0, dimension), dtype=np.float64)
    sample_count = max(8, int(n_samples))
    if len(curve) == 1:
        return np.repeat(curve, sample_count, axis=0)
    vectors = np.diff(curve, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    total_length = float(cumulative[-1])
    if total_length <= 1.0e-12:
        return np.repeat(curve[:1], sample_count, axis=0)
    targets = (np.arange(sample_count, dtype=np.float64) + 0.5) * (
        total_length / sample_count
    )
    segment_index = np.searchsorted(cumulative, targets, side="right") - 1
    segment_index = np.clip(segment_index, 0, len(lengths) - 1)
    segment_length = lengths[segment_index]
    fraction = np.divide(
        targets - cumulative[segment_index],
        segment_length,
        out=np.zeros_like(targets),
        where=segment_length > 1.0e-12,
    )
    return curve[segment_index] + fraction[:, None] * vectors[segment_index]


def edge_distance_metrics(predicted: Array, reference: Array) -> dict[str, float]:
    """Numerical arc-length symmetric mean, HD95 and length errors.

    Directed distances are exact point-to-target-polyline distances evaluated
    on a fixed dense global equal-arc-length midpoint grid.  The rule is
    invariant to collinear vertex subdivision and avoids duplicated periodic
    seam weighting.  It is a converged numerical approximation to the
    arc-length distribution, not an analytic continuous-curve integral.
    """

    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    valid_shape = pred.ndim == 2 and ref.ndim == 2 and pred.shape[1:] == ref.shape[1:]
    if (
        not valid_shape
        or len(pred) == 0
        or len(ref) == 0
        or not np.all(np.isfinite(pred))
        or not np.all(np.isfinite(ref))
    ):
        return {
            "symmetric_distance": math.nan,
            "hd95": math.nan,
            "length_predicted": math.nan,
            "length_reference": math.nan,
            "length_error_absolute": math.nan,
            "length_error_relative": math.nan,
            "curvature_mae": math.nan,
            "out_of_plane_rmse": math.nan,
            "out_of_plane_span_error": math.nan,
        }
    pred_finite = pred
    ref_finite = ref
    length_pred = _curve_length(pred_finite)
    length_ref = _curve_length(ref_finite)
    if (
        not math.isfinite(length_pred)
        or not math.isfinite(length_ref)
        or length_pred <= 1.0e-12
        or length_ref <= 1.0e-12
    ):
        return {
            "symmetric_distance": math.nan,
            "hd95": math.nan,
            "length_predicted": length_pred,
            "length_reference": length_ref,
            "length_error_absolute": (
                abs(length_pred - length_ref)
                if math.isfinite(length_pred) and math.isfinite(length_ref)
                else math.nan
            ),
            "length_error_relative": math.nan,
            "curvature_mae": math.nan,
            "out_of_plane_rmse": math.nan,
            "out_of_plane_span_error": math.nan,
        }
    pred_query = _global_arclength_midpoint_samples(pred_finite)
    ref_query = _global_arclength_midpoint_samples(ref_finite)
    forward = _point_to_polyline_distances(pred_query, ref)
    reverse = _point_to_polyline_distances(ref_query, pred)
    forward_mean = float(np.mean(forward))
    reverse_mean = float(np.mean(reverse))
    symmetric = 0.5 * (forward_mean + reverse_mean)
    combined = np.r_[forward, reverse]
    hd95 = float(np.quantile(combined, 0.95))
    absolute = abs(length_pred - length_ref)
    relative = absolute / max(length_ref, 1.0e-12)
    # Exploratory secondary metrics use normalized arc-length alignment. The
    # endpoint direction is chosen without reading any solver parameterization.
    aligned_pred = _global_arclength_midpoint_samples(pred_finite, 256)
    aligned_ref = _global_arclength_midpoint_samples(ref_finite, 256)
    pred_closed = np.linalg.norm(pred_finite[0] - pred_finite[-1]) <= 1.0e-8
    ref_closed = np.linalg.norm(ref_finite[0] - ref_finite[-1]) <= 1.0e-8
    if pred_closed and ref_closed:
        candidates = []
        for oriented in (aligned_ref, aligned_ref[::-1]):
            for shift in range(len(oriented)):
                shifted = np.roll(oriented, shift, axis=0)
                cost = float(np.mean(np.linalg.norm(aligned_pred - shifted, axis=1)))
                candidates.append((cost, shifted))
        aligned_ref = min(candidates, key=lambda item: item[0])[1]
    else:
        reverse_cost = float(
            np.mean(np.linalg.norm(aligned_pred - aligned_ref[::-1], axis=1))
        )
        forward_cost = float(
            np.mean(np.linalg.norm(aligned_pred - aligned_ref, axis=1))
        )
        if reverse_cost < forward_cost:
            aligned_ref = aligned_ref[::-1]

    def curvature(curve: Array) -> Array:
        first = np.gradient(curve, axis=0)
        second = np.gradient(first, axis=0)
        if curve.shape[1] == 2:
            numerator = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
        else:
            numerator = np.linalg.norm(np.cross(first, second), axis=1)
        denominator = np.linalg.norm(first, axis=1) ** 3
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 1.0e-12,
        )

    curvature_mae = float(
        np.mean(np.abs(curvature(aligned_pred) - curvature(aligned_ref)))
    )
    if aligned_pred.shape[1] >= 3:
        out_of_plane_rmse = float(
            np.sqrt(np.mean((aligned_pred[:, 2] - aligned_ref[:, 2]) ** 2))
        )
        out_of_plane_span_error = abs(
            float(np.ptp(aligned_pred[:, 2])) - float(np.ptp(aligned_ref[:, 2]))
        )
    else:
        out_of_plane_rmse = math.nan
        out_of_plane_span_error = math.nan
    return {
        "symmetric_distance": symmetric,
        "hd95": hd95,
        "length_predicted": length_pred,
        "length_reference": length_ref,
        "length_error_absolute": absolute,
        "length_error_relative": relative,
        "curvature_mae": curvature_mae,
        "out_of_plane_rmse": out_of_plane_rmse,
        "out_of_plane_span_error": out_of_plane_span_error,
    }


def _edge_geometry_metrics_are_finite(
    metrics: Mapping[str, Any],
) -> bool:
    return all(
        math.isfinite(float(metrics.get(name, math.nan)))
        for name in (
            "symmetric_distance",
            "hd95",
            "length_error_absolute",
            "length_error_relative",
        )
    )


def _truth_graph_failure_distance(truth: TruthGraph) -> float:
    points = [
        np.asarray(edge.points3d, dtype=np.float64)
        for edge in truth.edges.values()
        if len(edge.points3d)
    ]
    stacked = np.vstack(points) if points else np.zeros((1, 3))
    extent = float(np.linalg.norm(np.ptp(stacked, axis=0)))
    return 2.0 * max(extent, 1.0)


def _resample_polyline_nd(polyline: Array, n: int) -> Array:
    pts = np.asarray(polyline, dtype=np.float64)
    if len(pts) == 0:
        return np.full((int(n), 3), np.nan)
    if len(pts) == 1:
        return np.repeat(pts, int(n), axis=0)
    increments = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    parameter = np.r_[0.0, np.cumsum(increments)]
    keep = np.r_[True, np.diff(parameter) > 1.0e-12]
    pts, parameter = pts[keep], parameter[keep]
    if len(pts) == 1:
        return np.repeat(pts, int(n), axis=0)
    target = np.linspace(parameter[0], parameter[-1], int(n))
    return np.column_stack(
        [np.interp(target, parameter, pts[:, dim]) for dim in range(pts.shape[1])]
    )


def _incident_endpoint_predictions(
    topology: FixedTopology,
    edges3d: Mapping[str, Array],
) -> dict[str, list[Array]]:
    endpoint_predictions: dict[str, list[Array]] = {
        node_id: [] for node_id in topology.node_kinds
    }
    for edge_id, (start, end) in topology.edge_nodes.items():
        curve = edges3d.get(edge_id)
        if curve is None or len(curve) == 0:
            continue
        endpoint_predictions[start].append(np.asarray(curve[0], dtype=np.float64))
        endpoint_predictions[end].append(np.asarray(curve[-1], dtype=np.float64))
    return endpoint_predictions


def _node_junction_gap(endpoint_values: Sequence[Array]) -> float:
    finite = [
        np.asarray(p, dtype=float) for p in endpoint_values if np.all(np.isfinite(p))
    ]
    if len(finite) < 2:
        return 0.0 if len(finite) == 1 else math.nan
    points = np.asarray(finite)
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    return float(np.max(distances))


def evaluate_reconstruction_3d(
    result: ReconstructionResult,
    truth: TruthGraph,
) -> dict[str, Any]:
    """Evaluate co-primary node and edge geometry in the reference frame."""
    topology = topology_only(truth)
    failure_distance = _truth_graph_failure_distance(truth)
    node_metrics: dict[str, dict[str, float]] = {}
    for node_id, truth_node in truth.nodes.items():
        if truth_node.kind == "virtual_seam":
            continue
        predicted = result.nodes3d.get(node_id)
        finite = bool(
            predicted is not None
            and np.asarray(predicted).shape == np.asarray(truth_node.xyz).shape
            and np.all(np.isfinite(predicted))
        )
        error = (
            float(np.linalg.norm(np.asarray(predicted) - truth_node.xyz))
            if finite
            else failure_distance
        )
        node_metrics[node_id] = {
            "error": error,
            "penalized_pipeline_failure": not finite,
        }

    edge_metrics: dict[str, dict[str, float]] = {}
    for edge_id, truth_edge in truth.edges.items():
        if edge_id not in result.edges3d:
            edge_metrics[edge_id] = {
                "symmetric_distance": failure_distance,
                "hd95": failure_distance,
                "length_predicted": math.nan,
                "length_reference": math.nan,
                "length_error_absolute": failure_distance,
                "length_error_relative": 2.0,
                "curvature_mae": math.nan,
                "out_of_plane_rmse": math.nan,
                "out_of_plane_span_error": math.nan,
                "penalized_pipeline_failure": True,
            }
            continue
        metrics = edge_distance_metrics(result.edges3d[edge_id], truth_edge.points3d)
        if _edge_geometry_metrics_are_finite(metrics):
            edge_metrics[edge_id] = {
                **metrics,
                "penalized_pipeline_failure": False,
            }
        else:
            edge_metrics[edge_id] = {
                "symmetric_distance": failure_distance,
                "hd95": failure_distance,
                "length_predicted": metrics.get("length_predicted", math.nan),
                "length_reference": metrics.get(
                    "length_reference",
                    _curve_length(truth_edge.points3d),
                ),
                "length_error_absolute": failure_distance,
                "length_error_relative": 2.0,
                "curvature_mae": math.nan,
                "out_of_plane_rmse": math.nan,
                "out_of_plane_span_error": math.nan,
                "penalized_pipeline_failure": True,
            }

    endpoint_predictions = _incident_endpoint_predictions(topology, result.edges3d)
    junction_gap = {
        node_id: _node_junction_gap(endpoint_predictions[node_id])
        for node_id, kind in topology.node_kinds.items()
        if kind == "junction"
    }
    node_errors = [m["error"] for m in node_metrics.values()]
    symmetric = [m["symmetric_distance"] for m in edge_metrics.values()]
    hd95 = [m["hd95"] for m in edge_metrics.values()]
    length_rel = [m["length_error_relative"] for m in edge_metrics.values()]
    curvature_mae = [m["curvature_mae"] for m in edge_metrics.values()]
    out_of_plane_rmse = [m["out_of_plane_rmse"] for m in edge_metrics.values()]
    out_of_plane_span = [m["out_of_plane_span_error"] for m in edge_metrics.values()]
    return {
        "method": result.method,
        "status": result.status,
        "node": node_metrics,
        "edge": edge_metrics,
        "junction_gap": junction_gap,
        "failure_policy": (
            "fixed topology gives every physical node and edge a fixed "
            "denominator; an absent, nonfinite or zero-length prediction "
            "receives twice the truth-graph spatial extent (relative length "
            "loss 2) instead of being removed by NaN aggregation"
        ),
        "macro": {
            "node_error_mean": _nanmean_or_nan(node_errors),
            "node_error_max": _nanmax_or_nan(node_errors),
            "edge_symmetric_distance_mean": _nanmean_or_nan(symmetric),
            "edge_hd95_mean": _nanmean_or_nan(hd95),
            "edge_length_error_relative_mean": _nanmean_or_nan(length_rel),
            "edge_curvature_mae_mean_exploratory": _nanmean_or_nan(curvature_mae),
            "edge_out_of_plane_rmse_mean_exploratory": _nanmean_or_nan(
                out_of_plane_rmse
            ),
            "edge_out_of_plane_span_error_mean_exploratory": _nanmean_or_nan(
                out_of_plane_span
            ),
            "n_secondary_metric_valid_edges": int(
                sum(math.isfinite(float(value)) for value in curvature_mae)
            ),
            "junction_gap_max": _nanmax_or_nan(list(junction_gap.values())),
            "n_penalized_nodes": int(
                sum(
                    bool(item["penalized_pipeline_failure"])
                    for item in node_metrics.values()
                )
            ),
            "n_penalized_edges": int(
                sum(
                    bool(item["penalized_pipeline_failure"])
                    for item in edge_metrics.values()
                )
            ),
        },
    }


def _strict_path_from_cost(cost: Array) -> Array:
    """Return the minimum-cost strictly increasing column index per row."""

    matrix = np.asarray(cost, dtype=np.float64)
    n_rows, n_columns = matrix.shape
    if n_rows > n_columns:
        raise ValueError("strict alignment needs at least as many truth points")
    dynamic = np.full_like(matrix, np.inf)
    parent = np.full((n_rows, n_columns), -1, dtype=np.int32)
    dynamic[0] = matrix[0]
    for row in range(1, n_rows):
        previous = dynamic[row - 1]
        prefix = np.minimum.accumulate(previous)
        is_best = (previous == prefix) & np.isfinite(prefix)
        prefix_index = np.maximum.accumulate(
            np.where(is_best, np.arange(n_columns), -1)
        )
        dynamic[row, 1:] = matrix[row, 1:] + prefix[:-1]
        parent[row, 1:] = prefix_index[:-1]
    last = int(np.argmin(dynamic[-1]))
    if not np.isfinite(dynamic[-1, last]):
        raise ValueError("no finite strict geometry alignment")
    indices = np.empty(n_rows, dtype=int)
    indices[-1] = last
    for row in range(n_rows - 1, 0, -1):
        indices[row - 1] = parent[row, indices[row]]
    return indices


def _truth_parameter_for_solver_grid(
    result: ReconstructionResult,
    edge_id: str,
    parameter: Array,
    truth_edge: TruthEdge,
) -> Array:
    """Post-fit monotone geometry alignment to renderer material parameter."""

    curve = np.asarray(result.edges3d[edge_id], dtype=np.float64)
    grid = np.asarray(parameter, dtype=np.float64)
    curve_parameter = np.linspace(0.0, 1.0, len(curve))
    predicted = np.column_stack(
        [np.interp(grid, curve_parameter, curve[:, dim]) for dim in range(3)]
    )
    truth_points = np.asarray(truth_edge.points3d, dtype=np.float64)
    if (
        truth_edge.periodic
        and len(truth_points) > 1
        and np.linalg.norm(truth_points[0] - truth_points[-1]) < 1e-8
    ):
        truth_points = truth_points[:-1]
    target_count = max(len(truth_points), 2 * len(predicted), 16)
    if truth_edge.periodic:
        # Renderer intervals use its original uniform material parameter,
        # not normalized 3-D arc length.
        source_parameter = np.arange(len(truth_points) + 1, dtype=np.float64) / max(
            len(truth_points), 1
        )
        closed = np.vstack([truth_points, truth_points[0]])
        truth_parameter = np.arange(target_count, dtype=np.float64) / target_count
        dense = np.column_stack(
            [
                np.interp(
                    truth_parameter,
                    source_parameter,
                    closed[:, dim],
                )
                for dim in range(3)
            ]
        )
        base_orders = (
            np.arange(len(dense), dtype=int),
            np.arange(len(dense) - 1, -1, -1, dtype=int),
        )
        best: tuple[float, Array] | None = None
        for base_order in base_orders:
            for seam in range(len(dense)):
                order = np.roll(base_order, -seam)
                cost = np.sum(
                    (predicted[:, None, :] - dense[order][None, :, :]) ** 2,
                    axis=2,
                )
                indices = _strict_path_from_cost(cost)
                value = float(np.sum(cost[np.arange(len(predicted)), indices]))
                mapped = truth_parameter[order[indices]]
                if best is None or value < best[0]:
                    best = (value, mapped)
        if best is None:
            raise ValueError("periodic truth alignment failed")
        return best[1]

    source_parameter = np.linspace(0.0, 1.0, len(truth_points))
    truth_parameter = np.linspace(0.0, 1.0, target_count)
    dense = np.column_stack(
        [
            np.interp(
                truth_parameter,
                source_parameter,
                truth_points[:, dim],
            )
            for dim in range(3)
        ]
    )
    # Open-edge start/end nodes are labelled physical identities.  Reversing
    # material t during truth scoring would conceal an orientation error.
    cost = np.sum(
        (predicted[:, None, :] - dense[None, :, :]) ** 2,
        axis=2,
    )
    indices = _strict_path_from_cost(cost)
    return truth_parameter[indices]


def _mask_boundary_positions(mask: Array, periodic: bool) -> Array:
    values = np.asarray(mask, dtype=bool)
    if len(values) < 2:
        return np.empty(0, dtype=np.float64)
    grid_denominator = len(values) if periodic else len(values) - 1
    positions = list(
        (np.flatnonzero(values[1:] != values[:-1]) + 0.5) / grid_denominator
    )
    if periodic and values[0] != values[-1]:
        positions.append(0.0)
    return np.asarray(positions, dtype=np.float64)


def _boundary_distance(predicted: Array, truth: Array, *, periodic: bool) -> float:
    first = np.asarray(predicted, dtype=np.float64)
    second = np.asarray(truth, dtype=np.float64)
    if len(first) == 0 and len(second) == 0:
        return 0.0
    if len(first) == 0 or len(second) == 0:
        return 1.0
    distances = np.abs(first[:, None] - second[None, :])
    if periodic:
        distances = np.minimum(distances, 1.0 - distances)
    return 0.5 * (
        float(np.mean(np.min(distances, axis=1)))
        + float(np.mean(np.min(distances, axis=0)))
    )


def evaluate_visibility_state(
    result: ReconstructionResult,
    case: BlindImageCase,
    *,
    missing_correspondence_transition_penalty: float = 32.0,
) -> dict[str, Any]:
    """Score inferred availability on a fixed edge × training-view denominator.

    A visibility-capable method can succeed globally even when one edge-view
    path is absent or malformed because the edge remains reconstructible from
    other views.  Such an edge-view is a pipeline failure, not a reason to
    shrink the visibility denominator.  It therefore receives fixed worst
    scores instead of being silently omitted.
    """

    correspondence = result.diagnostics.get("graph_diagnostics", {}).get(
        "correspondence", {}
    )
    records: dict[str, dict[str, Any]] = {}
    visibility_capable = result.method in VISIBILITY_CAPABLE_METHODS
    if not visibility_capable:
        return {
            "definition": (
                "not applicable: this method does not estimate or freeze a "
                "solver-grid local availability state"
            ),
            "edge_view": {},
            "macro": {
                "availability_accuracy_mean": math.nan,
                "visible_iou_mean": math.nan,
                "missing_iou_mean_on_truth_missing": math.nan,
                "boundary_symmetric_error_mean": math.nan,
                "transition_count_error_mean": math.nan,
                "n_expected_edge_views": 0,
                "n_scored_edge_views": 0,
                "n_penalized_edge_views": 0,
                "n_truth_missing_edge_views": 0,
            },
        }

    def failure_record(
        edge_id: str,
        view_id: int,
        *,
        status: str,
    ) -> dict[str, Any]:
        truth_edge = case.truth.edges[edge_id]
        parameter = np.linspace(
            0.0,
            1.0,
            max(4, int(round(missing_correspondence_transition_penalty))),
            endpoint=not truth_edge.periodic,
        )
        truth_visible = np.ones(len(parameter), dtype=bool)
        for lo, hi in case.views[int(view_id)].missing_intervals_by_edge.get(
            edge_id, ()
        ):
            truth_visible &= ~(
                (parameter >= float(lo) - 1e-12) & (parameter <= float(hi) + 1e-12)
            )
        truth_boundaries = _mask_boundary_positions(truth_visible, truth_edge.periodic)
        return {
            "visibility_mode": "pipeline-missing-state",
            "visibility_scoring_status": status,
            "availability_accuracy": 0.0,
            "visible_iou": 0.0,
            "missing_iou": 0.0,
            "boundary_symmetric_error": 1.0,
            "predicted_transition_count": None,
            "truth_transition_count": int(len(truth_boundaries)),
            "transition_count_error": float(missing_correspondence_transition_penalty),
            "truth_has_missing": bool(np.any(~truth_visible)),
            "truth_missing_fraction": float(np.mean(~truth_visible)),
            "predicted_missing_fraction": math.nan,
            "truth_parameter_alignment": (
                "fixed post-fit material scoring grid; no valid solver path "
                "was available"
            ),
            "penalized_pipeline_failure": True,
        }

    for edge_id in case.truth.edges:
        for view_id in result.train_view_ids:
            key = f"{edge_id}:{view_id}"
            info = correspondence.get(key)
            if not isinstance(info, Mapping):
                records[key] = failure_record(
                    edge_id,
                    int(view_id),
                    status="missing_correspondence",
                )
                continue
            parameter = np.asarray(info.get("parameter_grid_s", ()), dtype=np.float64)
            predicted = np.asarray(
                info.get("visibility_mask_on_parameter_grid", ()),
                dtype=bool,
            )
            if (
                parameter.ndim != 1
                or predicted.shape != parameter.shape
                or len(parameter) == 0
                or edge_id not in result.edges3d
            ):
                records[key] = failure_record(
                    edge_id,
                    int(view_id),
                    status="invalid_correspondence_state",
                )
                continue
            truth_edge = case.truth.edges[edge_id]
            try:
                material_parameter = _truth_parameter_for_solver_grid(
                    result,
                    edge_id,
                    parameter,
                    truth_edge,
                )
            except (ValueError, np.linalg.LinAlgError):
                records[key] = failure_record(
                    edge_id,
                    int(view_id),
                    status="truth_alignment_failed",
                )
                continue
            truth_visible = np.ones(len(parameter), dtype=bool)
            missing_intervals = case.views[int(view_id)].missing_intervals_by_edge.get(
                edge_id, ()
            )
            for lo, hi in missing_intervals:
                truth_visible &= ~(
                    (material_parameter >= float(lo) - 1e-12)
                    & (material_parameter <= float(hi) + 1e-12)
                )
            truth_missing = ~truth_visible
            predicted_missing = ~predicted
            visible_union = np.sum(truth_visible | predicted)
            missing_union = np.sum(truth_missing | predicted_missing)
            visible_iou = (
                float(np.sum(truth_visible & predicted)) / visible_union
                if visible_union
                else 1.0
            )
            missing_iou = (
                float(np.sum(truth_missing & predicted_missing)) / missing_union
                if missing_union
                else 1.0
            )
            predicted_boundaries = _mask_boundary_positions(
                predicted, truth_edge.periodic
            )
            truth_boundaries = _mask_boundary_positions(
                truth_visible, truth_edge.periodic
            )
            records[key] = {
                "visibility_mode": info.get("visibility_mode"),
                "availability_accuracy": float(np.mean(truth_visible == predicted)),
                "visible_iou": visible_iou,
                "missing_iou": missing_iou,
                "boundary_symmetric_error": _boundary_distance(
                    predicted_boundaries,
                    truth_boundaries,
                    periodic=truth_edge.periodic,
                ),
                "predicted_transition_count": int(len(predicted_boundaries)),
                "truth_transition_count": int(len(truth_boundaries)),
                "transition_count_error": int(
                    abs(len(predicted_boundaries) - len(truth_boundaries))
                ),
                "truth_has_missing": bool(np.any(truth_missing)),
                "truth_missing_fraction": float(np.mean(truth_missing)),
                "predicted_missing_fraction": float(np.mean(predicted_missing)),
                "truth_parameter_alignment": (
                    "post-fit strict monotone 3D geometry alignment; "
                    "periodic edges enumerate direction and cyclic seam"
                ),
                "penalized_pipeline_failure": False,
            }
    all_records = list(records.values())
    missing_records = [record for record in all_records if record["truth_has_missing"]]
    return {
        "definition": (
            "post-fit scoring of local geometric evidence availability on "
            "the solver parameter grid; truth missing intervals are read "
            "only after reconstruction; every fixed-topology edge × training "
            "view remains in the pipeline denominator, with a fixed worst "
            "score for a missing or invalid correspondence state"
        ),
        "edge_view": records,
        "macro": {
            "availability_accuracy_mean": _nanmean_or_nan(
                [record["availability_accuracy"] for record in all_records]
            ),
            "visible_iou_mean": _nanmean_or_nan(
                [record["visible_iou"] for record in all_records]
            ),
            "missing_iou_mean_on_truth_missing": _nanmean_or_nan(
                [record["missing_iou"] for record in missing_records]
            ),
            "boundary_symmetric_error_mean": _nanmean_or_nan(
                [record["boundary_symmetric_error"] for record in all_records]
            ),
            "transition_count_error_mean": _nanmean_or_nan(
                [record["transition_count_error"] for record in all_records]
            ),
            "n_expected_edge_views": int(
                len(case.truth.edges) * len(result.train_view_ids)
            ),
            "n_scored_edge_views": len(all_records),
            "n_penalized_edge_views": int(
                sum(
                    bool(record["penalized_pipeline_failure"]) for record in all_records
                )
            ),
            "n_truth_missing_edge_views": len(missing_records),
        },
    }


def _nanmean_or_nan(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(arr)) if arr.size and np.any(np.isfinite(arr)) else math.nan


def _nanmedian_or_nan(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return (
        float(np.nanmedian(arr)) if arr.size and np.any(np.isfinite(arr)) else math.nan
    )


def _nanmax_or_nan(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmax(arr)) if arr.size and np.any(np.isfinite(arr)) else math.nan


def _project_result_edge(
    result: ReconstructionResult,
    edge_id: str,
    view: ValidationView,
    reference_view: ValidationView,
) -> Array:
    calibration = result.calibration.get(view.view_id, {})
    P, t = _view_projection_matrix(view, reference_view, calibration)
    return (P @ np.asarray(result.edges3d[edge_id]).T).T + t


def _project_result_node(
    result: ReconstructionResult,
    node_id: str,
    view: ValidationView,
    reference_view: ValidationView,
) -> Array:
    calibration = result.calibration.get(view.view_id, {})
    P, t = _view_projection_matrix(view, reference_view, calibration)
    return P @ np.asarray(result.nodes3d[node_id], dtype=np.float64) + t


def _project_truth_for_postfit_score(
    case: BlindImageCase,
    view_id: int,
    points3d: Array,
) -> Array:
    """Project renderer truth only after a LOVO fit has been frozen."""

    view = case.views[int(view_id)]
    reference = case.views[case.truth.reference_view_id]
    true_tilt = (
        float(view.true_tilt_deg)
        if view.true_tilt_deg is not None
        else float(view.tilt_deg)
    )
    reference_true_tilt = (
        float(reference.true_tilt_deg)
        if reference.true_tilt_deg is not None
        else float(reference.tilt_deg)
    )
    true_phi = (
        float(view.true_phi_deg)
        if view.true_phi_deg is not None
        else float(view.phi_deg)
    )
    return project_orthographic(
        np.asarray(points3d, dtype=np.float64),
        true_tilt - reference_true_tilt,
        true_phi,
        affine=np.asarray(view.true_affine, dtype=np.float64),
        translation=np.asarray(view.true_translation, dtype=np.float64),
    )


def _truth_visible_directed_projection_metrics(
    predicted: Array,
    truth_projected: Array,
    missing_intervals: Sequence[Interval],
    *,
    periodic: bool = False,
    n_samples: int = 160,
) -> dict[str, Any]:
    """Reparameterisation-invariant held-out truth-visible geometry errors.

    Renderer truth is sampled on its fixed material parameter solely after
    fitting.  The score is the directed distance from each truth-visible
    reference point to the complete predicted polyline.  It therefore asks
    whether the prediction covers the visible truth geometry without pairing
    two methods' unrelated internal spline/index parameterisations.  The
    complementary full-edge symmetric score remains responsible for
    penalising extraneous or inaccurate geometry outside this stratum.
    """
    sample_count = max(8, int(n_samples))
    predicted_polyline = np.asarray(predicted, dtype=np.float64)
    truth_sample = _resample_polyline(
        np.asarray(truth_projected, dtype=np.float64),
        sample_count + int(periodic),
        parameter=np.linspace(0.0, 1.0, len(truth_projected)),
    )
    if periodic:
        # The renderer closes periodic truth with a duplicated seam point.
        # Excluding the second copy avoids double-weighting t=0=1.
        truth_sample = truth_sample[:-1]
        parameter = np.linspace(0.0, 1.0, sample_count, endpoint=False)
    else:
        parameter = np.linspace(0.0, 1.0, sample_count)
    visible = np.ones(sample_count, dtype=bool)
    for lo, hi in missing_intervals:
        visible &= ~(
            (parameter >= float(lo) - 1e-12) & (parameter <= float(hi) + 1e-12)
        )
    errors = _point_to_polyline_distances(
        truth_sample[visible],
        predicted_polyline,
    )
    errors = errors[np.isfinite(errors)]
    return {
        "truth_visible_directed_distance_mean": (
            float(np.mean(errors)) if len(errors) else math.nan
        ),
        "truth_visible_directed_distance_hd95": (
            float(np.percentile(errors, 95.0)) if len(errors) else math.nan
        ),
        "truth_visible_fraction": float(np.mean(visible)),
        "n_truth_visible_samples": int(np.sum(visible)),
        "truth_visible_score_status": (
            "ok" if len(errors) else "no_truth_visible_samples"
        ),
        "truth_visible_score_definition": (
            "directed renderer-truth-visible point-to-predicted-polyline "
            "distance, uniformly weighted on renderer material t and not "
            "intersected with an additional image-FOV mask; invariant to the "
            "fitted curve parameterisation"
        ),
    }


# ---------------------------------------------------------------------------
# Strict leave-one-view-out
# ---------------------------------------------------------------------------


def strict_leave_one_view_out(
    case: BlindImageCase,
    method: str,
    held_out_view_id: int,
    *,
    config: ReconstructionConfig = ReconstructionConfig(),
) -> LeaveOneViewOutResult:
    """Fit without any held-out pixels, annotation, calibration or tuning.

    The held-out image is accessed only after fitting finishes.  Nominal
    acquisition covariates for all views remain conditioned-on metadata
    (including the global reference convention); the held-out image,
    extracted centre-line and calibration residual never enter fitting.
    """
    held = int(held_out_view_id)
    if held not in case.views:
        raise KeyError(f"held-out view {held} is absent")
    train = tuple(sorted(vid for vid in case.views if vid != held))
    if len(train) < 2:
        raise ValueError("strict LOVO needs at least two remaining training views")
    config_hash = config.frozen_hash()
    contract_source_paths = (
        Path(__file__).resolve(),
        Path(__file__).resolve().with_name("continuous_curve_graph.py"),
    )
    fit_contract_components = {
        "method": _canonical_method_name(method),
        "reconstruction_config": asdict(config),
        "extraction_config": asdict(case.extraction_config),
        "topology_kind": case.truth.topology_kind,
        "topology_version": case.truth.topology_version,
        "reference_view_id": int(case.truth.reference_view_id),
        "node_kinds": {
            node_id: node.kind for node_id, node in sorted(case.truth.nodes.items())
        },
        "edge_incidence": {
            edge_id: [
                edge.start_node_id,
                edge.end_node_id,
                bool(edge.periodic),
            ]
            for edge_id, edge in sorted(case.truth.edges.items())
        },
        "train_view_ids": list(train),
        "metadata_view_ids": sorted(int(view_id) for view_id in case.views),
        "nominal_view_metadata_and_training_calibration_evidence": {
            str(view_id): {
                "tilt_deg": float(view.tilt_deg),
                "phi_deg": float(view.phi_deg),
                "image_center_xy": np.asarray(
                    view.image_center_xy, dtype=float
                ).tolist(),
                "pixel_scale": float(view.pixel_scale),
                "training_external_calibration_observations": (
                    [
                        {
                            "point3d": np.asarray(item.point3d, dtype=float).tolist(),
                            "xy": np.asarray(item.xy, dtype=float).tolist(),
                            "sigma_px": float(item.sigma_px),
                            "confidence": float(item.confidence),
                        }
                        for item in view.external_calibration_observations
                    ]
                    if int(view_id) in train
                    else []
                ),
            }
            for view_id, view in sorted(case.views.items())
        },
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in contract_source_paths
            if path.exists()
        },
        "validation_contract_version": "strict-lovo-call-local-1.4",
    }
    fit_contract_hash = hashlib.sha256(
        json.dumps(
            fit_contract_components,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    pre_call_held_out_access_detected = any(
        int(item.get("view_id", -1)) == held for item in case.access_log
    )

    # Start a fresh call-local access audit.  A previous cache entry must not
    # hide a read within this invocation, so held-out extraction is removed.
    # Pre-call access is reported separately; how the caller chose the fixed
    # hyperparameter configuration is outside this audit.
    case.access_log.clear()
    case._extraction_cache.pop(held, None)
    reconstruction = run_reconstruction_method(
        case,
        method,
        train_view_ids=train,
        config=config,
        stage="fit",
    )
    held_observation = case.observations(
        [held], stage="held_out_score", use_cache=False
    )[held]

    # From this point onward the fit is frozen.  The extracted held-out trace
    # supplies an end-to-end pipeline score; renderer truth is read separately
    # for node/edge co-primary and truth-visibility-stratified simulation
    # scores.  Neither can influence reconstruction or calibration.
    reference_view = case.views[case.truth.reference_view_id]
    edge_scores: dict[str, dict[str, float]] = {}
    reference_edge_scores: dict[str, dict[str, Any]] = {}
    reference_node_scores: dict[str, dict[str, Any]] = {}
    image_height, image_width = case.views[held].image.shape[:2]
    failure_distance = 2.0 * float(
        np.linalg.norm([image_width, image_height])
        / max(case.views[held].pixel_scale, 1e-12)
    )
    for edge_id in case.truth.edges:
        observed_pixels = held_observation.polylines_by_edge.get(edge_id)
        if (
            not _fit_succeeded(reconstruction.status)
            or edge_id not in reconstruction.edges3d
            or observed_pixels is None
        ):
            edge_scores[edge_id] = {
                "symmetric_distance": failure_distance,
                "hd95": failure_distance,
                "length_predicted": math.nan,
                "length_reference": math.nan,
                "length_error_absolute": failure_distance,
                "length_error_relative": 2.0,
                "penalized_failure": True,
            }
            continue
        observed = case.views[held].pixels_to_observation(observed_pixels)
        predicted = _project_result_edge(
            reconstruction, edge_id, case.views[held], reference_view
        )
        metrics = edge_distance_metrics(predicted, observed)
        if _edge_geometry_metrics_are_finite(metrics):
            edge_scores[edge_id] = {
                **metrics,
                "penalized_failure": False,
            }
        else:
            edge_scores[edge_id] = {
                "symmetric_distance": failure_distance,
                "hd95": failure_distance,
                "length_predicted": metrics.get("length_predicted", math.nan),
                "length_reference": metrics.get("length_reference", math.nan),
                "length_error_absolute": failure_distance,
                "length_error_relative": 2.0,
                "penalized_failure": True,
            }

    for node_id, truth_node in case.truth.nodes.items():
        if truth_node.kind == "virtual_seam":
            continue
        if (
            not _fit_succeeded(reconstruction.status)
            or node_id not in reconstruction.nodes3d
        ):
            reference_node_scores[node_id] = {
                "error": failure_distance,
                "penalized_failure": True,
            }
            continue
        predicted_node = _project_result_node(
            reconstruction,
            node_id,
            case.views[held],
            reference_view,
        )
        truth_node_xy = _project_truth_for_postfit_score(
            case,
            held,
            np.asarray(truth_node.xyz, dtype=np.float64)[None, :],
        )[0]
        finite = bool(
            np.all(np.isfinite(predicted_node)) and np.all(np.isfinite(truth_node_xy))
        )
        reference_node_scores[node_id] = {
            "error": (
                float(np.linalg.norm(predicted_node - truth_node_xy))
                if finite
                else failure_distance
            ),
            "penalized_failure": not finite,
        }

    for edge_id, truth_edge in case.truth.edges.items():
        if (
            not _fit_succeeded(reconstruction.status)
            or edge_id not in reconstruction.edges3d
        ):
            scoring_parameter = np.linspace(
                0.0,
                1.0,
                160,
                endpoint=not truth_edge.periodic,
            )
            scoring_visible = np.ones(160, dtype=bool)
            missing_intervals = case.views[held].missing_intervals_by_edge.get(
                edge_id, ()
            )
            for lo, hi in missing_intervals:
                scoring_visible &= ~(
                    (scoring_parameter >= float(lo) - 1e-12)
                    & (scoring_parameter <= float(hi) + 1e-12)
                )
            has_truth_visible_samples = bool(np.any(scoring_visible))
            visible_metric = (
                math.nan if not has_truth_visible_samples else failure_distance
            )
            reference_edge_scores[edge_id] = {
                "symmetric_distance": failure_distance,
                "hd95": failure_distance,
                "length_predicted": math.nan,
                "length_reference": _curve_length(truth_edge.points3d),
                "length_error_absolute": failure_distance,
                "length_error_relative": 2.0,
                "truth_visible_directed_distance_mean": visible_metric,
                "truth_visible_directed_distance_hd95": visible_metric,
                "truth_visible_fraction": float(np.mean(scoring_visible)),
                "n_truth_visible_samples": int(np.sum(scoring_visible)),
                "truth_visible_score_status": (
                    "penalized_failure"
                    if has_truth_visible_samples
                    else "no_truth_visible_samples"
                ),
                "truth_visible_score_definition": (
                    "directed renderer-truth-visible point-to-predicted-"
                    "polyline distance; invariant to the fitted curve "
                    "parameterisation"
                ),
                "truth_has_missing": bool(missing_intervals),
                "penalized_failure": True,
            }
            continue
        predicted = _project_result_edge(
            reconstruction,
            edge_id,
            case.views[held],
            reference_view,
        )
        truth_projected = _project_truth_for_postfit_score(
            case,
            held,
            truth_edge.points3d,
        )
        missing_intervals = case.views[held].missing_intervals_by_edge.get(edge_id, ())
        visible_metrics = _truth_visible_directed_projection_metrics(
            predicted,
            truth_projected,
            missing_intervals,
            periodic=truth_edge.periodic,
        )
        geometry_finite = bool(
            np.all(np.isfinite(predicted)) and np.all(np.isfinite(truth_projected))
        )
        geometry_metrics = edge_distance_metrics(predicted, truth_projected)
        if geometry_finite and _edge_geometry_metrics_are_finite(geometry_metrics):
            reference_edge_scores[edge_id] = {
                **geometry_metrics,
                **visible_metrics,
                "truth_has_missing": bool(missing_intervals),
                "penalized_failure": False,
            }
        else:
            visible_metric = (
                math.nan
                if visible_metrics["n_truth_visible_samples"] == 0
                else failure_distance
            )
            reference_edge_scores[edge_id] = {
                "symmetric_distance": failure_distance,
                "hd95": failure_distance,
                "length_predicted": geometry_metrics.get("length_predicted", math.nan),
                "length_reference": geometry_metrics.get("length_reference", math.nan),
                "length_error_absolute": failure_distance,
                "length_error_relative": 2.0,
                "truth_visible_directed_distance_mean": visible_metric,
                "truth_visible_directed_distance_hd95": visible_metric,
                "truth_visible_fraction": visible_metrics["truth_visible_fraction"],
                "n_truth_visible_samples": visible_metrics["n_truth_visible_samples"],
                "truth_has_missing": bool(missing_intervals),
                "truth_visible_score_status": visible_metrics[
                    "truth_visible_score_status"
                ]
                if not math.isfinite(visible_metric)
                else ("penalized_failure"),
                "truth_visible_score_definition": visible_metrics[
                    "truth_visible_score_definition"
                ],
                "penalized_failure": True,
            }

    reference_node_errors = [
        float(item["error"]) for item in reference_node_scores.values()
    ]
    reference_edge_symmetric = [
        float(item["symmetric_distance"]) for item in reference_edge_scores.values()
    ]
    reference_edge_hd95 = [
        float(item["hd95"]) for item in reference_edge_scores.values()
    ]
    truth_visible_directed_mean = [
        float(item["truth_visible_directed_distance_mean"])
        for item in reference_edge_scores.values()
    ]
    truth_visible_directed_hd95 = [
        float(item["truth_visible_directed_distance_hd95"])
        for item in reference_edge_scores.values()
    ]
    held_metrics = {
        "held_out_view_id": held,
        "edge": edge_scores,
        "postfit_reference_node": reference_node_scores,
        "postfit_reference_edge": reference_edge_scores,
        "macro": {
            "edge_symmetric_distance_mean": _nanmean_or_nan(
                [item["symmetric_distance"] for item in edge_scores.values()]
            ),
            "edge_hd95_mean": _nanmean_or_nan(
                [item["hd95"] for item in edge_scores.values()]
            ),
            "n_expected_edges": len(case.truth.edges),
            "n_penalized_edges": int(
                sum(
                    bool(item.get("penalized_failure")) for item in edge_scores.values()
                )
            ),
            "reference_node_error_mean": _nanmean_or_nan(reference_node_errors),
            "reference_node_error_max": _nanmax_or_nan(reference_node_errors),
            "reference_edge_symmetric_distance_mean": _nanmean_or_nan(
                reference_edge_symmetric
            ),
            "reference_edge_hd95_mean": _nanmean_or_nan(reference_edge_hd95),
            "truth_visible_directed_distance_mean": _nanmean_or_nan(
                truth_visible_directed_mean
            ),
            "truth_visible_directed_distance_hd95_mean": _nanmean_or_nan(
                truth_visible_directed_hd95
            ),
            "n_expected_physical_nodes": len(reference_node_scores),
            "n_penalized_reference_nodes": int(
                sum(
                    bool(item["penalized_failure"])
                    for item in reference_node_scores.values()
                )
            ),
            "n_penalized_reference_edges": int(
                sum(
                    bool(item["penalized_failure"])
                    for item in reference_edge_scores.values()
                )
            ),
            "n_truth_missing_edges": int(
                sum(
                    bool(item["truth_has_missing"])
                    for item in reference_edge_scores.values()
                )
            ),
            "n_truth_visible_eligible_edges": int(
                sum(
                    int(item["n_truth_visible_samples"]) > 0
                    for item in reference_edge_scores.values()
                )
            ),
        },
        "failure_policy": (
            "every fixed-topology edge is retained; failed reconstruction, "
            "missing prediction or missing held-out extraction receives twice "
            "the held-out field-of-view diagonal as its fixed finite distance "
            "penalty. This scores the end-to-end extraction/reconstruction "
            "pipeline, not the reconstruction solver in isolation. After the "
            "fit is frozen, every physical node and edge is also scored "
            "against the renderer reference; directed truth-visible geometry "
            "errors use the truth missing mask only for post-fit "
            "stratification and do not pair internal curve parameters"
        ),
    }
    access = tuple(
        (str(item["stage"]), int(item["view_id"])) for item in case.access_log
    )
    first_holdout = next(
        (idx for idx, (_, vid) in enumerate(access) if vid == held), len(access)
    )
    if any(vid == held and stage != "held_out_score" for stage, vid in access):
        raise RuntimeError("strict LOVO violation: held-out image accessed during fit")
    if any(stage == "fit" for stage, _ in access[first_holdout:]):
        raise RuntimeError(
            "strict LOVO violation: fit access occurred after hold-out read"
        )

    calibration_enabled_for_method = bool(
        config.calibrate
        and _canonical_method_name(method) in (METHOD_CN, METHOD_CV, METHOD_FULL)
        and reconstruction.diagnostics.get("solver")
        == "continuous_curve_graph.fit_continuous_curve_graph"
    )
    external_calibration_view_ids = (
        tuple(
            view_id
            for view_id in train
            if view_id != case.truth.reference_view_id
            and case.views[view_id].external_calibration_observations
        )
        if calibration_enabled_for_method
        else ()
    )
    target_driven_calibration_view_ids = (
        tuple(view_id for view_id in train if view_id != case.truth.reference_view_id)
        if calibration_enabled_for_method and config.allow_target_driven_calibration
        else ()
    )
    calibration_view_ids = tuple(
        sorted(
            set(external_calibration_view_ids) | set(target_driven_calibration_view_ids)
        )
    )
    audit = LeaveOneViewOutAudit(
        held_out_view_id=held,
        fit_view_ids=train,
        metadata_view_ids=tuple(sorted(case.views)),
        calibration_view_ids=calibration_view_ids,
        external_calibration_view_ids=external_calibration_view_ids,
        target_driven_calibration_view_ids=target_driven_calibration_view_ids,
        calibration_view_ids_definition=(
            "non-reference training views whose external or explicitly "
            "allowed target-driven evidence was permitted to the production "
            "calibration-capable solver; actual request, release, target-"
            "driven use and rollback are recorded in graph diagnostics"
        ),
        # Hyperparameters are supplied as a pre-frozen config and use no view
        # in this validation function.
        hyperparameter_view_ids=(),
        config_hash_before_holdout_access=config_hash,
        fit_contract_hash_before_holdout_access=fit_contract_hash,
        fit_contract_components=fit_contract_components,
        access_log=access,
        held_out_truth_access_stage="post_fit_score_only",
        pre_call_held_out_access_detected=pre_call_held_out_access_detected,
        isolation_scope=(
            "call-local computational isolation with caller-declared frozen "
            "configuration; this audit does not prove that pre-call manual "
            "hyperparameter selection was blind to the held-out view"
        ),
    )
    return LeaveOneViewOutResult(reconstruction, held_metrics, audit)


# ---------------------------------------------------------------------------
# Monte-Carlo conditional coverage
# ---------------------------------------------------------------------------


def _fixed_validation_condition_hash(case: BlindImageCase) -> str:
    """Hash every non-random condition required to stay fixed across stacks."""

    truth = case.truth
    payload = {
        "truth": {
            "topology_kind": truth.topology_kind,
            "topology_version": truth.topology_version,
            "reference_view_id": int(truth.reference_view_id),
            "nodes": {
                node_id: {
                    "kind": node.kind,
                    "xyz": np.asarray(node.xyz, dtype=float).tolist(),
                }
                for node_id, node in sorted(truth.nodes.items())
            },
            "edges": {
                edge_id: {
                    "start_node_id": edge.start_node_id,
                    "end_node_id": edge.end_node_id,
                    "periodic": bool(edge.periodic),
                    "points3d": np.asarray(edge.points3d, dtype=float).tolist(),
                }
                for edge_id, edge in sorted(truth.edges.items())
            },
        },
        "views": {
            str(view_id): {
                "tilt_deg": float(view.tilt_deg),
                "phi_deg": float(view.phi_deg),
                "image_shape": list(view.image.shape),
                "image_center_xy": np.asarray(
                    view.image_center_xy, dtype=float
                ).tolist(),
                "pixel_scale": float(view.pixel_scale),
                "true_tilt_deg": (
                    None if view.true_tilt_deg is None else float(view.true_tilt_deg)
                ),
                "true_phi_deg": (
                    None if view.true_phi_deg is None else float(view.true_phi_deg)
                ),
                "true_affine": np.asarray(view.true_affine, dtype=float).tolist(),
                "true_translation": np.asarray(
                    view.true_translation, dtype=float
                ).tolist(),
                "missing_intervals_by_edge": {
                    edge_id: [[float(lo), float(hi)] for lo, hi in intervals]
                    for edge_id, intervals in sorted(
                        view.missing_intervals_by_edge.items()
                    )
                },
                "external_fiducial_design": [
                    {
                        "point3d": np.asarray(
                            observation.point3d, dtype=float
                        ).tolist(),
                        "sigma_px": float(observation.sigma_px),
                        "confidence": float(observation.confidence),
                    }
                    for observation in view.external_calibration_observations
                ],
            }
            for view_id, view in sorted(case.views.items())
        },
        "extraction_config": asdict(case.extraction_config),
        "render_condition": _json_safe(case.render_condition),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _coverage_records(
    result: ReconstructionResult,
    truth: TruthGraph,
) -> dict[str, list[tuple[float, float]]]:
    """Return node/edge ``(absolute error, standard error)`` records."""
    records: dict[str, list[tuple[float, float]]] = {
        "node": [],
        "edge": [],
    }
    for node_id, truth_node in truth.nodes.items():
        if truth_node.kind == "virtual_seam":
            continue
        estimate = result.nodes3d.get(node_id)
        covariance = result.node_covariances.get(node_id)
        if estimate is None or covariance is None:
            continue
        estimate = np.asarray(estimate, dtype=float)
        covariance = np.asarray(covariance, dtype=float)
        for dim in range(3):
            variance = covariance[dim, dim]
            if np.isfinite(estimate[dim]) and np.isfinite(variance) and variance > 0:
                records["node"].append(
                    (
                        abs(float(estimate[dim] - truth_node.xyz[dim])),
                        math.sqrt(variance),
                    )
                )
    for edge_id, truth_edge in truth.edges.items():
        if truth_edge.periodic:
            # A periodic spline has a free seam gauge in the solver, so
            # pointwise coordinate coverage is undefined unless that seam is
            # independently anchored.  Periodic edges are therefore skipped.
            continue
        estimate = result.edges3d.get(edge_id)
        covariance = result.edge_covariances.get(edge_id)
        if estimate is None or covariance is None:
            continue
        estimate = np.asarray(estimate, dtype=float)
        covariance = np.asarray(covariance, dtype=float)
        if covariance.shape != (len(estimate), 3, 3):
            continue
        # Pre-specified parameter-conditional target: uniform fitted spline
        # s_l is compared with the renderer's fixed material t_l=s_l.  It is
        # independent of this replicate's noisy estimate, so the tested error
        # is not minimized by a post-fit nearest/monotone truth alignment.
        truth_points = np.asarray(truth_edge.points3d, dtype=np.float64)
        source_parameter = np.linspace(0.0, 1.0, len(truth_points))
        target_parameter = np.linspace(0.0, 1.0, len(estimate))
        truth_sample = np.column_stack(
            [
                np.interp(
                    target_parameter,
                    source_parameter,
                    truth_points[:, dim],
                )
                for dim in range(3)
            ]
        )
        for idx in range(len(estimate)):
            for dim in range(3):
                variance = covariance[idx, dim, dim]
                if (
                    np.isfinite(estimate[idx, dim])
                    and np.isfinite(variance)
                    and variance > 0
                ):
                    records["edge"].append(
                        (
                            abs(float(estimate[idx, dim] - truth_sample[idx, dim])),
                            math.sqrt(variance),
                        )
                    )
    return records


def monte_carlo_coverage(
    case_factory: Callable[[int], BlindImageCase],
    method: str,
    *,
    n_replicates: int = 20,
    levels: Sequence[float] = (0.68, 0.95),
    config: ReconstructionConfig = ReconstructionConfig(),
    seed_offset: int = 0,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 20260716,
) -> dict[str, Any]:
    """Estimate conditional marginal interval coverage.

    Truth geometry, fixed topology, view angles and hyperparameters are held
    fixed.  Each replicate redraws rendered background/noise and re-runs blind
    centre-line extraction.  Per-fit linearized covariance supplies marginal
    Gaussian intervals.  Thus the result is *conditional Gaussian plug-in
    coverage*, not unconditional Bayesian posterior coverage.  Scalar
    coverage is also stratified by node/edge, while uncertainty on its mean is
    bootstrapped over whole rendered image stacks.  Failed fits and missing
    variances are conservatively treated as uncovered pre-specified targets.
    """
    if n_replicates < 1:
        raise ValueError("n_replicates must be positive")
    if n_bootstrap < 0:
        raise ValueError("n_bootstrap must be nonnegative")
    levels_clean = tuple(float(level) for level in levels)
    if any(not 0.0 < level < 1.0 for level in levels_clean):
        raise ValueError("coverage levels must lie in (0,1)")
    normal = statistics.NormalDist()
    z_by_level = {level: normal.inv_cdf(0.5 * (1.0 + level)) for level in levels_clean}
    covered = {level: 0 for level in levels_clean}
    total = {level: 0 for level in levels_clean}
    valid = {level: 0 for level in levels_clean}
    strata = ("node", "edge")
    covered_by_stratum = {
        stratum: {level: 0 for level in levels_clean} for stratum in strata
    }
    total_by_stratum = {
        stratum: {level: 0 for level in levels_clean} for stratum in strata
    }
    valid_by_stratum = {
        stratum: {level: 0 for level in levels_clean} for stratum in strata
    }
    replicate_coverage = {level: [] for level in levels_clean}
    coverage_by_replicate: list[dict[str, Any]] = []
    replicate_counts: list[int] = []
    failures = 0
    empty_interval_replicates = 0
    calibration_rollbacks = 0
    status_counts: dict[str, int] = {}
    template_case = case_factory(int(seed_offset))
    template_truth = template_case.truth
    fixed_condition_hash = _fixed_validation_condition_hash(template_case)
    expected_by_stratum = {
        "node": 3
        * sum(node.kind != "virtual_seam" for node in template_truth.nodes.values()),
        "edge": (
            3
            * int(config.n_curve_samples)
            * sum(not edge.periodic for edge in template_truth.edges.values())
        ),
    }
    expected_scalar_intervals = sum(expected_by_stratum.values())
    if expected_scalar_intervals == 0:
        not_applicable = (
            "no pre-specified physical-node or open-edge scalar target is "
            "eligible: virtual seam nodes and periodic-edge pointwise "
            "coordinates are excluded until an independent seam gauge is "
            "fixed"
        )
        return {
            "method": _canonical_method_name(method),
            "coverage_applicable": False,
            "not_applicable_reason": not_applicable,
            "coverage_definition": (
                "conditional marginal Gaussian plug-in coverage is not "
                "applicable to this target set because " + not_applicable
            ),
            "nominal_levels": list(levels_clean),
            "coverage": {str(level): math.nan for level in levels_clean},
            "coverage_by_stratum": {
                stratum: {str(level): math.nan for level in levels_clean}
                for stratum in strata
            },
            "replicate_cluster_coverage": {
                str(level): {
                    "mean_coverage_across_image_stacks": math.nan,
                    "bootstrap_95_ci_mean": [math.nan, math.nan],
                    "n_image_stack_clusters": 0,
                }
                for level in levels_clean
            },
            "coverage_by_replicate": [],
            "covered_counts": {str(level): 0 for level in levels_clean},
            "interval_counts": {str(level): 0 for level in levels_clean},
            "valid_interval_counts": {str(level): 0 for level in levels_clean},
            "invalid_or_missing_interval_counts": {
                str(level): 0 for level in levels_clean
            },
            "expected_scalar_intervals_per_replicate": 0,
            "expected_scalar_intervals_per_replicate_by_stratum": expected_by_stratum,
            "valid_interval_counts_by_stratum": {
                stratum: {str(level): 0 for level in levels_clean} for stratum in strata
            },
            "n_replicates": int(n_replicates),
            "n_replicates_executed": 0,
            "seed_offset": int(seed_offset),
            "n_bootstrap": int(n_bootstrap),
            "bootstrap_seed": int(bootstrap_seed),
            "fixed_validation_condition_sha256": fixed_condition_hash,
            "failed_replicates": 0,
            "empty_interval_replicates": 0,
            "status_counts": {},
            "calibration_rollback_replicates": 0,
            "scalar_intervals_per_replicate": [],
            "uncertainty_warning": not_applicable,
        }
    for repeat in range(int(n_replicates)):
        replicate_seed = int(seed_offset) + repeat
        case = template_case if repeat == 0 else case_factory(replicate_seed)
        replicate_condition_hash = _fixed_validation_condition_hash(case)
        if replicate_condition_hash != fixed_condition_hash:
            raise ValueError(
                "coverage case_factory changed truth geometry, topology, "
                "view/renderer metadata, missingness design, fiducial design "
                f"or extraction config at seed {replicate_seed}; expected "
                f"{fixed_condition_hash}, got {replicate_condition_hash}"
            )
        result = run_reconstruction_method(case, method, config=config)
        status = result.status.lower()
        status_counts[result.status] = status_counts.get(result.status, 0) + 1
        calibration_rollbacks += int("rollback" in status)
        replicate_covered = {level: 0 for level in levels_clean}
        replicate_covered_by_stratum = {
            stratum: {level: 0 for level in levels_clean} for stratum in strata
        }
        replicate_valid_by_stratum = {stratum: 0 for stratum in strata}
        for level in levels_clean:
            # A failed fit or invalid/missing variance is conservatively
            # counted as an uncovered pre-specified scalar target, rather
            # than silently disappearing from the coverage denominator.
            total[level] += expected_scalar_intervals
            for stratum in strata:
                total_by_stratum[stratum][level] += expected_by_stratum[stratum]
        if not status.startswith("ok"):
            failures += 1
            n_valid_replicate = 0
        else:
            records_by_stratum = _coverage_records(result, case.truth)
            n_valid_replicate = sum(len(items) for items in records_by_stratum.values())
            empty_interval_replicates += int(n_valid_replicate == 0)
            for stratum, records in records_by_stratum.items():
                replicate_valid_by_stratum[stratum] = len(records)
                for error, standard_error in records:
                    for level, z_value in z_by_level.items():
                        is_covered = int(error <= z_value * standard_error)
                        valid[level] += 1
                        valid_by_stratum[stratum][level] += 1
                        covered[level] += is_covered
                        covered_by_stratum[stratum][level] += is_covered
                        replicate_covered[level] += is_covered
                        replicate_covered_by_stratum[stratum][level] += is_covered
        replicate_counts.append(n_valid_replicate)
        for level in levels_clean:
            replicate_coverage[level].append(
                replicate_covered[level] / expected_scalar_intervals
            )
        coverage_by_replicate.append(
            {
                "replicate_index": int(repeat),
                "seed": replicate_seed,
                "status": result.status,
                "expected_scalar_intervals": expected_scalar_intervals,
                "expected_scalar_intervals_by_stratum": dict(expected_by_stratum),
                "valid_interval_count": n_valid_replicate,
                "valid_interval_counts_by_stratum": dict(replicate_valid_by_stratum),
                "covered_counts": {
                    str(level): replicate_covered[level] for level in levels_clean
                },
                "covered_counts_by_stratum": {
                    stratum: {
                        str(level): replicate_covered_by_stratum[stratum][level]
                        for level in levels_clean
                    }
                    for stratum in strata
                },
                "coverage": {
                    str(level): (replicate_covered[level] / expected_scalar_intervals)
                    for level in levels_clean
                },
                "coverage_by_stratum": {
                    stratum: {
                        str(level): (
                            replicate_covered_by_stratum[stratum][level]
                            / expected_by_stratum[stratum]
                            if expected_by_stratum[stratum]
                            else math.nan
                        )
                        for level in levels_clean
                    }
                    for stratum in strata
                },
            }
        )
    rng = np.random.default_rng(int(bootstrap_seed))
    replicate_cluster_summary: dict[str, Any] = {}
    for level in levels_clean:
        values = np.asarray(replicate_coverage[level], dtype=np.float64)
        lower, upper = _bootstrap_mean_interval(
            values, n_bootstrap=n_bootstrap, rng=rng
        )
        replicate_cluster_summary[str(level)] = {
            "mean_coverage_across_image_stacks": float(np.mean(values)),
            "bootstrap_95_ci_mean": [lower, upper],
            "n_image_stack_clusters": int(len(values)),
        }
    return {
        "method": _canonical_method_name(method),
        "coverage_applicable": True,
        "coverage_definition": (
            "conditional marginal Gaussian plug-in coverage of physical nodes "
            "and pre-specified open-edge parameter locations with renderer "
            "material t fixed equal to fitted spline s; periodic edge points "
            "are excluded until their seam gauge is independently fixed; truth, "
            "fixed topology, view geometry and hyperparameters fixed; rendered "
            "image/background noise and blind centre-line extraction repeated; "
            "failed fits and invalid variances count as uncovered pre-specified "
            "scalar targets"
        ),
        "nominal_levels": list(levels_clean),
        "coverage": {
            str(level): (covered[level] / total[level] if total[level] else math.nan)
            for level in levels_clean
        },
        "coverage_by_stratum": {
            stratum: {
                str(level): (
                    covered_by_stratum[stratum][level]
                    / total_by_stratum[stratum][level]
                    if total_by_stratum[stratum][level]
                    else math.nan
                )
                for level in levels_clean
            }
            for stratum in strata
        },
        "replicate_cluster_coverage": replicate_cluster_summary,
        "coverage_by_replicate": coverage_by_replicate,
        "covered_counts": {str(level): covered[level] for level in levels_clean},
        "interval_counts": {str(level): total[level] for level in levels_clean},
        "valid_interval_counts": {str(level): valid[level] for level in levels_clean},
        "invalid_or_missing_interval_counts": {
            str(level): total[level] - valid[level] for level in levels_clean
        },
        "expected_scalar_intervals_per_replicate": expected_scalar_intervals,
        "expected_scalar_intervals_per_replicate_by_stratum": expected_by_stratum,
        "valid_interval_counts_by_stratum": {
            stratum: {
                str(level): valid_by_stratum[stratum][level] for level in levels_clean
            }
            for stratum in strata
        },
        "n_replicates": int(n_replicates),
        "n_replicates_executed": int(n_replicates),
        "seed_offset": int(seed_offset),
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_seed": int(bootstrap_seed),
        "fixed_validation_condition_sha256": fixed_condition_hash,
        "failed_replicates": failures,
        "empty_interval_replicates": empty_interval_replicates,
        "status_counts": status_counts,
        "calibration_rollback_replicates": calibration_rollbacks,
        "scalar_intervals_per_replicate": replicate_counts,
        "uncertainty_warning": (
            "coverage pools strongly correlated coordinates and curve samples; "
            "failed fits and invalid/missing variances count as uncovered targets. "
            "Report replicate-cluster and node/edge-stratified diagnostics before "
            "any confirmatory uncertainty claim"
        ),
    }


# ---------------------------------------------------------------------------
# Paired blind-image increment experiment
# ---------------------------------------------------------------------------


_INCREMENT_METRICS = (
    "node_error_mean",
    "edge_symmetric_distance_mean",
    "edge_hd95_mean",
    "edge_length_error_relative_mean",
)


def _fit_succeeded(status: str) -> bool:
    return str(status).lower().startswith("ok")


def _restricted_calibration_state(
    result: ReconstructionResult,
) -> dict[str, bool]:
    """Distinguish reconstruction success from an accepted calibration move."""

    diagnostics = result.diagnostics.get("graph_diagnostics", {})
    observability = diagnostics.get("calibration_observability", {})
    requested = bool(diagnostics.get("calibration_requested", False))
    released = bool(diagnostics.get("calibration_released", False))
    rollback = bool(
        diagnostics.get("calibration_rollback", False)
        or "rollback" in str(result.status).lower()
    )
    observable_and_accepted = bool(
        isinstance(observability, Mapping) and observability.get("accepted", False)
    )
    accepted = bool(
        _fit_succeeded(result.status)
        and requested
        and released
        and observable_and_accepted
        and not rollback
    )
    return {
        "reconstruction_succeeded": _fit_succeeded(result.status),
        "calibration_requested": requested,
        "calibration_released": released,
        "calibration_observability_accepted": observable_and_accepted,
        "calibration_rollback": rollback,
        "calibration_accepted": accepted,
    }


def _geometry_failure_penalty(
    truth: TruthGraph,
) -> dict[str, float]:
    """Fixed finite loss assigned to an unsuccessful fixed-topology fit."""

    distance = _truth_graph_failure_distance(truth)
    has_physical_nodes = any(
        node.kind != "virtual_seam" for node in truth.nodes.values()
    )
    has_junction = any(node.kind == "junction" for node in truth.nodes.values())
    return {
        "node_error_mean": distance if has_physical_nodes else math.nan,
        "edge_symmetric_distance_mean": distance,
        "edge_hd95_mean": distance,
        "edge_length_error_relative_mean": 2.0,
        "junction_gap_max": distance if has_junction else math.nan,
    }


def _macro_with_failure_penalty(
    metrics: Mapping[str, Any],
    status: str,
    truth: TruthGraph,
) -> dict[str, float]:
    macro = {
        metric: float(metrics.get("macro", {}).get(metric, math.nan))
        for metric in _INCREMENT_METRICS
    }
    penalties = _geometry_failure_penalty(truth)
    if not _fit_succeeded(status):
        return penalties
    return {
        metric: (value if math.isfinite(value) else penalties[metric])
        for metric, value in macro.items()
    }


def _bootstrap_mean_interval(
    values: Sequence[float],
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return math.nan, math.nan
    if array.size == 1:
        return float(array[0]), float(array[0])
    if n_bootstrap < 2:
        return math.nan, math.nan
    indices = rng.integers(0, array.size, size=(int(n_bootstrap), array.size))
    means = np.mean(array[indices], axis=1)
    lower, upper = np.quantile(means, (0.025, 0.975))
    return float(lower), float(upper)


def paired_increment_experiment(
    case_factory: Callable[[int], BlindImageCase],
    *,
    baselines: Sequence[str] = (
        METHOD_B2,
        METHOD_E1,
        METHOD_B3,
        METHOD_B3N,
        METHOD_CN,
        METHOD_CV,
    ),
    candidate: str = METHOD_FULL,
    n_replicates: int = 20,
    config: ReconstructionConfig = ReconstructionConfig(),
    seed_offset: int = 0,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 20260716,
) -> dict[str, Any]:
    """Quantify paired blind-image loss deltas across rendered replicates.

    Every replicate renders one grayscale case and supplies the exact same
    extracted evidence to the candidate and all baselines.  For every loss,

    ``paired_delta = baseline_loss - candidate_loss``;

    positive values favour the candidate.  The percentile interval resamples
    whole image replicates, not individual curve samples.  The interval is
    descriptive unless the replicate count, seeds, thresholds and failure
    policy were fixed before the results were examined.
    """
    if n_replicates < 1:
        raise ValueError("n_replicates must be positive")
    if n_bootstrap < 0:
        raise ValueError("n_bootstrap must be nonnegative")
    canonical_candidate = _canonical_method_name(candidate)
    canonical_baselines = tuple(_canonical_method_name(method) for method in baselines)
    if canonical_candidate in canonical_baselines:
        raise ValueError("candidate must not also be listed as a baseline")

    paired_values: dict[str, dict[str, list[float]]] = {
        baseline: {metric: [] for metric in _INCREMENT_METRICS}
        for baseline in canonical_baselines
    }
    complete_success_values: dict[str, dict[str, list[float]]] = {
        baseline: {metric: [] for metric in _INCREMENT_METRICS}
        for baseline in canonical_baselines
    }
    visibility_metric_directions = {
        "availability_accuracy_mean": "candidate_minus_baseline",
        "visible_iou_mean": "candidate_minus_baseline",
        "missing_iou_mean_on_truth_missing": "candidate_minus_baseline",
        "boundary_symmetric_error_mean": "baseline_minus_candidate",
        "transition_count_error_mean": "baseline_minus_candidate",
    }
    visibility_metric_names = tuple(visibility_metric_directions)
    visibility_paired_values: dict[str, dict[str, list[float]]] = {
        baseline: {metric: [] for metric in visibility_metric_names}
        for baseline in canonical_baselines
    }
    visibility_complete_success_values: dict[str, dict[str, list[float]]] = {
        baseline: {metric: [] for metric in visibility_metric_names}
        for baseline in canonical_baselines
    }
    failures = {method: 0 for method in (canonical_candidate,) + canonical_baselines}
    replicate_records: list[dict[str, Any]] = []
    for repeat in range(int(n_replicates)):
        seed = int(seed_offset) + repeat
        case = case_factory(seed)
        metrics_by_method: dict[str, dict[str, Any]] = {}
        visibility_by_method: dict[str, dict[str, Any]] = {}
        for method in (canonical_candidate,) + canonical_baselines:
            reconstruction = run_reconstruction_method(
                case,
                method,
                config=config,
                stage=f"paired_increment:{repeat}:{method}",
            )
            if not _fit_succeeded(reconstruction.status):
                failures[method] += 1
            metrics_by_method[method] = evaluate_reconstruction_3d(
                reconstruction, case.truth
            )
            visibility_by_method[method] = evaluate_visibility_state(
                reconstruction,
                case,
                missing_correspondence_transition_penalty=(
                    config.correspondence_samples
                ),
            )

        candidate_status = metrics_by_method[canonical_candidate]["status"]
        candidate_macro = _macro_with_failure_penalty(
            metrics_by_method[canonical_candidate],
            candidate_status,
            case.truth,
        )
        candidate_visibility = dict(visibility_by_method[canonical_candidate]["macro"])
        if canonical_candidate in VISIBILITY_CAPABLE_METHODS and not _fit_succeeded(
            candidate_status
        ):
            candidate_visibility["availability_accuracy_mean"] = 0.0
            candidate_visibility["visible_iou_mean"] = 0.0
            candidate_visibility["boundary_symmetric_error_mean"] = 1.0
            candidate_visibility["transition_count_error_mean"] = float(
                config.correspondence_samples
            )
            if any(view.missing_intervals_by_edge for view in case.views.values()):
                candidate_visibility["missing_iou_mean_on_truth_missing"] = 0.0
        deltas_for_record: dict[str, Any] = {}
        visibility_deltas_for_record: dict[str, Any] = {}
        for baseline in canonical_baselines:
            baseline_status = metrics_by_method[baseline]["status"]
            baseline_macro = _macro_with_failure_penalty(
                metrics_by_method[baseline],
                baseline_status,
                case.truth,
            )
            pair_succeeded = _fit_succeeded(candidate_status) and _fit_succeeded(
                baseline_status
            )
            metric_deltas: dict[str, float | None] = {}
            for metric in _INCREMENT_METRICS:
                baseline_value = float(baseline_macro.get(metric, math.nan))
                candidate_value = float(candidate_macro.get(metric, math.nan))
                delta = baseline_value - candidate_value
                metric_deltas[metric] = float(delta) if math.isfinite(delta) else None
                if math.isfinite(delta):
                    paired_values[baseline][metric].append(float(delta))
                    if pair_succeeded:
                        complete_success_values[baseline][metric].append(float(delta))
            deltas_for_record[baseline] = metric_deltas
            baseline_visibility = visibility_by_method[baseline]["macro"]
            if baseline in VISIBILITY_CAPABLE_METHODS and not _fit_succeeded(
                baseline_status
            ):
                baseline_visibility = dict(baseline_visibility)
                baseline_visibility["availability_accuracy_mean"] = 0.0
                baseline_visibility["visible_iou_mean"] = 0.0
                baseline_visibility["boundary_symmetric_error_mean"] = 1.0
                baseline_visibility["transition_count_error_mean"] = float(
                    config.correspondence_samples
                )
                if any(view.missing_intervals_by_edge for view in case.views.values()):
                    baseline_visibility["missing_iou_mean_on_truth_missing"] = 0.0
            visibility_deltas: dict[str, float | None] = {}
            for metric in visibility_metric_names:
                baseline_value = float(baseline_visibility.get(metric, math.nan))
                candidate_value = float(candidate_visibility.get(metric, math.nan))
                delta = (
                    candidate_value - baseline_value
                    if visibility_metric_directions[metric]
                    == "candidate_minus_baseline"
                    else baseline_value - candidate_value
                )
                visibility_deltas[metric] = (
                    float(delta) if math.isfinite(delta) else None
                )
                if math.isfinite(delta):
                    visibility_paired_values[baseline][metric].append(float(delta))
                    if pair_succeeded:
                        visibility_complete_success_values[baseline][metric].append(
                            float(delta)
                        )
            visibility_deltas_for_record[baseline] = visibility_deltas
        replicate_records.append(
            {
                "seed": seed,
                "status": {
                    method: metrics_by_method[method]["status"]
                    for method in metrics_by_method
                },
                "paired_delta": deltas_for_record,
                "visibility_score_delta": visibility_deltas_for_record,
            }
        )

    rng = np.random.default_rng(int(bootstrap_seed))
    comparisons: dict[str, Any] = {}
    for baseline in canonical_baselines:
        summaries: dict[str, Any] = {}
        for metric, values in paired_values[baseline].items():
            array = np.asarray(values, dtype=np.float64)
            lower, upper = _bootstrap_mean_interval(
                array, n_bootstrap=n_bootstrap, rng=rng
            )
            summaries[metric] = {
                "mean_paired_delta": (
                    float(np.mean(array)) if array.size else math.nan
                ),
                "median_paired_delta": (
                    float(np.median(array)) if array.size else math.nan
                ),
                "bootstrap_95_ci_mean": [lower, upper],
                "fraction_positive": (
                    float(np.mean(array > 0.0)) if array.size else math.nan
                ),
                "n_all_replicate_pairs": int(array.size),
                "n_complete_pairs": len(complete_success_values[baseline][metric]),
                "complete_success_pair_sensitivity": {
                    "mean_paired_delta": (
                        float(np.mean(complete_success_values[baseline][metric]))
                        if complete_success_values[baseline][metric]
                        else math.nan
                    ),
                    "n_pairs": len(complete_success_values[baseline][metric]),
                },
            }
        comparisons[baseline] = summaries

    visibility_comparisons: dict[str, Any] = {}
    for baseline in canonical_baselines:
        summaries = {}
        for metric, values in visibility_paired_values[baseline].items():
            array = np.asarray(values, dtype=np.float64)
            lower, upper = _bootstrap_mean_interval(
                array, n_bootstrap=n_bootstrap, rng=rng
            )
            summaries[metric] = {
                "mean_paired_delta": (
                    float(np.mean(array)) if array.size else math.nan
                ),
                "median_paired_delta": (
                    float(np.median(array)) if array.size else math.nan
                ),
                "bootstrap_95_ci_mean": [lower, upper],
                "fraction_positive": (
                    float(np.mean(array > 0.0)) if array.size else math.nan
                ),
                "n_all_replicate_pairs": int(array.size),
                "n_complete_pairs": len(
                    visibility_complete_success_values[baseline][metric]
                ),
                "complete_success_pair_sensitivity": {
                    "mean_paired_delta": (
                        float(
                            np.mean(
                                visibility_complete_success_values[baseline][metric]
                            )
                        )
                        if visibility_complete_success_values[baseline][metric]
                        else math.nan
                    ),
                    "n_pairs": len(
                        visibility_complete_success_values[baseline][metric]
                    ),
                },
            }
        visibility_comparisons[baseline] = summaries

    return {
        "candidate": canonical_candidate,
        "baselines": list(canonical_baselines),
        "delta_definition": (
            "baseline loss minus candidate loss; positive values favour the candidate"
        ),
        "replicate_unit": (
            "one independently rendered grayscale image stack with blind "
            "centre-line extraction"
        ),
        "interval": (
            "95% percentile bootstrap of the mean paired delta, resampling "
            "whole image replicates"
        ),
        "claim_warning": (
            "pilot/descriptive unless replicate count, seeds, thresholds and "
            "failure handling were frozen before inspecting results"
        ),
        "failure_policy": (
            "the all-replicate pilot estimand retains every rendered replicate; "
            "a non-ok fixed-topology fit receives a pre-specified loss of "
            "twice the truth-graph spatial extent (relative length loss 2) "
            "and zero visibility score. This is a fixed composite penalty, "
            "not a mathematical upper bound on arbitrary 3-D error. Failure "
            "rates and complete-success pairs are reported separately"
        ),
        "junction_gap_warning": (
            "junction_gap_max is a feasibility diagnostic for a hard shared-node "
            "constraint, not independent node-accuracy evidence"
        ),
        "n_replicates": int(n_replicates),
        "n_bootstrap": int(n_bootstrap),
        "seed_offset": int(seed_offset),
        "bootstrap_seed": int(bootstrap_seed),
        "failures": failures,
        "comparisons": comparisons,
        "visibility_score_delta_definition": (
            "accuracy/IoU use candidate score minus baseline score; boundary "
            "and transition losses use baseline loss minus candidate loss. "
            "Positive values always favour candidate latent visibility; "
            "truth intervals are read only after every fit"
        ),
        "visibility_metric_directions": visibility_metric_directions,
        "visibility_comparisons": visibility_comparisons,
        "replicates": replicate_records,
    }


def paired_calibration_ablation(
    case_factory: Callable[[int], BlindImageCase],
    *,
    n_replicates: int = 20,
    config: ReconstructionConfig = ReconstructionConfig(),
    seed_offset: int = 0,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 20260716,
) -> dict[str, Any]:
    """Compare the full graph with restricted calibration enabled/disabled.

    The two fits use the same rendered grayscale stack, fixed topology,
    extractor and hyperparameters.  Only the permitted non-reference
    translation/small-tilt block differs.  Positive paired loss deltas favour
    enabling calibration.
    """
    if n_replicates < 1:
        raise ValueError("n_replicates must be positive")
    calibrated_config = replace(config, calibrate=True)
    fixed_config = replace(config, calibrate=False)
    paired_values = {metric: [] for metric in _INCREMENT_METRICS}
    complete_success_values = {metric: [] for metric in _INCREMENT_METRICS}
    translation_errors: list[float] = []
    tilt_errors: list[float] = []
    failures = {"fixed_calibration": 0, "restricted_calibration": 0}
    calibration_rollbacks = 0
    calibration_state_counts = {
        "requested": 0,
        "released": 0,
        "accepted": 0,
        "not_requested": 0,
        "requested_not_released": 0,
        "released_not_accepted": 0,
    }
    replicate_records: list[dict[str, Any]] = []

    for repeat in range(int(n_replicates)):
        seed = int(seed_offset) + repeat
        case = case_factory(seed)
        fixed = run_reconstruction_method(
            case,
            METHOD_FULL,
            config=fixed_config,
            stage=f"calibration_ablation:{repeat}:fixed",
        )
        calibrated = run_reconstruction_method(
            case,
            METHOD_FULL,
            config=calibrated_config,
            stage=f"calibration_ablation:{repeat}:restricted",
        )
        fixed_succeeded = _fit_succeeded(fixed.status)
        calibrated_succeeded = _fit_succeeded(calibrated.status)
        calibration_state = _restricted_calibration_state(calibrated)
        if not fixed_succeeded:
            failures["fixed_calibration"] += 1
        if not calibrated_succeeded:
            failures["restricted_calibration"] += 1
        calibration_rollbacks += int(calibration_state["calibration_rollback"])
        calibration_state_counts["requested"] += int(
            calibration_state["calibration_requested"]
        )
        calibration_state_counts["released"] += int(
            calibration_state["calibration_released"]
        )
        calibration_state_counts["accepted"] += int(
            calibration_state["calibration_accepted"]
        )
        calibration_state_counts["not_requested"] += int(
            not calibration_state["calibration_requested"]
        )
        calibration_state_counts["requested_not_released"] += int(
            calibration_state["calibration_requested"]
            and not calibration_state["calibration_released"]
        )
        calibration_state_counts["released_not_accepted"] += int(
            calibration_state["calibration_released"]
            and not calibration_state["calibration_accepted"]
        )
        fixed_metrics = evaluate_reconstruction_3d(fixed, case.truth)
        calibrated_metrics = evaluate_reconstruction_3d(calibrated, case.truth)
        fixed_macro = _macro_with_failure_penalty(
            fixed_metrics, fixed.status, case.truth
        )
        calibrated_macro = _macro_with_failure_penalty(
            calibrated_metrics, calibrated.status, case.truth
        )
        pair_succeeded = fixed_succeeded and calibrated_succeeded
        deltas: dict[str, float | None] = {}
        for metric in _INCREMENT_METRICS:
            delta = float(fixed_macro.get(metric, math.nan)) - float(
                calibrated_macro.get(metric, math.nan)
            )
            deltas[metric] = float(delta) if math.isfinite(delta) else None
            if math.isfinite(delta):
                paired_values[metric].append(float(delta))
                if pair_succeeded:
                    complete_success_values[metric].append(float(delta))

        ref = case.views[case.truth.reference_view_id]
        ref_true_tilt = (
            float(ref.true_tilt_deg)
            if ref.true_tilt_deg is not None
            else float(ref.tilt_deg)
        )
        ref_tilt_error = ref_true_tilt - float(ref.tilt_deg)
        parameter_record: dict[str, Any] = {}
        for view_id, view in case.views.items():
            if view_id == case.truth.reference_view_id:
                continue
            fitted = calibrated.calibration.get(view_id, {})
            estimated_translation = np.asarray(
                fitted.get("translation_px", np.zeros(2)), dtype=np.float64
            )
            target_translation = np.asarray(view.true_translation, dtype=np.float64)
            if calibration_state["calibration_accepted"]:
                translation_errors.extend(
                    (estimated_translation - target_translation).tolist()
                )
            view_true_tilt = (
                float(view.true_tilt_deg)
                if view.true_tilt_deg is not None
                else float(view.tilt_deg)
            )
            target_tilt = view_true_tilt - float(view.tilt_deg) - ref_tilt_error
            estimated_tilt = float(fitted.get("tilt_correction_deg", 0.0))
            if calibration_state["calibration_accepted"]:
                tilt_errors.append(estimated_tilt - target_tilt)
            parameter_record[str(view_id)] = {
                "translation_target_px": target_translation.tolist(),
                "translation_estimate_px": estimated_translation.tolist(),
                "tilt_target_deg": target_tilt,
                "tilt_estimate_deg": estimated_tilt,
            }
        replicate_records.append(
            {
                "seed": seed,
                "status": {
                    "fixed_calibration": fixed.status,
                    "restricted_calibration": calibrated.status,
                },
                "restricted_calibration_state": calibration_state,
                "paired_delta": deltas,
                "calibration": parameter_record,
            }
        )

    rng = np.random.default_rng(int(bootstrap_seed))
    summaries: dict[str, Any] = {}
    for metric, values in paired_values.items():
        array = np.asarray(values, dtype=np.float64)
        lower, upper = _bootstrap_mean_interval(array, n_bootstrap=n_bootstrap, rng=rng)
        summaries[metric] = {
            "mean_paired_delta": (float(np.mean(array)) if array.size else math.nan),
            "median_paired_delta": (
                float(np.median(array)) if array.size else math.nan
            ),
            "bootstrap_95_ci_mean": [lower, upper],
            "fraction_positive": (
                float(np.mean(array > 0.0)) if array.size else math.nan
            ),
            "n_all_replicate_pairs": int(array.size),
            "n_complete_pairs": len(complete_success_values[metric]),
            "complete_success_pair_sensitivity": {
                "mean_paired_delta": (
                    float(np.mean(complete_success_values[metric]))
                    if complete_success_values[metric]
                    else math.nan
                ),
                "n_pairs": len(complete_success_values[metric]),
            },
        }
    translation_array = np.asarray(translation_errors, dtype=np.float64)
    tilt_array = np.asarray(tilt_errors, dtype=np.float64)
    return {
        "candidate": "full-graph with restricted calibration",
        "baseline": "same full-graph solver with calibration fixed",
        "delta_definition": (
            "fixed-calibration loss minus restricted-calibration loss; "
            "positive values favour restricted calibration"
        ),
        "calibration_scope": (
            "non-reference per-view translation and small tilt correction "
            "supported by independent known-3D fiducials, with zero-centred "
            "priors, hard limits, delayed release and a data-only profiled "
            "Schur observability gate"
        ),
        "n_replicates": int(n_replicates),
        "n_bootstrap": int(n_bootstrap),
        "seed_offset": int(seed_offset),
        "bootstrap_seed": int(bootstrap_seed),
        "failures": failures,
        "calibration_rollbacks": int(calibration_rollbacks),
        "restricted_calibration_state_counts": calibration_state_counts,
        "failure_policy": (
            "all rendered replicates remain in the primary paired estimand; "
            "a non-ok fit receives the same finite truth-extent loss used by "
            "the main increment experiment. ok_calibration_rollback is a "
            "successful fixed-geometry fallback, counted separately rather "
            "than as a failed reconstruction. The finite penalty is a pilot "
            "composite loss, not a guaranteed error upper bound"
        ),
        "metrics": summaries,
        "parameter_recovery": {
            "translation_component_rmse_px": (
                float(np.sqrt(np.mean(translation_array**2)))
                if translation_array.size
                else math.nan
            ),
            "tilt_rmse_deg": (
                float(np.sqrt(np.mean(tilt_array**2))) if tilt_array.size else math.nan
            ),
            "n_accepted_restricted_calibration_replicates": int(
                calibration_state_counts["accepted"]
            ),
            # Backward-compatible field; "successful" means a released,
            # observable, non-rollback calibration, not merely an ok
            # reconstruction status.
            "n_successful_restricted_calibration_replicates": int(
                calibration_state_counts["accepted"]
            ),
            "n_translation_components": int(translation_array.size),
            "n_tilt_components": int(tilt_array.size),
            "warning": (
                "parameter RMSE is conditional on an accepted restricted "
                "calibration: requested, released, Schur-observable, and not "
                "rolled back. A merely successful reconstruction, a no-"
                "request fit, or a fixed-geometry rollback is excluded. The "
                "translation RMSE is interpretable when the reference-view "
                "injected translation is zero; tilt targets are relative to "
                "the reference-view tilt error"
            ),
        },
        "replicates": replicate_records,
    }


# ---------------------------------------------------------------------------
# Structured validation reports
# ---------------------------------------------------------------------------


def run_validation_suite(
    case: BlindImageCase,
    *,
    methods: Sequence[str] = VALIDATION_METHODS,
    config: ReconstructionConfig = ReconstructionConfig(),
    held_out_view_ids: Sequence[int] = (),
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for method in methods:
        canonical = _canonical_method_name(method)
        reconstruction = run_reconstruction_method(
            case, canonical, config=config, stage=f"fit:{canonical}"
        )
        results[canonical] = {
            "metrics_3d": evaluate_reconstruction_3d(reconstruction, case.truth),
            "visibility_metrics": evaluate_visibility_state(
                reconstruction,
                case,
                missing_correspondence_transition_penalty=(
                    config.correspondence_samples
                ),
            ),
            "diagnostics": _json_safe(reconstruction.diagnostics),
            "status": reconstruction.status,
        }
        if held_out_view_ids:
            folds: dict[str, Any] = {}
            for held in held_out_view_ids:
                # Each fold receives a fresh evidence container so a prior
                # full-data fit or another fold cannot contribute an
                # extraction cache or access-log entry.
                fold_case = copy.deepcopy(case)
                fold_case.access_log.clear()
                fold_case._extraction_cache.clear()
                fold = strict_leave_one_view_out(
                    fold_case, canonical, int(held), config=config
                )
                folds[str(held)] = {
                    "metrics": fold.held_out_metrics,
                    "audit": _json_safe(fold.audit),
                    "status": fold.reconstruction.status,
                }
            results[canonical]["leave_one_view_out"] = folds
            results[canonical]["leave_one_view_out_macro"] = {
                "edge_symmetric_distance_mean_over_folds": _nanmean_or_nan(
                    [
                        payload["metrics"]["macro"]["edge_symmetric_distance_mean"]
                        for payload in folds.values()
                    ]
                ),
                "edge_symmetric_distance_median_over_folds": _nanmedian_or_nan(
                    [
                        payload["metrics"]["macro"]["edge_symmetric_distance_mean"]
                        for payload in folds.values()
                    ]
                ),
                "edge_hd95_mean_over_folds": _nanmean_or_nan(
                    [
                        payload["metrics"]["macro"]["edge_hd95_mean"]
                        for payload in folds.values()
                    ]
                ),
                "edge_hd95_median_over_folds": _nanmedian_or_nan(
                    [
                        payload["metrics"]["macro"]["edge_hd95_mean"]
                        for payload in folds.values()
                    ]
                ),
                "reference_node_error_mean_over_folds": _nanmean_or_nan(
                    [
                        payload["metrics"]["macro"]["reference_node_error_mean"]
                        for payload in folds.values()
                    ]
                ),
                "reference_node_error_median_over_folds": _nanmedian_or_nan(
                    [
                        payload["metrics"]["macro"]["reference_node_error_mean"]
                        for payload in folds.values()
                    ]
                ),
                "reference_node_error_max_over_folds": _nanmax_or_nan(
                    [
                        payload["metrics"]["macro"]["reference_node_error_max"]
                        for payload in folds.values()
                    ]
                ),
                "reference_node_error_max_median_over_folds": _nanmedian_or_nan(
                    [
                        payload["metrics"]["macro"]["reference_node_error_max"]
                        for payload in folds.values()
                    ]
                ),
                "reference_edge_symmetric_distance_mean_over_folds": _nanmean_or_nan(
                    [
                        payload["metrics"]["macro"][
                            "reference_edge_symmetric_distance_mean"
                        ]
                        for payload in folds.values()
                    ]
                ),
                "reference_edge_symmetric_distance_median_over_folds": _nanmedian_or_nan(
                    [
                        payload["metrics"]["macro"][
                            "reference_edge_symmetric_distance_mean"
                        ]
                        for payload in folds.values()
                    ]
                ),
                "reference_edge_hd95_mean_over_folds": _nanmean_or_nan(
                    [
                        payload["metrics"]["macro"]["reference_edge_hd95_mean"]
                        for payload in folds.values()
                    ]
                ),
                "reference_edge_hd95_median_over_folds": _nanmedian_or_nan(
                    [
                        payload["metrics"]["macro"]["reference_edge_hd95_mean"]
                        for payload in folds.values()
                    ]
                ),
                "truth_visible_directed_distance_mean_over_folds": _nanmean_or_nan(
                    [
                        payload["metrics"]["macro"][
                            "truth_visible_directed_distance_mean"
                        ]
                        for payload in folds.values()
                    ]
                ),
                "truth_visible_directed_distance_median_over_folds": _nanmedian_or_nan(
                    [
                        payload["metrics"]["macro"][
                            "truth_visible_directed_distance_mean"
                        ]
                        for payload in folds.values()
                    ]
                ),
                "truth_visible_directed_distance_hd95_mean_over_folds": _nanmean_or_nan(
                    [
                        payload["metrics"]["macro"][
                            "truth_visible_directed_distance_hd95_mean"
                        ]
                        for payload in folds.values()
                    ]
                ),
                "truth_visible_directed_distance_hd95_median_over_folds": _nanmedian_or_nan(
                    [
                        payload["metrics"]["macro"][
                            "truth_visible_directed_distance_hd95_mean"
                        ]
                        for payload in folds.values()
                    ]
                ),
                "n_folds": len(folds),
                "n_successful_folds": int(
                    sum(_fit_succeeded(payload["status"]) for payload in folds.values())
                ),
                "failure_policy": (
                    "all folds, physical nodes and fixed-topology edges are "
                    "retained with the strict-LOVO field-of-view penalty; "
                    "renderer truth and truth visibility are read only for "
                    "post-fit simulation scoring"
                ),
                "primary_fold_aggregation": (
                    "object-level median across held-out views; mean fields "
                    "are retained as secondary descriptive summaries"
                ),
            }
    lovo_paired_comparisons: dict[str, Any] = {}
    if (
        held_out_view_ids
        and METHOD_FULL in results
        and "leave_one_view_out" in results[METHOD_FULL]
    ):
        metric_keys = {
            "pipeline_edge_symmetric_distance_mean": "edge_symmetric_distance_mean",
            "pipeline_edge_hd95_mean": "edge_hd95_mean",
            "reference_node_error_mean": "reference_node_error_mean",
            "reference_edge_symmetric_distance_mean": "reference_edge_symmetric_distance_mean",
            "reference_edge_hd95_mean": "reference_edge_hd95_mean",
            "truth_visible_directed_distance_mean": "truth_visible_directed_distance_mean",
        }
        candidate_folds = results[METHOD_FULL]["leave_one_view_out"]
        for baseline, payload in results.items():
            if baseline == METHOD_FULL or "leave_one_view_out" not in payload:
                continue
            baseline_folds = payload["leave_one_view_out"]
            common_folds = sorted(
                set(candidate_folds) & set(baseline_folds),
                key=int,
            )
            summaries: dict[str, Any] = {}
            for output_name, macro_name in metric_keys.items():
                fold_deltas: dict[str, float] = {}
                for fold_id in common_folds:
                    baseline_value = float(
                        baseline_folds[fold_id]["metrics"]["macro"].get(
                            macro_name, math.nan
                        )
                    )
                    candidate_value = float(
                        candidate_folds[fold_id]["metrics"]["macro"].get(
                            macro_name, math.nan
                        )
                    )
                    delta = baseline_value - candidate_value
                    if math.isfinite(delta):
                        fold_deltas[fold_id] = float(delta)
                values = np.asarray(list(fold_deltas.values()), dtype=np.float64)
                baseline_common = np.asarray(
                    [
                        float(
                            baseline_folds[fold_id]["metrics"]["macro"].get(
                                macro_name, math.nan
                            )
                        )
                        for fold_id in fold_deltas
                    ],
                    dtype=np.float64,
                )
                candidate_common = np.asarray(
                    [
                        float(
                            candidate_folds[fold_id]["metrics"]["macro"].get(
                                macro_name, math.nan
                            )
                        )
                        for fold_id in fold_deltas
                    ],
                    dtype=np.float64,
                )
                summaries[output_name] = {
                    "object_level_median_loss_delta": (
                        float(np.median(baseline_common) - np.median(candidate_common))
                        if values.size
                        else math.nan
                    ),
                    "mean_paired_delta": (
                        float(np.mean(values)) if values.size else math.nan
                    ),
                    "median_paired_delta": (
                        float(np.median(values)) if values.size else math.nan
                    ),
                    "fraction_positive": (
                        float(np.mean(values > 0.0)) if values.size else math.nan
                    ),
                    "n_paired_folds": int(values.size),
                    "paired_delta_by_held_out_view": fold_deltas,
                }
            lovo_paired_comparisons[baseline] = summaries
    report = {
        "schema_version": "continuous-curve-validation-1.5",
        "case_id": case.case_id,
        "topology": case.truth.topology_kind,
        "reference_view_id": case.truth.reference_view_id,
        "view_ids": sorted(case.views),
        "blind_image_level": True,
        "claim_policy": (
            "descriptive metrics only; this report does not assert that full-graph "
            "outperforms any baseline"
        ),
        "methods": results,
    }
    if lovo_paired_comparisons:
        report["strict_lovo_paired_comparisons"] = {
            "candidate": METHOD_FULL,
            "delta_definition": (
                "baseline held-out loss minus full-graph held-out loss; "
                "positive favours full-graph. The primary object-level "
                "summary is baseline median fold loss minus full-graph "
                "median fold loss; paired fold mean/median are secondary "
                "descriptive diagnostics, not independent clusters"
            ),
            "comparisons": lovo_paired_comparisons,
        }
    return report


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def validation_text_summary(report: Mapping[str, Any]) -> str:
    lines = [
        f"Case: {report.get('case_id')}",
        f"Topology: {report.get('topology')}",
        f"Reference view: {report.get('reference_view_id')}",
        "Evidence: blind grayscale image -> extracted centreline -> reconstruction",
        "No superiority claim is inferred from execution success.",
        "",
        (
            "method\tstatus\tnode_mean\tedge_sym_mean\tedge_HD95_mean\t"
            "junction_gap_max\tmissing_IoU"
        ),
    ]
    for method, payload in report.get("methods", {}).items():
        macro = payload.get("metrics_3d", {}).get("macro", {})
        fields = [
            method,
            str(payload.get("status", "unknown")),
            _format_metric(macro.get("node_error_mean")),
            _format_metric(macro.get("edge_symmetric_distance_mean")),
            _format_metric(macro.get("edge_hd95_mean")),
            _format_metric(macro.get("junction_gap_max")),
            _format_metric(
                payload.get("visibility_metrics", {})
                .get("macro", {})
                .get("missing_iou_mean_on_truth_missing")
            ),
        ]
        lines.append("\t".join(fields))
    if any(
        "leave_one_view_out_macro" in payload
        for payload in report.get("methods", {}).values()
    ):
        lines.extend(
            [
                "",
                (
                    "Strict leave-one-view-out prediction (primary object-"
                    "level median across held-out views)."
                ),
                (
                    "method\tpipeline_edge_sym_median\t"
                    "pipeline_edge_HD95_median\treference_node_median\t"
                    "reference_edge_sym_median\t"
                    "truth_visible_directed_median\tn_folds"
                ),
            ]
        )
        for method, payload in report.get("methods", {}).items():
            macro = payload.get("leave_one_view_out_macro")
            if not macro:
                continue
            lines.append(
                "\t".join(
                    [
                        str(method),
                        _format_metric(
                            macro.get("edge_symmetric_distance_median_over_folds")
                        ),
                        _format_metric(macro.get("edge_hd95_median_over_folds")),
                        _format_metric(
                            macro.get("reference_node_error_median_over_folds")
                        ),
                        _format_metric(
                            macro.get(
                                "reference_edge_symmetric_distance_median_over_folds"
                            )
                        ),
                        _format_metric(
                            macro.get(
                                "truth_visible_directed_distance_median_over_folds"
                            )
                        ),
                        str(macro.get("n_folds", 0)),
                    ]
                )
            )
        lovo_comparison = report.get("strict_lovo_paired_comparisons")
        if lovo_comparison:
            lines.extend(
                [
                    "",
                    (
                        "Paired strict-LOVO descriptive deltas: baseline "
                        "object-level median held-out loss - full-graph "
                        "object-level median held-out loss; positive favours "
                        "full-graph."
                    ),
                    "baseline\tmetric\tobject_median_delta\tn_paired_folds",
                ]
            )
            for baseline, metrics in lovo_comparison.get("comparisons", {}).items():
                for metric, summary in metrics.items():
                    lines.append(
                        "\t".join(
                            [
                                str(baseline),
                                str(metric),
                                _format_metric(
                                    summary.get("object_level_median_loss_delta")
                                ),
                                str(summary.get("n_paired_folds", 0)),
                            ]
                        )
                    )
    increment = report.get("paired_increment")
    if increment:
        lines.extend(
            [
                "",
                (
                    "Paired blind-image increment: delta = baseline loss - "
                    "candidate loss; positive favours candidate."
                ),
                "baseline\tmetric\tmean_delta\tbootstrap_95_ci\tn_all_replicate_pairs",
            ]
        )
        for baseline, metrics in increment.get("comparisons", {}).items():
            for metric, summary in metrics.items():
                interval = summary.get("bootstrap_95_ci_mean", [None, None])
                ci_text = (
                    f"[{_format_metric(interval[0])},{_format_metric(interval[1])}]"
                )
                lines.append(
                    "\t".join(
                        [
                            str(baseline),
                            str(metric),
                            _format_metric(summary.get("mean_paired_delta")),
                            ci_text,
                            str(summary.get("n_all_replicate_pairs", 0)),
                        ]
                    )
                )
        lines.extend(
            [
                "",
                (
                    "Paired latent-visibility increment: accuracy/IoU use "
                    "candidate score - baseline score; boundary/transition "
                    "losses use baseline loss - candidate loss; positive "
                    "always favours candidate."
                ),
                "baseline\tmetric\tmean_delta\tbootstrap_95_ci\tn_all_replicate_pairs",
            ]
        )
        for baseline, metrics in increment.get("visibility_comparisons", {}).items():
            for metric, summary in metrics.items():
                interval = summary.get("bootstrap_95_ci_mean", [None, None])
                lines.append(
                    "\t".join(
                        [
                            str(baseline),
                            str(metric),
                            _format_metric(summary.get("mean_paired_delta")),
                            (
                                f"[{_format_metric(interval[0])},"
                                f"{_format_metric(interval[1])}]"
                            ),
                            str(summary.get("n_all_replicate_pairs", 0)),
                        ]
                    )
                )
    coverage = report.get("coverage")
    if coverage:
        lines.extend(
            [
                "",
                "Conditional Gaussian plug-in coverage (not posterior coverage).",
                (
                    "method\tnominal\tobserved\tn_valid\tn_expected\t"
                    "cluster_mean\tcluster_bootstrap_95_ci\tnode\tedge\t"
                    "failed_replicates\tcalibration_rollbacks"
                ),
            ]
        )
        for method, payload in coverage.items():
            for level, observed in payload.get("coverage", {}).items():
                cluster = payload.get("replicate_cluster_coverage", {}).get(level, {})
                cluster_interval = cluster.get("bootstrap_95_ci_mean", [None, None])
                lines.append(
                    "\t".join(
                        [
                            str(method),
                            str(level),
                            _format_metric(observed),
                            str(payload.get("valid_interval_counts", {}).get(level, 0)),
                            str(payload.get("interval_counts", {}).get(level, 0)),
                            _format_metric(
                                cluster.get("mean_coverage_across_image_stacks")
                            ),
                            (
                                f"[{_format_metric(cluster_interval[0])},"
                                f"{_format_metric(cluster_interval[1])}]"
                            ),
                            _format_metric(
                                payload.get("coverage_by_stratum", {})
                                .get("node", {})
                                .get(level)
                            ),
                            _format_metric(
                                payload.get("coverage_by_stratum", {})
                                .get("edge", {})
                                .get(level)
                            ),
                            str(payload.get("failed_replicates", 0)),
                            str(payload.get("calibration_rollback_replicates", 0)),
                        ]
                    )
                )
    calibration_ablation = report.get("calibration_ablation")
    if calibration_ablation:
        lines.extend(
            [
                "",
                (
                    "Restricted calibration ablation: delta = fixed-calibration "
                    "loss - calibrated loss; positive favours calibration."
                ),
                "metric\tmean_delta\tbootstrap_95_ci\tn_all_replicate_pairs",
            ]
        )
        for metric, summary in calibration_ablation.get("metrics", {}).items():
            interval = summary.get("bootstrap_95_ci_mean", [None, None])
            lines.append(
                "\t".join(
                    [
                        str(metric),
                        _format_metric(summary.get("mean_paired_delta")),
                        (
                            f"[{_format_metric(interval[0])},"
                            f"{_format_metric(interval[1])}]"
                        ),
                        str(summary.get("n_all_replicate_pairs", 0)),
                    ]
                )
            )
        recovery = calibration_ablation.get("parameter_recovery", {})
        lines.append(
            "translation_component_rmse_px\t"
            + _format_metric(recovery.get("translation_component_rmse_px"))
        )
        lines.append("tilt_rmse_deg\t" + _format_metric(recovery.get("tilt_rmse_deg")))
    return "\n".join(lines) + "\n"


def _format_metric(value: Any) -> str:
    if value is None:
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.6g}" if math.isfinite(number) else "NA"


def write_validation_report(
    report: Mapping[str, Any],
    output_dir: Path | str,
    *,
    stem: str = "continuous_curve_validation",
) -> tuple[Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{stem}.json"
    text_path = directory / f"{stem}.txt"
    json_path.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    text_path.write_text(validation_text_summary(report), encoding="utf-8")
    return json_path, text_path


__all__ = [
    "BlindImageCase",
    "ExtractedView",
    "ExtractionConfig",
    "ExternalCalibrationObservation",
    "FitViewMetadata",
    "FixedTopology",
    "LeaveOneViewOutAudit",
    "LeaveOneViewOutResult",
    "METHOD_B2",
    "METHOD_B3",
    "METHOD_B3N",
    "METHOD_CN",
    "METHOD_CV",
    "METHOD_E1",
    "METHOD_FULL",
    "ReconstructionConfig",
    "ReconstructionResult",
    "RenderConfig",
    "TruthEdge",
    "TruthGraph",
    "TruthNode",
    "VALIDATION_METHODS",
    "ValidationView",
    "edge_distance_metrics",
    "evaluate_reconstruction_3d",
    "evaluate_visibility_state",
    "extract_centerlines_from_image",
    "fit_reconstruction_method",
    "generate_truth_graph",
    "make_blind_image_case",
    "make_rotation_matrix",
    "monte_carlo_coverage",
    "paired_increment_experiment",
    "paired_calibration_ablation",
    "project_orthographic",
    "render_truth_graph_views",
    "run_reconstruction_method",
    "run_validation_suite",
    "strict_leave_one_view_out",
    "topology_only",
    "validation_text_summary",
    "write_validation_report",
]
