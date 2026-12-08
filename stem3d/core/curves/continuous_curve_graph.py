"""Fixed-topology continuous 3-D curve-graph reconstruction.

The solver works on a *fixed* topology: nodes and incident edges must already
be supplied.  The returned covariance is a local conditional (linearised)
covariance.

The solver alternates between:

* strictly ordered partial 2-D curve correspondence and a latent local
  visibility/deletion state inside any externally admissible interval;
* one global equality-constrained, robust least-squares update of all 3-D
  spline control points and (when enabled) shared physical nodes; and
* tightly regularised per-view translation / small-tilt calibration updates.

Open edges use clamped cubic B-splines.  Periodic self-loops use the periodic
cardinal cubic basis.  All geometry is expressed in the single coordinate
frame named by ``GraphSpec.reference_view_id``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import (
    Any,
)

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import LinAlgWarning, null_space, solve
from scipy.optimize import lsq_linear

ArrayLike = Any
ViewId = Hashable
NodeId = Hashable
EdgeId = Hashable


# ---------------------------------------------------------------------------
# Public data contract
# ---------------------------------------------------------------------------


def _identity2() -> np.ndarray:
    return np.eye(2, dtype=np.float64)


def _zeros2() -> np.ndarray:
    return np.zeros(2, dtype=np.float64)


@dataclass
class CalibrationObservation:
    """Independent known-3D fiducial used only for view calibration.

    The 3-D position must already be expressed in the global reference frame.
    These observations are kept separate from the target dislocation curves so
    that calibration does not absorb target shape.
    """

    point3d: np.ndarray
    xy: np.ndarray
    sigma_px: float = 1.0
    confidence: float = 1.0

    def __post_init__(self) -> None:
        self.point3d = np.asarray(self.point3d, dtype=np.float64)
        self.xy = np.asarray(self.xy, dtype=np.float64)
        if self.point3d.shape != (3,):
            raise ValueError("calibration point3d must have shape (3,)")
        if self.xy.shape != (2,):
            raise ValueError("calibration xy must have shape (2,)")
        if not np.all(np.isfinite(self.point3d)) or not np.all(np.isfinite(self.xy)):
            raise ValueError("calibration observations must be finite")
        if not math.isfinite(float(self.sigma_px)) or self.sigma_px <= 0.0:
            raise ValueError("calibration sigma_px must be positive")
        if (
            not math.isfinite(float(self.confidence))
            or not 0.0 <= self.confidence <= 1.0
        ):
            raise ValueError("calibration confidence must lie in [0,1]")


@dataclass
class GraphViewSpec:
    """Known view geometry plus optional tightly constrained refinements.

    ``affine`` and ``offset`` are fixed image-coordinate calibration terms:

    ``pixel = affine @ (R[:2] @ point3d) + offset + translation``.

    The reference view is always held fixed by the solver, even if a refine
    flag is enabled on it.  Refinement should normally use
    ``calibration_observations`` from independent known-3D fiducials.
    ``allow_target_driven_calibration`` permits exploratory calibration from
    the target curves and is still subject to the data-only profiled Schur gate.

    ``initial_translation_px`` and ``initial_tilt_correction_deg`` are the
    externally frozen baseline corrections.  Refinement estimates a bounded,
    zero-prior-mean increment relative to that baseline; a rollback restores
    the baseline rather than forcing a zero total correction.
    """

    view_id: ViewId
    tilt_deg: float
    phi_deg: float = 0.0
    affine: np.ndarray = field(default_factory=_identity2)
    offset: np.ndarray = field(default_factory=_zeros2)
    refine_translation: bool = False
    translation_prior_sigma_px: float = 2.0
    translation_limit_px: float = 5.0
    refine_tilt: bool = False
    tilt_prior_sigma_deg: float = 0.5
    tilt_limit_deg: float = 2.0
    initial_translation_px: np.ndarray = field(default_factory=_zeros2)
    initial_tilt_correction_deg: float = 0.0
    calibration_observations: Sequence[CalibrationObservation] = ()
    allow_target_driven_calibration: bool = False
    beta_deg: float = 0.0
    rotation_matrix: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.affine = np.asarray(self.affine, dtype=np.float64)
        self.offset = np.asarray(self.offset, dtype=np.float64)
        self.initial_translation_px = np.asarray(
            self.initial_translation_px, dtype=np.float64
        )
        if self.rotation_matrix is not None:
            rot = np.asarray(self.rotation_matrix, dtype=np.float64)
            if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
                raise ValueError(
                    f"view {self.view_id!r}: rotation_matrix must be finite (3, 3)"
                )
            if (
                float(np.linalg.norm(rot.T @ rot - np.eye(3))) > 1e-4
                or float(np.linalg.det(rot)) < 0.99
            ):
                raise ValueError(
                    f"view {self.view_id!r}: rotation_matrix must be proper orthogonal (SO(3))"
                )
            self.rotation_matrix = rot
        self.calibration_observations = tuple(
            observation
            if isinstance(observation, CalibrationObservation)
            else CalibrationObservation(**observation)
            for observation in self.calibration_observations
        )
        if self.affine.shape != (2, 2):
            raise ValueError(f"view {self.view_id!r}: affine must have shape (2, 2)")
        if self.offset.shape != (2,):
            raise ValueError(f"view {self.view_id!r}: offset must have shape (2,)")
        if self.initial_translation_px.shape != (2,):
            raise ValueError(
                f"view {self.view_id!r}: initial_translation_px must have shape (2,)"
            )
        if not (
            np.all(np.isfinite(self.affine))
            and np.all(np.isfinite(self.offset))
            and np.all(np.isfinite(self.initial_translation_px))
            and all(
                math.isfinite(float(value))
                for value in (
                    self.tilt_deg,
                    self.phi_deg,
                    self.beta_deg,
                    self.translation_prior_sigma_px,
                    self.translation_limit_px,
                    self.tilt_prior_sigma_deg,
                    self.tilt_limit_deg,
                    self.initial_tilt_correction_deg,
                )
            )
        ):
            raise ValueError(
                f"view {self.view_id!r}: geometry and calibration values must be finite"
            )
        if abs(float(np.linalg.det(self.affine))) < 1e-12:
            raise ValueError(f"view {self.view_id!r}: affine must be nonsingular")
        if self.translation_prior_sigma_px <= 0.0:
            raise ValueError("translation_prior_sigma_px must be positive")
        if self.tilt_prior_sigma_deg <= 0.0:
            raise ValueError("tilt_prior_sigma_deg must be positive")
        if self.translation_limit_px < 0.0 or self.tilt_limit_deg < 0.0:
            raise ValueError("calibration limits must be nonnegative")
        if self.refine_translation and self.translation_limit_px == 0.0:
            raise ValueError(
                "translation_limit_px must be positive when refinement is enabled"
            )
        if self.refine_tilt and self.tilt_limit_deg == 0.0:
            raise ValueError(
                "tilt_limit_deg must be positive when refinement is enabled"
            )


@dataclass
class NodeSpec:
    """A physical graph node and its optional per-view 2-D observations."""

    node_id: NodeId
    kind: str = "junction"
    observations: Mapping[ViewId, ArrayLike] = field(default_factory=dict)
    observation_sigma_px: Any = 1.0
    observation_confidence: Any = 1.0

    def __post_init__(self) -> None:
        cleaned: dict[ViewId, np.ndarray] = {}
        for view_id, xy in self.observations.items():
            arr = np.asarray(xy, dtype=np.float64)
            if arr.shape != (2,):
                raise ValueError(
                    f"node {self.node_id!r}, view {view_id!r}: observation "
                    "must have shape (2,)"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"node {self.node_id!r}, view {view_id!r}: observation "
                    "must be finite"
                )
            cleaned[view_id] = arr
            sigma = _mapping_value(self.observation_sigma_px, view_id, 1.0)
            confidence = _mapping_value(self.observation_confidence, view_id, 1.0)
            if not math.isfinite(sigma) or sigma <= 0.0:
                raise ValueError(
                    f"node {self.node_id!r}, view {view_id!r}: "
                    "observation sigma must be positive"
                )
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError(
                    f"node {self.node_id!r}, view {view_id!r}: "
                    "observation confidence must lie in [0,1]"
                )
        self.observations = cleaned


@dataclass
class EdgeObservation:
    """One ordered 2-D trace of an edge in one view.

    ``visible_intervals`` is expressed in physical curve parameter ``s`` and
    is a *hard admissibility envelope*: samples outside it cannot be matched.
    When latent visibility inference is enabled, the solver jointly selects a
    strictly ordered visible subset inside this envelope.  ``presence_score``
    is independent image evidence for local line presence, whereas
    ``confidence`` controls localization reliability.  Confidence, presence,
    and sigma may be scalars or one value per polyline point.
    ``visibility_prior_intervals`` is an optional *soft*, image-derived
    initialization/prior inside the hard envelope and may be overridden at a
    configured energy cost.
    ``fixed_curve_parameters`` opts into a conditional, externally supplied
    correspondence hypothesis. Its per-source ``fit_mask`` is a hard evidence
    budget; all admitted source samples are fitted without reparameterization
    or further sampling. These fields do not imply correspondence uniqueness.
    """

    polyline: np.ndarray
    confidence: Any = 1.0
    visible_intervals: Sequence[tuple[float, float]] = ((0.0, 1.0),)
    sigma_px: Any = 1.0
    presence_score: Any = 1.0
    visibility_prior_intervals: Sequence[tuple[float, float]] | None = None
    fixed_curve_parameters: np.ndarray | None = None
    fit_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.polyline = np.asarray(self.polyline, dtype=np.float64)
        if (
            self.polyline.ndim != 2
            or self.polyline.shape[1] != 2
            or self.polyline.shape[0] < 2
        ):
            raise ValueError("edge polyline must have shape (M, 2), M >= 2")
        if not np.all(np.isfinite(self.polyline)):
            raise ValueError("edge polyline must contain finite coordinates")
        if self.fixed_curve_parameters is not None:
            self.fixed_curve_parameters = np.asarray(self.fixed_curve_parameters, float)
            parameters = self.fixed_curve_parameters
            if (
                parameters.shape != (len(self.polyline),)
                or not np.isfinite(parameters).all()
                or np.any((parameters < 0) | (parameters > 1))
                or np.any(np.diff(parameters) < 0)
            ):
                raise ValueError(
                    "fixed curve parameters must be ordered in [0,1] and match points"
                )
        if self.fit_mask is not None:
            self.fit_mask = np.asarray(self.fit_mask, bool)
            if self.fit_mask.shape != (len(self.polyline),):
                raise ValueError("fit mask must match source points")
            if self.fixed_curve_parameters is None:
                raise ValueError("a source fit mask requires fixed curve parameters")
        intervals: list[tuple[float, float]] = []
        for lo, hi in self.visible_intervals:
            lo_f, hi_f = float(lo), float(hi)
            if not (0.0 <= lo_f <= hi_f <= 1.0):
                raise ValueError("visible intervals must satisfy 0 <= lo <= hi <= 1")
            if hi_f - lo_f > 1e-12:
                intervals.append((lo_f, hi_f))
        merged: list[tuple[float, float]] = []
        for lo_f, hi_f in sorted(intervals):
            if merged and lo_f <= merged[-1][1] + 1e-12:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi_f))
            else:
                merged.append((lo_f, hi_f))
        self.visible_intervals = tuple(merged)
        if self.visibility_prior_intervals is not None:
            prior_intervals: list[tuple[float, float]] = []
            for lo, hi in self.visibility_prior_intervals:
                lo_f, hi_f = float(lo), float(hi)
                if not (0.0 <= lo_f <= hi_f <= 1.0):
                    raise ValueError(
                        "visibility prior intervals must satisfy 0 <= lo <= hi <= 1"
                    )
                if hi_f - lo_f > 1e-12:
                    prior_intervals.append((lo_f, hi_f))
            prior_merged: list[tuple[float, float]] = []
            for lo_f, hi_f in sorted(prior_intervals):
                if prior_merged and lo_f <= prior_merged[-1][1] + 1e-12:
                    prior_merged[-1] = (
                        prior_merged[-1][0],
                        max(prior_merged[-1][1], hi_f),
                    )
                else:
                    prior_merged.append((lo_f, hi_f))
            self.visibility_prior_intervals = tuple(prior_merged)
        _validate_point_attribute(self.confidence, len(self.polyline), "confidence")
        _validate_point_attribute(self.sigma_px, len(self.polyline), "sigma_px")
        _validate_point_attribute(
            self.presence_score, len(self.polyline), "presence_score"
        )


@dataclass
class EdgeSpec:
    """One fixed-topology spline edge."""

    edge_id: EdgeId
    start_node_id: NodeId
    end_node_id: NodeId
    observations: Mapping[ViewId, EdgeObservation]
    periodic: bool = False
    n_control_points: int = 6

    def __post_init__(self) -> None:
        if self.n_control_points < 4:
            raise ValueError("cubic splines need at least four control points")
        self.observations = dict(self.observations)
        if self.periodic and self.start_node_id != self.end_node_id:
            raise ValueError(
                f"periodic edge {self.edge_id!r} must be a self-loop "
                "(start_node_id == end_node_id)"
            )
        if len(self.observations) < 2:
            raise ValueError(
                f"edge {self.edge_id!r} needs observations in at least two views"
            )


@dataclass
class GraphSpec:
    """Complete fixed topology and the unique global reference view."""

    views: Mapping[ViewId, GraphViewSpec]
    nodes: Mapping[NodeId, NodeSpec]
    edges: Sequence[EdgeSpec]
    reference_view_id: ViewId
    topology_version: str = "1.0-fixed"

    def __post_init__(self) -> None:
        self.views = dict(self.views)
        self.nodes = dict(self.nodes)
        self.edges = list(self.edges)
        if self.reference_view_id not in self.views:
            raise ValueError(
                f"reference_view_id {self.reference_view_id!r} is not in views"
            )
        if not self.topology_version:
            raise ValueError("topology_version must be non-empty")
        if len({edge.edge_id for edge in self.edges}) != len(self.edges):
            raise ValueError("edge_id values must be unique")
        for key, view in self.views.items():
            if key != view.view_id:
                raise ValueError(f"view mapping key {key!r} != view.view_id")
        for key, node in self.nodes.items():
            if key != node.node_id:
                raise ValueError(f"node mapping key {key!r} != node.node_id")
        for edge in self.edges:
            if edge.start_node_id not in self.nodes:
                raise ValueError(
                    f"edge {edge.edge_id!r}: unknown start node {edge.start_node_id!r}"
                )
            if edge.end_node_id not in self.nodes:
                raise ValueError(
                    f"edge {edge.edge_id!r}: unknown end node {edge.end_node_id!r}"
                )
            unknown = set(edge.observations) - set(self.views)
            if unknown:
                raise ValueError(
                    f"edge {edge.edge_id!r}: observations use unknown views {unknown}"
                )
        for node in self.nodes.values():
            unknown = set(node.observations) - set(self.views)
            if unknown:
                raise ValueError(
                    f"node {node.node_id!r}: observations use unknown views {unknown}"
                )


@dataclass
class GraphResult:
    """Result of :func:`fit_continuous_curve_graph`.

    ``covariance`` follows ``diagnostics["variable_slices"]``.  It is the
    inverse conditional IRLS surrogate curvature (including spline
    regularisation), with topology, latent visibility, partial
    correspondence, robust weights and calibration frozen; it is not
    marginalised over visibility, correspondence or calibration.
    """

    nodes3d: dict[NodeId, np.ndarray]
    edge_control_points: dict[EdgeId, np.ndarray]
    covariance: np.ndarray
    status: str
    diagnostics: dict[str, Any]
    calibration: dict[ViewId, dict[str, Any]]
    reference_view_id: ViewId | None = None
    message: str = ""


@dataclass
class CorrespondenceResult:
    """Strictly monotone ordered (optionally partial) correspondence result."""

    observed_indices: np.ndarray
    matched_points: np.ndarray
    total_cost: float
    reversed: bool
    model_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    visible_mask: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    n_visibility_transitions: int = 0
    minimum_visible_samples: int = 0


# ---------------------------------------------------------------------------
# Projection and spline helpers
# ---------------------------------------------------------------------------


def make_rotation_matrix(tilt_deg: float, phi_deg: float = 0.0) -> np.ndarray:
    """Rodrigues rotation about ``(cos(phi), sin(phi), 0)``.

    For ``phi=0`` this gives ``y = Y*cos(theta) - Z*sin(theta)``.
    """

    phi = math.radians(float(phi_deg))
    theta = math.radians(float(tilt_deg))
    axis = np.array([math.cos(phi), math.sin(phi), 0.0], dtype=np.float64)
    kx, ky, kz = axis
    K = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    eye = np.eye(3, dtype=np.float64)
    return eye + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def make_dual_axis_rotation_matrix(
    alpha_deg: float, beta_deg: float = 0.0, phi_deg: float = 0.0
) -> np.ndarray:
    """Double-tilt stage rotation ``R_beta(phi + 90°) @ R_alpha(phi)`` in SO(3)."""

    r_alpha = make_rotation_matrix(alpha_deg, phi_deg)
    if abs(float(beta_deg)) == 0.0:
        return r_alpha
    r_beta = make_rotation_matrix(beta_deg, float(phi_deg) + 90.0)
    return r_beta @ r_alpha


def _view_stage_rotation(
    view: GraphViewSpec, tilt_correction_deg: float = 0.0
) -> np.ndarray:
    if view.rotation_matrix is not None:
        if abs(tilt_correction_deg) == 0.0:
            return view.rotation_matrix
        return (
            make_rotation_matrix(tilt_correction_deg, view.phi_deg)
            @ view.rotation_matrix
        )
    return make_dual_axis_rotation_matrix(
        view.tilt_deg + tilt_correction_deg, view.beta_deg, view.phi_deg
    )


def projection_matrix(
    view: GraphViewSpec,
    reference_tilt_deg: float,
    calibration: Mapping[str, Any] | None = None,
    *,
    reference_view: GraphViewSpec | None = None,
) -> np.ndarray:
    """Return the 2x3 linear part of the world-to-pixel projection."""

    tilt_correction = 0.0
    if calibration is not None:
        tilt_correction = float(calibration.get("tilt_correction_deg", 0.0))
    use_dual_or_so3 = (
        view.rotation_matrix is not None
        or abs(float(view.beta_deg)) > 0.0
        or (
            reference_view is not None
            and (
                reference_view.rotation_matrix is not None
                or abs(float(reference_view.beta_deg)) > 0.0
            )
        )
    )
    if not use_dual_or_so3:
        relative_tilt = view.tilt_deg + tilt_correction - float(reference_tilt_deg)
        rotation = make_rotation_matrix(relative_tilt, view.phi_deg)
        return view.affine @ rotation[:2, :]

    r_view = _view_stage_rotation(view, tilt_correction)
    if reference_view is not None:
        r_ref = _view_stage_rotation(reference_view, 0.0)
    else:
        r_ref = make_rotation_matrix(float(reference_tilt_deg), view.phi_deg)
    rotation = r_view @ r_ref.T
    return view.affine @ rotation[:2, :]


def project_points(
    points3d: ArrayLike,
    view: GraphViewSpec,
    reference_tilt_deg: float,
    calibration: Mapping[str, Any] | None = None,
    *,
    reference_view: GraphViewSpec | None = None,
) -> np.ndarray:
    """Orthographically project one or more 3-D points into ``view``."""

    points = np.asarray(points3d, dtype=np.float64)
    one_point = points.ndim == 1
    points = np.atleast_2d(points)
    if points.shape[1] != 3:
        raise ValueError("points3d must have trailing dimension 3")
    translation = np.zeros(2, dtype=np.float64)
    if calibration is not None:
        translation = np.asarray(
            calibration.get("translation_px", translation), dtype=np.float64
        )
    projected = (
        points
        @ projection_matrix(
            view, reference_tilt_deg, calibration, reference_view=reference_view
        ).T
    )
    projected += view.offset + translation
    return projected[0] if one_point else projected


def spline_basis(
    s: ArrayLike, n_control_points: int, periodic: bool = False
) -> np.ndarray:
    """Evaluate the clamped or periodic cardinal cubic basis."""

    if n_control_points < 4:
        raise ValueError("cubic splines need at least four control points")
    s_arr = np.asarray(s, dtype=np.float64).reshape(-1)
    if periodic:
        # Work on [0, 1); explicitly mapping 1 back to 0 makes closure exact.
        wrapped = np.mod(s_arr, 1.0)
        u = wrapped * n_control_points
        i = np.floor(u).astype(int)
        t = u - i
        weights = np.column_stack(
            [
                (1.0 - t) ** 3 / 6.0,
                (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0,
                (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0,
                t**3 / 6.0,
            ]
        )
        basis = np.zeros((len(s_arr), n_control_points), dtype=np.float64)
        offsets = (-1, 0, 1, 2)
        rows = np.arange(len(s_arr))
        for col, offset in enumerate(offsets):
            np.add.at(
                basis,
                (rows, (i + offset) % n_control_points),
                weights[:, col],
            )
        return basis

    clipped = np.clip(s_arr, 0.0, 1.0)
    degree = 3
    n_internal = n_control_points - degree - 1
    internal = (
        np.linspace(0.0, 1.0, n_internal + 2, dtype=np.float64)[1:-1]
        if n_internal > 0
        else np.empty(0, dtype=np.float64)
    )
    knots = np.concatenate([np.zeros(degree + 1), internal, np.ones(degree + 1)])
    basis_spline = BSpline(
        knots, np.eye(n_control_points, dtype=np.float64), degree, extrapolate=False
    )
    return np.asarray(basis_spline(clipped), dtype=np.float64)


def evaluate_edge(
    control_points: ArrayLike, s: ArrayLike, periodic: bool = False
) -> np.ndarray:
    """Evaluate one reconstructed spline edge."""

    controls = np.asarray(control_points, dtype=np.float64)
    if controls.ndim != 2 or controls.shape[1] != 3:
        raise ValueError("control_points must have shape (n_control_points, 3)")
    scalar = np.asarray(s).ndim == 0
    result = spline_basis(s, len(controls), periodic=periodic) @ controls
    return result[0] if scalar else result


# ---------------------------------------------------------------------------
# Ordered correspondence
# ---------------------------------------------------------------------------


def monotone_correspondence(
    predicted_xy: ArrayLike,
    observed_polyline: ArrayLike,
    confidence: Any = 1.0,
    *,
    allow_reverse: bool = True,
) -> CorrespondenceResult:
    """Match every predicted sample to a strictly increasing polyline index.

    Dynamic programming permits skipped observed points but never duplicated
    or order-reversing matches.  If enabled, the two possible trace
    orientations are evaluated and the lower-cost orientation is returned.
    """

    predicted = np.asarray(predicted_xy, dtype=np.float64)
    observed = np.asarray(observed_polyline, dtype=np.float64)
    if predicted.ndim != 2 or predicted.shape[1] != 2:
        raise ValueError("predicted_xy must have shape (N, 2)")
    if observed.ndim != 2 or observed.shape[1] != 2:
        raise ValueError("observed_polyline must have shape (M, 2)")
    n_pred, n_obs = len(predicted), len(observed)
    if n_pred == 0:
        return CorrespondenceResult(
            np.empty(0, dtype=int),
            np.empty((0, 2), dtype=np.float64),
            0.0,
            False,
            model_indices=np.empty(0, dtype=int),
            visible_mask=np.empty(0, dtype=bool),
        )
    if n_pred > n_obs:
        raise ValueError(
            "strict correspondence needs at least as many observed points "
            "as predicted samples"
        )
    conf = _point_attribute_array(confidence, n_obs, "confidence")
    conf = np.clip(conf, 1e-6, np.inf)

    forward = _monotone_dp(predicted, observed, conf)
    if not allow_reverse:
        return forward
    reverse_raw = _monotone_dp(predicted, observed[::-1], conf[::-1])
    reverse_indices = n_obs - 1 - reverse_raw.observed_indices
    reverse = CorrespondenceResult(
        observed_indices=reverse_indices,
        matched_points=observed[reverse_indices],
        total_cost=reverse_raw.total_cost,
        reversed=True,
        model_indices=reverse_raw.model_indices,
        visible_mask=reverse_raw.visible_mask,
        n_visibility_transitions=0,
        minimum_visible_samples=n_pred,
    )
    return reverse if reverse.total_cost < forward.total_cost else forward


def _monotone_dp(
    predicted: np.ndarray, observed: np.ndarray, confidence: np.ndarray
) -> CorrespondenceResult:
    n_pred, n_obs = len(predicted), len(observed)
    distances = np.sum((predicted[:, None, :] - observed[None, :, :]) ** 2, axis=2)
    # Correspondence should prefer reliable trace samples; low confidence is
    # therefore a penalty here.  (It becomes a down-weight in the subsequent
    # geometric likelihood, where its role is different.)
    costs = distances / np.clip(confidence[None, :], 0.05, 1.0)
    dp = np.full((n_pred, n_obs), np.inf, dtype=np.float64)
    parent = np.full((n_pred, n_obs), -1, dtype=int)
    dp[0] = costs[0]
    for i in range(1, n_pred):
        prefix_best = np.inf
        prefix_index = -1
        # j must leave at least i predecessors and enough successors.
        for j in range(i, n_obs):
            candidate_index = j - 1
            candidate = dp[i - 1, candidate_index]
            if candidate < prefix_best:
                prefix_best = candidate
                prefix_index = candidate_index
            if np.isfinite(prefix_best):
                dp[i, j] = costs[i, j] + prefix_best
                parent[i, j] = prefix_index
    last = int(np.argmin(dp[-1]))
    if not np.isfinite(dp[-1, last]):
        raise ValueError("no feasible strictly monotone correspondence")
    indices = np.empty(n_pred, dtype=int)
    indices[-1] = last
    for i in range(n_pred - 1, 0, -1):
        indices[i - 1] = parent[i, indices[i]]
    return CorrespondenceResult(
        observed_indices=indices,
        matched_points=observed[indices],
        total_cost=float(dp[-1, last]),
        reversed=False,
        model_indices=np.arange(n_pred, dtype=int),
        visible_mask=np.ones(n_pred, dtype=bool),
        n_visibility_transitions=0,
        minimum_visible_samples=n_pred,
    )


def _huber_cost(value: np.ndarray, delta: float) -> np.ndarray:
    absolute = np.asarray(value, dtype=np.float64)
    return np.where(
        absolute <= delta,
        0.5 * absolute**2,
        delta * (absolute - 0.5 * delta),
    )


def _strict_indices_from_cost(
    costs: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Minimum-cost strict full match for an arbitrary cost matrix."""

    n_pred, n_obs = costs.shape
    if n_pred > n_obs:
        raise ValueError("strict full match has fewer observations than model samples")
    dp = np.full_like(costs, np.inf, dtype=np.float64)
    parent = np.full((n_pred, n_obs), -1, dtype=int)
    dp[0] = costs[0]
    for model_index in range(1, n_pred):
        previous = dp[model_index - 1]
        prefix_values = np.minimum.accumulate(previous)
        prefix_is_current = (previous == prefix_values) & np.isfinite(prefix_values)
        prefix_indices = np.maximum.accumulate(
            np.where(
                prefix_is_current,
                np.arange(n_obs, dtype=int),
                -1,
            )
        )
        # Strictness requires previous observed index < current index.
        feasible = np.arange(n_obs) > 0
        dp[model_index, 1:] = costs[model_index, 1:] + prefix_values[:-1]
        parent[model_index, 1:] = prefix_indices[:-1]
        dp[model_index, ~feasible] = np.inf
    last = int(np.argmin(dp[-1]))
    if not np.isfinite(dp[-1, last]):
        raise ValueError("no feasible strict full correspondence")
    indices = np.empty(n_pred, dtype=int)
    indices[-1] = last
    for model_index in range(n_pred - 1, 0, -1):
        indices[model_index - 1] = parent[model_index, indices[model_index]]
    return indices, float(dp[-1, last])


def _partial_visibility_dp_one_orientation(
    predicted: np.ndarray,
    observed: np.ndarray,
    confidence: np.ndarray,
    presence: np.ndarray,
    sigma: np.ndarray,
    *,
    occlusion_penalty: float,
    visibility_prior: np.ndarray | None,
    prior_penalty: float,
    transition_penalties: np.ndarray,
    periodic_boundary_penalty: float,
    minimum_visible_samples: int,
    huber_delta: float,
) -> CorrespondenceResult:
    """Solve the exact count-constrained monotone match/delete lattice.

    The state tracks the last observed index, the number of visible model
    samples, and whether the current model sample is matched (visible) or
    deleted (locally unavailable).  Observed samples may be skipped, but every
    visible model sample consumes one strictly later observed sample.
    """

    n_pred, n_obs = len(predicted), len(observed)
    scale = 1.0 / max(float(n_pred), 1.0)
    standardized = np.linalg.norm(
        predicted[:, None, :] - observed[None, :, :], axis=2
    ) / np.maximum(sigma[None, :], 1e-8)
    reliability = np.clip(confidence, 1e-12, 1.0)
    line_presence = np.clip(presence, 1e-12, 1.0)
    match_cost = (
        reliability[None, :] * _huber_cost(standardized, huber_delta)
        - 2.0 * np.log(reliability[None, :])
        - 2.0 * np.log(line_presence[None, :])
    ) * scale
    match_cost[:, (confidence <= 0.0) | (presence <= 0.0)] = np.inf
    hidden_cost = np.full(
        n_pred,
        float(occlusion_penalty) * scale,
        dtype=np.float64,
    )
    if visibility_prior is not None:
        prior = np.asarray(visibility_prior, dtype=bool)
        if prior.shape != (n_pred,):
            raise ValueError(f"visibility prior must have shape ({n_pred},)")
        match_cost += float(prior_penalty) * (~prior)[:, None] * scale
        hidden_cost += float(prior_penalty) * prior * scale

    best_result: CorrespondenceResult | None = None
    # Enumerating the first state makes the open-chain choice exact and lets
    # periodic curves add the closing Potts edge without an extra state axis.
    first_state_options: Sequence[bool | None] = (
        (False, True) if periodic_boundary_penalty > 0.0 else (None,)
    )
    for forced_first_visible in first_state_options:
        visible_prev = np.full((n_pred + 1, n_obs + 1), np.inf, dtype=np.float64)
        hidden_prev = np.full_like(visible_prev, np.inf)
        parent_state = np.full(
            (n_pred, 2, n_pred + 1, n_obs + 1),
            -1,
            dtype=np.int8,
        )
        parent_q = np.full(
            (n_pred, 2, n_pred + 1, n_obs + 1),
            -1,
            dtype=np.int32,
        )

        if forced_first_visible is not False:
            visible_prev[1, 1:] = match_cost[0]
            finite = np.isfinite(match_cost[0])
            parent_state[0, 1, 1, 1:][finite] = 2
            parent_q[0, 1, 1, 1:][finite] = 0
        if forced_first_visible is not True:
            hidden_prev[0, 0] = hidden_cost[0]
            parent_state[0, 0, 0, 0] = 2
            parent_q[0, 0, 0, 0] = 0

        for model_index in range(1, n_pred):
            visible_current = np.full_like(visible_prev, np.inf)
            hidden_current = np.full_like(hidden_prev, np.inf)
            switch = float(transition_penalties[model_index])

            for count in range(0, model_index + 1):
                from_hidden = hidden_prev[count]
                from_visible = visible_prev[count] + switch
                choose_visible = from_visible < from_hidden
                chosen = np.where(choose_visible, from_visible, from_hidden)
                finite = np.isfinite(chosen)
                hidden_current[count, finite] = (
                    hidden_cost[model_index] + chosen[finite]
                )
                parent_state[model_index, 0, count, finite] = choose_visible[
                    finite
                ].astype(np.int8)
                parent_q[model_index, 0, count, finite] = np.nonzero(finite)[0]

            for count in range(1, model_index + 2):
                previous_count = count - 1
                from_visible = visible_prev[previous_count]
                from_hidden = hidden_prev[previous_count] + switch
                choose_hidden = from_hidden < from_visible
                combined = np.where(choose_hidden, from_hidden, from_visible)
                # Current observed index j permits previous q <= j, where
                # q==0 denotes "no previous observed match".
                prefix_values = np.minimum.accumulate(combined[:n_obs])
                prefix_is_current = (combined[:n_obs] == prefix_values) & np.isfinite(
                    prefix_values
                )
                prefix_q = np.maximum.accumulate(
                    np.where(
                        prefix_is_current,
                        np.arange(n_obs, dtype=int),
                        -1,
                    )
                )
                values = prefix_values + match_cost[model_index, :]
                finite = np.isfinite(values) & (prefix_q >= 0)
                visible_current[count, 1:][finite] = values[finite]
                parent_q[model_index, 1, count, 1:][finite] = prefix_q[finite]
                source_q = prefix_q[finite]
                parent_state[model_index, 1, count, 1:][finite] = np.where(
                    choose_hidden[source_q], 0, 1
                ).astype(np.int8)

            visible_prev = visible_current
            hidden_prev = hidden_current

        final_cost = np.inf
        final_state = -1
        final_count = -1
        final_q = -1
        for state, table in ((0, hidden_prev), (1, visible_prev)):
            closing = (
                periodic_boundary_penalty
                if (
                    forced_first_visible is not None
                    and bool(state) != forced_first_visible
                )
                else 0.0
            )
            restricted = table[minimum_visible_samples:] + closing
            if restricted.size == 0 or not np.any(np.isfinite(restricted)):
                continue
            flat_index = int(np.nanargmin(restricted))
            local_count, q_value = np.unravel_index(flat_index, restricted.shape)
            value = float(restricted[local_count, q_value])
            if value < final_cost:
                final_cost = value
                final_state = state
                final_count = local_count + minimum_visible_samples
                final_q = int(q_value)

        if not np.isfinite(final_cost):
            continue
        visible_mask = np.zeros(n_pred, dtype=bool)
        observed_indices_reversed: list[int] = []
        state = final_state
        count = final_count
        q_value = final_q
        for model_index in range(n_pred - 1, -1, -1):
            previous_state = int(parent_state[model_index, state, count, q_value])
            previous_q = int(parent_q[model_index, state, count, q_value])
            if previous_state < 0:
                raise ValueError("partial correspondence backtracking failed")
            if state == 1:
                visible_mask[model_index] = True
                observed_indices_reversed.append(q_value - 1)
                count -= 1
            state = previous_state
            q_value = previous_q
        model_indices = np.flatnonzero(visible_mask)
        observed_indices = np.asarray(observed_indices_reversed[::-1], dtype=int)
        if (
            len(model_indices) != len(observed_indices)
            or len(model_indices) < minimum_visible_samples
            or np.any(np.diff(observed_indices) <= 0)
        ):
            raise ValueError(
                "partial correspondence violated its support/order contract"
            )
        transitions = int(
            np.sum(
                (visible_mask[1:] != visible_mask[:-1])
                & (transition_penalties[1:] > 0.0)
            )
        )
        if periodic_boundary_penalty > 0.0 and visible_mask[0] != visible_mask[-1]:
            transitions += 1
        result = CorrespondenceResult(
            observed_indices=observed_indices,
            matched_points=observed[observed_indices],
            total_cost=final_cost,
            reversed=False,
            model_indices=model_indices,
            visible_mask=visible_mask,
            n_visibility_transitions=transitions,
            minimum_visible_samples=minimum_visible_samples,
        )
        if best_result is None or result.total_cost < best_result.total_cost:
            best_result = result

    if best_result is None:
        raise ValueError(
            "no feasible partial monotone correspondence satisfies the "
            "minimum visibility support"
        )
    return best_result


def monotone_partial_correspondence(
    predicted_xy: ArrayLike,
    observed_polyline: ArrayLike,
    confidence: Any = 1.0,
    *,
    presence_score: Any = 1.0,
    sigma_px: Any = 1.0,
    allow_reverse: bool = True,
    periodic: bool = False,
    segment_ids: ArrayLike | None = None,
    model_visibility_prior: ArrayLike | None = None,
    occlusion_penalty: float = 3.0,
    visibility_prior_penalty: float = 1.0,
    switch_penalty: float = 0.15,
    min_visible_fraction: float = 0.25,
    min_visible_samples: int = 4,
    huber_delta: float = 2.5,
    _enumerate_periodic_seams: bool = True,
    _periodic_boundary_connected: bool | None = None,
) -> CorrespondenceResult:
    """Jointly infer a partial strict match and latent local visibility.

    ``visible_intervals`` are handled by the caller as a hard admissibility
    envelope.  Inside that envelope this routine minimizes a count-constrained
    match/delete energy with a Potts transition penalty.  It therefore cannot
    obtain a low objective by declaring the whole curve invisible.
    """

    predicted = np.asarray(predicted_xy, dtype=np.float64)
    observed = np.asarray(observed_polyline, dtype=np.float64)
    if predicted.ndim != 2 or predicted.shape[1] != 2:
        raise ValueError("predicted_xy must have shape (N, 2)")
    if observed.ndim != 2 or observed.shape[1] != 2:
        raise ValueError("observed_polyline must have shape (M, 2)")
    n_pred, n_obs = len(predicted), len(observed)
    if n_pred == 0:
        return CorrespondenceResult(
            np.empty(0, dtype=int),
            np.empty((0, 2), dtype=np.float64),
            0.0,
            False,
            model_indices=np.empty(0, dtype=int),
            visible_mask=np.empty(0, dtype=bool),
        )
    if n_obs == 0:
        raise ValueError("observed_polyline must contain at least one point")
    if occlusion_penalty <= 0.0:
        raise ValueError("occlusion_penalty must be positive")
    if visibility_prior_penalty < 0.0:
        raise ValueError("visibility_prior_penalty must be nonnegative")
    if switch_penalty < 0.0:
        raise ValueError("switch_penalty must be nonnegative")
    if not 0.0 < min_visible_fraction <= 1.0:
        raise ValueError("min_visible_fraction must lie in (0,1]")
    if min_visible_samples < 1:
        raise ValueError("min_visible_samples must be positive")
    if huber_delta <= 0.0:
        raise ValueError("huber_delta must be positive")

    conf = _point_attribute_array(confidence, n_obs, "confidence")
    presence = _point_attribute_array(presence_score, n_obs, "presence_score")
    sigma = _point_attribute_array(sigma_px, n_obs, "sigma_px")
    minimum = max(
        int(min_visible_samples),
        int(math.ceil(float(min_visible_fraction) * n_pred)),
    )
    if minimum > n_pred:
        raise ValueError(
            "hard admissibility envelope contains fewer model samples than "
            "the configured minimum visibility support"
        )
    usable_observations = int(np.sum((conf > 0.0) & (presence > 0.0)))
    if usable_observations < minimum:
        raise ValueError(
            "fewer positive-confidence/presence observations than the "
            "minimum visibility support"
        )

    if segment_ids is None:
        segments = np.zeros(n_pred, dtype=int)
    else:
        segments = np.asarray(segment_ids, dtype=int)
        if segments.shape != (n_pred,):
            raise ValueError(f"segment_ids must have shape ({n_pred},)")
    if model_visibility_prior is None:
        visibility_prior = None
    else:
        visibility_prior = np.asarray(model_visibility_prior, dtype=bool)
        if visibility_prior.shape != (n_pred,):
            raise ValueError(f"model_visibility_prior must have shape ({n_pred},)")
    if periodic and _enumerate_periodic_seams and n_obs > 1:
        candidate_results: list[CorrespondenceResult] = []
        base_orders = [np.arange(n_obs, dtype=int)]
        if allow_reverse:
            base_orders.append(np.arange(n_obs - 1, -1, -1, dtype=int))
        for orientation_index, base_order in enumerate(base_orders):
            for seam in range(n_obs):
                order = np.roll(base_order, -seam)
                try:
                    raw = monotone_partial_correspondence(
                        predicted,
                        observed[order],
                        conf[order],
                        presence_score=presence[order],
                        sigma_px=sigma[order],
                        allow_reverse=False,
                        periodic=True,
                        segment_ids=segments,
                        model_visibility_prior=visibility_prior,
                        occlusion_penalty=occlusion_penalty,
                        visibility_prior_penalty=visibility_prior_penalty,
                        switch_penalty=switch_penalty,
                        min_visible_fraction=min_visible_fraction,
                        min_visible_samples=min_visible_samples,
                        huber_delta=huber_delta,
                        _enumerate_periodic_seams=False,
                        _periodic_boundary_connected=(_periodic_boundary_connected),
                    )
                except ValueError:
                    continue
                original_indices = order[raw.observed_indices]
                candidate_results.append(
                    CorrespondenceResult(
                        observed_indices=original_indices,
                        matched_points=observed[original_indices],
                        total_cost=raw.total_cost,
                        reversed=bool(orientation_index),
                        model_indices=raw.model_indices,
                        visible_mask=raw.visible_mask,
                        n_visibility_transitions=(raw.n_visibility_transitions),
                        minimum_visible_samples=(raw.minimum_visible_samples),
                    )
                )
        if not candidate_results:
            raise ValueError(
                "no feasible periodic seam/orientation satisfies the "
                "minimum visibility support"
            )
        return min(
            candidate_results,
            key=lambda item: (
                item.total_cost,
                int(item.reversed),
                tuple(item.observed_indices.tolist()),
            ),
        )

    transition_penalties = np.zeros(n_pred, dtype=np.float64)
    if n_pred > 1:
        same_segment = segments[1:] == segments[:-1]
        transition_penalties[1:] = float(switch_penalty) * same_segment.astype(
            np.float64
        )
    boundary_connected = (
        bool(_periodic_boundary_connected)
        if _periodic_boundary_connected is not None
        else bool(segments[0] == segments[-1])
    )
    periodic_boundary_penalty = (
        float(switch_penalty) if periodic and boundary_connected else 0.0
    )

    # Certified clean-data shortcut.  Any path containing at least one
    # deletion costs at least occlusion_penalty / N before nonnegative match
    # and Potts terms.  If the exact best all-visible path is already below
    # that lower bound, latent deletion cannot improve the joint energy.
    if n_pred <= n_obs:
        standardized = np.linalg.norm(
            predicted[:, None, :] - observed[None, :, :],
            axis=2,
        ) / np.maximum(sigma[None, :], 1e-8)
        reliability = np.clip(conf, 1e-12, 1.0)
        line_presence = np.clip(presence, 1e-12, 1.0)
        all_visible_costs = (
            reliability[None, :] * _huber_cost(standardized, huber_delta)
            - 2.0 * np.log(reliability[None, :])
            - 2.0 * np.log(line_presence[None, :])
        ) / max(float(n_pred), 1.0)
        all_visible_costs[:, (conf <= 0.0) | (presence <= 0.0)] = np.inf
        if visibility_prior is not None:
            all_visible_costs += (
                float(visibility_prior_penalty) * (~visibility_prior)[:, None] / n_pred
            )
        candidate_results: list[CorrespondenceResult] = []
        try:
            forward_indices, forward_cost = _strict_indices_from_cost(all_visible_costs)
            candidate_results.append(
                CorrespondenceResult(
                    observed_indices=forward_indices,
                    matched_points=observed[forward_indices],
                    total_cost=forward_cost,
                    reversed=False,
                    model_indices=np.arange(n_pred, dtype=int),
                    visible_mask=np.ones(n_pred, dtype=bool),
                    minimum_visible_samples=minimum,
                )
            )
            if allow_reverse:
                reverse_raw, reverse_cost = _strict_indices_from_cost(
                    all_visible_costs[:, ::-1]
                )
                reverse_indices = n_obs - 1 - reverse_raw
                candidate_results.append(
                    CorrespondenceResult(
                        observed_indices=reverse_indices,
                        matched_points=observed[reverse_indices],
                        total_cost=reverse_cost,
                        reversed=True,
                        model_indices=np.arange(n_pred, dtype=int),
                        visible_mask=np.ones(n_pred, dtype=bool),
                        minimum_visible_samples=minimum,
                    )
                )
        except ValueError:
            candidate_results = []
        if candidate_results:
            best_complete = min(candidate_results, key=lambda item: item.total_cost)
            # Fixed visibility with a full hard envelope admits no deletion.
            # Returning the exact strict match here avoids running the much
            # larger count/state DP once per periodic seam.
            if minimum >= n_pred:
                return best_complete
            hidden_lower_bound = (
                float(occlusion_penalty)
                + (
                    float(visibility_prior_penalty) * float(np.min(visibility_prior))
                    if visibility_prior is not None
                    else 0.0
                )
            ) / n_pred
            if best_complete.total_cost <= hidden_lower_bound + 1e-14:
                return best_complete

    forward = _partial_visibility_dp_one_orientation(
        predicted,
        observed,
        conf,
        presence,
        sigma,
        occlusion_penalty=occlusion_penalty,
        visibility_prior=visibility_prior,
        prior_penalty=visibility_prior_penalty,
        transition_penalties=transition_penalties,
        periodic_boundary_penalty=periodic_boundary_penalty,
        minimum_visible_samples=minimum,
        huber_delta=huber_delta,
    )
    if not allow_reverse:
        return forward
    reverse_raw = _partial_visibility_dp_one_orientation(
        predicted,
        observed[::-1],
        conf[::-1],
        presence[::-1],
        sigma[::-1],
        occlusion_penalty=occlusion_penalty,
        visibility_prior=visibility_prior,
        prior_penalty=visibility_prior_penalty,
        transition_penalties=transition_penalties,
        periodic_boundary_penalty=periodic_boundary_penalty,
        minimum_visible_samples=minimum,
        huber_delta=huber_delta,
    )
    reverse_indices = n_obs - 1 - reverse_raw.observed_indices
    reverse = CorrespondenceResult(
        observed_indices=reverse_indices,
        matched_points=observed[reverse_indices],
        total_cost=reverse_raw.total_cost,
        reversed=True,
        model_indices=reverse_raw.model_indices,
        visible_mask=reverse_raw.visible_mask,
        n_visibility_transitions=(reverse_raw.n_visibility_transitions),
        minimum_visible_samples=minimum,
    )
    return reverse if reverse.total_cost < forward.total_cost else forward


# ---------------------------------------------------------------------------
# Solver internals
# ---------------------------------------------------------------------------


@dataclass
class _Layout:
    size: int
    node_slices: dict[NodeId, slice]
    edge_slices: dict[EdgeId, slice]


@dataclass
class _Match:
    edge_id: EdgeId
    view_id: ViewId
    s: np.ndarray
    xy: np.ndarray
    sigma: np.ndarray
    confidence: np.ndarray
    model_indices: np.ndarray
    observed_indices: np.ndarray
    reversed: bool
    fixed_envelope_weight: float


def _validate_point_attribute(value: Any, n: int, name: str) -> None:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        scalar = float(arr)
        if not math.isfinite(scalar):
            raise ValueError(f"{name} must be finite")
        if name == "sigma_px" and scalar <= 0.0:
            raise ValueError("sigma_px must be positive")
        if name == "confidence" and not 0.0 <= scalar <= 1.0:
            raise ValueError("confidence must lie in [0,1]")
        if name == "presence_score" and not 0.0 <= scalar <= 1.0:
            raise ValueError("presence_score must lie in [0,1]")
        return
    if arr.shape != (n,):
        raise ValueError(f"{name} must be scalar or shape ({n},)")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if name == "sigma_px" and np.any(arr <= 0.0):
        raise ValueError("sigma_px must be positive")
    if name == "confidence" and np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("confidence must lie in [0,1]")
    if name == "presence_score" and np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("presence_score must lie in [0,1]")


def _point_attribute_array(value: Any, n: int, name: str) -> np.ndarray:
    _validate_point_attribute(value, n, name)
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=np.float64)
    return arr.copy()


def _mapping_value(value: Any, key: ViewId, default: float) -> float:
    if isinstance(value, Mapping):
        return float(value.get(key, default))
    return float(value)


def _visible_mask(
    s: np.ndarray, intervals: Sequence[tuple[float, float]]
) -> np.ndarray:
    mask = np.zeros(len(s), dtype=bool)
    for lo, hi in intervals:
        mask |= (s >= lo - 1e-12) & (s <= hi + 1e-12)
    return mask


def _eligible_parameter_samples(
    s: np.ndarray,
    intervals: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return hard-admissible samples, their interval ids and base indices."""

    segment_ids = np.full(len(s), -1, dtype=int)
    for segment_id, (lo, hi) in enumerate(intervals):
        inside = (s >= lo - 1e-12) & (s <= hi + 1e-12)
        segment_ids[inside] = segment_id
    indices = np.flatnonzero(segment_ids >= 0)
    return s[indices], segment_ids[indices], indices


def _polyline_parameter(
    polyline: np.ndarray, periodic: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(polyline, dtype=np.float64)
    if periodic and np.linalg.norm(points[0] - points[-1]) > 1e-12:
        points = np.vstack([points, points[0]])
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(distances)])
    if cumulative[-1] <= 1e-12:
        parameter = np.linspace(0.0, 1.0, len(points))
    else:
        parameter = cumulative / cumulative[-1]
    # np.interp requires increasing abscissae.  Remove exact duplicate points.
    keep = np.concatenate([[True], np.diff(parameter) > 1e-12])
    return parameter[keep], points[keep]


def _interpolate_polyline(
    polyline: np.ndarray, s: np.ndarray, periodic: bool = False
) -> np.ndarray:
    parameter, points = _polyline_parameter(polyline, periodic=periodic)
    return np.column_stack(
        [
            np.interp(np.clip(s, 0.0, 1.0), parameter, points[:, axis])
            for axis in range(2)
        ]
    )


def _make_layout(graph: GraphSpec, share_nodes: bool) -> _Layout:
    offset = 0
    node_slices: dict[NodeId, slice] = {}
    if share_nodes:
        for node_id in graph.nodes:
            node_slices[node_id] = slice(offset, offset + 3)
            offset += 3
    edge_slices: dict[EdgeId, slice] = {}
    for edge in graph.edges:
        width = 3 * edge.n_control_points
        edge_slices[edge.edge_id] = slice(offset, offset + width)
        offset += width
    return _Layout(offset, node_slices, edge_slices)


def _edge_controls_from_x(x: np.ndarray, edge: EdgeSpec, layout: _Layout) -> np.ndarray:
    return x[layout.edge_slices[edge.edge_id]].reshape(edge.n_control_points, 3)


def _initial_calibration(
    graph: GraphSpec,
) -> dict[ViewId, dict[str, Any]]:
    calibration: dict[ViewId, dict[str, Any]] = {}
    for view_id, view in graph.views.items():
        if view_id == graph.reference_view_id:
            translation = np.zeros(2, dtype=np.float64)
            tilt = 0.0
        else:
            translation = view.initial_translation_px.copy()
            tilt = float(view.initial_tilt_correction_deg)
        calibration[view_id] = {
            "translation_px": translation,
            "tilt_correction_deg": tilt,
        }
    return calibration


def _used_view_ids(graph: GraphSpec) -> list[ViewId]:
    used = set()
    for edge in graph.edges:
        used.update(edge.observations)
    for node in graph.nodes.values():
        used.update(node.observations)
    return [view_id for view_id in graph.views if view_id in used]


def _geometry_diagnostics(
    graph: GraphSpec,
    calibration: Mapping[ViewId, Mapping[str, Any]],
    condition_threshold: float,
) -> dict[str, Any]:
    ref_view = graph.views[graph.reference_view_id]
    ref_tilt = ref_view.tilt_deg
    matrices = [
        projection_matrix(
            graph.views[view_id],
            ref_tilt,
            calibration[view_id],
            reference_view=ref_view,
        )
        for view_id in _used_view_ids(graph)
    ]
    if not matrices:
        return {
            "geometry_rank": 0,
            "geometry_condition": math.inf,
            "geometry_singular_values": np.empty(0),
            "geometry_ok": False,
        }
    stacked = np.vstack(matrices)
    singular = np.linalg.svd(stacked, compute_uv=False)
    tolerance = max(stacked.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.sum(singular > tolerance))
    condition = (
        float(singular[0] / singular[-1])
        if len(singular) >= 3 and singular[-1] > tolerance
        else math.inf
    )
    return {
        "geometry_rank": rank,
        "geometry_condition": condition,
        "geometry_singular_values": singular,
        "geometry_ok": rank == 3 and condition <= condition_threshold,
    }


def _triangulate_xy(
    observations: Iterable[tuple[ViewId, np.ndarray, float, float]],
    graph: GraphSpec,
    calibration: Mapping[ViewId, Mapping[str, Any]],
) -> np.ndarray:
    ref_view = graph.views[graph.reference_view_id]
    ref_tilt = ref_view.tilt_deg
    rows: list[np.ndarray] = []
    targets: list[float] = []
    weights: list[float] = []
    used_views = set()
    for view_id, xy, sigma, confidence in observations:
        view = graph.views[view_id]
        P = projection_matrix(
            view, ref_tilt, calibration[view_id], reference_view=ref_view
        )
        translation = np.asarray(calibration[view_id]["translation_px"])
        target = np.asarray(xy) - view.offset - translation
        weight = max(float(confidence), 1e-8) / max(float(sigma), 1e-8) ** 2
        rows.extend([P[0], P[1]])
        targets.extend([float(target[0]), float(target[1])])
        weights.extend([weight, weight])
        used_views.add(view_id)
    if len(used_views) < 2 or len(rows) < 4:
        return np.full(3, np.nan, dtype=np.float64)
    A = np.asarray(rows, dtype=np.float64)
    b = np.asarray(targets, dtype=np.float64)
    sw = np.sqrt(np.asarray(weights, dtype=np.float64))
    solution, _, rank, _ = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)
    return solution if rank == 3 else np.full(3, np.nan, dtype=np.float64)


def _fill_missing_samples(points: np.ndarray, s: np.ndarray) -> np.ndarray:
    result = points.copy()
    valid = np.all(np.isfinite(result), axis=1)
    if np.sum(valid) == 0:
        return np.column_stack([s, np.zeros_like(s), np.zeros_like(s)])
    if np.sum(valid) == 1:
        result[:] = result[valid][0]
        return result
    for axis in range(3):
        result[:, axis] = np.interp(s, s[valid], result[valid, axis])
    return result


def _initialise_geometry(
    graph: GraphSpec,
    layout: _Layout,
    calibration: Mapping[ViewId, Mapping[str, Any]],
    share_nodes: bool,
) -> np.ndarray:
    x = np.zeros(layout.size, dtype=np.float64)
    edge_initial: dict[EdgeId, np.ndarray] = {}
    for edge in graph.edges:
        n_samples = max(16, edge.n_control_points * 3)
        s = np.linspace(0.0, 1.0, n_samples, endpoint=not edge.periodic)
        samples = np.full((len(s), 3), np.nan, dtype=np.float64)
        for index, value in enumerate(s):
            observations = []
            for view_id, observation in edge.observations.items():
                if not _visible_mask(np.array([value]), observation.visible_intervals)[
                    0
                ]:
                    continue
                if observation.fixed_curve_parameters is not None:
                    parameters = observation.fixed_curve_parameters
                    usable = _fixed_observation_indices(observation)
                    if (
                        not len(usable)
                        or not parameters[usable[0]] <= value <= parameters[usable[-1]]
                    ):
                        continue
                    right = min(
                        int(np.searchsorted(parameters, value)), len(parameters) - 1
                    )
                    left = max(right - 1, 0)
                    if right not in usable or (
                        parameters[right] != value and left not in usable
                    ):
                        continue
                    xy = np.array(
                        [
                            np.interp(value, parameters, observation.polyline[:, axis])
                            for axis in range(2)
                        ]
                    )
                else:
                    xy = _interpolate_polyline(
                        observation.polyline,
                        np.array([value]),
                        periodic=edge.periodic,
                    )[0]
                confidence = float(
                    np.mean(
                        _point_attribute_array(
                            observation.confidence,
                            len(observation.polyline),
                            "confidence",
                        )
                    )
                )
                sigma = float(
                    np.mean(
                        _point_attribute_array(
                            observation.sigma_px,
                            len(observation.polyline),
                            "sigma_px",
                        )
                    )
                )
                observations.append((view_id, xy, sigma, confidence))
            samples[index] = _triangulate_xy(observations, graph, calibration)
        samples = _fill_missing_samples(samples, s)
        basis = spline_basis(s, edge.n_control_points, periodic=edge.periodic)
        controls, _, _, _ = np.linalg.lstsq(basis, samples, rcond=None)
        edge_initial[edge.edge_id] = controls
        x[layout.edge_slices[edge.edge_id]] = controls.reshape(-1)

    if share_nodes:
        incident: dict[NodeId, list[np.ndarray]] = {
            node_id: [] for node_id in graph.nodes
        }
        for edge in graph.edges:
            controls = edge_initial[edge.edge_id]
            if edge.periodic:
                endpoint = evaluate_edge(controls, 0.0, periodic=True)
                incident[edge.start_node_id].append(endpoint)
            else:
                incident[edge.start_node_id].append(controls[0])
                incident[edge.end_node_id].append(controls[-1])
        for node_id, node in graph.nodes.items():
            observations = []
            for view_id, xy in node.observations.items():
                observations.append(
                    (
                        view_id,
                        xy,
                        _mapping_value(node.observation_sigma_px, view_id, 1.0),
                        _mapping_value(node.observation_confidence, view_id, 1.0),
                    )
                )
            position = _triangulate_xy(observations, graph, calibration)
            if not np.all(np.isfinite(position)):
                positions = incident[node_id]
                position = (
                    np.mean(positions, axis=0)
                    if positions
                    else np.zeros(3, dtype=np.float64)
                )
            x[layout.node_slices[node_id]] = position
        # Project the independent initial edges onto exact endpoint constraints.
        for edge in graph.edges:
            controls = _edge_controls_from_x(x, edge, layout).copy()
            if not edge.periodic:
                controls[0] = x[layout.node_slices[edge.start_node_id]]
                controls[-1] = x[layout.node_slices[edge.end_node_id]]
                x[layout.edge_slices[edge.edge_id]] = controls.reshape(-1)
    return x


def _constraint_matrix(
    graph: GraphSpec, layout: _Layout, share_nodes: bool
) -> np.ndarray:
    if not share_nodes:
        return np.empty((0, layout.size), dtype=np.float64)
    rows: list[np.ndarray] = []
    for edge in graph.edges:
        edge_slice = layout.edge_slices[edge.edge_id]
        first = edge_slice.start
        if edge.periodic:
            basis0 = spline_basis(
                np.array([0.0]), edge.n_control_points, periodic=True
            )[0]
            for axis in range(3):
                row = np.zeros(layout.size, dtype=np.float64)
                node_slice = layout.node_slices[edge.start_node_id]
                row[node_slice.start + axis] = -1.0
                for control_index, coefficient in enumerate(basis0):
                    row[first + 3 * control_index + axis] = coefficient
                rows.append(row)
        else:
            endpoint_specs = (
                (edge.start_node_id, 0),
                (edge.end_node_id, edge.n_control_points - 1),
            )
            for node_id, control_index in endpoint_specs:
                for axis in range(3):
                    row = np.zeros(layout.size, dtype=np.float64)
                    node_slice = layout.node_slices[node_id]
                    row[node_slice.start + axis] = -1.0
                    row[first + 3 * control_index + axis] = 1.0
                    rows.append(row)
    return np.vstack(rows) if rows else np.empty((0, layout.size))


def _fixed_observation_indices(observation):
    """Admissible source samples of a fixed correspondence hypothesis."""
    count = len(observation.polyline)
    mask = (
        np.ones(count, bool)
        if observation.fit_mask is None
        else observation.fit_mask.copy()
    )
    mask &= _visible_mask(
        observation.fixed_curve_parameters, observation.visible_intervals
    )
    for name in ("confidence", "presence_score"):
        mask &= _point_attribute_array(getattr(observation, name), count, name) > 0
    return np.flatnonzero(mask)


def _build_correspondences(
    graph: GraphSpec,
    x: np.ndarray,
    layout: _Layout,
    calibration: Mapping[ViewId, Mapping[str, Any]],
    correspondence_samples: int,
    *,
    infer_visibility: bool,
    visibility_occlusion_penalty: float,
    visibility_prior_penalty: float,
    visibility_switch_penalty: float,
    visibility_min_fraction: float,
    visibility_min_samples: int,
    huber_delta: float,
) -> tuple[list[_Match], dict[str, Any]]:
    matches: list[_Match] = []
    diagnostics: dict[str, Any] = {}
    ref_tilt = graph.views[graph.reference_view_id].tilt_deg
    for edge in graph.edges:
        controls = _edge_controls_from_x(x, edge, layout)
        for view_id, observation in edge.observations.items():
            n_observed = len(observation.polyline)
            confidence_all = _point_attribute_array(
                observation.confidence, n_observed, "confidence"
            )
            presence_all = _point_attribute_array(
                observation.presence_score,
                n_observed,
                "presence_score",
            )
            sigma_all = _point_attribute_array(
                observation.sigma_px, n_observed, "sigma_px"
            )
            if observation.fixed_curve_parameters is not None:
                # A partial source remains on the original curve domain. Fixed
                # mappings are conditional hypotheses and bypass the latent DP.
                indices = _fixed_observation_indices(observation)
                visible_s = observation.fixed_curve_parameters[indices]
                if len(indices):
                    matches.append(
                        _Match(
                            edge.edge_id,
                            view_id,
                            visible_s,
                            observation.polyline[indices],
                            sigma_all[indices],
                            confidence_all[indices],
                            np.arange(len(indices)),
                            indices,
                            False,
                            1.0 / max(len(indices), 1),
                        )
                    )
                diagnostics[f"{edge.edge_id!s}:{view_id!s}"] = {
                    "n_visible_samples": len(indices),
                    "visible_s": visible_s.copy(),
                    "observed_indices": indices.copy(),
                    "visibility_mode": "fixed-source-correspondence-hypothesis",
                    "hard_admissible_intervals": observation.visible_intervals,
                    "soft_visibility_prior_intervals": observation.visibility_prior_intervals,
                    "reversed": False,
                    "dp_cost": 0.0,
                }
                continue
            usable_observations = int(
                np.sum((confidence_all > 0.0) & (presence_all > 0.0))
            )
            # Cap the model grid at the number of usable observed samples so
            # that a strict one-to-one partial match does not create model
            # deletions merely because the grid is denser than the observed
            # sequence.  The same pre-fit grid is used for the latent and C-V
            # paths; its size depends only on the input evidence and cap, not
            # on the inferred visibility state.
            grid_count = min(
                max(4, int(correspondence_samples)),
                usable_observations,
            )
            base_s = np.linspace(
                0.0,
                1.0,
                grid_count,
                endpoint=not edge.periodic,
            )
            eligible_s, segment_ids, eligible_base_indices = (
                _eligible_parameter_samples(base_s, observation.visible_intervals)
            )
            if len(eligible_s) == 0:
                diagnostics[f"{edge.edge_id!s}:{view_id!s}"] = {
                    "n_visible_samples": 0,
                    "n_eligible_samples": 0,
                    "visible_s": eligible_s,
                    "parameter_grid_s": base_s.copy(),
                    "visibility_mask_on_parameter_grid": np.zeros(
                        len(base_s), dtype=bool
                    ),
                    "unavailable_s": base_s.copy(),
                    "visibility_mode": (
                        "latent-partial-match"
                        if infer_visibility
                        else "fixed-hard-envelope"
                    ),
                    "hard_admissible_intervals": observation.visible_intervals,
                    "soft_visibility_prior_intervals": observation.visibility_prior_intervals,
                }
                continue
            candidate_s = eligible_s
            candidate_segments = segment_ids
            candidate_base_indices = eligible_base_indices
            visibility_prior = (
                _visible_mask(
                    candidate_s,
                    observation.visibility_prior_intervals,
                )
                if observation.visibility_prior_intervals is not None
                else None
            )
            periodic_boundary_connected = bool(
                edge.periodic
                and observation.visible_intervals
                and observation.visible_intervals[0][0] <= 1.0e-12
                and observation.visible_intervals[-1][1] >= 1.0 - 1.0e-12
            )
            points3d = evaluate_edge(controls, candidate_s, periodic=edge.periodic)
            predicted = project_points(
                points3d,
                graph.views[view_id],
                ref_tilt,
                calibration[view_id],
                reference_view=graph.views[graph.reference_view_id],
            )
            if infer_visibility:
                try:
                    correspondence = monotone_partial_correspondence(
                        predicted,
                        observation.polyline,
                        confidence_all,
                        presence_score=presence_all,
                        sigma_px=sigma_all,
                        allow_reverse=True,
                        periodic=edge.periodic,
                        segment_ids=candidate_segments,
                        model_visibility_prior=visibility_prior,
                        occlusion_penalty=(visibility_occlusion_penalty),
                        visibility_prior_penalty=(visibility_prior_penalty),
                        switch_penalty=visibility_switch_penalty,
                        min_visible_fraction=visibility_min_fraction,
                        min_visible_samples=visibility_min_samples,
                        huber_delta=huber_delta,
                        _periodic_boundary_connected=(periodic_boundary_connected),
                    )
                except ValueError as exc:
                    diagnostics[f"{edge.edge_id!s}:{view_id!s}"] = {
                        "n_visible_samples": 0,
                        "n_eligible_samples": len(candidate_s),
                        "eligible_s": candidate_s,
                        "visible_s": np.empty(0, dtype=np.float64),
                        "parameter_grid_s": base_s.copy(),
                        "visibility_mask_on_parameter_grid": np.zeros(
                            len(base_s), dtype=bool
                        ),
                        "unavailable_s": base_s.copy(),
                        "visibility_mode": "latent-partial-match",
                        "visibility_status": "infeasible",
                        "visibility_error": str(exc),
                        "hard_admissible_intervals": observation.visible_intervals,
                        "soft_visibility_prior_intervals": observation.visibility_prior_intervals,
                    }
                    continue
            else:
                # Matched fixed-visibility ablation: use exactly the same
                # residual, localisation, confidence and presence evidence as
                # the latent path, but force every sample in the hard envelope
                # to be matched.  This isolates visibility-state inference
                # without changing the correspondence objective.
                try:
                    correspondence = monotone_partial_correspondence(
                        predicted,
                        observation.polyline,
                        confidence_all,
                        presence_score=presence_all,
                        sigma_px=sigma_all,
                        allow_reverse=True,
                        periodic=edge.periodic,
                        segment_ids=candidate_segments,
                        model_visibility_prior=None,
                        occlusion_penalty=visibility_occlusion_penalty,
                        visibility_prior_penalty=0.0,
                        switch_penalty=visibility_switch_penalty,
                        min_visible_fraction=1.0,
                        min_visible_samples=max(
                            visibility_min_samples,
                            len(candidate_s),
                        ),
                        huber_delta=huber_delta,
                        _periodic_boundary_connected=(periodic_boundary_connected),
                    )
                except ValueError as exc:
                    diagnostics[f"{edge.edge_id!s}:{view_id!s}"] = {
                        "n_visible_samples": 0,
                        "n_eligible_samples": len(candidate_s),
                        "eligible_s": candidate_s,
                        "visible_s": np.empty(0, dtype=np.float64),
                        "parameter_grid_s": base_s.copy(),
                        "visibility_mask_on_parameter_grid": np.zeros(
                            len(base_s), dtype=bool
                        ),
                        "unavailable_s": base_s.copy(),
                        "visibility_mode": "fixed-hard-envelope",
                        "visibility_status": "infeasible",
                        "visibility_error": str(exc),
                        "hard_admissible_intervals": observation.visible_intervals,
                        "soft_visibility_prior_intervals": observation.visibility_prior_intervals,
                    }
                    continue
            model_indices = np.asarray(correspondence.model_indices, dtype=int)
            if len(model_indices) == 0 and len(candidate_s):
                model_indices = np.arange(len(candidate_s), dtype=int)
            visible_s = candidate_s[model_indices]
            indices = correspondence.observed_indices
            sigma = sigma_all[indices]
            confidence = confidence_all[indices]
            matched_points = correspondence.matched_points
            positive = confidence > 0.0
            if not np.all(positive):
                # Latent DP makes zero confidence infeasible.  This branch is
                # retained only for the fixed-envelope compatibility path.
                visible_s = visible_s[positive]
                model_indices = model_indices[positive]
                indices = indices[positive]
                sigma = sigma[positive]
                confidence = confidence[positive]
                matched_points = matched_points[positive]
            if len(visible_s) == 0:
                diagnostics[f"{edge.edge_id!s}:{view_id!s}"] = {
                    "n_visible_samples": 0,
                    "visible_s": visible_s,
                    "excluded_zero_confidence": True,
                    "parameter_grid_s": base_s.copy(),
                    "visibility_mask_on_parameter_grid": np.zeros(
                        len(base_s), dtype=bool
                    ),
                    "unavailable_s": base_s.copy(),
                }
                continue
            matches.append(
                _Match(
                    edge.edge_id,
                    view_id,
                    visible_s,
                    matched_points,
                    sigma,
                    confidence,
                    model_indices,
                    indices,
                    correspondence.reversed,
                    1.0 / max(float(len(candidate_s)), 1.0),
                )
            )
            visible_mask = np.zeros(len(candidate_s), dtype=bool)
            visible_mask[model_indices] = True
            base_visible_mask = np.zeros(len(base_s), dtype=bool)
            base_visible_mask[candidate_base_indices[model_indices]] = True
            diagnostics[f"{edge.edge_id!s}:{view_id!s}"] = {
                "n_visible_samples": len(visible_s),
                "n_eligible_samples": len(candidate_s),
                "visible_fraction": (len(visible_s) / len(candidate_s)),
                "eligible_s": candidate_s.copy(),
                "eligible_base_indices": candidate_base_indices.copy(),
                "visible_s": visible_s.copy(),
                "occluded_s": np.delete(candidate_s, model_indices),
                "model_indices": model_indices.copy(),
                "latent_visible_mask": visible_mask,
                "parameter_grid_s": base_s.copy(),
                "visibility_mask_on_parameter_grid": base_visible_mask,
                "unavailable_s": base_s[~base_visible_mask],
                "observed_indices": indices.copy(),
                "reversed": correspondence.reversed,
                "dp_cost": correspondence.total_cost,
                "visibility_mode": (
                    "latent-partial-match"
                    if infer_visibility
                    else "fixed-hard-envelope"
                ),
                "visibility_status": "ok",
                "minimum_visible_samples": correspondence.minimum_visible_samples,
                "n_visibility_transitions": correspondence.n_visibility_transitions,
                "hard_admissible_intervals": observation.visible_intervals,
                "soft_visibility_prior_intervals": observation.visibility_prior_intervals,
            }
    return matches, diagnostics


def _insufficient_visibility_support(
    graph: GraphSpec, matches: Sequence[_Match]
) -> dict[EdgeId, dict[str, Any]]:
    supported: dict[EdgeId, set] = {edge.edge_id: set() for edge in graph.edges}
    for match in matches:
        if len(match.s):
            supported[match.edge_id].add(match.view_id)
    return {
        edge.edge_id: {
            "supported_view_ids": tuple(
                view_id for view_id in graph.views if view_id in supported[edge.edge_id]
            ),
            "n_supported_views": len(supported[edge.edge_id]),
            "required_views": 2,
        }
        for edge in graph.edges
        if len(supported[edge.edge_id]) < 2
    }


def _data_system(
    graph: GraphSpec,
    matches: Sequence[_Match],
    layout: _Layout,
    calibration: Mapping[ViewId, Mapping[str, Any]],
    share_nodes: bool,
    edge_observation_weight: float = 1.0,
    node_observation_weight: float = 1.0,
    normalize_data_terms: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[int, int, float]],
]:
    rows: list[np.ndarray] = []
    targets: list[float] = []
    weights: list[float] = []
    # Each group stores the 2-D row interval and its localisation-only
    # standardiser.  Confidence scales the loss through ``weights`` but must
    # not move the Huber breakpoint.
    groups: list[tuple[int, int, float]] = []
    ref_tilt = graph.views[graph.reference_view_id].tilt_deg
    edge_by_id = {edge.edge_id: edge for edge in graph.edges}
    edge_denominator = max(len(matches), 1) if normalize_data_terms else 1
    node_observation_count = sum(
        1
        for node in graph.nodes.values()
        for view_id in node.observations
        if _mapping_value(node.observation_confidence, view_id, 1.0) > 0.0
    )
    node_denominator = max(node_observation_count, 1) if normalize_data_terms else 1
    ref_view = graph.views[graph.reference_view_id]
    for match in matches:
        edge = edge_by_id[match.edge_id]
        view = graph.views[match.view_id]
        P = projection_matrix(
            view, ref_tilt, calibration[match.view_id], reference_view=ref_view
        )
        translation = np.asarray(calibration[match.view_id]["translation_px"])
        basis = spline_basis(match.s, edge.n_control_points, periodic=edge.periodic)
        edge_start = layout.edge_slices[edge.edge_id].start
        for sample_index in range(len(match.s)):
            group_start = len(rows)
            target_xy = match.xy[sample_index] - view.offset - translation
            base_weight = float(match.confidence[sample_index])
            base_weight /= max(float(match.sigma[sample_index]), 1e-8) ** 2
            base_weight *= float(match.fixed_envelope_weight)
            base_weight *= float(edge_observation_weight) / edge_denominator
            for image_axis in range(2):
                row = np.zeros(layout.size, dtype=np.float64)
                for control_index, coefficient in enumerate(basis[sample_index]):
                    control_start = edge_start + 3 * control_index
                    row[control_start : control_start + 3] = coefficient * P[image_axis]
                rows.append(row)
                targets.append(float(target_xy[image_axis]))
                weights.append(base_weight)
            groups.append(
                (
                    group_start,
                    group_start + 2,
                    1.0 / max(float(match.sigma[sample_index]), 1e-8),
                )
            )

    if share_nodes:
        for node_id, node in graph.nodes.items():
            node_slice = layout.node_slices[node_id]
            for view_id, xy in node.observations.items():
                view = graph.views[view_id]
                P = projection_matrix(
                    view, ref_tilt, calibration[view_id], reference_view=ref_view
                )
                translation = np.asarray(calibration[view_id]["translation_px"])
                target_xy = xy - view.offset - translation
                sigma = _mapping_value(node.observation_sigma_px, view_id, 1.0)
                confidence = _mapping_value(node.observation_confidence, view_id, 1.0)
                if confidence <= 0.0:
                    continue
                group_start = len(rows)
                for image_axis in range(2):
                    row = np.zeros(layout.size, dtype=np.float64)
                    row[node_slice] = P[image_axis]
                    rows.append(row)
                    targets.append(float(target_xy[image_axis]))
                    weights.append(
                        float(node_observation_weight)
                        * confidence
                        / (node_denominator * max(sigma, 1e-8) ** 2)
                    )
                groups.append(
                    (
                        group_start,
                        group_start + 2,
                        1.0 / max(float(sigma), 1e-8),
                    )
                )

    if not rows:
        return (
            np.empty((0, layout.size), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            [],
        )
    return (
        np.vstack(rows),
        np.asarray(targets, dtype=np.float64),
        np.asarray(weights, dtype=np.float64),
        groups,
    )


def _data_term_breakdown(
    graph: GraphSpec,
    matches: Sequence[_Match],
    A_data: np.ndarray,
    b_data: np.ndarray,
    weights: np.ndarray,
    x: np.ndarray,
) -> dict[str, Any]:
    residual = A_data @ x - b_data
    n_edge_groups = sum(len(match.s) for match in matches)
    n_edge_rows = 2 * n_edge_groups
    edge_rows = residual[:n_edge_rows]
    node_rows = residual[n_edge_rows:]
    edge_pairs = edge_rows.reshape(-1, 2) if len(edge_rows) else np.empty((0, 2))
    node_pairs = node_rows.reshape(-1, 2) if len(node_rows) else np.empty((0, 2))
    n_node_groups = sum(
        1
        for node in graph.nodes.values()
        for view_id in node.observations
        if _mapping_value(node.observation_confidence, view_id, 1.0) > 0.0
    )

    def rmse(pairs: np.ndarray) -> float:
        return (
            float(np.sqrt(np.mean(np.sum(pairs**2, axis=1))))
            if len(pairs)
            else math.nan
        )

    return {
        "n_edge_groups": int(n_edge_groups),
        "n_edge_rows": int(n_edge_rows),
        "n_node_groups": int(n_node_groups),
        "n_node_rows": int(len(node_rows)),
        "edge_reprojection_rmse_px": rmse(edge_pairs),
        "node_reprojection_rmse_px": rmse(node_pairs),
        "edge_weighted_quadratic": float(np.sum(weights[:n_edge_rows] * edge_rows**2)),
        "node_weighted_quadratic": float(np.sum(weights[n_edge_rows:] * node_rows**2)),
    }


def _regularisation_system(
    graph: GraphSpec, layout: _Layout, smoothness: float
) -> tuple[np.ndarray, np.ndarray]:
    if smoothness <= 0.0:
        return (
            np.empty((0, layout.size), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    rows: list[np.ndarray] = []
    scale = math.sqrt(float(smoothness))
    for edge in graph.edges:
        start = layout.edge_slices[edge.edge_id].start
        n = edge.n_control_points
        centers = range(n) if edge.periodic else range(1, n - 1)
        for center in centers:
            indices = (
                ((center - 1) % n, center, (center + 1) % n)
                if edge.periodic
                else (center - 1, center, center + 1)
            )
            for axis in range(3):
                row = np.zeros(layout.size, dtype=np.float64)
                row[start + 3 * indices[0] + axis] = scale
                row[start + 3 * indices[1] + axis] = -2.0 * scale
                row[start + 3 * indices[2] + axis] = scale
                rows.append(row)
    return (
        np.vstack(rows) if rows else np.empty((0, layout.size)),
        np.zeros(len(rows), dtype=np.float64),
    )


def _solve_constrained_irls(
    A_data: np.ndarray,
    b_data: np.ndarray,
    base_weights: np.ndarray,
    groups: Sequence[tuple[int, int, float]],
    A_reg: np.ndarray,
    b_reg: np.ndarray,
    constraints: np.ndarray,
    x_initial: np.ndarray,
    huber_delta: float,
    max_irls_iterations: int,
    condition_threshold: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if len(A_data) == 0:
        raise ValueError("the graph has no visible data rows")
    x = x_initial.copy()
    robust = np.ones(len(A_data), dtype=np.float64)
    irls_iterations = 0
    linear_solver_counts = {"symmetric_kkt": 0, "svd_lstsq": 0}

    def solve_with_weights(current_robust: np.ndarray) -> np.ndarray:
        row_weights = base_weights * current_robust
        sw = np.sqrt(np.maximum(row_weights, 1e-16))
        A_weighted = A_data * sw[:, None]
        b_weighted = b_data * sw
        A_aug = np.vstack([A_weighted, A_reg])
        b_aug = np.concatenate([b_weighted, b_reg])
        H = A_aug.T @ A_aug
        g = A_aug.T @ b_aug
        if len(constraints):
            zeros = np.zeros((len(constraints), len(constraints)))
            kkt = np.block([[H, constraints.T], [constraints, zeros]])
            rhs = np.concatenate([g, np.zeros(len(constraints))])
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", LinAlgWarning)
                    solution = solve(
                        kkt,
                        rhs,
                        assume_a="sym",
                        check_finite=False,
                    )
                relative_residual = float(
                    np.linalg.norm(kkt @ solution - rhs) / max(np.linalg.norm(rhs), 1.0)
                )
                if not np.all(np.isfinite(solution)) or relative_residual > 1.0e-8:
                    raise np.linalg.LinAlgError(
                        "symmetric KKT solve failed residual audit"
                    )
                linear_solver_counts["symmetric_kkt"] += 1
            except (np.linalg.LinAlgError, LinAlgWarning):
                solution, _, _, _ = np.linalg.lstsq(kkt, rhs, rcond=None)
                linear_solver_counts["svd_lstsq"] += 1
            return solution[: len(x)]
        solution, _, _, _ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
        linear_solver_counts["svd_lstsq"] += 1
        return solution

    def robust_from_solution(solution: np.ndarray) -> np.ndarray:
        residual = A_data @ solution - b_data
        new_robust = np.ones_like(robust)
        for start, stop, standardizer in groups:
            standardized_norm = float(standardizer) * float(
                np.linalg.norm(residual[start:stop])
            )
            multiplier = (
                1.0
                if standardized_norm <= huber_delta
                else huber_delta / max(standardized_norm, 1e-15)
            )
            new_robust[start:stop] = multiplier
        return new_robust

    # The final iteration count is reported after the loop.
    for irls_iterations in range(1, max_irls_iterations + 1):  # noqa: B007
        x_new = solve_with_weights(robust)
        new_robust = robust_from_solution(x_new)
        relative_change = np.linalg.norm(x_new - x) / max(np.linalg.norm(x), 1.0)
        robust_change = float(np.max(np.abs(new_robust - robust)))
        x = x_new
        robust = new_robust
        if relative_change < 1e-8 and robust_change < 1e-8:
            break

    # ``robust`` was computed from the last iterate.  Solve once more using
    # exactly those weights, then use that same fixed surrogate for every
    # rank/condition calculation and for the returned covariance.  This
    # prevents a stale-x/new-weights covariance when the iteration budget is
    # exhausted.
    x_before_polish = x.copy()
    x = solve_with_weights(robust)
    final_polish_change = float(
        np.linalg.norm(x - x_before_polish) / max(np.linalg.norm(x_before_polish), 1.0)
    )
    implied_robust = robust_from_solution(x)
    final_weight_fixed_point_change = float(np.max(np.abs(implied_robust - robust)))
    irls_fixed_point_tolerance = 1.0e-5
    irls_fixed_point_converged = bool(
        final_polish_change <= irls_fixed_point_tolerance
        and final_weight_fixed_point_change <= irls_fixed_point_tolerance
    )

    row_weights = base_weights * robust
    sw = np.sqrt(np.maximum(row_weights, 1e-16))
    A_aug = np.vstack([A_data * sw[:, None], A_reg])
    H = A_aug.T @ A_aug
    if len(constraints):
        tangent = null_space(constraints)
    else:
        tangent = np.eye(H.shape[0], dtype=np.float64)
    data_reduced = (A_data * sw[:, None]) @ tangent
    data_singular = np.linalg.svd(data_reduced, compute_uv=False)
    data_tolerance = (
        max(data_reduced.shape) * np.finfo(float).eps * data_singular[0]
        if len(data_singular)
        else 0.0
    )
    data_rank = int(np.sum(data_singular > data_tolerance))
    data_condition = (
        float(data_singular[0] / data_singular[-1])
        if len(data_singular) and data_singular[-1] > data_tolerance
        else math.inf
    )
    reduced = A_aug @ tangent
    singular = np.linalg.svd(reduced, compute_uv=False)
    if len(singular):
        tolerance = max(reduced.shape) * np.finfo(float).eps * singular[0]
        rank = int(np.sum(singular > tolerance))
        condition = (
            float(singular[0] / singular[-1]) if singular[-1] > tolerance else math.inf
        )
    else:
        rank, condition = 0, math.inf
    reduced_hessian = tangent.T @ H @ tangent
    covariance = (
        tangent
        @ np.linalg.pinv(reduced_hessian, rcond=1.0 / max(condition_threshold, 1.0))
        @ tangent.T
    )
    diagnostics = {
        "irls_iterations": irls_iterations,
        "robust_row_weights": robust,
        "irls_final_polish_change": final_polish_change,
        "irls_weight_fixed_point_change": final_weight_fixed_point_change,
        "irls_fixed_point_converged": irls_fixed_point_converged,
        "irls_fixed_point_tolerance": irls_fixed_point_tolerance,
        "linear_solver_counts": linear_solver_counts,
        "solver_rank": rank,
        "solver_null_dimension": tangent.shape[1],
        "solver_condition": condition,
        "solver_singular_values": singular,
        "data_only_rank": data_rank,
        "data_only_null_dimension": tangent.shape[1],
        "data_only_condition": data_condition,
        "data_only_singular_values": data_singular,
        "regularisation_supplies_rank": data_rank < tangent.shape[1],
        "constraint_residual_max": (
            float(np.max(np.abs(constraints @ x))) if len(constraints) else 0.0
        ),
        "weighted_objective": 0.5
        * float(
            np.sum(row_weights * (A_data @ x - b_data) ** 2)
            + np.sum((A_reg @ x - b_reg) ** 2)
        ),
    }
    return x, covariance, diagnostics


def _calibration_observations(
    graph: GraphSpec,
    matches: Sequence[_Match],
    x: np.ndarray,
    layout: _Layout,
    _share_nodes: bool,
) -> dict[
    ViewId,
    list[tuple[np.ndarray, np.ndarray, float, float]],
]:
    edge_by_id = {edge.edge_id: edge for edge in graph.edges}
    observations: dict[
        ViewId,
        list[tuple[np.ndarray, np.ndarray, float, float]],
    ] = {view_id: [] for view_id in graph.views}
    for view_id, view in graph.views.items():
        for observation in view.calibration_observations:
            if observation.confidence <= 0.0:
                continue
            weight = float(observation.confidence)
            weight /= max(float(observation.sigma_px), 1.0e-8) ** 2
            observations[view_id].append(
                (
                    observation.point3d,
                    observation.xy,
                    weight,
                    1.0 / max(float(observation.sigma_px), 1.0e-8),
                )
            )
    for match in matches:
        if not graph.views[match.view_id].allow_target_driven_calibration:
            continue
        edge = edge_by_id[match.edge_id]
        controls = _edge_controls_from_x(x, edge, layout)
        points = evaluate_edge(controls, match.s, periodic=edge.periodic)
        for point, xy, sigma, confidence in zip(
            points, match.xy, match.sigma, match.confidence
        ):
            weight = max(float(confidence), 1e-8) / max(float(sigma), 1e-8) ** 2
            weight *= float(match.fixed_envelope_weight)
            observations[match.view_id].append(
                (
                    point,
                    xy,
                    weight,
                    1.0 / max(float(sigma), 1.0e-8),
                )
            )
    return observations


def _update_calibration(
    graph: GraphSpec,
    matches: Sequence[_Match],
    x: np.ndarray,
    layout: _Layout,
    share_nodes: bool,
    calibration: dict[ViewId, dict[str, Any]],
    huber_delta: float,
) -> float:
    observations = _calibration_observations(graph, matches, x, layout, share_nodes)
    ref_tilt = graph.views[graph.reference_view_id].tilt_deg
    max_change = 0.0
    for view_id, view in graph.views.items():
        if view_id == graph.reference_view_id:
            calibration[view_id]["translation_px"] = np.zeros(2)
            calibration[view_id]["tilt_correction_deg"] = 0.0
            continue
        refine_t = bool(view.refine_translation)
        refine_angle = bool(view.refine_tilt)
        if not (refine_t or refine_angle) or not observations[view_id]:
            continue
        columns: list[str] = []
        if refine_t:
            columns.extend(["tx", "ty"])
        if refine_angle:
            columns.append("tilt")
        design_rows: list[np.ndarray] = []
        targets: list[float] = []
        weights: list[float] = []
        standardizers: list[float] = []
        # Solve for an increment about the externally frozen baseline.  The
        # Gaussian prior and hard bounds apply to this increment.
        baseline_cal = {
            "translation_px": np.asarray(view.initial_translation_px, dtype=np.float64),
            "tilt_correction_deg": float(view.initial_tilt_correction_deg),
        }
        h_deg = 1e-3
        plus_cal = {
            "translation_px": baseline_cal["translation_px"],
            "tilt_correction_deg": baseline_cal["tilt_correction_deg"] + h_deg,
        }
        minus_cal = {
            "translation_px": baseline_cal["translation_px"],
            "tilt_correction_deg": baseline_cal["tilt_correction_deg"] - h_deg,
        }
        ref_view = graph.views[graph.reference_view_id]
        for point, xy, weight, standardizer in observations[view_id]:
            base = project_points(
                point, view, ref_tilt, baseline_cal, reference_view=ref_view
            )
            derivative = (
                project_points(point, view, ref_tilt, plus_cal, reference_view=ref_view)
                - project_points(
                    point, view, ref_tilt, minus_cal, reference_view=ref_view
                )
            ) / (2.0 * h_deg)
            for image_axis in range(2):
                row_values: list[float] = []
                if refine_t:
                    row_values.extend(
                        [
                            1.0 if image_axis == 0 else 0.0,
                            1.0 if image_axis == 1 else 0.0,
                        ]
                    )
                if refine_angle:
                    row_values.append(float(derivative[image_axis]))
                design_rows.append(np.asarray(row_values, dtype=np.float64))
                targets.append(float(xy[image_axis] - base[image_axis]))
                weights.append(weight)
                standardizers.append(float(standardizer))
        A = np.vstack(design_rows)
        b = np.asarray(targets)
        w = np.asarray(weights)
        residual_standardizers = np.asarray(standardizers)
        prior_rows: list[np.ndarray] = []
        prior_weights: list[float] = []
        for column_index, name in enumerate(columns):
            row = np.zeros(len(columns), dtype=np.float64)
            row[column_index] = 1.0
            prior_rows.append(row)
            sigma = (
                view.translation_prior_sigma_px
                if name in ("tx", "ty")
                else view.tilt_prior_sigma_deg
            )
            prior_weights.append(1.0 / sigma**2)
        prior_A = np.vstack(prior_rows)
        prior_b = np.zeros(len(prior_rows))
        prior_w = np.asarray(prior_weights)
        # The bounded variables are increments relative to baseline, not the
        # total corrections stored in ``calibration``.
        parameters = np.zeros(len(columns), dtype=np.float64)
        lower_bounds: list[float] = []
        upper_bounds: list[float] = []
        for name in columns:
            limit = (
                view.translation_limit_px
                if name in ("tx", "ty")
                else view.tilt_limit_deg
            )
            lower_bounds.append(-float(limit))
            upper_bounds.append(float(limit))
        robust = np.ones(len(A), dtype=np.float64)
        for _ in range(6):
            A_all = np.vstack([A, prior_A])
            b_all = np.concatenate([b, prior_b])
            w_all = np.concatenate([w * robust, prior_w])
            sw = np.sqrt(np.maximum(w_all, 1e-16))
            bounded = lsq_linear(
                A_all * sw[:, None],
                b_all * sw,
                bounds=(
                    np.asarray(lower_bounds, dtype=np.float64),
                    np.asarray(upper_bounds, dtype=np.float64),
                ),
                lsmr_tol="auto",
            )
            if (
                not bounded.success
                or not np.all(np.isfinite(bounded.x))
                or not np.isfinite(float(bounded.optimality))
            ):
                raise np.linalg.LinAlgError(
                    f"bounded calibration solve failed for view "
                    f"{view_id!r}: {bounded.message}"
                )
            updated = bounded.x
            residual = A @ updated - b
            new_robust = np.ones_like(robust)
            for pair_start in range(0, len(A), 2):
                pair_stop = min(pair_start + 2, len(A))
                standardized_norm = float(
                    np.mean(residual_standardizers[pair_start:pair_stop])
                ) * float(np.linalg.norm(residual[pair_start:pair_stop]))
                multiplier = (
                    1.0
                    if standardized_norm <= huber_delta
                    else huber_delta / max(standardized_norm, 1e-15)
                )
                new_robust[pair_start:pair_stop] = multiplier
            if np.linalg.norm(updated - parameters) < 1e-9:
                parameters = updated
                break
            parameters = updated
            robust = new_robust
        old_translation = np.asarray(calibration[view_id]["translation_px"]).copy()
        old_tilt = float(calibration[view_id]["tilt_correction_deg"])
        cursor = 0
        if refine_t:
            translation = (
                np.asarray(view.initial_translation_px, dtype=np.float64)
                + parameters[cursor : cursor + 2]
            )
            calibration[view_id]["translation_px"] = translation
            cursor += 2
        if refine_angle:
            tilt = float(view.initial_tilt_correction_deg) + float(parameters[cursor])
            calibration[view_id]["tilt_correction_deg"] = tilt
        max_change = max(
            max_change,
            float(
                np.linalg.norm(
                    np.asarray(calibration[view_id]["translation_px"]) - old_translation
                )
            ),
            abs(float(calibration[view_id]["tilt_correction_deg"]) - old_tilt),
        )
    return max_change


def _calibration_jacobian(
    graph: GraphSpec,
    matches: Sequence[_Match],
    x: np.ndarray,
    layout: _Layout,
    share_nodes: bool,
    calibration: Mapping[ViewId, Mapping[str, Any]],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
    list[float],
    list[float],
]:
    """Linearise enabled calibration parameters in data-row order.

    The returned rows exactly follow :func:`_data_system`.  Translation is
    analytic; the small-tilt derivative is a centred finite difference around
    the final correction.  Prior sigmas and hard limits follow the same
    parameter order as the columns.
    """
    labels: list[str] = []
    prior_sigmas: list[float] = []
    limits: list[float] = []
    columns_by_view: dict[ViewId, dict[str, int]] = {}
    for view_id, view in graph.views.items():
        if view_id == graph.reference_view_id:
            continue
        view_columns: dict[str, int] = {}
        if view.refine_translation:
            for axis_name in ("tx", "ty"):
                view_columns[axis_name] = len(labels)
                labels.append(f"{view_id!s}:{axis_name}")
                prior_sigmas.append(float(view.translation_prior_sigma_px))
                limits.append(float(view.translation_limit_px))
        if view.refine_tilt:
            view_columns["tilt"] = len(labels)
            labels.append(f"{view_id!s}:tilt_deg")
            prior_sigmas.append(float(view.tilt_prior_sigma_deg))
            limits.append(float(view.tilt_limit_deg))
        if view_columns:
            columns_by_view[view_id] = view_columns
    if not labels:
        return (
            np.empty((0, 0), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            labels,
            prior_sigmas,
            limits,
        )

    ref_tilt = graph.views[graph.reference_view_id].tilt_deg
    edge_by_id = {edge.edge_id: edge for edge in graph.edges}
    rows: list[np.ndarray] = []
    independent_weights: list[float] = []
    independent_residuals: list[float] = []
    independent_standardizers: list[float] = []

    def append_point_rows(view_id: ViewId, point: np.ndarray, *, enabled: bool) -> None:
        row_x = np.zeros(len(labels), dtype=np.float64)
        row_y = np.zeros(len(labels), dtype=np.float64)
        view_columns = columns_by_view.get(view_id, {})
        if enabled and "tx" in view_columns:
            row_x[view_columns["tx"]] = 1.0
            row_y[view_columns["ty"]] = 1.0
        if enabled and "tilt" in view_columns:
            current = dict(calibration[view_id])
            h_deg = 1.0e-3
            plus = dict(current)
            minus = dict(current)
            plus["tilt_correction_deg"] = (
                float(current.get("tilt_correction_deg", 0.0)) + h_deg
            )
            minus["tilt_correction_deg"] = (
                float(current.get("tilt_correction_deg", 0.0)) - h_deg
            )
            ref_view = graph.views[graph.reference_view_id]
            derivative = (
                project_points(
                    point, graph.views[view_id], ref_tilt, plus, reference_view=ref_view
                )
                - project_points(
                    point,
                    graph.views[view_id],
                    ref_tilt,
                    minus,
                    reference_view=ref_view,
                )
            ) / (2.0 * h_deg)
            row_x[view_columns["tilt"]] = float(derivative[0])
            row_y[view_columns["tilt"]] = float(derivative[1])
        rows.extend([row_x, row_y])

    for match in matches:
        edge = edge_by_id[match.edge_id]
        controls = _edge_controls_from_x(x, edge, layout)
        points = evaluate_edge(controls, match.s, periodic=edge.periodic)
        for point in points:
            append_point_rows(
                match.view_id,
                point,
                enabled=graph.views[match.view_id].allow_target_driven_calibration,
            )
    if share_nodes:
        for node_id, node in graph.nodes.items():
            point = x[layout.node_slices[node_id]]
            for view_id in node.observations:
                # Node observations are already part of the target curve
                # system and may duplicate edge endpoints.  They constrain
                # shape but are not counted again as calibration evidence.
                append_point_rows(view_id, point, enabled=False)
    for view_id, view in graph.views.items():
        for observation in view.calibration_observations:
            if observation.confidence <= 0.0:
                continue
            append_point_rows(view_id, observation.point3d, enabled=True)
            residual = (
                project_points(
                    observation.point3d,
                    view,
                    ref_tilt,
                    calibration[view_id],
                    reference_view=graph.views[graph.reference_view_id],
                )
                - observation.xy
            )
            independent_residuals.extend(
                np.asarray(residual, dtype=np.float64).tolist()
            )
            weight = float(observation.confidence)
            weight /= max(float(observation.sigma_px), 1.0e-8) ** 2
            independent_weights.extend([weight, weight])
            standardizer = 1.0 / max(float(observation.sigma_px), 1.0e-8)
            independent_standardizers.extend([standardizer, standardizer])
    return (
        np.vstack(rows) if rows else np.empty((0, len(labels))),
        np.asarray(independent_weights, dtype=np.float64),
        np.asarray(independent_residuals, dtype=np.float64),
        np.asarray(independent_standardizers, dtype=np.float64),
        labels,
        prior_sigmas,
        limits,
    )


def _calibration_observability_diagnostics(
    graph: GraphSpec,
    matches: Sequence[_Match],
    x: np.ndarray,
    layout: _Layout,
    share_nodes: bool,
    calibration: Mapping[ViewId, Mapping[str, Any]],
    A_data: np.ndarray,
    base_weights: np.ndarray,
    constraints: np.ndarray,
    robust_row_weights: np.ndarray,
    condition_threshold: float,
    huber_delta: float,
    max_directional_prior_fraction: float,
) -> dict[str, Any]:
    """Profile shape directions and diagnose restricted calibration.

    This is a local Schur-complement diagnostic.  It does not enlarge the
    returned geometry covariance: both geometry and calibration uncertainty
    remain conditional on the final correspondence and robust weights.
    """
    (
        J_cal,
        independent_weights,
        independent_residuals,
        independent_standardizers,
        labels,
        prior_sigmas,
        limits,
    ) = _calibration_jacobian(graph, matches, x, layout, share_nodes, calibration)
    if not labels:
        return {
            "enabled": False,
            "parameter_labels": [],
            "n_parameters": 0,
            "data_rank_after_shape_profile": 0,
            "data_condition_after_shape_profile": math.nan,
            "locally_observable_without_priors": True,
            "accepted": True,
        }
    n_independent_rows = len(independent_weights)
    n_target_rows = len(J_cal) - n_independent_rows
    if n_target_rows != len(A_data):
        return {
            "enabled": True,
            "parameter_labels": labels,
            "n_parameters": len(labels),
            "locally_observable_without_priors": False,
            "accepted": False,
            "error": (
                "target calibration Jacobian rows do not match the final "
                "geometry data system"
            ),
        }

    target_row_weights = base_weights * np.asarray(robust_row_weights, dtype=np.float64)
    independent_robust = np.ones_like(independent_weights)
    for pair_start in range(0, len(independent_weights), 2):
        pair_stop = min(pair_start + 2, len(independent_weights))
        standardized_norm = float(
            np.mean(independent_standardizers[pair_start:pair_stop])
        ) * float(np.linalg.norm(independent_residuals[pair_start:pair_stop]))
        multiplier = (
            1.0
            if standardized_norm <= huber_delta
            else huber_delta / max(standardized_norm, 1.0e-15)
        )
        independent_robust[pair_start:pair_stop] = multiplier
    effective_independent_weights = independent_weights * independent_robust
    row_weights = np.concatenate([target_row_weights, effective_independent_weights])
    sw = np.sqrt(np.maximum(row_weights, 1.0e-16))
    tangent = (
        null_space(constraints)
        if len(constraints)
        else np.eye(A_data.shape[1], dtype=np.float64)
    )
    shape_rows = np.vstack(
        [
            A_data,
            np.zeros(
                (n_independent_rows, A_data.shape[1]),
                dtype=np.float64,
            ),
        ]
    )
    # Data-only profile: spline smoothness and calibration priors are excluded
    # so that they cannot add observability.
    geometry_design = (shape_rows * sw[:, None]) @ tangent
    calibration_design_physical = J_cal * sw[:, None]
    singular_geometry = np.empty(0, dtype=np.float64)
    tolerance_geometry = 0.0
    if geometry_design.size:
        U, singular_geometry, _ = np.linalg.svd(geometry_design, full_matrices=False)
        tolerance_geometry = (
            max(geometry_design.shape) * np.finfo(float).eps * singular_geometry[0]
            if len(singular_geometry)
            else 0.0
        )
        geometry_rank = int(np.sum(singular_geometry > tolerance_geometry))
        if geometry_rank:
            U_geometry = U[:, :geometry_rank]
            profiled_physical = calibration_design_physical - U_geometry @ (
                U_geometry.T @ calibration_design_physical
            )
        else:
            profiled_physical = calibration_design_physical
    else:
        geometry_rank = 0
        profiled_physical = calibration_design_physical

    # Work in dimensionless prior-standard-deviation coordinates.  Rank and
    # condition decisions on raw [px, px, deg] columns would change merely by
    # changing angle units.  With gamma = D eta and D=diag(prior_sigma), the
    # Gaussian prior precision in eta coordinates is the identity.
    parameter_scales = np.maximum(np.asarray(prior_sigmas, dtype=np.float64), 1.0e-12)
    profiled = profiled_physical * parameter_scales[None, :]

    singular = np.linalg.svd(profiled, compute_uv=False)
    tolerance = (
        max(profiled.shape) * np.finfo(float).eps * singular[0]
        if len(singular)
        else 0.0
    )
    rank = int(np.sum(singular > tolerance))
    condition = (
        float(singular[0] / singular[-1])
        if len(singular) and singular[-1] > tolerance
        else math.inf
    )
    schur_data_scaled = profiled.T @ profiled
    schur_data_physical = profiled_physical.T @ profiled_physical
    prior_precision = (
        1.0 / np.maximum(np.asarray(prior_sigmas, dtype=np.float64), 1.0e-12) ** 2
    )
    schur_posterior_scaled = schur_data_scaled + np.eye(len(labels))
    posterior_singular = np.linalg.svd(schur_posterior_scaled, compute_uv=False)
    posterior_condition = (
        float(posterior_singular[0] / posterior_singular[-1])
        if len(posterior_singular) and posterior_singular[-1] > 0.0
        else math.inf
    )
    posterior_covariance_scaled = np.linalg.pinv(
        schur_posterior_scaled,
        rcond=1.0 / max(float(condition_threshold), 1.0),
    )
    scale_matrix = np.diag(parameter_scales)
    posterior_covariance = scale_matrix @ posterior_covariance_scaled @ scale_matrix
    data_information = np.diag(schur_data_physical)
    coordinate_prior_fraction = prior_precision / np.maximum(
        data_information + prior_precision, 1.0e-16
    )
    directional_data_information = np.linalg.eigvalsh(
        0.5 * (schur_data_scaled + schur_data_scaled.T)
    )
    directional_data_information = np.maximum(directional_data_information, 0.0)
    directional_prior_fraction = 1.0 / (1.0 + directional_data_information)

    values: list[float] = []
    total_values: list[float] = []
    for label in labels:
        raw_view_id, parameter = label.rsplit(":", 1)
        matching = [view_id for view_id in graph.views if str(view_id) == raw_view_id]
        view_id = matching[0]
        if parameter in ("tx", "ty"):
            axis = 0 if parameter == "tx" else 1
            total = float(calibration[view_id]["translation_px"][axis])
            total_values.append(total)
            values.append(
                total - float(graph.views[view_id].initial_translation_px[axis])
            )
        else:
            total = float(calibration[view_id]["tilt_correction_deg"])
            total_values.append(total)
            values.append(
                total - float(graph.views[view_id].initial_tilt_correction_deg)
            )
    at_hard_limit = (
        np.abs(np.asarray(values, dtype=np.float64))
        >= np.maximum(np.asarray(limits, dtype=np.float64), 0.0) - 1.0e-9
    )
    locally_observable = rank == len(labels) and condition <= condition_threshold
    prior_dominated = directional_prior_fraction >= float(
        max_directional_prior_fraction
    )
    accepted = (
        locally_observable
        and not bool(np.any(prior_dominated))
        and not bool(np.any(at_hard_limit))
    )
    return {
        "enabled": True,
        "parameter_labels": labels,
        "parameter_values": np.asarray(values, dtype=np.float64),
        "parameter_total_corrections": np.asarray(total_values, dtype=np.float64),
        "n_parameters": len(labels),
        "parameter_scales_prior_sigma": parameter_scales,
        "n_independent_fiducial_rows": n_independent_rows,
        "independent_fiducial_robust_row_weights": independent_robust,
        "target_driven_view_ids": [
            view_id
            for view_id, view in graph.views.items()
            if view.allow_target_driven_calibration
            and view_id != graph.reference_view_id
            and (view.refine_translation or view.refine_tilt)
        ],
        "profiled_geometry_rank": geometry_rank,
        "data_only_geometry_null_dimension": tangent.shape[1],
        "data_only_geometry_condition": (
            float(singular_geometry[0] / singular_geometry[-1])
            if len(singular_geometry) and singular_geometry[-1] > tolerance_geometry
            else math.inf
        ),
        "profiled_singular_values": singular,
        "data_rank_after_shape_profile": rank,
        "data_condition_after_shape_profile": condition,
        "locally_observable_without_priors": locally_observable,
        "data_schur_information_physical_units": schur_data_physical,
        "data_schur_information_scaled": schur_data_scaled,
        "prior_information_fraction_by_parameter": coordinate_prior_fraction,
        "directional_data_to_prior_information": directional_data_information,
        "directional_prior_information_fraction": directional_prior_fraction,
        "max_directional_prior_fraction": float(max_directional_prior_fraction),
        "prior_dominated": prior_dominated,
        "posterior_schur_condition": posterior_condition,
        "conditional_calibration_covariance": posterior_covariance,
        "at_hard_limit": at_hard_limit,
        "accepted": accepted,
        "warning": (
            "local profile diagnostic only; final correspondence, robust "
            "weights and spline regularisation are frozen"
        ),
    }


def _extract_result_geometry(
    graph: GraphSpec, x: np.ndarray, layout: _Layout, share_nodes: bool
) -> tuple[dict[NodeId, np.ndarray], dict[EdgeId, np.ndarray], dict[str, Any]]:
    controls = {
        edge.edge_id: _edge_controls_from_x(x, edge, layout).copy()
        for edge in graph.edges
    }
    incident: dict[NodeId, list[np.ndarray]] = {node_id: [] for node_id in graph.nodes}
    for edge in graph.edges:
        edge_controls = controls[edge.edge_id]
        if edge.periodic:
            endpoint = evaluate_edge(edge_controls, 0.0, periodic=True)
            incident[edge.start_node_id].append(endpoint)
        else:
            incident[edge.start_node_id].append(edge_controls[0].copy())
            incident[edge.end_node_id].append(edge_controls[-1].copy())
    if share_nodes:
        nodes = {
            node_id: x[layout.node_slices[node_id]].copy() for node_id in graph.nodes
        }
    else:
        nodes = {
            node_id: (
                np.mean(positions, axis=0)
                if positions
                else np.full(3, np.nan, dtype=np.float64)
            )
            for node_id, positions in incident.items()
        }
    gaps: dict[NodeId, float] = {}
    for node_id, positions in incident.items():
        if len(positions) < 2:
            gaps[node_id] = 0.0
            continue
        gap = max(
            np.linalg.norm(positions[i] - positions[j])
            for i in range(len(positions))
            for j in range(i + 1, len(positions))
        )
        gaps[node_id] = float(gap)
    return (
        nodes,
        controls,
        {
            "incident_node_positions": {
                node_id: np.asarray(positions, dtype=np.float64)
                for node_id, positions in incident.items()
            },
            "node_max_gaps": gaps,
            "max_node_gap": max(gaps.values(), default=0.0),
        },
    )


def _failed_result(
    graph: GraphSpec,
    status: str,
    message: str,
    diagnostics: dict[str, Any],
    calibration: dict[ViewId, dict[str, Any]],
) -> GraphResult:
    return GraphResult(
        nodes3d={},
        edge_control_points={},
        covariance=np.empty((0, 0), dtype=np.float64),
        status=status,
        diagnostics=diagnostics,
        calibration=calibration,
        reference_view_id=graph.reference_view_id,
        message=message,
    )


# ---------------------------------------------------------------------------
# Public solver
# ---------------------------------------------------------------------------


def fit_continuous_curve_graph(
    graph: GraphSpec,
    *,
    max_outer_iterations: int = 8,
    max_irls_iterations: int = 8,
    huber_delta: float = 2.5,
    smoothness: float = 4.0e-4,
    edge_observation_weight: float = 1.0,
    node_observation_weight: float = 1.0,
    normalize_data_terms: bool = False,
    condition_threshold: float = 1e8,
    correspondence_samples: int = 24,
    share_nodes: bool = True,
    infer_visibility: bool = True,
    visibility_occlusion_penalty: float = 3.0,
    visibility_prior_penalty: float = 1.0,
    visibility_switch_penalty: float = 0.15,
    visibility_min_fraction: float = 0.25,
    visibility_min_samples: int = 4,
    calibrate: bool = True,
    convergence_tol: float = 1e-5,
    calibration_release_after: int = 2,
    calibration_max_directional_prior_fraction: float = 0.5,
    calibration_correspondence_stability_tol: float = 0.02,
) -> GraphResult:
    """Fit a fixed-topology continuous 3-D curve graph.

    Parameters
    ----------
    share_nodes:
        ``True`` is the proposed shared-node model.  ``False`` is the matched
        C-N ablation: node variables and endpoint equality constraints are
        both removed, so incident edges may develop a physical gap.
    edge_observation_weight, node_observation_weight:
        Multipliers for centre-line and independent physical-node
        observations. A zero node weight is the node-term ablation.
    normalize_data_terms:
        If true, divide edge evidence by the frozen edge-view match count and
        node evidence by the frozen positive node-view count, so that sampling
        density does not determine the line/node trade-off.
    infer_visibility:
        If true, infer a count-constrained local match/delete state inside
        each observation's hard admissibility envelope.  If false, every
        admissible sample is matched; this is the C-V fixed-visibility
        ablation.
    calibrate:
        Alternate the geometry update with enabled non-reference translation
        and small-tilt corrections after two fixed-geometry outer updates.
        Priors, hard bounds and independent fiducials come from each
        :class:`GraphViewSpec`.  A failed data-only profiled Schur/bound gate
        returns the fixed-calibration solution with
        ``status="ok_calibration_rollback"``.

    Notes
    -----
    The function returns ``status="near_degenerate"`` instead of
    pseudo-inverting a rank-deficient viewing geometry.  The topology is taken
    as given, and the returned covariance does not integrate over visibility,
    correspondence or calibration uncertainty.
    """

    if max_outer_iterations < 1 or max_irls_iterations < 1:
        raise ValueError("iteration counts must be positive")
    if huber_delta <= 0.0:
        raise ValueError("huber_delta must be positive")
    if edge_observation_weight < 0.0 or node_observation_weight < 0.0:
        raise ValueError("edge/node observation weights must be nonnegative")
    if correspondence_samples < 4:
        raise ValueError("correspondence_samples must be at least four")
    if visibility_occlusion_penalty <= 0.0:
        raise ValueError("visibility_occlusion_penalty must be positive")
    if visibility_prior_penalty < 0.0:
        raise ValueError("visibility_prior_penalty must be nonnegative")
    if visibility_switch_penalty < 0.0:
        raise ValueError("visibility_switch_penalty must be nonnegative")
    if not 0.0 < visibility_min_fraction <= 1.0:
        raise ValueError("visibility_min_fraction must lie in (0,1]")
    if visibility_min_samples < 1:
        raise ValueError("visibility_min_samples must be positive")
    if calibration_release_after < 0:
        raise ValueError("calibration_release_after must be nonnegative")
    if not 0.0 < calibration_max_directional_prior_fraction < 1.0:
        raise ValueError("calibration_max_directional_prior_fraction must lie in (0,1)")
    if calibration_correspondence_stability_tol < 0.0:
        raise ValueError("calibration_correspondence_stability_tol must be nonnegative")
    calibration = _initial_calibration(graph)
    geometry_diag = _geometry_diagnostics(graph, calibration, condition_threshold)
    common_diagnostics: dict[str, Any] = {
        "topology_version": graph.topology_version,
        "reference_view_id": graph.reference_view_id,
        "share_nodes": bool(share_nodes),
        "infer_visibility": bool(infer_visibility),
        "edge_observation_weight": float(edge_observation_weight),
        "node_observation_weight": float(node_observation_weight),
        "normalize_data_terms": bool(normalize_data_terms),
        **geometry_diag,
    }
    if not geometry_diag["geometry_ok"]:
        return _failed_result(
            graph,
            "near_degenerate",
            "viewing geometry has rank < 3 or exceeds the condition threshold",
            common_diagnostics,
            calibration,
        )

    layout = _make_layout(graph, share_nodes)
    x = _initialise_geometry(graph, layout, calibration, share_nodes)
    constraints = _constraint_matrix(graph, layout, share_nodes)
    A_reg, b_reg = _regularisation_system(graph, layout, smoothness)
    variable_slices: dict[str, tuple[int, int]] = {}
    for node_id, value in layout.node_slices.items():
        variable_slices[f"node:{node_id!s}"] = (value.start, value.stop)
    for edge_id, value in layout.edge_slices.items():
        variable_slices[f"edge:{edge_id!s}"] = (value.start, value.stop)

    objective_history: list[float] = []
    covariance = np.empty((layout.size, layout.size), dtype=np.float64)
    final_corr_diag: dict[str, Any] = {}
    final_solver_diag: dict[str, Any] = {}
    calibration_requested = bool(
        calibrate
        and any(
            view_id != graph.reference_view_id
            and (view.refine_translation or view.refine_tilt)
            for view_id, view in graph.views.items()
        )
    )
    calibration_released = False
    calibration_release_iteration: int | None = None
    previous_correspondence_state: (
        dict[tuple[EdgeId, ViewId], tuple[np.ndarray, np.ndarray, bool]] | None
    ) = None
    correspondence_stable_iterations = 0
    correspondence_change_history: list[float] = []

    def correspondence_state_and_change(
        current_matches: Sequence[_Match],
        previous_state: dict[tuple[EdgeId, ViewId], tuple[np.ndarray, np.ndarray, bool]]
        | None,
    ) -> tuple[
        dict[
            tuple[EdgeId, ViewId],
            tuple[np.ndarray, np.ndarray, bool],
        ],
        float,
    ]:
        state = {
            (match.edge_id, match.view_id): (
                np.asarray(match.model_indices, dtype=int),
                np.asarray(match.observed_indices, dtype=np.float64),
                bool(match.reversed),
            )
            for match in current_matches
        }
        if previous_state is None or set(state) != set(previous_state):
            return state, math.inf
        changes: list[np.ndarray] = []
        for key, (
            model_indices,
            observed_indices,
            reversed_now,
        ) in state.items():
            (
                previous_model_indices,
                previous_observed_indices,
                reversed_before,
            ) = previous_state[key]
            if (
                reversed_now != reversed_before
                or not np.array_equal(model_indices, previous_model_indices)
                or len(observed_indices) != len(previous_observed_indices)
            ):
                return state, math.inf
            scale = max(
                float(np.max(observed_indices)) if len(observed_indices) else 0.0,
                float(np.max(previous_observed_indices))
                if len(previous_observed_indices)
                else 0.0,
                1.0,
            )
            changes.append((observed_indices - previous_observed_indices) / scale)
        flattened = (
            np.concatenate(changes) if changes else np.zeros(1, dtype=np.float64)
        )
        return state, float(np.sqrt(np.mean(flattened**2)))

    def rollback_to_fixed_calibration(
        reason: str, attempt_diagnostics: Mapping[str, Any]
    ) -> GraphResult:
        """Return a fresh fixed-calibration fit after any candidate failure."""

        attempt = dict(attempt_diagnostics)
        attempt["accepted"] = False
        attempt["rollback_reason"] = reason
        attempt["candidate_calibration"] = {
            view_id: {
                "translation_px": np.asarray(
                    values["translation_px"], dtype=np.float64
                ).copy(),
                "tilt_correction_deg": float(values["tilt_correction_deg"]),
            }
            for view_id, values in calibration.items()
        }
        fallback = fit_continuous_curve_graph(
            graph,
            max_outer_iterations=max_outer_iterations,
            max_irls_iterations=max_irls_iterations,
            huber_delta=huber_delta,
            smoothness=smoothness,
            edge_observation_weight=edge_observation_weight,
            node_observation_weight=node_observation_weight,
            normalize_data_terms=normalize_data_terms,
            condition_threshold=condition_threshold,
            correspondence_samples=correspondence_samples,
            share_nodes=share_nodes,
            infer_visibility=infer_visibility,
            visibility_occlusion_penalty=(visibility_occlusion_penalty),
            visibility_prior_penalty=visibility_prior_penalty,
            visibility_switch_penalty=visibility_switch_penalty,
            visibility_min_fraction=visibility_min_fraction,
            visibility_min_samples=visibility_min_samples,
            calibrate=False,
            convergence_tol=convergence_tol,
            calibration_release_after=calibration_release_after,
            calibration_max_directional_prior_fraction=(
                calibration_max_directional_prior_fraction
            ),
            calibration_correspondence_stability_tol=(
                calibration_correspondence_stability_tol
            ),
        )
        if fallback.status == "ok":
            fallback.status = "ok_calibration_rollback"
            fallback.message = (
                "restricted calibration was rejected; returned the freshly "
                f"recomputed fixed-calibration curve solution ({reason})"
            )
            fallback.diagnostics["calibration_attempt"] = attempt
            fallback.diagnostics["calibration_requested"] = True
            fallback.diagnostics["calibration_released"] = calibration_released
            fallback.diagnostics["calibration_release_iteration"] = (
                calibration_release_iteration
            )
            fallback.diagnostics["correspondence_stable_iterations"] = (
                correspondence_stable_iterations
            )
            fallback.diagnostics["correspondence_change_history"] = np.asarray(
                correspondence_change_history
            )
            fallback.diagnostics["calibration_correspondence_stability_tol"] = float(
                calibration_correspondence_stability_tol
            )
            fallback.diagnostics["calibration_rollback"] = True
            return fallback
        return _failed_result(
            graph,
            "calibration_unidentifiable",
            "restricted calibration was rejected and the fixed-calibration "
            "fallback also failed",
            {
                **common_diagnostics,
                "calibration_attempt": attempt,
                "fixed_calibration_fallback_status": fallback.status,
                "fixed_calibration_fallback_message": fallback.message,
            },
            calibration,
        )

    for outer_iteration in range(1, max_outer_iterations + 1):
        matches, corr_diag = _build_correspondences(
            graph,
            x,
            layout,
            calibration,
            correspondence_samples,
            infer_visibility=infer_visibility,
            visibility_occlusion_penalty=(visibility_occlusion_penalty),
            visibility_prior_penalty=visibility_prior_penalty,
            visibility_switch_penalty=visibility_switch_penalty,
            visibility_min_fraction=visibility_min_fraction,
            visibility_min_samples=visibility_min_samples,
            huber_delta=huber_delta,
        )
        insufficient_visibility = _insufficient_visibility_support(graph, matches)
        if insufficient_visibility:
            diagnostics = {
                **common_diagnostics,
                "correspondence": corr_diag,
                "insufficient_visibility_edges": insufficient_visibility,
                "failure_stage": "outer_visibility_support_gate",
            }
            if calibration_requested and calibration_released:
                return rollback_to_fixed_calibration(
                    "calibrated partial correspondence left fewer than "
                    "two supported views for an edge",
                    diagnostics,
                )
            return _failed_result(
                graph,
                "insufficient_visibility",
                "at least one edge has fewer than two views satisfying "
                "the minimum local visibility support",
                diagnostics,
                calibration,
            )
        correspondence_state, correspondence_change = correspondence_state_and_change(
            matches, previous_correspondence_state
        )
        correspondence_change_history.append(correspondence_change)
        if correspondence_change <= calibration_correspondence_stability_tol:
            correspondence_stable_iterations += 1
        else:
            correspondence_stable_iterations = 0
        previous_correspondence_state = correspondence_state
        A_data, b_data, weights, groups = _data_system(
            graph,
            matches,
            layout,
            calibration,
            share_nodes,
            edge_observation_weight,
            node_observation_weight,
            normalize_data_terms,
        )
        if len(A_data) == 0:
            diagnostics = {
                **common_diagnostics,
                "correspondence": corr_diag,
                "failure_stage": "outer_data_system",
            }
            if calibration_requested and calibration_released:
                return rollback_to_fixed_calibration(
                    "calibrated correspondence left no visible data rows",
                    diagnostics,
                )
            return _failed_result(
                graph,
                "insufficient_data",
                "no samples remain after applying visibility intervals",
                diagnostics,
                calibration,
            )
        previous = x.copy()
        try:
            x, covariance, solver_diag = _solve_constrained_irls(
                A_data,
                b_data,
                weights,
                groups,
                A_reg,
                b_reg,
                constraints,
                x,
                huber_delta,
                max_irls_iterations,
                condition_threshold,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            diagnostics = {
                **common_diagnostics,
                "correspondence": corr_diag,
                "failure_stage": "outer_curve_solve",
                "solver_error": str(exc),
            }
            if calibration_requested and calibration_released:
                return rollback_to_fixed_calibration(
                    "calibrated curve solve failed", diagnostics
                )
            return _failed_result(
                graph,
                "failed",
                str(exc),
                diagnostics,
                calibration,
            )
        if (
            solver_diag["solver_rank"] < solver_diag["solver_null_dimension"]
            or solver_diag["solver_condition"] > condition_threshold
            or solver_diag["data_only_rank"] < solver_diag["data_only_null_dimension"]
            or solver_diag["data_only_condition"] > condition_threshold
        ):
            diagnostics = {
                **common_diagnostics,
                **solver_diag,
                "correspondence": corr_diag,
                "failure_stage": "outer_curve_condition_gate",
            }
            if calibration_requested and calibration_released:
                return rollback_to_fixed_calibration(
                    "calibrated curve system failed its rank/condition gate",
                    diagnostics,
                )
            return _failed_result(
                graph,
                "near_degenerate",
                "data-only or regularised constrained curve system is rank "
                "deficient or exceeds the condition threshold",
                diagnostics,
                calibration,
            )
        relative_change = np.linalg.norm(x - previous) / max(
            np.linalg.norm(previous), 1.0
        )
        calibration_change = 0.0
        release_ready = (
            calibration_requested
            and outer_iteration > calibration_release_after
            and relative_change < 5.0e-2
            and correspondence_stable_iterations >= 1
        )
        if release_ready:
            if not calibration_released:
                calibration_release_iteration = outer_iteration
            calibration_released = True
            try:
                calibration_change = _update_calibration(
                    graph,
                    matches,
                    x,
                    layout,
                    share_nodes,
                    calibration,
                    huber_delta,
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                return rollback_to_fixed_calibration(
                    "bounded calibration update failed",
                    {
                        **common_diagnostics,
                        "failure_stage": "calibration_update",
                        "calibration_error": str(exc),
                        "correspondence": corr_diag,
                    },
                )
        objective_history.append(solver_diag["weighted_objective"])
        final_corr_diag = corr_diag
        final_solver_diag = solver_diag
        if (
            relative_change < convergence_tol
            and calibration_change < convergence_tol
            and (not calibration_requested or calibration_released)
            and (not calibration_requested or correspondence_stable_iterations >= 1)
            and (not infer_visibility or correspondence_stable_iterations >= 1)
        ):
            break

    # Recompute a final covariance at the final calibration/correspondence so
    # its documented conditioning point exactly matches the returned state.
    outer_final_correspondence_stable_iterations = correspondence_stable_iterations
    matches, final_corr_diag = _build_correspondences(
        graph,
        x,
        layout,
        calibration,
        correspondence_samples,
        infer_visibility=infer_visibility,
        visibility_occlusion_penalty=visibility_occlusion_penalty,
        visibility_prior_penalty=visibility_prior_penalty,
        visibility_switch_penalty=visibility_switch_penalty,
        visibility_min_fraction=visibility_min_fraction,
        visibility_min_samples=visibility_min_samples,
        huber_delta=huber_delta,
    )
    insufficient_visibility = _insufficient_visibility_support(graph, matches)
    if insufficient_visibility:
        diagnostics = {
            **common_diagnostics,
            "correspondence": final_corr_diag,
            "insufficient_visibility_edges": insufficient_visibility,
            "failure_stage": "final_visibility_support_gate",
        }
        if calibration_requested and calibration_released:
            return rollback_to_fixed_calibration(
                "final calibrated partial correspondence left fewer than "
                "two supported views for an edge",
                diagnostics,
            )
        return _failed_result(
            graph,
            "insufficient_visibility",
            "final partial correspondence has fewer than two supported "
            "views for at least one edge",
            diagnostics,
            calibration,
        )
    final_correspondence_state, final_correspondence_change = (
        correspondence_state_and_change(matches, previous_correspondence_state)
    )
    correspondence_change_history.append(final_correspondence_change)
    if final_correspondence_change <= calibration_correspondence_stability_tol:
        correspondence_stable_iterations += 1
    else:
        correspondence_stable_iterations = 0
    previous_correspondence_state = final_correspondence_state
    A_data, b_data, weights, groups = _data_system(
        graph,
        matches,
        layout,
        calibration,
        share_nodes,
        edge_observation_weight,
        node_observation_weight,
        normalize_data_terms,
    )
    try:
        x, covariance, final_solver_diag = _solve_constrained_irls(
            A_data,
            b_data,
            weights,
            groups,
            A_reg,
            b_reg,
            constraints,
            x,
            huber_delta,
            max_irls_iterations,
            condition_threshold,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        diagnostics = {
            **common_diagnostics,
            "correspondence": final_corr_diag,
            "failure_stage": "final_curve_solve",
            "solver_error": str(exc),
        }
        if calibration_requested and calibration_released:
            return rollback_to_fixed_calibration(
                "final calibrated curve solve failed", diagnostics
            )
        return _failed_result(graph, "failed", str(exc), diagnostics, calibration)
    if not final_solver_diag.get("irls_fixed_point_converged", False):
        diagnostics = {
            **common_diagnostics,
            **final_solver_diag,
            "correspondence": final_corr_diag,
            "failure_stage": "final_irls_fixed_point_gate",
        }
        if calibration_requested and calibration_released:
            return rollback_to_fixed_calibration(
                "final robust weights did not reach their fixed-point gate",
                diagnostics,
            )
        return _failed_result(
            graph,
            "robust_not_converged",
            "final IRLS robust weights did not reach the configured "
            "fixed-point tolerance",
            diagnostics,
            calibration,
        )
    if (
        final_solver_diag["solver_rank"] < final_solver_diag["solver_null_dimension"]
        or final_solver_diag["solver_condition"] > condition_threshold
        or final_solver_diag["data_only_rank"]
        < final_solver_diag["data_only_null_dimension"]
        or final_solver_diag["data_only_condition"] > condition_threshold
    ):
        diagnostics = {
            **common_diagnostics,
            **final_solver_diag,
            "correspondence": final_corr_diag,
            "failure_stage": "final_curve_condition_gate",
        }
        if calibration_requested and calibration_released:
            return rollback_to_fixed_calibration(
                "final calibrated curve system failed its rank/condition gate",
                diagnostics,
            )
        return _failed_result(
            graph,
            "near_degenerate",
            "final data-only or regularised constrained curve system is rank "
            "deficient or exceeds the condition threshold",
            diagnostics,
            calibration,
        )
    if (
        calibration_requested
        and calibration_released
        and (
            outer_final_correspondence_stable_iterations < 1
            or final_correspondence_change > calibration_correspondence_stability_tol
        )
    ):
        return rollback_to_fixed_calibration(
            "final calibrated correspondence failed its stability gate",
            {
                **common_diagnostics,
                **final_solver_diag,
                "correspondence": final_corr_diag,
                "failure_stage": "final_correspondence_stability_gate",
                "final_correspondence_change": (final_correspondence_change),
                "outer_final_correspondence_stable_iterations": (
                    outer_final_correspondence_stable_iterations
                ),
                "calibration_correspondence_stability_tol": float(
                    calibration_correspondence_stability_tol
                ),
            },
        )
    if infer_visibility and (
        outer_final_correspondence_stable_iterations < 1
        or final_correspondence_change > calibration_correspondence_stability_tol
    ):
        return _failed_result(
            graph,
            "ambiguous_visibility_path",
            "latent visibility/partial correspondence did not stabilize "
            "within the configured outer iterations",
            {
                **common_diagnostics,
                **final_solver_diag,
                "correspondence": final_corr_diag,
                "failure_stage": "final_visibility_stability_gate",
                "final_correspondence_change": final_correspondence_change,
                "outer_final_correspondence_stable_iterations": (
                    outer_final_correspondence_stable_iterations
                ),
                "correspondence_stability_tol": float(
                    calibration_correspondence_stability_tol
                ),
            },
            calibration,
        )
    # The final curve solve can itself move a match/delete boundary.  Rebuild
    # once from the geometry that will actually be returned.  The discrete
    # visibility state and direction must agree exactly; the observed-index
    # path may move only within the declared normalized stability tolerance.
    # Otherwise the stored visibility diagnostics and conditional curvature
    # would refer to a stale pre-solve state.
    post_matches, post_corr_diag = _build_correspondences(
        graph,
        x,
        layout,
        calibration,
        correspondence_samples,
        infer_visibility=infer_visibility,
        visibility_occlusion_penalty=visibility_occlusion_penalty,
        visibility_prior_penalty=visibility_prior_penalty,
        visibility_switch_penalty=visibility_switch_penalty,
        visibility_min_fraction=visibility_min_fraction,
        visibility_min_samples=visibility_min_samples,
        huber_delta=huber_delta,
    )
    post_insufficient_visibility = _insufficient_visibility_support(graph, post_matches)
    post_state, post_change = correspondence_state_and_change(
        post_matches, final_correspondence_state
    )

    def states_are_exact(
        first: Mapping[
            tuple[EdgeId, ViewId],
            tuple[np.ndarray, np.ndarray, bool],
        ],
        second: Mapping[
            tuple[EdgeId, ViewId],
            tuple[np.ndarray, np.ndarray, bool],
        ],
    ) -> bool:
        return set(first) == set(second) and all(
            bool(first[key][2]) == bool(second[key][2])
            and np.array_equal(first[key][0], second[key][0])
            and np.array_equal(first[key][1], second[key][1])
            for key in first
        )

    def visibility_states_are_exact(
        first: Mapping[
            tuple[EdgeId, ViewId],
            tuple[np.ndarray, np.ndarray, bool],
        ],
        second: Mapping[
            tuple[EdgeId, ViewId],
            tuple[np.ndarray, np.ndarray, bool],
        ],
    ) -> bool:
        return set(first) == set(second) and all(
            bool(first[key][2]) == bool(second[key][2])
            and np.array_equal(first[key][0], second[key][0])
            for key in first
        )

    exact_final_path = not post_insufficient_visibility and states_are_exact(
        post_state, final_correspondence_state
    )
    stable_final_path = (
        not post_insufficient_visibility
        and visibility_states_are_exact(post_state, final_correspondence_state)
        and post_change <= calibration_correspondence_stability_tol
    )
    closure_iterations = 0
    closure_error: str | None = None
    state_used_for_solve = final_correspondence_state
    # If the first post-solve check moves the path, continue the same two
    # blocks for a bounded closure phase.  Success requires exact agreement of
    # the visibility state/direction and tolerance agreement of the matched
    # observed indices after the immediately following rebuild.
    while (
        not stable_final_path
        and not post_insufficient_visibility
        and closure_iterations < max(2, max_outer_iterations)
    ):
        closure_iterations += 1
        closure_matches = post_matches
        closure_corr_diag = post_corr_diag
        state_used_for_solve = post_state
        A_data, b_data, weights, groups = _data_system(
            graph,
            closure_matches,
            layout,
            calibration,
            share_nodes,
            edge_observation_weight,
            node_observation_weight,
            normalize_data_terms,
        )
        try:
            x, covariance, final_solver_diag = _solve_constrained_irls(
                A_data,
                b_data,
                weights,
                groups,
                A_reg,
                b_reg,
                constraints,
                x,
                huber_delta,
                max_irls_iterations,
                condition_threshold,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            closure_error = str(exc)
            break
        if not final_solver_diag.get("irls_fixed_point_converged", False):
            closure_error = (
                "closure robust weights did not reach their fixed-point tolerance"
            )
            break
        if (
            final_solver_diag["solver_rank"]
            < final_solver_diag["solver_null_dimension"]
            or final_solver_diag["solver_condition"] > condition_threshold
            or final_solver_diag["data_only_rank"]
            < final_solver_diag["data_only_null_dimension"]
            or final_solver_diag["data_only_condition"] > condition_threshold
        ):
            closure_error = (
                "closure curve system failed its data/regularised rank-condition gate"
            )
            break
        post_matches, post_corr_diag = _build_correspondences(
            graph,
            x,
            layout,
            calibration,
            correspondence_samples,
            infer_visibility=infer_visibility,
            visibility_occlusion_penalty=(visibility_occlusion_penalty),
            visibility_prior_penalty=visibility_prior_penalty,
            visibility_switch_penalty=visibility_switch_penalty,
            visibility_min_fraction=visibility_min_fraction,
            visibility_min_samples=visibility_min_samples,
            huber_delta=huber_delta,
        )
        post_insufficient_visibility = _insufficient_visibility_support(
            graph, post_matches
        )
        post_state, post_change = correspondence_state_and_change(
            post_matches, state_used_for_solve
        )
        exact_final_path = not post_insufficient_visibility and states_are_exact(
            post_state, state_used_for_solve
        )
        stable_final_path = (
            not post_insufficient_visibility
            and visibility_states_are_exact(post_state, state_used_for_solve)
            and post_change <= calibration_correspondence_stability_tol
        )
        if stable_final_path:
            # Keep the path that actually formed A_data/covariance.  The next
            # rebuilt path has the identical visibility mask/orientation and
            # differs, at most, by the declared normalized index tolerance.
            matches = closure_matches
            final_corr_diag = closure_corr_diag
    if not stable_final_path:
        failure = {
            **common_diagnostics,
            **final_solver_diag,
            "correspondence": post_corr_diag,
            "failure_stage": "post_solve_correspondence_closure_gate",
            "post_solve_correspondence_change": post_change,
            "insufficient_visibility_edges": post_insufficient_visibility,
            "closure_iterations": closure_iterations,
            "closure_error": closure_error,
        }
        if calibration_requested and calibration_released:
            return rollback_to_fixed_calibration(
                "returned geometry changed the final correspondence/visibility path",
                failure,
            )
        return _failed_result(
            graph,
            (
                "ambiguous_visibility_path"
                if infer_visibility
                else "ambiguous_correspondence_path"
            ),
            "the final curve update changed the correspondence/visibility "
            "path; increase max_outer_iterations or revise the evidence model",
            failure,
            calibration,
        )
    final_calibration_stationarity_change = 0.0
    nodes, controls, gap_diag = _extract_result_geometry(graph, x, layout, share_nodes)
    calibration_observability = _calibration_observability_diagnostics(
        graph,
        matches,
        x,
        layout,
        share_nodes,
        calibration,
        A_data,
        weights,
        constraints,
        final_solver_diag["robust_row_weights"],
        condition_threshold,
        huber_delta,
        calibration_max_directional_prior_fraction,
    )
    if calibration_requested and not calibration_released:
        calibration_observability["accepted"] = False
        calibration_observability["release_failure"] = (
            "geometry/correspondence did not reach the configured delayed "
            "calibration release within max_outer_iterations"
        )
    geometry_diag = _geometry_diagnostics(graph, calibration, condition_threshold)
    if not geometry_diag["geometry_ok"]:
        diagnostics = {
            **common_diagnostics,
            **geometry_diag,
            "calibration_observability": calibration_observability,
            "failure_stage": "final_view_geometry_gate",
        }
        if calibration_requested:
            return rollback_to_fixed_calibration(
                "final calibrated viewing geometry failed its rank/condition gate",
                diagnostics,
            )
        return _failed_result(
            graph,
            "near_degenerate",
            "final calibrated viewing geometry failed the rank/condition gate",
            diagnostics,
            calibration,
        )
    if calibration_requested and not calibration_observability.get("accepted", False):
        return rollback_to_fixed_calibration(
            "data-only profiled Schur/prior/bound/release gate failed",
            calibration_observability,
        )
    if calibration_requested and calibration_released:
        calibration_probe = {
            view_id: {
                "translation_px": np.asarray(
                    values["translation_px"], dtype=np.float64
                ).copy(),
                "tilt_correction_deg": float(values["tilt_correction_deg"]),
            }
            for view_id, values in calibration.items()
        }
        try:
            final_calibration_stationarity_change = _update_calibration(
                graph,
                matches,
                x,
                layout,
                share_nodes,
                calibration_probe,
                huber_delta,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            return rollback_to_fixed_calibration(
                "final calibration stationarity probe failed",
                {
                    **common_diagnostics,
                    **final_solver_diag,
                    "failure_stage": "final_calibration_stationarity_probe",
                    "calibration_error": str(exc),
                    "correspondence": final_corr_diag,
                },
            )
        if final_calibration_stationarity_change > convergence_tol:
            return rollback_to_fixed_calibration(
                "final curve/correspondence state is not stationary for "
                "the restricted calibration block",
                {
                    **common_diagnostics,
                    **final_solver_diag,
                    "failure_stage": "final_calibration_stationarity_gate",
                    "final_calibration_stationarity_change": float(
                        final_calibration_stationarity_change
                    ),
                    "calibration_stationarity_tolerance": float(convergence_tol),
                    "proposed_calibration": calibration_probe,
                    "correspondence": final_corr_diag,
                },
            )
    status = "ok"
    message = (
        "fixed-topology conditional solution; topology, final latent "
        "visibility, partial correspondence, and final calibration are "
        "treated as fixed in covariance"
    )
    data_term_breakdown = _data_term_breakdown(
        graph, matches, A_data, b_data, weights, x
    )
    diagnostics = {
        **common_diagnostics,
        **geometry_diag,
        **final_solver_diag,
        **gap_diag,
        "variable_slices": variable_slices,
        "n_variables": layout.size,
        "n_constraints": len(constraints),
        "n_data_rows": len(A_data),
        "n_matched_points": len(A_data) // 2,
        "data_term_breakdown": data_term_breakdown,
        "outer_iterations": outer_iteration,
        "objective_history": np.asarray(objective_history),
        "objective_history_definition": (
            "conditional geometry IRLS objective only; deletion, Potts, "
            "presence and soft-prior correspondence energies are reported "
            "per edge-view as dp_cost and are not summed here"
        ),
        "correspondence": final_corr_diag,
        "post_solve_rebuilt_correspondence": post_corr_diag,
        "conditional_correspondence_definition": (
            "correspondence contains the path that formed the final data "
            "system/covariance; post_solve_rebuilt_correspondence is the "
            "immediate DP rebuild on returned geometry"
        ),
        "post_solve_correspondence_exact": bool(exact_final_path),
        "post_solve_visibility_state_exact": True,
        "post_solve_correspondence_tolerance_stable": bool(stable_final_path),
        "post_solve_correspondence_change": float(post_change),
        "post_solve_closure_iterations": int(closure_iterations),
        "final_calibration_stationarity_change": float(
            final_calibration_stationarity_change
        ),
        "calibration_stationarity_tolerance": float(convergence_tol),
        "visibility_inferred": bool(infer_visibility),
        "visibility_energy": {
            "occlusion_penalty": float(visibility_occlusion_penalty),
            "switch_penalty": float(visibility_switch_penalty),
            "soft_prior_penalty": float(visibility_prior_penalty),
            "minimum_visible_fraction": float(visibility_min_fraction),
            "minimum_visible_samples": int(visibility_min_samples),
        },
        "calibration_is_conditional": True,
        "covariance_definition": (
            "conditional_irls_surrogate_curvature_inverse_with_spline_"
            "regularisation_given_final_visibility_partial_correspondence_"
            "calibration_and_robust_weights; not measurement covariance and "
            "not visibility/correspondence/calibration-marginal posterior "
            "covariance"
        ),
        "calibration_requested": calibration_requested,
        "calibration_released": calibration_released,
        "calibration_release_iteration": calibration_release_iteration,
        "correspondence_stable_iterations": correspondence_stable_iterations,
        "correspondence_change_history": np.asarray(correspondence_change_history),
        "calibration_correspondence_stability_tol": float(
            calibration_correspondence_stability_tol
        ),
        "calibration_rollback": False,
        "calibration_observability": calibration_observability,
        "topology_was_inferred": False,
    }
    return GraphResult(
        nodes3d=nodes,
        edge_control_points=controls,
        covariance=covariance,
        status=status,
        diagnostics=diagnostics,
        calibration=calibration,
        reference_view_id=graph.reference_view_id,
        message=message,
    )


def fit_continuous_curve_graph_componentwise(
    graph: GraphSpec,
    **solver_options: Any,
) -> GraphResult:
    """Fit disconnected physical components independently and merge them.

    With fixed per-view calibration, disconnected components share neither
    variables nor equality constraints, so the conditional objective is
    exactly separable.  The merged covariance is block diagonal.  Joint
    calibration is left to the monolithic solver because
    calibration variables are shared across every component.
    """

    if bool(solver_options.get("calibrate", False)) or len(graph.edges) <= 1:
        return fit_continuous_curve_graph(graph, **solver_options)

    parent = list(range(len(graph.edges)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    incident: dict[NodeId, int] = {}
    for edge_index, edge in enumerate(graph.edges):
        for node_id in {edge.start_node_id, edge.end_node_id}:
            if node_id in incident:
                union(edge_index, incident[node_id])
            else:
                incident[node_id] = edge_index

    grouped: dict[int, list[EdgeSpec]] = {}
    for edge_index, edge in enumerate(graph.edges):
        grouped.setdefault(find(edge_index), []).append(edge)
    components = list(grouped.values())
    if len(components) <= 1:
        return fit_continuous_curve_graph(graph, **solver_options)

    share_nodes = bool(solver_options.get("share_nodes", True))
    global_layout = _make_layout(graph, share_nodes)
    global_variable_slices: dict[str, tuple[int, int]] = {}
    for node_id, value in global_layout.node_slices.items():
        global_variable_slices[f"node:{node_id!s}"] = (value.start, value.stop)
    for edge_id, value in global_layout.edge_slices.items():
        global_variable_slices[f"edge:{edge_id!s}"] = (value.start, value.stop)

    covariance = np.zeros((global_layout.size, global_layout.size), dtype=np.float64)
    nodes3d: dict[NodeId, np.ndarray] = {}
    edge_control_points: dict[EdgeId, np.ndarray] = {}
    calibration: dict[ViewId, dict[str, Any]] = {}
    component_summaries = []
    correspondence: dict[Any, Any] = {}
    post_correspondence: dict[Any, Any] = {}
    node_max_gaps: dict[Any, float] = {}
    total_objective = 0.0
    total_constraints = 0
    total_data_rows = 0
    total_matched_points = 0
    max_node_gap = 0.0
    constraint_residual_max = 0.0
    solver_counts = {"symmetric_kkt": 0, "svd_lstsq": 0}

    for component_index, edges in enumerate(components):
        node_ids = {
            node_id
            for edge in edges
            for node_id in (edge.start_node_id, edge.end_node_id)
        }
        subgraph = GraphSpec(
            views=graph.views,
            nodes={
                node_id: node
                for node_id, node in graph.nodes.items()
                if node_id in node_ids
            },
            edges=edges,
            reference_view_id=graph.reference_view_id,
            topology_version=f"{graph.topology_version}:component-{component_index}",
        )
        result = fit_continuous_curve_graph(subgraph, **solver_options)
        component_summaries.append(
            {
                "component_index": component_index,
                "edge_ids": [edge.edge_id for edge in edges],
                "status": result.status,
                "weighted_objective": result.diagnostics.get("weighted_objective"),
                "outer_iterations": result.diagnostics.get("outer_iterations"),
                "n_variables": result.diagnostics.get("n_variables"),
            }
        )
        if result.status not in {"ok", "ok_calibration_rollback"}:
            result.diagnostics["componentwise_solver"] = True
            result.diagnostics["failed_component_index"] = component_index
            result.diagnostics["component_summaries"] = component_summaries
            return result

        nodes3d.update(result.nodes3d)
        edge_control_points.update(result.edge_control_points)
        if not calibration:
            calibration = result.calibration
        local_slices = result.diagnostics.get("variable_slices", {})
        for key, local_bounds in local_slices.items():
            if key not in global_variable_slices:
                continue
            local_start, local_stop = local_bounds
            global_start, global_stop = global_variable_slices[key]
            covariance[global_start:global_stop, global_start:global_stop] = (
                result.covariance[local_start:local_stop, local_start:local_stop]
            )
        # Cross-variable covariance within one component must also be copied.
        keys = [key for key in local_slices if key in global_variable_slices]
        for left_key in keys:
            ls0, ls1 = local_slices[left_key]
            gs0, gs1 = global_variable_slices[left_key]
            for right_key in keys:
                lt0, lt1 = local_slices[right_key]
                gt0, gt1 = global_variable_slices[right_key]
                covariance[gs0:gs1, gt0:gt1] = result.covariance[ls0:ls1, lt0:lt1]

        diagnostics = result.diagnostics
        total_objective += float(diagnostics.get("weighted_objective", 0.0))
        total_constraints += int(diagnostics.get("n_constraints", 0))
        total_data_rows += int(diagnostics.get("n_data_rows", 0))
        total_matched_points += int(diagnostics.get("n_matched_points", 0))
        max_node_gap = max(max_node_gap, float(diagnostics.get("max_node_gap", 0.0)))
        constraint_residual_max = max(
            constraint_residual_max,
            float(diagnostics.get("constraint_residual_max", 0.0)),
        )
        correspondence.update(diagnostics.get("correspondence", {}))
        post_correspondence.update(
            diagnostics.get("post_solve_rebuilt_correspondence", {})
        )
        node_max_gaps.update(diagnostics.get("node_max_gaps", {}))
        counts = diagnostics.get("linear_solver_counts", {})
        for key in solver_counts:
            solver_counts[key] += int(counts.get(key, 0))

    diagnostics = {
        "componentwise_solver": True,
        "componentwise_exact_under_fixed_calibration": True,
        "n_components": len(components),
        "component_summaries": component_summaries,
        "variable_slices": global_variable_slices,
        "n_variables": global_layout.size,
        "n_constraints": total_constraints,
        "n_data_rows": total_data_rows,
        "n_matched_points": total_matched_points,
        "weighted_objective": total_objective,
        "max_node_gap": max_node_gap,
        "node_max_gaps": node_max_gaps,
        "constraint_residual_max": constraint_residual_max,
        "correspondence": correspondence,
        "post_solve_rebuilt_correspondence": post_correspondence,
        "linear_solver_counts": solver_counts,
        "calibration_requested": False,
        "calibration_released": False,
        "calibration_rollback": False,
        "topology_was_inferred": False,
        "covariance_definition": (
            "block_diagonal_merge_of_component_conditional_irls_covariances_"
            "under_fixed_shared_view_geometry"
        ),
    }
    return GraphResult(
        nodes3d=nodes3d,
        edge_control_points=edge_control_points,
        covariance=covariance,
        status="ok",
        diagnostics=diagnostics,
        calibration=calibration,
        reference_view_id=graph.reference_view_id,
        message=(
            "disconnected fixed-calibration components solved independently; "
            "global conditional covariance is block diagonal"
        ),
    )


__all__ = [
    "CalibrationObservation",
    "GraphViewSpec",
    "NodeSpec",
    "EdgeObservation",
    "EdgeSpec",
    "GraphSpec",
    "GraphResult",
    "CorrespondenceResult",
    "make_dual_axis_rotation_matrix",
    "make_rotation_matrix",
    "projection_matrix",
    "project_points",
    "spline_basis",
    "evaluate_edge",
    "monotone_correspondence",
    "monotone_partial_correspondence",
    "fit_continuous_curve_graph",
    "fit_continuous_curve_graph_componentwise",
]
