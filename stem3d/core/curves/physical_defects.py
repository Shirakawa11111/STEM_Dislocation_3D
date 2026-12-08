"""Physical-integrity contract for crystallographic dislocation benchmarks.

The reconstruction solver operates on continuous curves and image evidence.
This module is separate from the solver: it decides whether a known-truth
synthetic network has enough crystallographic and specimen metadata to be
called a *materials-informed* dislocation benchmark rather than a purely
geometric curve phantom.

Schema ``stem3d-physical-defect-benchmark-v2`` uses sample-frame coordinates in
nanometres. ``orientation_crystal_to_sample`` maps a crystal-frame vector into
the sample frame. Burgers vectors are stored in lattice-coordinate units, so a
bcc perfect dislocation is represented by e.g. ``[0.5, 0.5, 0.5]``.

The checks are necessary conditions for physical consistency; they do not test
mechanical equilibrium, dislocation-dynamics realism, or dynamical-diffraction
fidelity.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PHYSICAL_SCHEMA = "stem3d-physical-defect-benchmark-v2"
GEOMETRY_SCHEMA = "stem3d-complex-defect-phantom-v1"


def _finite_array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be finite with shape {shape}")
    return array


def _unit(value: Sequence[float], label: str) -> np.ndarray:
    array = _finite_array(value, (3,), label)
    norm = float(np.linalg.norm(array))
    if norm <= 1.0e-12:
        raise ValueError(f"{label} must be non-zero")
    return array / norm


def _miller_family(value: Sequence[float]) -> str:
    array = np.abs(_finite_array(value, (3,), "Miller index"))
    nonzero = array[array > 1.0e-9]
    if nonzero.size == 0:
        return "{000}"
    scaled = array / float(np.min(nonzero))
    rounded = np.rint(scaled).astype(int)
    if not np.allclose(scaled, rounded, atol=1.0e-6):
        return "non-integer"
    key = tuple(sorted(int(item) for item in rounded))
    return {
        (0, 1, 1): "{110}",
        (1, 1, 2): "{112}",
        (1, 2, 3): "{123}",
        (0, 0, 1): "{100}",
    }.get(key, "{" + "".join(str(item) for item in key) + "}")


def _burgers_family(value: Sequence[float]) -> str:
    array = np.sort(np.abs(_finite_array(value, (3,), "Burgers vector")))
    if np.allclose(array, (0.5, 0.5, 0.5), atol=1.0e-8):
        return "1/2<111>"
    if np.allclose(array, (0.0, 0.0, 1.0), atol=1.0e-8):
        return "<100>"
    return "other"


@dataclass(frozen=True)
class PhysicalValidationConfig:
    plane_tolerance_nm: float = 0.05
    node_tolerance_nm: float = 0.05
    boundary_tolerance_nm: float = 0.10
    burgers_conservation_tolerance_lattice: float = 1.0e-8
    orthogonality_tolerance: float = 1.0e-8
    g_dot_b_visibility_tolerance: float = 1.0e-8
    projected_fov_policy: str = "ignore"
    projected_fov_tolerance_nm: float = 0.10

    def __post_init__(self) -> None:
        if (
            min(
                self.plane_tolerance_nm,
                self.node_tolerance_nm,
                self.boundary_tolerance_nm,
                self.burgers_conservation_tolerance_lattice,
                self.orthogonality_tolerance,
                self.g_dot_b_visibility_tolerance,
                self.projected_fov_tolerance_nm,
            )
            < 0.0
        ):
            raise ValueError("physical-validation tolerances must be nonnegative")
        if self.projected_fov_policy not in {"ignore", "warn", "error"}:
            raise ValueError("projected_fov_policy must be ignore, warn, or error")


@dataclass(frozen=True)
class PhysicalIssue:
    code: str
    severity: str
    scope: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "scope": self.scope,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class EdgePhysicalAudit:
    edge_id: str
    status: str
    physical_role: str
    burgers_family: str
    burgers_vector_lattice: tuple[float, float, float]
    burgers_magnitude_nm: float
    slip_plane_family: str
    burgers_plane_dot: float
    maximum_plane_residual_nm: float
    inside_specimen: bool
    g_dot_b: float
    predicted_visible: bool
    g_dot_b_by_view: Mapping[str, float]
    visibility_by_view: Mapping[str, bool]
    screw_fraction: float
    edge_fraction: float
    mixed_fraction: float
    projected_inside_fov_by_view: Mapping[str, bool] = field(default_factory=dict)
    minimum_projected_fov_margin_nm: float = math.nan

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "status": self.status,
            "physical_role": self.physical_role,
            "burgers_family": self.burgers_family,
            "burgers_vector_lattice": list(self.burgers_vector_lattice),
            "burgers_magnitude_nm": self.burgers_magnitude_nm,
            "slip_plane_family": self.slip_plane_family,
            "burgers_plane_dot": self.burgers_plane_dot,
            "maximum_plane_residual_nm": self.maximum_plane_residual_nm,
            "inside_specimen": self.inside_specimen,
            "g_dot_b": self.g_dot_b,
            "predicted_visible": self.predicted_visible,
            "g_dot_b_by_view": dict(self.g_dot_b_by_view),
            "visibility_by_view": dict(self.visibility_by_view),
            "projected_inside_fov_by_view": dict(self.projected_inside_fov_by_view),
            "minimum_projected_fov_margin_nm": (self.minimum_projected_fov_margin_nm),
            "line_character_fraction": {
                "screw": self.screw_fraction,
                "edge": self.edge_fraction,
                "mixed": self.mixed_fraction,
            },
        }


@dataclass(frozen=True)
class NodePhysicalAudit:
    node_id: str
    kind: str
    status: str
    incident_edge_ids: tuple[str, ...]
    maximum_endpoint_gap_nm: float
    burgers_residual_lattice: tuple[float, float, float]
    burgers_residual_norm_lattice: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "status": self.status,
            "incident_edge_ids": list(self.incident_edge_ids),
            "maximum_endpoint_gap_nm": self.maximum_endpoint_gap_nm,
            "burgers_residual_lattice": list(self.burgers_residual_lattice),
            "burgers_residual_norm_lattice": self.burgers_residual_norm_lattice,
        }


@dataclass(frozen=True)
class PhysicalDefectAudit:
    schema: str
    status: str
    material: str
    n_edges: int
    n_nodes: int
    edge_audits: tuple[EdgePhysicalAudit, ...]
    node_audits: tuple[NodePhysicalAudit, ...]
    issues: tuple[PhysicalIssue, ...]
    claim_boundary: str

    @property
    def n_errors(self) -> int:
        return sum(item.severity == "ERROR" for item in self.issues)

    @property
    def n_warnings(self) -> int:
        return sum(item.severity == "WARN" for item in self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "stem3d-physical-defect-audit-v1",
            "input_schema": self.schema,
            "status": self.status,
            "material": self.material,
            "n_edges": self.n_edges,
            "n_nodes": self.n_nodes,
            "n_errors": self.n_errors,
            "n_warnings": self.n_warnings,
            "edge_audits": [item.to_dict() for item in self.edge_audits],
            "node_audits": [item.to_dict() for item in self.node_audits],
            "issues": [item.to_dict() for item in self.issues],
            "claim_boundary": self.claim_boundary,
        }


def _line_character(
    controls_sample_nm: np.ndarray,
    burgers_sample_nm: np.ndarray,
) -> tuple[float, float, float]:
    segments = np.diff(controls_sample_nm, axis=0)
    norms = np.linalg.norm(segments, axis=1)
    valid = norms > 1.0e-12
    if not np.any(valid):
        return 0.0, 0.0, 1.0
    tangents = segments[valid] / norms[valid, None]
    burgers_norm = float(np.linalg.norm(burgers_sample_nm))
    if burgers_norm <= 1.0e-12:
        return 0.0, 0.0, 1.0
    b_hat = burgers_sample_nm / burgers_norm
    cosine = np.abs(tangents @ b_hat)
    screw = cosine >= math.cos(math.radians(15.0))
    edge = cosine <= math.sin(math.radians(15.0))
    mixed = ~(screw | edge)
    weights = norms[valid]
    total = float(np.sum(weights))
    return (
        float(np.sum(weights[screw]) / total),
        float(np.sum(weights[edge]) / total),
        float(np.sum(weights[mixed]) / total),
    )


def _maximum_pairwise_gap(points: Sequence[np.ndarray]) -> float:
    if len(points) < 2:
        return 0.0
    array = np.asarray(points, dtype=np.float64)
    delta = array[:, None, :] - array[None, :, :]
    return float(np.max(np.linalg.norm(delta, axis=2)))


def _rotation_about_axis(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    angle = math.radians(float(angle_deg))
    x, y, z = axis
    cross = np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )
    return (
        np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)
    )


def _detector_basis(
    beam: np.ndarray,
    tilt_axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    detector_x = tilt_axis - float(tilt_axis @ beam) * beam
    norm = float(np.linalg.norm(detector_x))
    if norm <= 1.0e-10:
        fallback = np.array((1.0, 0.0, 0.0))
        if abs(float(fallback @ beam)) > 0.9:
            fallback = np.array((0.0, 1.0, 0.0))
        detector_x = fallback - float(fallback @ beam) * beam
        norm = float(np.linalg.norm(detector_x))
    detector_x /= norm
    detector_y = np.cross(beam, detector_x)
    detector_y /= np.linalg.norm(detector_y)
    return detector_x, detector_y


def _geometry_only_audit(payload: Mapping[str, Any]) -> PhysicalDefectAudit:
    edges = tuple(payload.get("edges", ()))
    nodes = tuple(payload.get("nodes", ()))
    issue = PhysicalIssue(
        code="GEOMETRY_ONLY_SCHEMA",
        severity="WARN",
        scope="dataset",
        message=(
            "The input defines 3-D curve geometry but no crystallographic, "
            "specimen-boundary, Burgers-vector or diffraction-visibility contract."
        ),
        details={
            "required_upgrade": PHYSICAL_SCHEMA,
            "permitted_claim": "geometry-controlled known-truth benchmark",
        },
    )
    return PhysicalDefectAudit(
        schema=str(payload.get("schema", "unknown")),
        status="GEOMETRY_ONLY",
        material="unverified",
        n_edges=len(edges),
        n_nodes=len(nodes),
        edge_audits=(),
        node_audits=(),
        issues=(issue,),
        claim_boundary=(
            "Suitable for numerical geometry/association tests only; not a "
            "crystallographically or diffraction-physically validated dislocation model."
        ),
    )


def validate_physical_defect_config(
    source: str | Path | Mapping[str, Any],
    *,
    config: PhysicalValidationConfig = PhysicalValidationConfig(),
) -> PhysicalDefectAudit:
    """Validate a physical-defect configuration and return an auditable report."""

    if isinstance(source, Mapping):
        payload = dict(source)
    else:
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
    schema = str(payload.get("schema", "unknown"))
    if schema == GEOMETRY_SCHEMA:
        return _geometry_only_audit(payload)
    if schema != PHYSICAL_SCHEMA:
        return PhysicalDefectAudit(
            schema=schema,
            status="UNSUPPORTED_SCHEMA",
            material="unknown",
            n_edges=len(payload.get("edges", ())),
            n_nodes=len(payload.get("nodes", ())),
            edge_audits=(),
            node_audits=(),
            issues=(
                PhysicalIssue(
                    "UNSUPPORTED_SCHEMA",
                    "ERROR",
                    "dataset",
                    f"Expected {PHYSICAL_SCHEMA!r}; received {schema!r}.",
                ),
            ),
            claim_boundary="No physical claim is permitted for an unsupported schema.",
        )

    issues: list[PhysicalIssue] = []
    material = dict(payload.get("material", {}))
    specimen = dict(payload.get("specimen", {}))
    imaging = dict(payload.get("imaging", {}))
    if str(material.get("crystal_structure", "")).lower() != "bcc":
        issues.append(
            PhysicalIssue(
                "UNSUPPORTED_CRYSTAL_STRUCTURE",
                "ERROR",
                "material",
                "The frozen physical pilot currently validates bcc networks only.",
            )
        )
    lattice = float(material.get("lattice_parameter_nm", math.nan))
    if not math.isfinite(lattice) or lattice <= 0.0:
        issues.append(
            PhysicalIssue(
                "INVALID_LATTICE_PARAMETER",
                "ERROR",
                "material",
                "lattice_parameter_nm must be positive and finite.",
            )
        )
        lattice = 1.0
    orientation = np.asarray(
        material.get("orientation_crystal_to_sample", np.full((3, 3), np.nan)),
        dtype=np.float64,
    )
    if orientation.shape != (3, 3) or not np.all(np.isfinite(orientation)):
        issues.append(
            PhysicalIssue(
                "INVALID_ORIENTATION",
                "ERROR",
                "material",
                "orientation_crystal_to_sample must be a finite 3x3 rotation.",
            )
        )
        orientation = np.eye(3)
    else:
        orthogonality = float(np.linalg.norm(orientation.T @ orientation - np.eye(3)))
        determinant = float(np.linalg.det(orientation))
        if (
            orthogonality > config.orthogonality_tolerance
            or abs(determinant - 1.0) > config.orthogonality_tolerance
        ):
            issues.append(
                PhysicalIssue(
                    "NON_ROTATION_ORIENTATION",
                    "ERROR",
                    "material",
                    "orientation_crystal_to_sample is not a proper rotation.",
                    {"orthogonality_error": orthogonality, "determinant": determinant},
                )
            )

    thickness = float(specimen.get("thickness_nm", math.nan))
    fov = np.asarray(specimen.get("fov_xy_nm", (math.nan, math.nan)), dtype=np.float64)
    if not math.isfinite(thickness) or thickness <= 0.0:
        issues.append(
            PhysicalIssue(
                "INVALID_THICKNESS",
                "ERROR",
                "specimen",
                "specimen thickness_nm must be positive and finite.",
            )
        )
        thickness = 0.0
    if fov.shape != (2,) or not np.all(np.isfinite(fov)) or np.any(fov <= 0.0):
        issues.append(
            PhysicalIssue(
                "INVALID_FOV",
                "ERROR",
                "specimen",
                "specimen fov_xy_nm must contain two positive finite values.",
            )
        )
        fov = np.zeros(2)
    detector_fov = np.asarray(
        imaging.get("detector_fov_xy_nm", fov),
        dtype=np.float64,
    )
    if (
        detector_fov.shape != (2,)
        or not np.all(np.isfinite(detector_fov))
        or np.any(detector_fov <= 0.0)
    ):
        issues.append(
            PhysicalIssue(
                "INVALID_DETECTOR_FOV",
                "ERROR",
                "imaging",
                "detector_fov_xy_nm must contain two positive finite values.",
            )
        )
        detector_fov = fov.copy()
    beam = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    tilt_axis = np.array((1.0, 0.0, 0.0), dtype=np.float64)
    try:
        _unit(specimen.get("surface_normal_sample", (0, 0, 0)), "surface normal")
        beam = _unit(imaging.get("beam_direction_sample", (0, 0, 0)), "beam direction")
        tilt_axis = _unit(imaging.get("tilt_axis_sample", (0, 0, 0)), "tilt axis")
        if abs(float(beam @ tilt_axis)) > 1.0e-6:
            issues.append(
                PhysicalIssue(
                    "NON_TRANSVERSE_TILT_AXIS",
                    "WARN",
                    "imaging",
                    "The nominal tilt axis is not perpendicular to the incident beam.",
                    {"beam_dot_axis": float(beam @ tilt_axis)},
                )
            )
    except ValueError as exc:
        issues.append(
            PhysicalIssue(
                "INVALID_IMAGING_DIRECTION",
                "ERROR",
                "imaging",
                str(exc),
            )
        )
    g_vector = np.asarray(
        imaging.get("diffraction_vector_crystal", (math.nan,) * 3),
        dtype=np.float64,
    )
    if g_vector.shape != (3,) or not np.all(np.isfinite(g_vector)):
        issues.append(
            PhysicalIssue(
                "MISSING_DIFFRACTION_VECTOR",
                "WARN",
                "imaging",
                "A finite diffraction_vector_crystal is required for g·b visibility audit.",
            )
        )
        g_vector = np.zeros(3)
    raw_views = tuple(imaging.get("views", ()))
    view_diffraction_vectors: dict[str, np.ndarray] = {}
    view_tilts: dict[str, float] = {}
    if len(raw_views) < 2:
        issues.append(
            PhysicalIssue(
                "INSUFFICIENT_PHYSICAL_VIEWS",
                "ERROR",
                "imaging",
                "A multiview physical benchmark requires at least two views.",
            )
        )
    for raw_view in raw_views:
        view_id = str(raw_view.get("id"))
        if view_id in view_diffraction_vectors:
            issues.append(
                PhysicalIssue(
                    "DUPLICATE_VIEW_ID",
                    "ERROR",
                    f"view:{view_id}",
                    "Physical view identifiers must be unique.",
                )
            )
        tilt = float(raw_view.get("tilt_deg", math.nan))
        if not math.isfinite(tilt):
            issues.append(
                PhysicalIssue(
                    "INVALID_VIEW_TILT",
                    "ERROR",
                    f"view:{view_id}",
                    "Each physical view requires a finite tilt_deg.",
                )
            )
        else:
            view_tilts[view_id] = tilt
        candidate = np.asarray(
            raw_view.get("diffraction_vector_crystal", g_vector),
            dtype=np.float64,
        )
        if candidate.shape != (3,) or not np.all(np.isfinite(candidate)):
            issues.append(
                PhysicalIssue(
                    "INVALID_VIEW_DIFFRACTION_VECTOR",
                    "ERROR",
                    f"view:{view_id}",
                    "Per-view diffraction_vector_crystal must be a finite 3-vector.",
                )
            )
            candidate = g_vector.copy()
        view_diffraction_vectors[view_id] = candidate

    raw_nodes = {str(item["id"]): dict(item) for item in payload.get("nodes", ())}
    raw_edges = {str(item["id"]): dict(item) for item in payload.get("edges", ())}
    edge_audits: list[EdgePhysicalAudit] = []
    endpoint_positions: dict[str, list[np.ndarray]] = {key: [] for key in raw_nodes}
    incident_edges: dict[str, list[str]] = {key: [] for key in raw_nodes}
    burgers_by_edge: dict[str, np.ndarray] = {}

    for edge_id, edge in raw_edges.items():
        scope = f"edge:{edge_id}"
        controls = np.asarray(edge.get("controls_nm", ()), dtype=np.float64)
        if controls.ndim != 2 or controls.shape[1:] != (3,) or len(controls) < 4:
            issues.append(
                PhysicalIssue(
                    "INVALID_CONTROLS",
                    "ERROR",
                    scope,
                    "controls_nm must have shape (N>=4,3).",
                )
            )
            continue
        b_lattice = np.asarray(edge.get("burgers_vector_lattice", ()), dtype=np.float64)
        normal = np.asarray(edge.get("slip_plane_normal_miller", ()), dtype=np.float64)
        if b_lattice.shape != (3,) or not np.all(np.isfinite(b_lattice)):
            issues.append(
                PhysicalIssue(
                    "MISSING_BURGERS_VECTOR",
                    "ERROR",
                    scope,
                    "burgers_vector_lattice must be a finite 3-vector.",
                )
            )
            continue
        try:
            normal_hat = _unit(normal, "slip-plane normal")
        except ValueError as exc:
            issues.append(
                PhysicalIssue(
                    "INVALID_SLIP_PLANE",
                    "ERROR",
                    scope,
                    str(exc),
                )
            )
            continue
        burgers_by_edge[edge_id] = b_lattice
        b_family = _burgers_family(b_lattice)
        plane_family = _miller_family(normal)
        role = str(edge.get("physical_role", "unverified"))
        if float(np.linalg.norm(b_lattice)) <= 1.0e-12:
            issues.append(
                PhysicalIssue(
                    "ZERO_BURGERS_VECTOR",
                    "ERROR",
                    scope,
                    "A physical dislocation edge requires a non-zero Burgers vector.",
                )
            )
        if role not in {"glissile", "junction_product"}:
            issues.append(
                PhysicalIssue(
                    "UNSUPPORTED_PHYSICAL_ROLE",
                    "ERROR",
                    scope,
                    "physical_role must be glissile or junction_product in v2.",
                    {"physical_role": role},
                )
            )
        if role == "glissile" and b_family != "1/2<111>":
            issues.append(
                PhysicalIssue(
                    "NON_BCC_GLISSILE_BURGERS",
                    "ERROR",
                    scope,
                    "A bcc-Mo glissile edge must use a 1/2<111> Burgers vector.",
                    {"burgers_family": b_family},
                )
            )
        if role == "glissile" and plane_family not in {"{110}", "{112}", "{123}"}:
            issues.append(
                PhysicalIssue(
                    "NON_BCC_SLIP_PLANE",
                    "ERROR",
                    scope,
                    "A bcc-Mo glissile edge must use a {110}, {112}, or {123} plane.",
                    {"slip_plane_family": plane_family},
                )
            )
        if role == "junction_product" and b_family != "<100>":
            issues.append(
                PhysicalIssue(
                    "UNSUPPORTED_JUNCTION_PRODUCT",
                    "WARN",
                    scope,
                    "The frozen bcc-Mo pilot expects an a<100> junction product.",
                    {"burgers_family": b_family},
                )
            )
        b_dot_n = float(b_lattice @ normal)
        if abs(b_dot_n) > config.burgers_conservation_tolerance_lattice:
            issues.append(
                PhysicalIssue(
                    "BURGERS_NOT_IN_SLIP_PLANE",
                    "ERROR",
                    scope,
                    "The Burgers vector is not contained in the declared slip plane.",
                    {"b_dot_n": b_dot_n},
                )
            )
        controls_crystal = controls @ orientation
        plane_residual = np.abs((controls_crystal - controls_crystal[0]) @ normal_hat)
        max_plane = float(np.max(plane_residual))
        if max_plane > config.plane_tolerance_nm:
            issues.append(
                PhysicalIssue(
                    "NON_PLANAR_EDGE",
                    "ERROR",
                    scope,
                    "Control points leave the declared crystallographic plane.",
                    {"maximum_plane_residual_nm": max_plane},
                )
            )
        inside = bool(
            np.all(
                np.abs(controls[:, 0]) <= 0.5 * fov[0] + config.boundary_tolerance_nm
            )
            and np.all(
                np.abs(controls[:, 1]) <= 0.5 * fov[1] + config.boundary_tolerance_nm
            )
            and np.all(
                np.abs(controls[:, 2]) <= 0.5 * thickness + config.boundary_tolerance_nm
            )
        )
        if not inside:
            issues.append(
                PhysicalIssue(
                    "OUTSIDE_SPECIMEN",
                    "ERROR",
                    scope,
                    "At least one control point lies outside the declared FOV/thickness.",
                )
            )
        start = str(edge.get("start"))
        end = str(edge.get("end"))
        if start not in raw_nodes or end not in raw_nodes:
            issues.append(
                PhysicalIssue(
                    "UNKNOWN_ENDPOINT_NODE",
                    "ERROR",
                    scope,
                    "The edge references a node absent from the node table.",
                )
            )
        else:
            endpoint_positions[start].append(controls[0])
            endpoint_positions[end].append(controls[-1])
            incident_edges[start].append(edge_id)
            incident_edges[end].append(edge_id)
        periodic = bool(edge.get("periodic", False))
        if periodic and start != end:
            issues.append(
                PhysicalIssue(
                    "OPEN_PERIODIC_EDGE",
                    "ERROR",
                    scope,
                    "A periodic edge must use the same loop node at both ends.",
                )
            )
        b_sample = orientation @ (lattice * b_lattice)
        screw, edge_fraction, mixed = _line_character(controls, b_sample)
        g_dot_b = float(g_vector @ b_lattice)
        g_dot_b_by_view = {
            view_id: float(candidate @ b_lattice)
            for view_id, candidate in view_diffraction_vectors.items()
        }
        visibility_by_view = {
            view_id: abs(value) > config.g_dot_b_visibility_tolerance
            for view_id, value in g_dot_b_by_view.items()
        }
        projected_inside_fov_by_view: dict[str, bool] = {}
        minimum_projected_margin = math.nan
        if config.projected_fov_policy != "ignore" and np.all(fov > 0.0) and view_tilts:
            from .continuous_curve_graph import evaluate_edge

            parameter = np.linspace(
                0.0,
                1.0,
                401,
                endpoint=not periodic,
            )
            curve = evaluate_edge(
                controls,
                parameter,
                periodic=periodic,
            )
            detector_x, detector_y = _detector_basis(beam, tilt_axis)
            margins = []
            for view_id, tilt in view_tilts.items():
                rotated = (
                    curve
                    @ _rotation_about_axis(
                        tilt_axis,
                        tilt,
                    ).T
                )
                x_coordinate = rotated @ detector_x
                y_coordinate = rotated @ detector_y
                margin = float(
                    min(
                        np.min(0.5 * detector_fov[0] - np.abs(x_coordinate)),
                        np.min(0.5 * detector_fov[1] - np.abs(y_coordinate)),
                    )
                )
                margins.append(margin)
                projected_inside_fov_by_view[view_id] = bool(
                    margin >= -config.projected_fov_tolerance_nm
                )
            minimum_projected_margin = min(margins)
            outside_views = sorted(
                view_id
                for view_id, valid in projected_inside_fov_by_view.items()
                if not valid
            )
            if outside_views:
                issues.append(
                    PhysicalIssue(
                        "PROJECTED_CURVE_OUTSIDE_FOV",
                        ("ERROR" if config.projected_fov_policy == "error" else "WARN"),
                        scope,
                        (
                            "The tilted curve projection leaves the declared "
                            "image field of view."
                        ),
                        {
                            "outside_view_ids": outside_views,
                            "minimum_projected_fov_margin_nm": (
                                minimum_projected_margin
                            ),
                        },
                    )
                )
        local_errors = [
            item for item in issues if item.scope == scope and item.severity == "ERROR"
        ]
        edge_audits.append(
            EdgePhysicalAudit(
                edge_id=edge_id,
                status="PHYSICALLY_ADMISSIBLE"
                if not local_errors
                else "PHYSICALLY_INADMISSIBLE",
                physical_role=role,
                burgers_family=b_family,
                burgers_vector_lattice=tuple(float(item) for item in b_lattice),
                burgers_magnitude_nm=float(np.linalg.norm(b_sample)),
                slip_plane_family=plane_family,
                burgers_plane_dot=b_dot_n,
                maximum_plane_residual_nm=max_plane,
                inside_specimen=inside,
                g_dot_b=g_dot_b,
                predicted_visible=abs(g_dot_b) > config.g_dot_b_visibility_tolerance,
                g_dot_b_by_view=g_dot_b_by_view,
                visibility_by_view=visibility_by_view,
                screw_fraction=screw,
                edge_fraction=edge_fraction,
                mixed_fraction=mixed,
                projected_inside_fov_by_view=projected_inside_fov_by_view,
                minimum_projected_fov_margin_nm=minimum_projected_margin,
            )
        )

    node_audits: list[NodePhysicalAudit] = []
    for node_id, node in raw_nodes.items():
        scope = f"node:{node_id}"
        kind = str(node.get("kind", "unverified"))
        uses = incident_edges.get(node_id, [])
        unique_uses = tuple(dict.fromkeys(uses))
        points = endpoint_positions.get(node_id, [])
        if kind not in {"roi_boundary", "surface_endpoint", "junction", "loop"}:
            issues.append(
                PhysicalIssue(
                    "UNSUPPORTED_NODE_KIND",
                    "ERROR",
                    scope,
                    "Node kind must be roi_boundary, surface_endpoint, junction, or loop.",
                    {"kind": kind},
                )
            )
        if kind == "junction" and len(unique_uses) < 3:
            issues.append(
                PhysicalIssue(
                    "INVALID_JUNCTION_DEGREE",
                    "ERROR",
                    scope,
                    "A physical junction requires at least three distinct incident edges.",
                    {"incident_edge_count": len(unique_uses)},
                )
            )
        maximum_gap = 0.0 if kind == "loop" else _maximum_pairwise_gap(points)
        if maximum_gap > config.node_tolerance_nm:
            issues.append(
                PhysicalIssue(
                    "NODE_ENDPOINT_GAP",
                    "ERROR",
                    scope,
                    "Incident edge endpoints do not share one physical coordinate.",
                    {"maximum_endpoint_gap_nm": maximum_gap},
                )
            )
        if kind == "loop":
            invalid_loop_edges = sorted(
                {
                    edge_id
                    for edge_id in uses
                    if not bool(raw_edges[edge_id].get("periodic", False))
                    or str(raw_edges[edge_id].get("start")) != node_id
                    or str(raw_edges[edge_id].get("end")) != node_id
                }
            )
            if invalid_loop_edges:
                issues.append(
                    PhysicalIssue(
                        "INVALID_LOOP_NODE",
                        "ERROR",
                        scope,
                        "A loop node may only anchor periodic self-loop edges.",
                        {"invalid_edge_ids": invalid_loop_edges},
                    )
                )
        residual = np.zeros(3, dtype=np.float64)
        if kind == "junction":
            for edge_id in uses:
                edge = raw_edges[edge_id]
                b_lattice = burgers_by_edge.get(edge_id, np.zeros(3))
                if str(edge.get("start")) == node_id:
                    residual += b_lattice
                if str(edge.get("end")) == node_id:
                    residual -= b_lattice
            residual_norm = float(np.linalg.norm(residual))
            if residual_norm > config.burgers_conservation_tolerance_lattice:
                issues.append(
                    PhysicalIssue(
                        "JUNCTION_BURGERS_NOT_CONSERVED",
                        "ERROR",
                        scope,
                        "Signed incident Burgers vectors do not sum to zero.",
                        {"residual_lattice": residual.tolist()},
                    )
                )
        else:
            residual_norm = 0.0
        if kind in {"roi_boundary", "surface_endpoint"} and len(points) != 1:
            issues.append(
                PhysicalIssue(
                    "INVALID_TERMINAL_DEGREE",
                    "ERROR",
                    scope,
                    "A boundary terminal must have exactly one incident endpoint.",
                    {"endpoint_count": len(points)},
                )
            )
        if kind == "roi_boundary" and points:
            point = points[0]
            distance = min(
                abs(abs(float(point[0])) - 0.5 * fov[0]),
                abs(abs(float(point[1])) - 0.5 * fov[1]),
            )
            if distance > config.boundary_tolerance_nm:
                issues.append(
                    PhysicalIssue(
                        "ROI_TERMINAL_NOT_ON_BOUNDARY",
                        "ERROR",
                        scope,
                        "The ROI terminal is not on an x/y field boundary.",
                        {"distance_to_boundary_nm": distance},
                    )
                )
        if kind == "surface_endpoint" and points:
            distance = abs(abs(float(points[0][2])) - 0.5 * thickness)
            if distance > config.boundary_tolerance_nm:
                issues.append(
                    PhysicalIssue(
                        "SURFACE_TERMINAL_NOT_ON_SURFACE",
                        "ERROR",
                        scope,
                        "The surface terminal is not on the top/bottom specimen surface.",
                        {"distance_to_surface_nm": distance},
                    )
                )
        local_errors = [
            item for item in issues if item.scope == scope and item.severity == "ERROR"
        ]
        node_audits.append(
            NodePhysicalAudit(
                node_id=node_id,
                kind=kind,
                status="PHYSICALLY_ADMISSIBLE"
                if not local_errors
                else "PHYSICALLY_INADMISSIBLE",
                incident_edge_ids=unique_uses,
                maximum_endpoint_gap_nm=maximum_gap,
                burgers_residual_lattice=tuple(float(item) for item in residual),
                burgers_residual_norm_lattice=residual_norm,
            )
        )

    n_errors = sum(item.severity == "ERROR" for item in issues)
    n_warnings = sum(item.severity == "WARN" for item in issues)
    if n_errors:
        status = "PHYSICALLY_INADMISSIBLE"
    elif n_warnings:
        status = "PHYSICALLY_ADMISSIBLE_WITH_WARNINGS"
    else:
        status = "PHYSICALLY_ADMISSIBLE"
    return PhysicalDefectAudit(
        schema=schema,
        status=status,
        material=str(material.get("name", "unknown")),
        n_edges=len(raw_edges),
        n_nodes=len(raw_nodes),
        edge_audits=tuple(edge_audits),
        node_audits=tuple(node_audits),
        issues=tuple(issues),
        claim_boundary=(
            "Passing this audit establishes crystallographic bookkeeping, "
            "plane/boundary consistency, junction Burgers conservation and a "
            "g·b visibility label. It does not establish mechanical equilibrium, "
            "DDD realism, multislice contrast, or experimental accuracy."
        ),
    )


def save_physical_defect_audit(path: str | Path, audit: PhysicalDefectAudit) -> None:
    Path(path).write_text(
        json.dumps(audit.to_dict(), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


__all__ = [
    "GEOMETRY_SCHEMA",
    "PHYSICAL_SCHEMA",
    "EdgePhysicalAudit",
    "NodePhysicalAudit",
    "PhysicalDefectAudit",
    "PhysicalIssue",
    "PhysicalValidationConfig",
    "save_physical_defect_audit",
    "validate_physical_defect_config",
]
