"""Measured calibration, correlated uncertainty and independent-reference gates."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..core.measurement_covariance import covariance_square_root

SCHEMA = "stem3d-quantitative-calibration-v1"
VIEW_FIELDS = {
    "tilt_deg": "deg",
    "offset_x_px": "px",
    "offset_y_px": "px",
    "affine_00": "dimensionless",
    "affine_01": "dimensionless",
    "affine_10": "dimensionless",
    "affine_11": "dimensionless",
}


def required_parameters(view_ids):
    return {
        "pixel_size_nm": "nm/px",
        "tilt_axis_phi_deg": "deg",
        **{
            f"view:{v}:{name}": unit
            for v in view_ids
            for name, unit in VIEW_FIELDS.items()
        },
    }


def verify_source_record(record, root):
    if not isinstance(record, dict):
        return "MISSING_SOURCE_RECORD"
    if record.get("verification_status") != "verified":
        return "UNVERIFIED_SOURCE_RECORD"
    if record.get("independent_of_target_reconstruction") is not True:
        return "CALIBRATION_TARGET_LEAKAGE"
    if not record.get("path") or not record.get("sha256"):
        return "MISSING_SOURCE_LOCK"
    path = Path(record["path"])
    if not path.is_absolute():
        path = Path(root) / path
    if not path.is_file():
        return "SOURCE_FILE_NOT_FOUND"
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        return "SOURCE_HASH_MISMATCH"
    return None


def validate_quantitative_calibration(
    bundle, view_ids, *, root, input_image_sha256=None
):
    issues = []

    def issue(code, scope):
        issues.append({"code": code, "scope": scope})

    if bundle.get("schema") != SCHEMA:
        issue("UNSUPPORTED_SCHEMA", "schema")
    if bundle.get("status") != "VERIFIED":
        issue("CALIBRATION_NOT_VERIFIED", "status")
    if not bundle.get("dataset_id"):
        issue("MISSING_DATASET_ID", "dataset_id")
    bindings = bundle.get("input_image_sha256", {})
    if set(bindings) != set(map(str, view_ids)) or any(
        not isinstance(v, str)
        or len(v) != 64
        or any(c not in "0123456789abcdef" for c in v)
        for v in bindings.values()
    ):
        issue("MISSING_IMAGE_BINDING", "input_image_sha256")
    if input_image_sha256 is None:
        issue("IMAGE_BINDING_NOT_CHECKED", "input_image_sha256")
    elif bindings != {str(k): v for k, v in input_image_sha256.items()}:
        issue("CALIBRATION_IMAGE_BINDING_MISMATCH", "input_image_sha256")
    if bundle.get("reference_view_id") not in view_ids:
        issue("REFERENCE_VIEW_MISMATCH", "reference_view_id")
    if bundle.get("evidence_kind") not in {"experimental", "synthetic_fixture"}:
        issue("UNKNOWN_EVIDENCE_KIND", "evidence_kind")
    required = required_parameters(view_ids)
    optional = {
        "volume_nm3": "nm^3",
        "burgers_x_nm": "nm",
        "burgers_y_nm": "nm",
        "burgers_z_nm": "nm",
    }
    parameters = bundle.get("parameters", [])
    ids = [row.get("id") for row in parameters]
    if len(set(ids)) != len(ids):
        issue("DUPLICATE_PARAMETER_ID", "parameters")
    by_id = {row.get("id"): row for row in parameters}
    for name in required:
        if name not in by_id:
            issue("MISSING_CALIBRATION_PARAMETER", name)
    sources = bundle.get("source_records", {})

    def check_sources(source_ids, scope):
        if not source_ids:
            issue("MISSING_MEASUREMENT_PROVENANCE", scope)
        for source_id in source_ids or []:
            error = verify_source_record(sources.get(source_id), root)
            if error:
                issue(error, f"{scope}:{source_id}")

    geometry = bundle.get("geometry_model", {})
    if geometry.get("name") != "orthographic_common_inplane_axis":
        issue("UNSUPPORTED_PROJECTION_MODEL", "geometry_model")
    if (
        geometry.get("validated_on_independent_fiducials") is not True
        or geometry.get("coordinate_convention_verified") is not True
    ):
        issue("PROJECTION_MODEL_NOT_INDEPENDENTLY_VALIDATED", "geometry_model")
    residual, limit = (
        geometry.get("maximum_fiducial_residual_px"),
        geometry.get("prefrozen_residual_limit_px"),
    )
    if (
        not isinstance(residual, (int, float))
        or not isinstance(limit, (int, float))
        or not np.isfinite([residual, limit]).all()
        or not 0 <= residual <= limit
        or limit <= 0
    ):
        issue("FIDUCIAL_MODEL_FIT_NOT_ACCEPTED", "geometry_model")
    check_sources(geometry.get("source_ids"), "geometry_model")
    values = []
    for row in parameters:
        name = row.get("id")
        if name not in required and name not in optional:
            issue("UNKNOWN_CALIBRATION_PARAMETER", str(name))
        if row.get("unit") != {**required, **optional}.get(name):
            issue("PARAMETER_UNIT_MISMATCH", str(name))
        value = row.get("value")
        valid = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and np.isfinite(value)
        )
        if not valid:
            issue("MISSING_FINITE_PARAMETER_VALUE", str(name))
        elif name in {"pixel_size_nm", "volume_nm3"} and value <= 0:
            issue("NONPOSITIVE_MEASUREMENT", str(name))
        values.append(value if valid else np.nan)
        check_sources(row.get("source_ids"), str(name))
    uncertainty = bundle.get("uncertainty", {})
    if uncertainty.get("parameter_ids") != ids:
        issue("COVARIANCE_PARAMETER_ORDER_MISMATCH", "uncertainty")
    if uncertainty.get("distribution") != "joint_gaussian":
        issue("UNKNOWN_UNCERTAINTY_MODEL", "uncertainty")
    check_sources(uncertainty.get("source_ids"), "uncertainty")
    covariance = None
    try:
        covariance = np.asarray(uncertainty.get("covariance"), float)
        if (
            covariance.shape != (len(ids), len(ids))
            or not np.isfinite(covariance).all()
        ):
            issue("MISSING_FINITE_COVARIANCE", "uncertainty")
            covariance = None
        else:
            covariance_square_root(covariance)
            exact = uncertainty.get("zero_variance_justification", {})
            for i, name in enumerate(ids):
                if covariance[i, i] == 0:
                    check_sources(exact.get(name), f"exact_parameter:{name}")
    except (ValueError, TypeError, np.linalg.LinAlgError):
        issue("INVALID_COVARIANCE", "uncertainty")
    localization = bundle.get("localization", {})
    if localization.get("model") != "gaussian_source_arclength":
        issue("UNKNOWN_LOCALIZATION_MODEL", "localization")
    if localization.get("cross_view_independent_after_calibration") is not True:
        issue("UNSPECIFIED_CROSS_VIEW_NOISE_MODEL", "localization")
    for v in view_ids:
        row = localization.get("views", {}).get(str(v), {})
        for key in ("sigma_x_px", "sigma_y_px", "correlation_length_px"):
            value = row.get(key)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not np.isfinite(value)
                or value <= 0
            ):
                issue("MISSING_LOCALIZATION_MEASUREMENT", f"{v}:{key}")
        rho = row.get("rho_xy")
        if not isinstance(rho, (int, float)) or not np.isfinite(rho) or abs(rho) > 1:
            issue("INVALID_XY_CORRELATION", str(v))
        check_sources(row.get("source_ids"), f"localization:{v}")
    if np.isfinite(values).all() and required.keys() <= by_id.keys():
        for v in view_ids:
            a = np.array(
                [
                    [by_id[f"view:{v}:affine_{i}{j}"]["value"] for j in range(2)]
                    for i in range(2)
                ]
            )
            if abs(np.linalg.det(a)) < 1e-12:
                issue("SINGULAR_AFFINE", str(v))
    b_ids = {f"burgers_{axis}_nm" for axis in "xyz"}
    if b_ids & by_id.keys() and not b_ids <= by_id.keys():
        issue("INCOMPLETE_BURGERS_VECTOR", "parameters")
    return {
        "schema": "quantitative-calibration-readiness-v1",
        "status": "READY" if not issues else "NOT_READY",
        "issues": issues,
        "evidence_kind": bundle.get("evidence_kind"),
        "experimental_calibration_permitted": not issues
        and bundle.get("evidence_kind") == "experimental",
        "parameter_ids": ids,
        "n_parameters": len(ids),
        "covariance_semantics": "joint measurement covariance; absence is never replaced by zero",
    }


def calibration_template(graph, dataset_id, input_image_sha256=None):
    parameters = [
        {"id": "pixel_size_nm", "unit": "nm/px", "value": None, "source_ids": []},
        {
            "id": "tilt_axis_phi_deg",
            "unit": "deg",
            "value": graph.views[graph.reference_view_id].phi_deg,
            "source_ids": [],
        },
    ]
    for v, view in graph.views.items():
        values = {
            "tilt_deg": view.tilt_deg,
            "offset_x_px": float(view.offset[0]),
            "offset_y_px": float(view.offset[1]),
            **{
                f"affine_{i}{j}": float(view.affine[i, j])
                for i in range(2)
                for j in range(2)
            },
        }
        parameters.extend(
            {
                "id": f"view:{v}:{key}",
                "unit": VIEW_FIELDS[key],
                "value": value,
                "source_ids": [],
            }
            for key, value in values.items()
        )
    return {
        "schema": SCHEMA,
        "status": "DRAFT",
        "dataset_id": dataset_id,
        "reference_view_id": graph.reference_view_id,
        "input_image_sha256": (
            {}
            if input_image_sha256 is None
            else {str(k): v for k, v in input_image_sha256.items()}
        ),
        "evidence_kind": "experimental",
        "parameters": parameters,
        "source_records": {},
        "geometry_model": {
            "name": "orthographic_common_inplane_axis",
            "validated_on_independent_fiducials": None,
            "coordinate_convention_verified": None,
            "maximum_fiducial_residual_px": None,
            "prefrozen_residual_limit_px": None,
            "source_ids": [],
        },
        "uncertainty": {
            "parameter_ids": [r["id"] for r in parameters],
            "distribution": "joint_gaussian",
            "covariance": None,
            "source_ids": [],
            "zero_variance_justification": {},
        },
        "localization": {
            "model": "gaussian_source_arclength",
            "cross_view_independent_after_calibration": None,
            "views": {
                str(v): {
                    "sigma_x_px": None,
                    "sigma_y_px": None,
                    "rho_xy": None,
                    "correlation_length_px": None,
                    "source_ids": [],
                }
                for v in graph.views
            },
        },
        "nominal_values_warning": "existing graph values are unverified initialization values, not measured calibration",
        "material_context": {
            "complete_roi_inventory_verified": False,
            "volume_evidence_available": False,
            "burgers_evidence_available": False,
        },
    }


def validate_independent_reference(
    manifest, *, root, development_dataset_ids, development_registry=None
):
    issues = []

    def add(code):
        issues.append(code)

    if manifest.get("schema") != "stem3d-independent-quantitative-validation-v1":
        add("INVALID_INDEPENDENT_SCHEMA")
    if manifest.get("status") != "FROZEN":
        add("INDEPENDENT_DATA_NOT_FROZEN")
    if not manifest.get("dataset_id"):
        add("MISSING_INDEPENDENT_DATASET_ID")
    elif manifest["dataset_id"] in development_dataset_ids:
        add("DEVELOPMENT_DATA_REUSED_AS_INDEPENDENT")
    if manifest.get("used_for_development") is not False:
        add("INDEPENDENT_DATA_USAGE_UNVERIFIED")
    if manifest.get("selection_before_reconstruction") is not True:
        add("OUTCOME_SELECTED_VALIDATION")
    if manifest.get("reference_kind") not in {
        "independent_3d_measurement",
        "synthetic_known_truth",
        "expert_2d_only",
    }:
        add("UNKNOWN_REFERENCE_KIND")
    if manifest.get("statistical_unit") != "physical_object":
        add("PSEUDOREPLICATION_RISK")
    for name in (
        "acquisition_record",
        "reference_record",
        "method_freeze_record",
        "split_record",
    ):
        error = verify_source_record(manifest.get(name), root)
        if error:
            add(f"{name}:{error}")
    raw_records = manifest.get("raw_input_records", [])
    raw_hashes = []
    if not raw_records:
        add("MISSING_INDEPENDENT_RAW_INPUT_LOCKS")
    for record in raw_records:
        error = verify_source_record(record, root)
        if error:
            add(f"raw_input:{error}")
        if record.get("sha256"):
            raw_hashes.append(record["sha256"])
    if not manifest.get("specimen_id"):
        add("MISSING_SPECIMEN_IDENTITY")
    physical_ids = [r.get("physical_object_id") for r in manifest.get("objects", [])]
    if any(not value for value in physical_ids) or len(physical_ids) != len(
        set(physical_ids)
    ):
        add("MISSING_OR_DUPLICATE_PHYSICAL_OBJECT_IDENTITY")
    registry = development_registry or {}
    if registry.get("identity_audit_complete") is not True:
        add("DEVELOPMENT_IDENTITY_REGISTRY_NOT_COMPLETE")
    if set(raw_hashes) & set(registry.get("raw_input_sha256", [])):
        add("DEVELOPMENT_RAW_CONTENT_REUSED")
    if manifest.get("specimen_id") in registry.get("specimen_ids", []):
        add("DEVELOPMENT_SPECIMEN_REUSED")
    if set(physical_ids) & set(registry.get("physical_object_ids", [])):
        add("DEVELOPMENT_PHYSICAL_OBJECT_REUSED")
    if verify_source_record(manifest.get("split_record"), root) is None:
        import json

        split_path = Path(manifest["split_record"]["path"])
        if not split_path.is_absolute():
            split_path = Path(root) / split_path
        expected = {
            "dataset_id": manifest.get("dataset_id"),
            "specimen_id": manifest.get("specimen_id"),
            "raw_input_sha256": sorted(raw_hashes),
            "physical_object_ids": sorted(x for x in physical_ids if x),
            "used_for_development": False,
            "selection_before_reconstruction": True,
        }
        try:
            split = json.loads(split_path.read_text(encoding="utf-8"))
            if any(split.get(k) != value for k, value in expected.items()):
                add("SPLIT_RECORD_IDENTITY_MISMATCH")
        except (ValueError, OSError):
            add("INVALID_SPLIT_RECORD_CONTENT")
    if manifest.get("reference_units") != "nm":
        add("REFERENCE_UNITS_UNVERIFIED")
    transform = manifest.get("reference_to_reconstruction_transform")
    try:
        t = np.asarray(transform, float)
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(t[:3, :3]) < 0
        ):
            add("INVALID_REFERENCE_FRAME_TRANSFORM")
    except (TypeError, ValueError):
        add("INVALID_REFERENCE_FRAME_TRANSFORM")
    if manifest.get("registration_uses_target_reconstruction") is not False:
        add("TARGET_REGISTRATION_LEAKAGE")
    if not manifest.get("objects"):
        add("NO_INDEPENDENT_OBJECTS")
    ids = [r.get("object_id") for r in manifest.get("objects", [])]
    if len(ids) != len(set(ids)) or any(not x for x in ids):
        add("INVALID_INDEPENDENT_OBJECT_IDS")
    references = [
        r.get("reference_object_id", r.get("object_id"))
        for r in manifest.get("objects", [])
    ]
    if len(references) != len(set(references)):
        add("DUPLICATE_REFERENCE_OBJECT")
    limits = manifest.get("prefrozen_limits", {})
    for key in ("symmetric_rmse_nm_max", "symmetric_hd95_nm_max"):
        value = limits.get(key)
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            add("MISSING_PREFROZEN_ACCURACY_LIMIT")
    count = limits.get("minimum_physical_objects")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        add("MISSING_OBJECT_COUNT_GATE")
    failure = limits.get("maximum_failure_fraction")
    if (
        not isinstance(failure, (int, float))
        or not np.isfinite(failure)
        or not 0 <= failure <= 1
    ):
        add("INVALID_FAILURE_RATE_GATE")
    if manifest.get("reference_kind") == "expert_2d_only":
        add("TWO_DIMENSIONAL_REFERENCE_ONLY")
    return {
        "status": "READY" if not issues else "NOT_READY",
        "issues": issues,
        "absolute_3d_accuracy_permitted": False,
        "independent_3d_reference_available": not issues
        and manifest.get("reference_kind") == "independent_3d_measurement",
        "synthetic_validation_only": manifest.get("reference_kind")
        == "synthetic_known_truth",
        "reference_kind": manifest.get("reference_kind"),
    }


def independent_reference_template():
    return {
        "schema": "stem3d-independent-quantitative-validation-v1",
        "status": "DRAFT",
        "dataset_id": None,
        "specimen_id": None,
        "raw_input_records": [],
        "used_for_development": None,
        "selection_before_reconstruction": None,
        "reference_kind": None,
        "statistical_unit": "physical_object",
        "acquisition_record": None,
        "reference_record": None,
        "method_freeze_record": None,
        "split_record": None,
        "reference_units": "nm",
        "reference_to_reconstruction_transform": None,
        "registration_uses_target_reconstruction": None,
        "objects": [],
        "prefrozen_limits": {
            "symmetric_rmse_nm_max": None,
            "symmetric_hd95_nm_max": None,
            "minimum_physical_objects": None,
            "maximum_failure_fraction": None,
        },
        "required_object_fields": [
            "object_id",
            "reference_object_id",
            "physical_object_id",
        ],
        "reference_error_distribution": None,
        "reference_propagation_draws": 128,
        "reference_model_validation_record": None,
        "reference_file_schema": {
            "units": "nm",
            "objects": [
                {
                    "object_id": None,
                    "curve_nm": None,
                    "standard_uncertainty_nm": None,
                    "periodic": None,
                    "joint_reference_registration_covariance": None,
                }
            ],
        },
        "claim_boundary": "2-D expert annotation or same-cohort LOVO does not establish independent absolute 3-D accuracy",
    }
