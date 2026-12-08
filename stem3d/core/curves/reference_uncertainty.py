"""Joint propagation of reference-curve and rigid-registration measurements.

This module evaluates numerical agreement uncertainty. Source qualification,
independent-data eligibility and experimental accuracy decisions belong to the
calling validation workflow.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..measurement_covariance import covariance_square_root


def _array_sha256(array):
    value = np.asarray(array, dtype="<f8", order="C")
    header = json.dumps(
        {"shape": list(value.shape), "dtype": "float64_little_endian"},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(header + b"\n" + value.tobytes(order="C")).hexdigest()


def _agreement_metrics(reference, predicted, predicted_tree):
    residual = np.concatenate(
        (
            cKDTree(reference).query(predicted)[0],
            predicted_tree.query(reference)[0],
        )
    )
    result = {
        "symmetric_rmse_nm": float(np.sqrt(np.mean(residual**2))),
        "symmetric_hd95_nm": float(np.quantile(residual, 0.95)),
    }
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("nonfinite agreement metric during reference propagation")
    return result


def propagate_reference_uncertainty(
    reference_nm,
    predicted_nm,
    transform,
    joint_covariance,
    *,
    distribution,
    draws,
    seed=0,
    context=None,
):
    """Propagate an explicitly supplied joint Gaussian measurement model.

    Parameter order is flattened reference coordinates ``[x0,y0,z0,...]`` in
    the reference frame, then ``[rot_x,rot_y,rot_z,tx,ty,tz]``. Rotation errors
    are in radians, reference and translation errors in nm. Each draw uses
    ``R_draw = Exp(delta_rot) @ R`` and ``t_draw = t + delta_t``: rotation is
    left-multiplied and translation is additive in the reconstruction frame.
    All reference/reference, reference/registration and registration cross
    covariances are retained. Predictions and their sampling remain fixed.

    ``one_sided_upper_95`` is the empirical 95th percentile of propagated
    error, using the higher sample. It is not a confidence bound on the Monte
    Carlo quantile, nor an experimental accuracy qualification.
    """
    reference = np.asarray(reference_nm, dtype=float)
    predicted = np.asarray(predicted_nm, dtype=float)
    for name, curve in (("reference", reference), ("predicted", predicted)):
        if (
            curve.ndim != 2
            or curve.shape[1] != 3
            or len(curve) < 2
            or not np.isfinite(curve).all()
        ):
            raise ValueError(f"{name} curve must contain at least two finite 3-vectors")
    rigid = np.asarray(transform, dtype=float)
    if (
        rigid.shape != (4, 4)
        or not np.isfinite(rigid).all()
        or not np.allclose(rigid[3], [0, 0, 0, 1], atol=1e-12, rtol=0)
        or not np.allclose(
            rigid[:3, :3].T @ rigid[:3, :3], np.eye(3), atol=1e-10, rtol=0
        )
        or not np.isclose(np.linalg.det(rigid[:3, :3]), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError(
            "reference propagation requires a fixed proper rigid transform"
        )
    if distribution != "joint_gaussian":
        raise ValueError(
            "reference propagation requires an explicit joint_gaussian model"
        )
    if (
        isinstance(draws, (bool, np.bool_))
        or not isinstance(draws, (int, np.integer))
        or draws < 64
    ):
        raise ValueError(
            "reference propagation requires an integer draw count of at least 64"
        )
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or seed < 0
    ):
        raise ValueError("reference propagation requires a nonnegative integer seed")
    dimension = reference.size + 6
    covariance = np.asarray(joint_covariance, dtype=float)
    if covariance.shape != (dimension, dimension):
        raise ValueError("joint covariance must have shape (3*N+6, 3*N+6)")
    factor = covariance_square_root(covariance)
    if context is not None and not isinstance(context, dict):
        raise ValueError("reference propagation context must be a JSON object")
    try:
        context_json = json.dumps(
            context or {}, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "reference propagation context must contain finite JSON values"
        ) from exc
    identities = {
        "reference_nm": _array_sha256(reference),
        "predicted_nm": _array_sha256(predicted),
        "reference_to_reconstruction_transform": _array_sha256(rigid),
        "joint_covariance": _array_sha256(covariance),
    }
    contract = {
        "schema": "stem3d-reference-uncertainty-v1",
        "input_sha256": identities,
        "reference_parameter_order": "reference-frame point-major xyz in nm",
        "registration_parameter_order": [
            "left_rotation_x_rad",
            "left_rotation_y_rad",
            "left_rotation_z_rad",
            "reconstruction_translation_x_nm",
            "reconstruction_translation_y_nm",
            "reconstruction_translation_z_nm",
        ],
        "transform_draw_rule": "R_draw=Exp(delta_rot)@R; t_draw=t+delta_t",
        "distribution": distribution,
        "draws": int(draws),
        "seed": int(seed),
        "context": json.loads(context_json),
    }
    contract_bytes = json.dumps(
        contract, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    predicted_tree = cKDTree(predicted)
    rotation, translation = rigid[:3, :3], rigid[:3, 3]
    nominal = _agreement_metrics(
        reference @ rotation.T + translation, predicted, predicted_tree
    )
    samples = {name: np.empty(draws, dtype=float) for name in nominal}
    rng = np.random.default_rng(seed)
    for draw in range(draws):
        delta = factor @ rng.standard_normal(dimension)
        displaced = (
            reference + delta[: reference.size].reshape(reference.shape)
        ) @ rotation.T
        registered = (
            Rotation.from_rotvec(delta[-6:-3]).apply(displaced)
            + translation
            + delta[-3:]
        )
        metrics = _agreement_metrics(registered, predicted, predicted_tree)
        for name, value in metrics.items():
            samples[name][draw] = value
    return {
        **contract,
        "status": "REFERENCE_UNCERTAINTY_PROPAGATED",
        "context_sha256": hashlib.sha256(contract_bytes).hexdigest(),
        "nominal": nominal,
        "metrics": {
            name: {
                "draw_values": values.tolist(),
                "mean": float(values.mean()),
                "standard_deviation": float(values.std(ddof=1)),
                "one_sided_upper_95": float(np.quantile(values, 0.95, method="higher")),
            }
            for name, values in samples.items()
        },
        "draws_successful": int(draws),
        "failed_draws_dropped": False,
        "joint_cross_covariance_retained": True,
        "conditioned_on": [
            "predicted_curve",
            "curve_sampling",
            "joint_measurement_model",
        ],
        "source_qualification_evaluated": False,
        "upper_bound_semantics": "empirical one-sided 95th percentile; not a Monte Carlo quantile confidence bound",
        "claim_boundary": "numerical reference-agreement propagation only; the caller must qualify independent data and apply frozen accuracy limits",
    }
