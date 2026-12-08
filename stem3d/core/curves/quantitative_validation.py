"""Conditional measurement propagation and calibrated material-geometry metrics.

Source, correspondence, visibility and topology uncertainty remain distinct
from measurement uncertainty. This module does not use solver objective
curvature as a measurement covariance.
"""

from __future__ import annotations

import copy

import numpy as np
from scipy.spatial import cKDTree

from ...io.quantitative_calibration import validate_quantitative_calibration
from ..measurement_covariance import covariance_square_root
from .continuous_curve_graph import (
    GraphViewSpec,
    _fixed_observation_indices,
    _triangulate_xy,
    evaluate_edge,
    fit_continuous_curve_graph,
    project_points,
)
from .continuous_curve_validation import _b3_postfit_spline
from .fold_route_topology import fingerprint
from .material_metrics import _curvature, resample_curve_arclength
from .partial_image_routes import mask_runs
from .route_decision import graph_evidence_budget


def fit_independent_affine_calibration(
    reference_xy,
    observed_xy,
    reference_covariance,
    observed_covariance,
    *,
    fit_indices,
    validation_indices,
    validation_limit_px,
):
    """Fit external registration fiducials, retaining independent check points.

    Exact reference coordinates use GLS. Measured reference coordinates use
    SciPy ODR so their uncertainties are not assigned solely to detector y.
    """
    from scipy.odr import ODR, Model, RealData

    x, y = np.asarray(reference_xy, float), np.asarray(observed_xy, float)
    cx, cy = (
        np.asarray(reference_covariance, float),
        np.asarray(observed_covariance, float),
    )
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or y.shape != x.shape
        or cx.shape != (len(x), 2, 2)
        or cy.shape != cx.shape
    ):
        raise ValueError(
            "fiducial coordinates and measured covariance shapes do not match"
        )
    if not all(np.isfinite(a).all() for a in (x, y, cx, cy)):
        raise ValueError("fiducial measurements must be finite")
    fit_ids = np.asarray(fit_indices, int)
    held_ids = np.asarray(validation_indices, int)
    if (
        len(fit_ids) < 4
        or len(held_ids) < 3
        or len(set(fit_ids)) != len(fit_ids)
        or len(set(held_ids)) != len(held_ids)
        or set(fit_ids) & set(held_ids)
    ):
        raise ValueError(
            "calibration requires disjoint fit and independent validation fiducials"
        )
    if min(np.r_[fit_ids, held_ids]) < 0 or max(np.r_[fit_ids, held_ids]) >= len(x):
        raise ValueError("fiducial index out of bounds")
    if not np.isfinite(validation_limit_px) or validation_limit_px <= 0:
        raise ValueError("validation limit must be frozen and positive")
    for covariance in (*cx, *cy):
        psd_square_root(covariance)
    if np.any(np.linalg.eigvalsh(cy) <= 0):
        raise ValueError("observed fiducial covariances must be positive definite")

    def design(q):
        a = np.zeros((2, 6))
        a[0, :2] = q
        a[0, 4] = 1
        a[1, 2:4] = q
        a[1, 5] = 1
        return a

    matrices = []
    targets = []
    for i in fit_ids:
        root = np.linalg.cholesky(cy[i])
        matrices.append(np.linalg.solve(root, design(x[i])))
        targets.append(np.linalg.solve(root, y[i]))
    a, b = np.vstack(matrices), np.concatenate(targets)
    _, singular, vt = np.linalg.svd(a, full_matrices=False)
    if len(singular) < 6 or singular[-1] <= singular[0] * 1e-12:
        raise ValueError("fiducial geometry is rank deficient")
    beta = np.linalg.lstsq(a, b, rcond=None)[0]
    if np.all(cx[fit_ids] == 0):
        covariance = (vt.T / singular**2) @ vt
        method = "absolute-covariance-GLS"
    else:
        if len(fit_ids) < 6:
            raise ValueError(
                "ODR affine calibration requires at least six fitted fiducials plus independent check points"
            )
        if np.any(np.linalg.eigvalsh(cx[fit_ids]) <= 0):
            raise ValueError(
                "ODR needs positive definite reference covariance or wholly exact references"
            )

        def parameter_jacobian(parameters, q):
            jacobian = np.zeros((2, 6, q.shape[1]))
            jacobian[0, 0] = q[0]
            jacobian[0, 1] = q[1]
            jacobian[0, 4] = 1
            jacobian[1, 2] = q[0]
            jacobian[1, 3] = q[1]
            jacobian[1, 5] = 1
            return jacobian

        model = Model(
            lambda parameters, q: (
                parameters[:4].reshape(2, 2) @ q + parameters[4:, None]
            ),
            fjacb=parameter_jacobian,
            fjacd=lambda parameters, q: np.repeat(
                parameters[:4].reshape(2, 2)[:, :, None], q.shape[1], axis=2
            ),
        )
        data = RealData(
            x[fit_ids].T,
            y[fit_ids].T,
            covx=np.moveaxis(cx[fit_ids], 0, -1),
            covy=np.moveaxis(cy[fit_ids], 0, -1),
        )
        estimator = ODR(data, model, beta0=beta, maxit=200)
        estimator.set_job(deriv=3)
        result = estimator.run()
        if result.info not in {1, 2, 3}:
            raise ValueError(
                f"external affine ODR did not converge: {result.info}, {result.stopreason}"
            )
        beta, covariance = result.beta, result.cov_beta
        method = "errors-in-variables-ODR-absolute-covariance"
    affine = beta[:4].reshape(2, 2)
    offset = beta[4:]
    if abs(np.linalg.det(affine)) < 1e-12:
        raise ValueError("external calibration produced a singular affine map")
    psd_square_root(covariance)
    validation = []
    for i in held_ids:
        residual = affine @ x[i] + offset - y[i]
        c = (
            cy[i]
            + affine @ cx[i] @ affine.T
            + design(x[i]) @ covariance @ design(x[i]).T
        )
        validation.append(
            {
                "fiducial_index": int(i),
                "residual_px": float(np.linalg.norm(residual)),
                "mahalanobis_squared": float(residual @ np.linalg.solve(c, residual)),
            }
        )
    maximum = max(r["residual_px"] for r in validation)
    return {
        "status": (
            "PASS"
            if maximum <= validation_limit_px
            else "INDEPENDENT_FIDUCIAL_FIT_FAILED"
        ),
        "method": method,
        "parameter_order": [
            "affine_00",
            "affine_01",
            "affine_10",
            "affine_11",
            "offset_x_px",
            "offset_y_px",
        ],
        "affine": affine.tolist(),
        "offset_xy_px": offset.tolist(),
        "parameter_covariance": covariance.tolist(),
        "fit_indices": fit_ids.tolist(),
        "validation_indices": held_ids.tolist(),
        "validation": validation,
        "maximum_fiducial_residual_px": maximum,
        "prefrozen_residual_limit_px": validation_limit_px,
        "covariance_rescaled_by_fit_residuals": False,
        "scope": "external 2-D affine registration only; scale, angular geometry and their cross-covariance require their own measured records",
    }


def material_geometry(
    points,
    mask,
    *,
    periodic=False,
    pixel_size_nm=None,
    volume_nm3=None,
    burgers_sample_nm=None,
):
    points = np.asarray(points, float)
    mask = np.asarray(mask, bool)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or mask.shape != (len(points),)
        or not np.isfinite(points[mask]).all()
    ):
        raise ValueError(
            "material geometry requires finite supported 3-D points and a matching mask"
        )
    scale = 1.0 if pixel_size_nm is None else float(pixel_size_nm)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("pixel size must be positive")
    q = points * scale
    runs = mask_runs(mask)
    closed = bool(periodic and mask.all())
    if closed and np.linalg.norm(q[0] - q[-1]) > 1e-10:
        runs = [np.arange(len(q) + 1)]
        q = np.vstack((q, q[0]))
    elif periodic and not closed and len(runs) > 1 and mask[0] and mask[-1]:
        runs = [np.r_[runs[-1], runs[0]], *runs[1:-1]]
    length = 0.0
    curvature_numerator = 0.0
    curvature_length = 0.0
    character_numerator = 0.0
    b = None if burgers_sample_nm is None else np.asarray(burgers_sample_nm, float)
    if b is not None and (
        b.shape != (3,) or not np.isfinite(b).all() or np.linalg.norm(b) <= 0
    ):
        raise ValueError("Burgers vector must be a finite nonzero sample-frame vector")
    for run in runs:
        segment = q[run]
        if len(segment) < 2:
            continue
        delta = np.diff(segment, axis=0)
        ds = np.linalg.norm(delta, axis=1)
        arc = float(ds.sum())
        length += arc
        if len(segment) >= 4 and arc > 1e-9:
            sampled = resample_curve_arclength(segment, n_samples=128, periodic=closed)
            curvature_numerator += (
                float(np.mean(_curvature(sampled, length=arc, periodic=closed))) * arc
            )
            curvature_length += arc
        if b is not None:
            valid = ds > 1e-12
            cosine = np.abs(delta[valid] @ b / (ds[valid] * np.linalg.norm(b)))
            character_numerator += float(np.sum(ds[valid] * np.clip(cosine, 0, 1) ** 2))
    supported = points[mask] * scale
    unit = "nm" if pixel_size_nm is not None else "px"
    result = {
        f"supported_length_{unit}": length,
        f"supported_depth_span_{unit}": (
            float(np.ptp(supported[:, 2])) if len(supported) else None
        ),
        f"mean_curvature_per_{unit}": (
            curvature_numerator / curvature_length if curvature_length else None
        ),
        "supported_sample_fraction": float(mask.mean()),
        "full_curve_supported": bool(mask.all()),
        "scope": "sum over supported runs; no bridge across unavailable intervals",
    }
    if closed:
        loop = q[:-1] if np.linalg.norm(q[-1] - q[0]) < 1e-10 else q
        centered = loop - loop.mean(axis=0)
        area_vector = 0.5 * np.sum(
            np.cross(centered, np.roll(centered, -1, axis=0)), axis=0
        )
        result[f"loop_vector_area_{unit}2"] = float(np.linalg.norm(area_vector))
        result[f"equivalent_projected_loop_radius_{unit}"] = float(
            np.sqrt(np.linalg.norm(area_vector) / np.pi)
        )
    if pixel_size_nm is not None and volume_nm3 is not None:
        if not np.isfinite(volume_nm3) or volume_nm3 <= 0:
            raise ValueError("volume must be positive")
        result["observed_line_length_density_nm_minus2"] = length / volume_nm3
    if b is not None and length > 0:
        result["length_weighted_screw_character_cos2"] = character_numerator / length
    return result


def calibrated_graph(graph, bundle, values=None):
    parameters = {r["id"]: r["value"] for r in bundle["parameters"]}
    if values is not None:
        if len(values) != len(bundle["parameters"]):
            raise ValueError("calibration draw dimension mismatch")
        parameters.update(zip([r["id"] for r in bundle["parameters"]], values))
    if graph.reference_view_id != bundle["reference_view_id"]:
        raise ValueError("calibration reference frame mismatch")
    if parameters["pixel_size_nm"] <= 0:
        raise ValueError("calibration draw has nonpositive scale")
    output = copy.deepcopy(graph)
    for v in output.views:
        prefix = f"view:{v}:"
        output.views[v] = GraphViewSpec(
            v,
            parameters[prefix + "tilt_deg"],
            parameters["tilt_axis_phi_deg"],
            np.array(
                [
                    [parameters[prefix + f"affine_{i}{j}"] for j in range(2)]
                    for i in range(2)
                ]
            ),
            np.array(
                [parameters[prefix + "offset_x_px"], parameters[prefix + "offset_y_px"]]
            ),
        )
    return output, parameters


def psd_square_root(matrix):
    return covariance_square_root(matrix)


def localization_noise_factor(points, record):
    points = np.asarray(points, float)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    ell = record["correlation_length_px"]
    if ell <= 0:
        raise ValueError("localization correlation length must be positive")
    spatial = np.exp(-0.5 * ((arc[:, None] - arc[None, :]) / ell) ** 2)
    sx, sy, rho = record["sigma_x_px"], record["sigma_y_px"], record["rho_xy"]
    xy = np.array([[sx * sx, rho * sx * sy], [rho * sx * sy, sy * sy]])
    return psd_square_root(spatial), psd_square_root(xy)


def _default_reconstruct(graph, options, samples):
    fit = fit_continuous_curve_graph(graph, **options)
    if fit.status not in {"ok", "ok_calibration_rollback"}:
        return {
            "status": fit.status,
            "failure_stage": fit.diagnostics.get("failure_stage"),
        }
    output = {}
    for edge in graph.edges:
        s = np.linspace(0, 1, samples, endpoint=not edge.periodic)
        support = np.zeros(samples, int)
        for obs in edge.observations.values():
            if obs.fixed_curve_parameters is None:
                raise ValueError(
                    "quantitative propagation requires an explicit source correspondence contract"
                )
            mask = np.zeros(len(obs.polyline), bool)
            mask[_fixed_observation_indices(obs)] = True
            view_support = np.zeros(samples, bool)
            for run in mask_runs(mask):
                if len(run) > 1:
                    view_support |= (s >= obs.fixed_curve_parameters[run[0]]) & (
                        s <= obs.fixed_curve_parameters[run[-1]]
                    )
            support += view_support
        output[edge.edge_id] = {
            "points": evaluate_edge(
                fit.edge_control_points[edge.edge_id], s, edge.periodic
            ),
            "mask": support >= 2,
            "periodic": edge.periodic,
        }
    return {"status": "ok", "curves": output}


def propagate_measurement_uncertainty(
    graph,
    bundle,
    *,
    root,
    draws=128,
    seed=233,
    samples=128,
    solver_options=None,
    reconstruct=None,
    conditioning=None,
    input_image_sha256=None,
    reconstruct_context=None,
):
    readiness = validate_quantitative_calibration(
        bundle, tuple(graph.views), root=root, input_image_sha256=input_image_sha256
    )
    if readiness["status"] != "READY":
        return {
            "status": "BLOCKED_CALIBRATION",
            "calibration_readiness": readiness,
            "intervals": {},
        }
    if draws < 32:
        raise ValueError("measurement propagation requires at least 32 draws")
    options = {
        "calibrate": False,
        "infer_visibility": False,
        "max_outer_iterations": 16,
        "max_irls_iterations": 32,
        "smoothness": 0.0,
        **(solver_options or {}),
    }
    if options["calibrate"] or options["infer_visibility"]:
        raise ValueError("measurement propagation needs frozen nuisance policies")
    if any(n.observations for n in graph.nodes.values()):
        raise ValueError(
            "node targets need a separate measured noise model before uncertainty propagation"
        )
    if reconstruct is not None and conditioning is None:
        raise ValueError(
            "a reconstruction callback must declare what remains conditioned"
        )
    estimator = reconstruct or (lambda g, p: _default_reconstruct(g, options, samples))
    conditions = (
        list(conditioning)
        if conditioning is not None
        else [
            "source_assignment",
            "correspondence_parameters",
            "visibility",
            "topology",
        ]
    )
    import hashlib
    from pathlib import Path

    context = {
        "implementation_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "measurement_covariance_sha256": hashlib.sha256(
            (Path(__file__).parents[1] / "measurement_covariance.py").read_bytes()
        ).hexdigest(),
        "solver_options": options,
        "conditioning": conditions,
        "custom_estimator": reconstruct_context,
        "measurement_evidence_kind": bundle["evidence_kind"],
        "calibration_uncertainty": bundle["uncertainty"],
        "localization": bundle["localization"],
        "geometry_model": bundle["geometry_model"],
        "model_dimensions": [
            {
                "periodic": e.periodic,
                "controls": e.n_control_points,
                "views": list(e.observations),
            }
            for e in graph.edges
        ],
        "nominal_view_geometry": [
            r for r in bundle["parameters"] if r["id"] != "pixel_size_nm"
        ],
        "evaluation_samples": samples,
    }
    context_hash = fingerprint(context)
    rng = np.random.default_rng(seed)
    means = np.asarray([r["value"] for r in bundle["parameters"]], float)
    cal_factor = psd_square_root(bundle["uncertainty"]["covariance"])
    factors = {
        (e.edge_id, v): localization_noise_factor(
            obs.polyline, bundle["localization"]["views"][str(v)]
        )
        for e in graph.edges
        for v, obs in e.observations.items()
    }
    nominal_graph, nominal_parameters = calibrated_graph(graph, bundle)
    nominal = estimator(nominal_graph, nominal_parameters)
    if nominal["status"] != "ok":
        return {"status": "NOMINAL_SOLVER_FAILURE", "nominal": nominal, "intervals": {}}
    records = []
    failures = []
    for draw in range(draws):
        try:
            perturbed, parameters = calibrated_graph(
                graph, bundle, means + cal_factor @ rng.normal(size=len(means))
            )
            for e in perturbed.edges:
                for v, obs in e.observations.items():
                    spatial, xy = factors[e.edge_id, v]
                    obs.polyline = (
                        obs.polyline
                        + spatial @ rng.normal(size=obs.polyline.shape) @ xy.T
                    )
            estimate = estimator(perturbed, parameters)
            if estimate["status"] != "ok":
                failures.append({"draw": draw, "status": estimate["status"]})
                continue
            metrics = {}
            for eid, curve in estimate["curves"].items():
                expected = nominal["curves"][eid]
                if not np.array_equal(curve["mask"], expected["mask"]):
                    raise ValueError(
                        "reporting domain changed during propagation; report a separate support envelope"
                    )
                b = (
                    [parameters[f"burgers_{axis}_nm"] for axis in "xyz"]
                    if all(f"burgers_{axis}_nm" in parameters for axis in "xyz")
                    else None
                )
                metrics[eid] = material_geometry(
                    curve["points"],
                    curve["mask"],
                    periodic=curve["periodic"],
                    pixel_size_nm=parameters["pixel_size_nm"],
                    volume_nm3=parameters.get("volume_nm3"),
                    burgers_sample_nm=b,
                )
            records.append(metrics)
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures.append(
                {"draw": draw, "status": "PROPAGATION_FAILURE", "message": str(exc)}
            )
    intervals = {}
    if not failures:
        for eid in nominal["curves"]:
            quantities = {}
            for key, value in records[0][eid].items():
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and value is not None
                ):
                    values = np.asarray([r[eid][key] for r in records])
                    quantities[key] = {
                        "mean": float(values.mean()),
                        "standard_deviation": float(values.std(ddof=1)),
                        "interval_95": np.quantile(values, [0.025, 0.975]).tolist(),
                    }
            intervals[eid] = quantities
    return {
        "status": (
            "PROPAGATED_CONDITIONALLY" if not failures else "PROPAGATION_INCOMPLETE"
        ),
        "draws_requested": draws,
        "draws_successful": len(records),
        "seed": seed,
        "failures": failures,
        "intervals": intervals,
        "conditioned_on": conditions,
        "measurement_sources": [
            "joint_calibration_covariance",
            "correlated_source_localization",
        ],
        "solver_curvature_covariance_used": False,
        "propagation_context_sha256": context_hash,
        "propagation_context": context,
        "coverage_binding_permitted": reconstruct is None
        or isinstance(reconstruct_context, dict),
        "estimator_policy": (
            "unregularized_fixed_support_refit"
            if options["smoothness"] == 0
            else "regularized_fixed_support_refit"
        ),
        "covariance_role": "parametric measurement propagation, not posterior probability over topology",
        "calibration_readiness": readiness,
    }


def quantitative_reportability(
    layers,
    calibration,
    propagation,
    *,
    full_support,
    periodic,
    independent_validation=None,
    coverage_validation=None,
    coverage_root=None,
):
    blockers = []
    if calibration.get("status") != "READY" or not calibration.get(
        "experimental_calibration_permitted"
    ):
        blockers.append("EXPERIMENTAL_CALIBRATION_NOT_READY")
    for name in (
        "image_support",
        "association",
        "visibility",
        "identifiability",
        "topology",
        "geometry",
    ):
        if layers.get(name, {}).get("state") != "PASS" or not layers.get(name, {}).get(
            "evidence_refs"
        ):
            blockers.append(f"{name.upper()}_NOT_CONFIRMED")
    if propagation.get("status") != "PROPAGATED_CONDITIONALLY":
        blockers.append("MEASUREMENT_PROPAGATION_NOT_READY")
    coverage = coverage_validation or {}
    required = {
        key
        for values in propagation.get("intervals", {}).values()
        for key in values
        if key != "supported_sample_fraction"
    }
    binding_valid = (
        bool(required)
        and propagation.get("coverage_binding_permitted") is True
        and coverage.get("status") == "PASS"
        and coverage.get("propagation_context_sha256")
        == propagation.get("propagation_context_sha256")
        and coverage.get("evidence_role")
        in {
            "independent_simulation_validation",
            "independent_physical_object_validation",
        }
        and required <= set(coverage.get("covered_quantities", []))
    )
    if binding_valid:
        import json
        from pathlib import Path

        from ...io.quantitative_calibration import verify_source_record

        record = coverage.get("evidence_record")
        error = verify_source_record(record, coverage_root or ".")
        if error:
            binding_valid = False
        else:
            path = Path(record["path"])
            if not path.is_absolute():
                path = Path(coverage_root or ".") / path
            try:
                binding_valid = json.loads(path.read_text(encoding="utf-8")) == {
                    k: v for k, v in coverage.items() if k != "evidence_record"
                }
            except (ValueError, OSError):
                binding_valid = False
    if not binding_valid:
        blockers.append("INTERVAL_COVERAGE_NOT_VALIDATED")
    if not full_support:
        blockers.append("FULL_CURVE_NOT_SUPPORTED")
    return {
        "status": (
            "QUANTITATIVE_REPORTABLE_CONDITIONALLY"
            if not blockers
            else "NOT_QUANTITATIVELY_REPORTABLE"
        ),
        "blocking_reasons": blockers,
        "unique_material_quantities_permitted": not blockers,
        "full_loop_area_permitted": not blockers
        and periodic
        and "loop_vector_area_nm2" in required,
        "absolute_3d_accuracy_permitted": not blockers
        and bool((independent_validation or {}).get("absolute_3d_accuracy_permitted")),
        "conditional_supported_subset_diagnostics_permitted": True,
    }


def assess_interval_coverage(
    rows, *, statistical_unit, nominal_coverage=0.95, minimum_coverage=0.9
):
    from scipy.stats import binomtest

    if statistical_unit not in {"physical_object", "independent_simulation_replicate"}:
        raise ValueError(
            "curve sample points cannot serve as independent coverage replicates"
        )
    ids = [r["unit_id"] for r in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("coverage requires distinct declared statistical units")
    covered = 0
    failed = []
    for row in rows:
        interval = row.get("interval")
        value = row.get("reference_value")
        if (
            interval is None
            or value is None
            or len(interval) != 2
            or not np.isfinite([*interval, value]).all()
            or interval[0] > interval[1]
        ):
            failed.append(row["unit_id"])
            continue
        covered += interval[0] <= value <= interval[1]
    bound = binomtest(int(covered), len(rows), p=nominal_coverage).proportion_ci(
        confidence_level=0.95
    )
    state = (
        "PASS"
        if bound.low >= minimum_coverage and not failed
        else "FAIL"
        if bound.high < minimum_coverage or failed
        else "INCONCLUSIVE"
    )
    return {
        "status": state,
        "statistical_unit": statistical_unit,
        "n_units": len(rows),
        "n_covered": int(covered),
        "empirical_coverage": float(covered / len(rows)),
        "coverage_interval_95": [float(bound.low), float(bound.high)],
        "nominal_coverage": nominal_coverage,
        "minimum_coverage": minimum_coverage,
        "failed_units": failed,
    }


def _source_interpolation(obs, s):
    if obs.fixed_curve_parameters is None:
        raise ValueError("same-evidence baseline requires original curve parameters")
    mask = np.zeros(len(obs.polyline), bool)
    mask[_fixed_observation_indices(obs)] = True
    for run in mask_runs(mask):
        parameters = obs.fixed_curve_parameters[run]
        if len(run) < 2 or not parameters[0] <= s <= parameters[-1]:
            continue
        xy = np.array(
            [np.interp(s, parameters, obs.polyline[run, axis]) for axis in range(2)]
        )
        confidence = np.broadcast_to(obs.confidence, (len(obs.polyline),))[run]
        sigma = np.broadcast_to(obs.sigma_px, (len(obs.polyline),))[run]
        return (
            xy,
            float(np.interp(s, parameters, sigma)),
            float(np.interp(s, parameters, confidence)),
        )
    return None


def fit_same_evidence_baseline(graph, *, method="B3", n_samples=201, view_count=None):
    if method not in {"B2", "B3"}:
        raise ValueError("unsupported pointwise baseline")
    views = sorted(
        {v for e in graph.edges for v in e.observations},
        key=lambda v: (graph.views[v].tilt_deg, str(v)),
    )
    if view_count is not None:
        if len(views) < view_count:
            return {"status": "INSUFFICIENT_BASELINE_VIEWS", "curves": {}}
        views = [
            views[i]
            for i in np.rint(np.linspace(0, len(views) - 1, view_count)).astype(int)
        ]
    calibration = {
        v: {"translation_px": np.zeros(2), "tilt_correction_deg": 0.0}
        for v in graph.views
    }
    curves = {}
    for edge in graph.edges:
        s = np.linspace(0, 1, n_samples, endpoint=not edge.periodic)
        points = np.full((n_samples, 3), np.nan)
        for i, value in enumerate(s):
            observations = []
            for v in views:
                if v not in edge.observations:
                    continue
                observed = _source_interpolation(edge.observations[v], value)
                if observed is not None:
                    observations.append((v, *observed))
            points[i] = _triangulate_xy(observations, graph, calibration)
        mask = np.isfinite(points).all(axis=1)
        if method == "B3":
            for run in mask_runs(mask):
                if len(run) >= 4:
                    points[run], _ = _b3_postfit_spline(
                        points[run],
                        np.zeros((len(run), 3, 3)),
                        periodic=edge.periodic and mask.all(),
                    )
        curves[edge.edge_id] = {
            "parameter_s": s,
            "points": points,
            "mask": mask,
            "periodic": edge.periodic,
        }
    used_graph = copy.deepcopy(graph)
    for edge in used_graph.edges:
        edge.observations = {
            v: obs for v, obs in edge.observations.items() if v in views
        }
    shared = {}
    for edge in graph.edges:
        if edge.periodic:
            continue
        for node, index in ((edge.start_node_id, 0), (edge.end_node_id, -1)):
            shared.setdefault(node, []).append((edge.edge_id, index))
    incomplete_shared = False
    if method == "B3":
        for incidence in shared.values():
            if len(incidence) < 2:
                continue
            if not all(curves[eid]["mask"][i] for eid, i in incidence):
                incomplete_shared = True
                continue
            point = np.mean([curves[eid]["points"][i] for eid, i in incidence], axis=0)
            for eid, i in incidence:
                curves[eid]["points"][i] = point
    return {
        "status": (
            "INSUFFICIENT_BASELINE_NODE_SUPPORT"
            if incomplete_shared
            else (
                "ok"
                if any(c["mask"].any() for c in curves.values())
                else "INSUFFICIENT_BASELINE_SUPPORT"
            )
        ),
        "method": method,
        "curves": curves,
        "training_view_ids": views,
        "source_evidence_budget": graph_evidence_budget(used_graph),
        "reselection_performed": False,
        "source_domain_renormalized": False,
        "scope": "pointwise WLS with frozen B3 smoother on each supported run; no uncertainty claim from its surrogate covariance",
    }


def score_same_domain_baseline(baseline, source_score_rows, graph, held_view_id):
    if baseline["status"] != "ok":
        return {
            "status": baseline["status"],
            "rmse_px": None,
            "scored_points": 0,
            "required_points": len(source_score_rows),
        }
    residuals = []
    missing = []
    reference = graph.views[graph.reference_view_id].tilt_deg
    for row in source_score_rows:
        curve = baseline["curves"].get(row["source_edge_id"])
        if curve is None:
            missing.append(row["source_index"])
            continue
        value = row["curve_parameter"]
        prediction = None
        for run in mask_runs(curve["mask"]):
            s = curve["parameter_s"][run]
            if len(run) > 1 and s[0] <= value <= s[-1]:
                xyz = np.array(
                    [
                        np.interp(value, s, curve["points"][run, axis])
                        for axis in range(3)
                    ]
                )
                prediction = project_points(xyz, graph.views[held_view_id], reference)
                break
        if prediction is None:
            missing.append(row["source_index"])
        else:
            residuals.append(float(np.linalg.norm(prediction - row["source_xy"])))
    return {
        "status": (
            "PASS"
            if not missing and residuals
            else "INSUFFICIENT_BASELINE_SCORING_SUPPORT"
        ),
        "rmse_px": (
            float(np.sqrt(np.mean(np.square(residuals))))
            if residuals and not missing
            else None
        ),
        "scored_points": len(residuals),
        "required_points": len(source_score_rows),
        "unsupported_source_indices": missing,
    }


def registered_curve_error(reference_nm, predicted_nm, transform):
    reference = np.asarray(reference_nm, float)
    predicted = np.asarray(predicted_nm, float)
    if (
        reference.ndim != 2
        or predicted.ndim != 2
        or reference.shape[1] != 3
        or predicted.shape[1] != 3
        or min(len(reference), len(predicted)) < 2
        or not np.isfinite(reference).all()
        or not np.isfinite(predicted).all()
    ):
        raise ValueError("independent 3-D curves must contain finite 3-vectors")
    t = np.asarray(transform, float)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(t[:3, :3]) < 0
    ):
        raise ValueError(
            "independent comparison requires a frozen rigid frame transform"
        )
    reference = reference @ t[:3, :3].T + t[:3, 3]
    residual = np.r_[
        cKDTree(reference).query(predicted)[0], cKDTree(predicted).query(reference)[0]
    ]
    return {
        "symmetric_rmse_nm": float(np.sqrt(np.mean(residual**2))),
        "symmetric_hd95_nm": float(np.quantile(residual, 0.95)),
        "registration_estimated_from_target": False,
    }


def evaluate_independent_reference(
    manifest, predictions, *, root, development_dataset_ids, development_registry=None
):
    import json
    from pathlib import Path

    from ...io.quantitative_calibration import validate_independent_reference

    readiness = validate_independent_reference(
        manifest,
        root=root,
        development_dataset_ids=development_dataset_ids,
        development_registry=development_registry,
    )
    if readiness["status"] != "READY":
        return {
            "status": "BLOCKED_INDEPENDENT_DATA",
            "readiness": readiness,
            "objects": [],
            "absolute_3d_accuracy_permitted": False,
        }
    path = Path(manifest["reference_record"]["path"])
    if not path.is_absolute():
        path = Path(root) / path
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference.get("units") != "nm":
        raise ValueError("locked reference file has incompatible units")
    rows = reference.get("objects", [])
    by_id = {r["object_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("locked reference file duplicates physical objects")
    limits = manifest["prefrozen_limits"]
    output = []
    for item in manifest["objects"]:
        oid = item["object_id"]
        truth = by_id.get(item.get("reference_object_id", oid))
        prediction = predictions.get(oid)
        if truth is None or prediction is None or prediction.get("status") != "ok":
            output.append({"object_id": oid, "status": "MISSING_OR_FAILED_PREDICTION"})
            continue
        if (
            prediction.get("method_freeze_sha256")
            != manifest["method_freeze_record"]["sha256"]
        ):
            output.append({"object_id": oid, "status": "METHOD_FREEZE_MISMATCH"})
            continue
        sigma = truth.get("standard_uncertainty_nm")
        if not isinstance(sigma, (int, float)) or not np.isfinite(sigma) or sigma < 0:
            output.append({"object_id": oid, "status": "REFERENCE_UNCERTAINTY_MISSING"})
            continue
        try:
            metrics = registered_curve_error(
                truth["curve_nm"],
                prediction["points_nm"],
                manifest["reference_to_reconstruction_transform"],
            )
            passed = (
                metrics["symmetric_rmse_nm"] <= limits["symmetric_rmse_nm_max"]
                and metrics["symmetric_hd95_nm"] <= limits["symmetric_hd95_nm_max"]
            )
            reference_propagation = None
            upper_bound_pass = False
            covariance = truth.get("joint_reference_registration_covariance")
            if covariance is not None:
                from .reference_uncertainty import propagate_reference_uncertainty

                covariance_array = np.asarray(covariance, float)
                reference_dimension = 3 * len(truth["curve_nm"])
                if covariance_array.shape != (
                    reference_dimension + 6,
                    reference_dimension + 6,
                ):
                    raise ValueError("reference joint covariance shape mismatch")
                reference_sigma = float(
                    np.sqrt(
                        np.trace(
                            covariance_array[:reference_dimension, :reference_dimension]
                        )
                        / reference_dimension
                    )
                )
                if not np.isfinite(reference_sigma) or not np.isclose(
                    reference_sigma, sigma, rtol=1e-6, atol=1e-12
                ):
                    raise ValueError(
                        "reference standard uncertainty disagrees with its joint covariance"
                    )
                reference_propagation = propagate_reference_uncertainty(
                    truth["curve_nm"],
                    prediction["points_nm"],
                    manifest["reference_to_reconstruction_transform"],
                    covariance,
                    distribution=manifest.get("reference_error_distribution"),
                    draws=manifest.get("reference_propagation_draws", 128),
                    context={
                        "object_id": oid,
                        "reference_record_sha256": manifest["reference_record"][
                            "sha256"
                        ],
                        "method_freeze_sha256": manifest["method_freeze_record"][
                            "sha256"
                        ],
                    },
                )
                upper_bound_pass = (
                    reference_propagation["metrics"]["symmetric_rmse_nm"][
                        "one_sided_upper_95"
                    ]
                    <= limits["symmetric_rmse_nm_max"]
                    and reference_propagation["metrics"]["symmetric_hd95_nm"][
                        "one_sided_upper_95"
                    ]
                    <= limits["symmetric_hd95_nm_max"]
                )
            output.append(
                {
                    "object_id": oid,
                    "status": "PASS" if passed else "ACCURACY_LIMIT_FAILED",
                    "metrics": metrics,
                    "reference_standard_uncertainty_nm": sigma,
                    "reference_uncertainty_propagation": reference_propagation,
                    "reference_error_upper_bound_pass": upper_bound_pass,
                }
            )
        except (ValueError, KeyError) as exc:
            output.append(
                {"object_id": oid, "status": "INVALID_PREDICTION", "message": str(exc)}
            )
    failures = sum(r["status"] != "PASS" for r in output)
    enough = len(output) >= limits["minimum_physical_objects"]
    passed = enough and failures / len(output) <= limits["maximum_failure_fraction"]
    # A pointwise agreement score alone cannot certify an absolute accuracy
    # threshold. Qualify the reference error model separately against standards.
    reference_model_validated = False
    record = manifest.get("reference_model_validation_record")
    from ...io.quantitative_calibration import verify_source_record

    if verify_source_record(record, root) is None:
        import hashlib

        path = Path(record["path"])
        if not path.is_absolute():
            path = Path(root) / path
        try:
            evidence = json.loads(path.read_text(encoding="utf-8"))
            expected = {
                item["object_id"]: {
                    "covariance_sha256": item["reference_uncertainty_propagation"][
                        "input_sha256"
                    ]["joint_covariance"],
                    "frame_transform_sha256": item["reference_uncertainty_propagation"][
                        "input_sha256"
                    ]["reference_to_reconstruction_transform"],
                }
                for item in output
                if item.get("reference_uncertainty_propagation")
            }
            reference_model_validated = (
                len(expected) == len(output)
                and evidence.get("status") == "PASS"
                and evidence.get("evidence_role")
                == "independent_reference_model_validation"
                and evidence.get("method_source_sha256")
                == hashlib.sha256(
                    (Path(__file__).parent / "reference_uncertainty.py").read_bytes()
                ).hexdigest()
                and evidence.get("object_uncertainty_bindings") == expected
            )
        except (ValueError, OSError, KeyError):
            reference_model_validated = False
    return {
        "status": "PASS" if passed else "INDEPENDENT_VALIDATION_FAILED",
        "objects": output,
        "n_physical_objects": len(output),
        "n_failed_objects": failures,
        "failure_fraction": failures / len(output),
        "readiness": readiness,
        "absolute_3d_accuracy_permitted": passed
        and readiness["independent_3d_reference_available"]
        and reference_model_validated
        and all(r.get("reference_error_upper_bound_pass") for r in output),
        "independent_reference_agreement_pass": passed,
        "reference_error_model_validated": reference_model_validated,
        "statistical_unit": "physical_object",
        "point_samples_are_replicates": False,
        "scope": "agreement with a locked independent reference in its frozen coordinate frame; reference uncertainty is retained",
    }
