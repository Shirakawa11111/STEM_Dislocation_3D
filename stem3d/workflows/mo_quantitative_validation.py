"""Quantitative integration, nominal metadata reading and data-readiness checks."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from stem3d.core.curves.continuous_curve_graph import (
    EdgeObservation,
    EdgeSpec,
    GraphSpec,
    GraphViewSpec,
    NodeSpec,
    evaluate_edge,
    fit_continuous_curve_graph,
    project_points,
)
from stem3d.core.curves.quantitative_validation import (
    assess_interval_coverage,
    evaluate_independent_reference,
    fit_independent_affine_calibration,
    fit_same_evidence_baseline,
    localization_noise_factor,
    material_geometry,
    propagate_measurement_uncertainty,
    quantitative_reportability,
    score_same_domain_baseline,
)
from stem3d.io.image_route_session import write_json
from stem3d.io.quantitative_calibration import (
    calibration_template,
    independent_reference_template,
    validate_quantitative_calibration,
    verify_source_record,
)
from stem3d.io.session import _graph_spec_from_v2_payload, load_graph_session

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_lock(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "verification_status": "verified",
        "independent_of_target_reconstruction": True,
    }


def synthetic_case(output):
    views = {i: GraphViewSpec(i, t) for i, t in enumerate((-25.0, 0.0, 25.0))}
    s = np.linspace(0, 1, 41)
    controls = np.array([[20, 40, 5], [45, 42, 12], [75, 50, 11], [100, 50, 15]], float)
    xyz = evaluate_edge(controls, s)
    observations = {
        v: EdgeObservation(
            project_points(xyz, view, 0),
            fixed_curve_parameters=s,
            fit_mask=np.ones(len(s), bool),
        )
        for v, view in views.items()
    }
    graph = GraphSpec(
        views,
        {"a": NodeSpec("a", "endpoint"), "b": NodeSpec("b", "endpoint")},
        [EdgeSpec("analytic", "a", "b", observations, False, 4)],
        1,
    )
    hashes = {
        str(v): hashlib.sha256(obs.polyline.tobytes()).hexdigest()
        for v, obs in observations.items()
    }
    bundle = calibration_template(graph, "synthetic-calibrated-curve", hashes)
    bundle.update(status="VERIFIED", evidence_kind="synthetic_fixture")
    definition = output / "synthetic/definition.json"
    write_json(
        definition,
        {
            "evidence_kind": "synthetic_fixture",
            "controls_px": controls,
            "pixel_size_nm": 0.5,
            "pixel_size_standard_uncertainty_nm": 0.01,
            "localization_sigma_px": 0.04,
            "correlation_length_px": 2.0,
            "rho_xy": 0.2,
            "physical_microscope_data": False,
        },
    )
    bundle["source_records"] = {"analytic_definition": source_lock(definition)}
    bundle["geometry_model"].update(
        validated_on_independent_fiducials=True,
        coordinate_convention_verified=True,
        maximum_fiducial_residual_px=0.0,
        prefrozen_residual_limit_px=0.1,
        source_ids=["analytic_definition"],
    )
    for row in bundle["parameters"]:
        if row["id"] == "pixel_size_nm":
            row["value"] = 0.5
        row["source_ids"] = ["analytic_definition"]
    count = len(bundle["parameters"])
    covariance = np.zeros((count, count))
    covariance[0, 0] = 0.01**2
    bundle["uncertainty"].update(
        covariance=covariance.tolist(),
        source_ids=["analytic_definition"],
        zero_variance_justification={
            r["id"]: ["analytic_definition"] for r in bundle["parameters"][1:]
        },
    )
    bundle["localization"]["cross_view_independent_after_calibration"] = True
    for row in bundle["localization"]["views"].values():
        row.update(
            sigma_x_px=0.04,
            sigma_y_px=0.04,
            rho_xy=0.2,
            correlation_length_px=2.0,
            source_ids=["analytic_definition"],
        )
    return graph, bundle, hashes, xyz


def run_synthetic_validation(output, *, draws=64, repeats=16):
    graph, bundle, hashes, truth = synthetic_case(output)
    write_json(output / "synthetic/calibration.json", bundle)
    nominal = propagate_measurement_uncertainty(
        graph, bundle, root=output, draws=draws, seed=233, input_image_sha256=hashes
    )
    write_json(output / "synthetic/measurement_propagation.json", nominal)
    bias = []
    for smoothness in (4e-4, 0.0):
        fit = fit_continuous_curve_graph(
            graph,
            calibrate=False,
            infer_visibility=False,
            max_irls_iterations=32,
            smoothness=smoothness,
        )
        points = evaluate_edge(
            fit.edge_control_points["analytic"], np.linspace(0, 1, 128)
        )
        bias.append(
            {
                "smoothness": smoothness,
                "solver_status": fit.status,
                "noiseless_material_metrics": material_geometry(
                    points, np.ones(128, bool), pixel_size_nm=0.5
                ),
            }
        )
    write_json(
        output / "synthetic/regularization_bias_diagnostic.json",
        {
            "rows": bias,
            "policy": "unregularized fixed-support refit for quantitative propagation; legacy reconstruction defaults unchanged",
        },
    )
    rng = np.random.default_rng(20260905)
    factors = {
        v: localization_noise_factor(
            obs.polyline, bundle["localization"]["views"][str(v)]
        )
        for v, obs in graph.edges[0].observations.items()
    }
    truth_dense = evaluate_edge(
        np.array([[20, 40, 5], [45, 42, 12], [75, 50, 11], [100, 50, 15]], float),
        np.linspace(0, 1, 128),
    )
    truth_metrics = material_geometry(
        truth_dense, np.ones(128, bool), pixel_size_nm=0.5
    )
    coverage_rows = {
        key: []
        for key in (
            "supported_length_nm",
            "supported_depth_span_nm",
            "mean_curvature_per_nm",
        )
    }
    for repeat in range(repeats):
        noisy = copy.deepcopy(graph)
        measured = copy.deepcopy(bundle)
        measured["parameters"][0]["value"] += rng.normal(scale=0.01)
        for v, obs in noisy.edges[0].observations.items():
            a, b = factors[v]
            obs.polyline += a @ rng.normal(size=obs.polyline.shape) @ b.T
        bindings = {
            str(v): hashlib.sha256(obs.polyline.tobytes()).hexdigest()
            for v, obs in noisy.edges[0].observations.items()
        }
        measured["input_image_sha256"] = bindings
        result = propagate_measurement_uncertainty(
            noisy,
            measured,
            root=output,
            draws=draws,
            seed=1000 + repeat,
            input_image_sha256=bindings,
        )
        for key in coverage_rows:
            row = result.get("intervals", {}).get("analytic", {}).get(key)
            coverage_rows[key].append(
                {
                    "unit_id": f"simulation-{repeat:03d}",
                    "reference_value": truth_metrics[key],
                    "interval": None if row is None else row["interval_95"],
                }
            )
        print(
            f"synthetic uncertainty replicate {repeat + 1}/{repeats}: {result['status']}",
            flush=True,
        )
    coverage = {
        key: assess_interval_coverage(
            rows, statistical_unit="independent_simulation_replicate"
        )
        for key, rows in coverage_rows.items()
    }
    report = {
        "status": "SOFTWARE_MEASUREMENT_VALIDATION_ONLY",
        "nominal_propagation_status": nominal["status"],
        "coverage": coverage,
        "replicate_records": coverage_rows,
        "repeats": repeats,
        "draws_per_repeat": draws,
        "scope": "analytic projection/noise model; finite repeat count and simple geometry do not establish experimental interval calibration",
        "propagation_context_sha256": nominal.get("propagation_context_sha256"),
        "evidence_role": "software_fixture",
        "estimator_policy": nominal.get("estimator_policy"),
    }
    write_json(output / "synthetic/coverage_validation.json", report)
    return report


def run_matched_baselines(output, l232):
    rows = []
    for fold_path in sorted((l232 / "folds").glob("held_*.json")):
        fold = read(fold_path)
        held = fold["held_view_id"]
        for comparison in fold["comparisons"]:
            if comparison["comparison_id"] not in {
                "open_closed",
                "missing_continuation",
            }:
                continue
            name = (
                "open"
                if comparison["comparison_id"] == "open_closed"
                else "continuation"
            )
            hypothesis = next(
                h for h in comparison["hypotheses"] if h["hypothesis_id"] == name
            )
            graph = _graph_spec_from_v2_payload(hypothesis["training_graph"])
            source_scores = hypothesis["held_score"]["source_residuals"]
            for method, count in (
                ("B2", None),
                ("B3", None),
                ("B3", 2),
                ("B3", 3),
                ("B3", 5),
            ):
                baseline = fit_same_evidence_baseline(
                    graph, method=method, view_count=count
                )
                score = score_same_domain_baseline(baseline, source_scores, graph, held)
                rows.append(
                    {
                        "held_view_id": held,
                        "comparison_id": comparison["comparison_id"],
                        "baseline": method,
                        "view_subset": "all_training" if count is None else count,
                        "joint_rmse_px": hypothesis["held_score"]["rmse_px"],
                        "baseline_score": score,
                        "source_evidence_budget": baseline.get(
                            "source_evidence_budget"
                        ),
                        "joint_source_evidence_budget": hypothesis[
                            "training_evidence_budget"
                        ],
                        "same_evidence_budget": (
                            None
                            if count is not None
                            else baseline.get("source_evidence_budget", {}).get(
                                "sha256"
                            )
                            == hypothesis["training_evidence_budget"]["sha256"]
                        ),
                        "training_view_ids": baseline.get("training_view_ids", []),
                        "held_view_excluded": held
                        not in baseline.get("training_view_ids", []),
                        "reselection_performed": baseline.get(
                            "reselection_performed", False
                        ),
                        "source_domain_renormalized": baseline.get(
                            "source_domain_renormalized", False
                        ),
                    }
                )
    groups = []
    for comparison in ("open_closed", "missing_continuation"):
        for method, count in (
            ("B2", "all_training"),
            ("B3", "all_training"),
            ("B3", 2),
            ("B3", 3),
            ("B3", 5),
        ):
            selected = [
                r
                for r in rows
                if r["comparison_id"] == comparison
                and r["baseline"] == method
                and r["view_subset"] == count
            ]
            valid = [r for r in selected if r["baseline_score"]["status"] == "PASS"]
            groups.append(
                {
                    "comparison_id": comparison,
                    "baseline": method,
                    "view_subset": count,
                    "n_requested_folds": len(selected),
                    "n_paired_valid_folds": len(valid),
                    "n_failed_folds": len(selected) - len(valid),
                    "mean_baseline_rmse_px": (
                        float(np.mean([r["baseline_score"]["rmse_px"] for r in valid]))
                        if valid
                        else None
                    ),
                    "mean_joint_rmse_px_same_valid_folds": (
                        float(np.mean([r["joint_rmse_px"] for r in valid]))
                        if valid
                        else None
                    ),
                }
            )
    report = {
        "status": "DEVELOPMENT_LOVO_BASELINES_PX_ONLY",
        "fold_results": rows,
        "summary": groups,
        "selection_rule": "2/3/5 subsets chosen from training tilt metadata only; all-training B2/B3 reuse the joint method's admitted sources",
        "scope": "held-out consistency on the developed Mo cohort, not independent absolute 3-D accuracy; failed fold denominators retained",
    }
    write_json(output / "matched_baselines.json", report)
    return report


def render_quantitative_status(output, matched, synthetic):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    mapping = output / "metadata/candidate_export_mapping.json"
    if mapping.exists():
        rows = read(mapping)["rows"]
        axes[0].plot(
            [r["view_id"] for r in rows],
            [r["difference_deg"] * 1000 for r in rows],
            "o-",
            color="#087f8c",
            lw=1.5,
        )
        axes[0].axhline(0, color="#777777", lw=0.7)
    axes[0].set(
        title="Candidate Export Mapping",
        xlabel="Graph view",
        ylabel="Recorded minus declared tilt (mdeg)",
    )
    labels = {
        "supported_length_nm": "Length",
        "supported_depth_span_nm": "Depth span",
        "mean_curvature_per_nm": "Curvature",
    }
    for i, row in enumerate(synthetic["coverage"].values()):
        value = row["empirical_coverage"]
        lo, hi = row["coverage_interval_95"]
        axes[1].errorbar(
            value,
            i,
            xerr=[[value - lo], [hi - value]],
            fmt="o",
            color="#087f8c",
            capsize=4,
        )
    axes[1].set_yticks(range(3), [labels[k] for k in synthetic["coverage"]])
    axes[1].axvline(0.95, color="#b04455", ls="--", lw=1)
    axes[1].axvline(0.9, color="#777777", ls=":", lw=1)
    axes[1].set(
        title=f"Synthetic Coverage / {synthetic['repeats']} Repeats",
        xlabel="Coverage and exact 95% interval",
        xlim=(0, 1.02),
    )
    subsets = [2, 3, 5, "all_training"]
    for shift, case, color, label in (
        (-0.18, "open_closed", "#087f8c", "C03 upper"),
        (0.18, "missing_continuation", "#b04455", "C03 lower"),
    ):
        counts = [
            next(
                r["n_paired_valid_folds"]
                for r in matched["summary"]
                if r["comparison_id"] == case
                and r["baseline"] == "B3"
                and r["view_subset"] == subset
            )
            for subset in subsets
        ]
        axes[2].bar(np.arange(4) + shift, counts, width=0.36, color=color, label=label)
    axes[2].set_xticks(np.arange(4), ["2", "3", "5", "all"])
    axes[2].set(
        title="B3 Matched Scoring Support",
        xlabel="Training view subset",
        ylabel="Valid paired folds / 8",
        ylim=(0, 8.5),
    )
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Quantitative integration: experimental data requirements not yet met",
        fontsize=14,
    )
    fig.savefig(output / "quantitative_status.png", dpi=180)
    plt.close(fig)


def run(
    output,
    *,
    calibration_path=None,
    independent_path=None,
    predictions_path=None,
    metadata_dependency_dir=None,
    draws=64,
    repeats=16,
    fiducials_path=None,
    development_registry_path=None,
    upstream_dirs=None,
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if upstream_dirs is None:
        baselines = [
            ROOT / f"LATEST/{name}"
            for name in (
                "230_mo_image_route_integration",
                "231_mo_route_decision",
                "232_mo_fold_local_topology",
            )
        ]
    else:
        keys = ("integration", "decision", "fold_topology")
        if set(upstream_dirs) != set(keys):
            raise ValueError(
                "upstream_dirs requires integration, decision and fold_topology"
            )
        baselines = [Path(upstream_dirs[key]).resolve() for key in keys]
        if not all(path.is_dir() for path in baselines):
            raise ValueError("every explicit upstream directory must exist")
    baseline_hashes = {
        str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in baselines
        for p in directory.rglob("*.json")
    }
    session = baselines[0] / "input_session.json"
    loaded = load_graph_session(str(session))
    graph, raw = loaded["graph_spec"], loaded["raw"]
    image_hashes = {}
    for view in raw["views"]:
        path = Path(view["img"])
        if not path.is_absolute():
            path = session.parent / path
        image_hashes[str(view["id"])] = hashlib.sha256(path.read_bytes()).hexdigest()
    sources = [
        Path(__file__).resolve(),
        ROOT / "stem3d/io/quantitative_calibration.py",
        ROOT / "stem3d/io/microscope_metadata.py",
        ROOT / "stem3d/core/curves/quantitative_validation.py",
        ROOT / "stem3d/core/measurement_covariance.py",
        ROOT / "stem3d/core/curves/reference_uncertainty.py",
    ]
    execution = {
        "upstream_directories": {
            key: str(directory)
            for key, directory in zip(
                ("integration", "decision", "fold_topology"), baselines
            )
        },
        "baseline_artifact_sha256": baseline_hashes,
        "implementation_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        "input_image_sha256": image_hashes,
        "synthetic_draws": draws,
        "synthetic_repeats": repeats,
    }
    write_json(output / "execution_manifest.json", execution)
    metadata: dict[str, dict] = {}
    if metadata_dependency_dir:
        sys.path.insert(0, str(metadata_dependency_dir))
    write_json(
        output / "metadata/readiness.json",
        {
            "status": "METADATA_READER_UNAVAILABLE_OR_UNSUPPORTED",
            "message": "Raw acquisition stack metadata not supplied in bundled demo session.",
        },
    )
    template_path = output / "calibration_input.template.json"
    if not template_path.exists():
        template = calibration_template(graph, "mo-bf-developed-c01-c06", image_hashes)
        if "BF" in metadata:
            template["parameters"][0]["value"] = metadata["BF"][
                "nominal_pixel_size_x_nm"
            ]
            template["parameters"][0]["source_ids"] = ["nominal_tiff_metadata"]
            record = source_lock(output / "metadata/BF_nominal_stack.json")
            record["verification_status"] = "nominal_metadata_only"
            template["source_records"]["nominal_tiff_metadata"] = record
        write_json(template_path, template)
    calibration_path = (
        template_path if calibration_path is None else Path(calibration_path)
    )
    bundle = read(calibration_path)
    calibration = validate_quantitative_calibration(
        bundle,
        tuple(graph.views),
        root=calibration_path.parent,
        input_image_sha256=image_hashes,
    )
    write_json(output / "calibration_readiness.json", calibration)
    fiducial_template = output / "registration_fiducials.template.json"
    if not fiducial_template.exists():
        write_json(
            fiducial_template,
            {
                "schema": "independent-registration-fiducials-v1",
                "source_record": None,
                "views": {
                    str(v): {
                        "reference_xy_px": [],
                        "observed_xy_px": [],
                        "reference_covariance_px2": [],
                        "observed_covariance_px2": [],
                        "fit_indices": [],
                        "validation_indices": [],
                        "prefrozen_validation_limit_px": None,
                    }
                    for v in graph.views
                },
                "scope": "independent fiducials outside target ROIs; per-view covariance blocks are not assumed independent when reference measurements are shared",
            },
        )
    fiducials_path = (
        fiducial_template if fiducials_path is None else Path(fiducials_path)
    )
    fiducials = read(fiducials_path)
    error = verify_source_record(fiducials.get("source_record"), fiducials_path.parent)
    registration = {
        "status": "BLOCKED_FIDUCIAL_DATA" if error else "EVALUATED",
        "source_issue": error,
        "views": {},
    }
    if not error:
        for v, row in fiducials.get("views", {}).items():
            try:
                registration["views"][v] = fit_independent_affine_calibration(
                    row["reference_xy_px"],
                    row["observed_xy_px"],
                    row["reference_covariance_px2"],
                    row["observed_covariance_px2"],
                    fit_indices=row["fit_indices"],
                    validation_indices=row["validation_indices"],
                    validation_limit_px=row["prefrozen_validation_limit_px"],
                )
            except (ValueError, KeyError, TypeError) as exc:
                registration["views"][v] = {
                    "status": "INVALID_FIDUCIAL_INPUT",
                    "message": str(exc),
                }
    write_json(output / "fiducial_registration.json", registration)
    independent_template = output / "independent_data.template.json"
    if not independent_template.exists():
        write_json(independent_template, independent_reference_template())
    independent_path = (
        independent_template if independent_path is None else Path(independent_path)
    )
    independent_manifest = read(independent_path)
    registry_template = output / "development_identity_registry.template.json"
    if not registry_template.exists():
        write_json(
            registry_template,
            {
                "identity_audit_complete": False,
                "dataset_ids": ["mo-bf-developed-c01-c06"],
                "raw_input_sha256": sorted(image_hashes.values()),
                "specimen_ids": [],
                "physical_object_ids": [],
                "unresolved_identity_records": [
                    "physical specimen identity and cross-acquisition object registry"
                ],
                "scope": "raw Mo inputs are already used for development; empty specimen/object lists mean unverified identities, not an empty development history",
            },
        )
    registry_path = (
        registry_template
        if development_registry_path is None
        else Path(development_registry_path)
    )
    registry = read(registry_path)
    predictions = {} if predictions_path is None else read(predictions_path)
    independent = evaluate_independent_reference(
        independent_manifest,
        predictions,
        root=independent_path.parent,
        development_dataset_ids={
            "mo-bf-developed-c01-c06",
            "Mo-BF",
            "L230",
            "L231",
            "L232",
        },
        development_registry=registry,
    )
    write_json(output / "independent_validation.json", independent)
    material = []
    layers = {
        r["edge_id"]: r["layers"]
        for r in read(baselines[1] / "layered_decisions.json")["objects"]
    }
    for eid in ("C03_lower", "C03_upper", "C05_right"):
        support = read(baselines[1] / f"{eid}_supported_geometry.json")["edges"][0]
        points = np.asarray(support["curve3d"])
        mask = np.asarray(support["resolved_mask"], bool)
        propagation = {"status": "BLOCKED_CALIBRATION", "intervals": {}}
        if calibration["status"] == "READY":
            observed = load_graph_session(
                str(baselines[1] / f"{eid}_partial_session.json")
            )["graph_spec"]
            propagation = propagate_measurement_uncertainty(
                observed,
                bundle,
                root=calibration_path.parent,
                draws=draws,
                input_image_sha256=image_hashes,
            )
        reportability = quantitative_reportability(
            layers[eid],
            calibration,
            propagation,
            full_support=bool(mask.all()),
            periodic=False,
            independent_validation=independent,
        )
        material.append(
            {
                "edge_id": eid,
                "pixel_domain_diagnostics": material_geometry(points, mask),
                "measurement_propagation": propagation,
                "reportability": reportability,
                "support_evidence_ref": os.path.relpath(
                    baselines[1] / f"{eid}_supported_geometry.json", output
                ),
            }
        )
    loops = read(baselines[1] / "periodic_identifiability.json")
    loop_envelopes = {}
    for eid, record in loops.items():
        alternatives = []
        for candidate in record["candidates"]:
            if candidate["curve3d"] is None:
                continue
            points = np.asarray(candidate["curve3d"])
            alternatives.append(
                {
                    "hypothesis_id": candidate["hypothesis_id"],
                    "image_rmse_px": candidate["image_rmse_px"],
                    "model_geometry_px": material_geometry(
                        points, np.ones(len(points), bool), periodic=True
                    ),
                }
            )
        loop_envelopes[eid] = {
            "identifiability_state": record["state"],
            "alternatives": alternatives,
            "scope": "model geometry per correspondence hypothesis, not unique physical loop size or a probabilistic mixture",
        }
    write_json(
        output / "material_quantities.json",
        {
            "objects": material,
            "periodic_hypothesis_envelopes": loop_envelopes,
            "missing_material_measurements": [
                "specimen thickness and ROI volume",
                "crystal-to-sample orientation",
                "verified Burgers vector and diffraction g",
                "complete ROI line inventory",
            ],
            "experimental_nm_quantities_emitted": calibration[
                "experimental_calibration_permitted"
            ],
        },
    )
    print("evaluating same-evidence baselines on held-out-view folds", flush=True)
    matched = run_matched_baselines(output, baselines[2])
    synthetic = run_synthetic_validation(output, draws=draws, repeats=repeats)
    render_quantitative_status(output, matched, synthetic)
    required = [
        "confirmed export mapping and raw stack/acquisition log",
        "scale, tilt-axis, affine and registration calibration with joint covariance",
        "independently measured source localization covariance and correlation length",
        "thickness/volume, crystal orientation, g and b for requested material quantities",
        "two-expert centerline signoff or an independently validated source detector",
        "untouched object registry and independent 3-D reference with uncertainty",
        "validated interval coverage and resolution of association/topology ambiguity",
    ]
    write_json(
        output / "data_requirements.json",
        {
            "status": "DATA_COMPLETION_REQUIRED",
            "requirements": required,
            "nominal_metadata_recovered": bool(metadata),
            "calibration_ready": calibration["status"] == "READY",
            "independent_reference_ready": independent["status"]
            not in {"BLOCKED_INDEPENDENT_DATA"},
            "parallel_work": "code and synthetic checks can run while independent measurements and data provenance are completed",
        },
    )
    checks = {
        "baseline_artifacts_unchanged": all(
            hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == sha
            for p, sha in baseline_hashes.items()
        ),
        "implementation_hashes_match": all(
            hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == sha
            for p, sha in execution["implementation_sha256"].items()
        ),
        "same_evidence_baselines_audited": all(
            r["same_evidence_budget"]
            for r in matched["fold_results"]
            if r["view_subset"] == "all_training"
        ),
        "baselines_exclude_held_view": all(
            r["held_view_excluded"] for r in matched["fold_results"]
        ),
        "baseline_partial_domains_preserved": all(
            not r["source_domain_renormalized"] for r in matched["fold_results"]
        ),
        "synthetic_measurement_propagation_runs": synthetic[
            "nominal_propagation_status"
        ]
        == "PROPAGATED_CONDITIONALLY",
        "coverage_is_reported_without_forcing_pass": all(
            r["n_units"] == repeats for r in synthetic["coverage"].values()
        ),
        "unready_data_do_not_emit_unique_material_claims": all(
            not r["reportability"]["unique_material_quantities_permitted"]
            for r in material
        ),
        "independent_accuracy_not_assumed": (
            not independent["absolute_3d_accuracy_permitted"]
            if independent["status"] == "BLOCKED_INDEPENDENT_DATA"
            else True
        ),
    }
    acceptance = {
        "schema": "quantitative-integration-acceptance-v1",
        "engineering_status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "experimental_quantitative_status": "BLOCKED_PENDING_MEASUREMENTS_AND_INDEPENDENT_VALIDATION",
        "calibration_status": calibration["status"],
        "independent_validation_status": independent["status"],
        "source_metadata_status": "NOMINAL_ONLY" if metadata else "UNAVAILABLE",
        "synthetic_coverage_status": {
            k: v["status"] for k, v in synthetic["coverage"].items()
        },
        "scope": "quantitative code integration and software checks, not completed experimental quantitative validation",
    }
    write_json(output / "acceptance.json", acceptance)
    print(json.dumps(acceptance, indent=2), flush=True)
    return acceptance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--independent-manifest", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--metadata-dependency-dir", type=Path)
    parser.add_argument("--fiducials", type=Path)
    parser.add_argument("--development-registry", type=Path)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    result = run(
        args.output.resolve(),
        calibration_path=args.calibration,
        independent_path=args.independent_manifest,
        predictions_path=args.predictions,
        metadata_dependency_dir=args.metadata_dependency_dir,
        draws=args.draws,
        repeats=args.repeats,
        fiducials_path=args.fiducials,
        development_registry_path=args.development_registry,
    )
    raise SystemExit(0 if result["engineering_status"] == "PASS" else 2)
