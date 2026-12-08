"""Rerun source allocation and parameter mapping inside every LOVO fold."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from stem3d.core.curves.fold_route_topology import (
    FoldRouteConfig,
    TopologyComparison,
    aggregate_fold_topologies,
    comparison_association,
    execute_fold,
    fingerprint,
)
from stem3d.core.curves.image_routes import source_pixels
from stem3d.io.fold_route_evidence import ViewLocalImageProvider
from stem3d.io.image_route_session import write_json
from stem3d.parallel import parallel_map

ROOT = Path(__file__).resolve().parents[2]


COMPARISONS = (
    TopologyComparison("open_closed", ("C03_upper",), ("open", "closed")),
    TopologyComparison(
        "missing_continuation", ("C03_lower",), ("continuation", "independent_segments")
    ),
    TopologyComparison(
        "independent_shared",
        ("C03_lower", "C03_upper"),
        ("independent_crossing", "shared_node"),
    ),
)


def snapshot(paths):
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in paths
        for path in sorted(directory.rglob("*.json"))
    }


def fold_summary(fold):
    assignment = fold["training"]["assignment"]
    return {
        "held_view_id": fold["held_view_id"],
        "training_view_ids": fold["training"]["training_view_ids"],
        "parameter_bounds_px": fold["training"]["parameter_bounds_px"],
        "assignment_status": assignment["status"],
        "normalized_assignment_margin": assignment["normalized_margin"],
        "comparison_association": {
            case.comparison_id: comparison_association(
                fold["training"], case.edge_ids, 0.1
            )
            for case in COMPARISONS
        },
        "native_pixels_consumed": fold["training"]["capacity_audit"][
            "n_source_pixels_consumed"
        ],
        "illegal_duplicate_pixels": fold["training"]["capacity_audit"][
            "n_illegal_duplicate_pixels"
        ],
        "leakage_checks": fold["leakage_checks"],
        "training_state_sha256": fold["training"]["training_state_sha256"],
        "training_lock_sha256": fold["training_lock_sha256"],
        "held_coverage": {
            eid: row.get("held_domain_coverage")
            for eid, row in fold["held_validation"].items()
        },
        "comparisons": [
            {
                "comparison_id": r["comparison_id"],
                "training_comparability": r["training_comparability"],
                "hypotheses": [
                    {
                        "hypothesis_id": h["hypothesis_id"],
                        "fit_status": h["fit"]["status"],
                        "held_score_status": h["held_score"]["state"],
                        "rmse_px": h["held_score"]["rmse_px"],
                    }
                    for h in r["hypotheses"]
                ],
            }
            for r in fold["comparisons"]
        ],
    }


def poison_held_evidence(evidence, view_id, config):
    poisoned = copy.deepcopy(evidence)
    shift = np.array([2048.0, -2048.0])
    for fid, p in list(poisoned.proposals[view_id].items()):
        points = p.points + shift
        poisoned.proposals[view_id][fid] = replace(
            p,
            points=points,
            pixels=source_pixels(points, poisoned.source_shapes[view_id]),
        )
    return poisoned


def render(summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(COMPARISONS), figsize=(13, 4), layout="constrained")
    colors = ("#087f8c", "#b04455")
    titles = {
        "open_closed": "Open / Partial Closed",
        "missing_continuation": "Continuation / Independent Segments",
        "independent_shared": "Independent / Shared Node",
    }
    for ax, case in zip(axes, COMPARISONS):
        for color, kind in zip(colors, case.hypotheses):
            points = []
            for fold in summary:
                comparison = next(
                    r
                    for r in fold["comparisons"]
                    if r["comparison_id"] == case.comparison_id
                )
                row = next(
                    (h for h in comparison["hypotheses"] if h["hypothesis_id"] == kind),
                    None,
                )
                points.append(
                    np.nan if row is None or row["rmse_px"] is None else row["rmse_px"]
                )
            ax.plot(
                [f["held_view_id"] for f in summary],
                points,
                "o-",
                color=color,
                lw=1.5,
                ms=4,
                label=kind.replace("_", " "),
            )
        ax.axhline(5, color="#777777", lw=0.8, ls=":")
        ax.set_title(titles[case.comparison_id], fontsize=10)
        ax.set_xlabel("Held-out view")
        ax.set_ylabel("Held-out source RMSE (px)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Held-out-view topology scores", fontsize=13)
    fig.savefig(output / "fold_scores.png", dpi=180)
    plt.close(fig)


def _fold_task(task):
    """Run one held-out-view fold or contamination challenge in a fresh provider."""
    kind, session, cache_dir, output, config, held, extracted = task
    provider = ViewLocalImageProvider(session, cache_dir, extracted=extracted)
    if kind == "fold":
        return _run_fold(provider, held, output, config)
    return _run_challenge(provider, held, config)


def _run_fold(provider, held, output, config):
    print(f"fold {held}: allocating and mapping training views", flush=True)

    def locked(payload):
        write_json(output / f"training_locks/held_{held}.json", payload)
        print(f"fold {held}: training locked; scoring held-out image", flush=True)

    fold = execute_fold(
        provider.design, held, provider, COMPARISONS, config, training_locked=locked
    )
    fold["provider_access_log"] = provider.events
    expected = [(v, "training") for v in provider.design.views if v != held] + [
        (held, "scoring")
    ]
    actual = [(r["view_id"], r["purpose"]) for r in fold["provider_access_log"]]
    fold["leakage_checks"]["provider_access_order_verified"] = actual == expected
    write_json(output / f"folds/held_{held}.json", fold)
    print(
        f"fold {held}: {fold['training']['assignment']['status']}, capacity violations={fold['training']['capacity_audit']['n_illegal_duplicate_pixels']}",
        flush=True,
    )
    return fold


def _run_challenge(provider, held, config):
    """Repeat a fold with corrupted held-out evidence; training must not change."""
    print(f"fold {held}: held-evidence contamination challenge", flush=True)

    def poisoned_provider(v, purpose):
        evidence = provider(v, purpose)
        return (
            poison_held_evidence(evidence, v, config)
            if purpose == "scoring"
            else evidence
        )

    return execute_fold(provider.design, held, poisoned_provider, COMPARISONS, config)


def run(session, output, *, audit_views=(0, 7)):
    output.mkdir(parents=True, exist_ok=True)
    baselines = (
        ROOT / "LATEST/230_mo_image_route_integration",
        ROOT / "LATEST/231_mo_route_decision",
    )
    baseline_hashes = snapshot(baselines)
    provider = ViewLocalImageProvider(
        session, output / "view_evidence", progress=lambda s: print(s, flush=True)
    )
    config = FoldRouteConfig()
    method = {
        "schema": "fold-local-topology-protocol-v1",
        "config": asdict(config),
        "comparisons": [asdict(c) for c in COMPARISONS],
        "hypothesis_provenance": "finite external topology menu; fold-local source allocation and source-domain mapping",
        "source_assignment": "simultaneous image-only native-pixel MILP, no L230 or L231 selected routes",
        "association_certificate": "target-conditioned alternatives with all competing edges free; normalized by compared edge-view groups",
        "heldout_policy": "request only after all training fits are locked; primary image-only scoring source common to all hypotheses",
        "closed_policy": "observed source maps to [0,0.75]; [0.75,1] is unobserved closure",
        "cohort_role": "development_reuse",
        "scientific_confirmation_established": False,
        "threshold_role": "inherited development thresholds; not a new calibrated physical decision threshold",
    }
    protocol = output / "protocol.json"
    if protocol.exists() and fingerprint(
        json.loads(protocol.read_text(encoding="utf-8"))
    ) != fingerprint(method):
        raise ValueError(
            "output protocol is already frozen with different settings; use a new output directory"
        )
    write_json(protocol, method)
    sources = [
        Path(__file__).resolve(),
        ROOT / "stem3d/core/curves/fold_route_topology.py",
        ROOT / "stem3d/io/fold_route_evidence.py",
        ROOT / "stem3d/core/curves/partial_image_routes.py",
        ROOT / "stem3d/core/curves/route_decision.py",
        ROOT / "stem3d/core/curves/continuous_curve_graph.py",
        ROOT / "stem3d/core/curves/image_routes.py",
        ROOT / "stem3d/core/curves/topology_selection.py",
    ]
    execution = {
        "method_protocol_sha256": fingerprint(method),
        "input_session_sha256": hashlib.sha256(Path(session).read_bytes()).hexdigest(),
        "implementation_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        "baseline_artifact_sha256": baseline_hashes,
    }
    write_json(output / "execution_manifest.json", execution)
    views = list(provider.design.views)
    audited = [held for held in audit_views if held in views]
    # Views are extracted once, in the order the first fold requests them;
    # every fold and contamination challenge then runs in its own process.
    extracted = provider.extract([v for v in views if v != views[0]] + [views[0]])
    tasks = [
        ("fold", session, provider.cache_dir, output, config, held, extracted)
        for held in views[:1]
    ]
    tasks += [
        ("fold", session, provider.cache_dir, output, config, held, None)
        for held in views[1:]
    ]
    tasks += [
        ("challenge", session, provider.cache_dir, output, config, held, None)
        for held in audited
    ]
    results = parallel_map(_fold_task, tasks)
    folds = results[: len(views)]
    challenges = dict(zip(audited, results[len(views) :]))
    report = aggregate_fold_topologies(
        folds, COMPARISONS, config, freeze_evidence_ref="protocol.json"
    )
    report["cohort_role"] = method["cohort_role"]
    report["scientific_confirmation_established"] = False
    write_json(output / "topology_comparison.json", report)
    audits = []
    for held in audited:
        challenged = challenges[held]
        original = next(f for f in folds if f["held_view_id"] == held)
        checks = {
            "assignment_and_parameter_state_unchanged": original["training"][
                "training_state_sha256"
            ]
            == challenged["training"]["training_state_sha256"],
            "initialization_and_training_fit_unchanged": original[
                "training_lock_sha256"
            ]
            == challenged["training_lock_sha256"],
            "held_evidence_actually_changed": original["held_evidence_sha256"]
            != challenged["held_evidence_sha256"],
        }
        audits.append(
            {
                "held_view_id": held,
                "checks": checks,
                "original_training_sha256": original["training_lock_sha256"],
                "challenged_training_sha256": challenged["training_lock_sha256"],
                "challenged_held_validation": {
                    eid: row["state"]
                    for eid, row in challenged["held_validation"].items()
                },
            }
        )
    write_json(output / "held_contamination_audit.json", audits)
    summary = [fold_summary(f) for f in folds]
    write_json(output / "fold_summary.json", summary)
    write_json(output / "input_evidence_manifest.json", provider.input_manifest)
    render(summary, output)

    def hypotheses():
        return [h for f in folds for c in f["comparisons"] for h in c["hypotheses"]]

    checks = {
        "all_eight_views_held_out": {f["held_view_id"] for f in folds}
        == set(provider.design.views),
        "source_allocation_recomputed_in_each_fold": all(
            not f["training"]["baseline_selected_paths_used"] for f in folds
        ),
        "parameter_mapping_uses_only_training_views": all(
            set(f["training"]["parameter_bound_source_views"])
            == set(provider.design.views) - {f["held_view_id"]}
            for f in folds
        ),
        "no_full_data_geometry_initialization": all(
            not f["training"]["full_data_geometry_used"] for f in folds
        ),
        "heldout_evidence_firewall": all(
            all(f["leakage_checks"].values()) for f in folds
        ),
        "native_pixel_capacity": all(
            f["training"]["capacity_audit"]["n_illegal_duplicate_pixels"] == 0
            for f in folds
        ),
        "partial_source_footprints_independently_verified": all(
            f["training"]["independent_partial_audit"]["status"] == "PASS"
            for f in folds
        ),
        "finite_comparisons_executed": all(
            len(c["hypotheses"]) == 2 for f in folds for c in f["comparisons"]
        ),
        "equal_training_evidence_budgets": all(
            c["training_comparability"] == "PASS"
            for f in folds
            for c in f["comparisons"]
        ),
        "equal_held_scoring_budgets": all(
            c["held_score_budget_equal"] is True
            for f in folds
            for c in f["comparisons"]
        ),
        "target_conditioned_assignment_certificates": all(
            c.get("mip_gap") == 0.0 and c["all_other_source_edges_free"]
            for f in folds
            for c in f["training"]["association_certificates"].values()
        ),
        "held_nodes_and_edges_absent_from_training": all(
            h.get("held_view_excluded_from_edges")
            and h.get("held_view_excluded_from_nodes")
            for h in hypotheses()
        ),
        "contamination_challenge_passes": bool(audits)
        and all(all(a["checks"].values()) for a in audits),
        "baselines_unchanged": snapshot(baselines) == baseline_hashes,
        "source_hashes_match_execution": all(
            hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == sha
            for p, sha in execution["implementation_sha256"].items()
        ),
        "invalid_comparisons_never_select_a_winner": all(
            not r["blocking_reasons"] or r["selected_hypothesis_id"] is None
            for r in report["comparisons"]
        ),
    }
    acceptance = {
        "schema": "fold-local-topology-acceptance-v1",
        "engineering_status": "PASS" if all(checks.values()) else "FAIL",
        "strict_lovo_leakage_contract": (
            "PASS"
            if checks["heldout_evidence_firewall"]
            and checks["contamination_challenge_passes"]
            else "FAIL"
        ),
        "checks": checks,
        "fold_count": len(folds),
        "hypothesis_fit_count": len(hypotheses()),
        "topology_decisions": [
            {
                "comparison_id": r["comparison_id"],
                "state": r["state"],
                "blocking_reasons": r["blocking_reasons"],
            }
            for r in report["comparisons"]
        ],
        "scientific_confirmation_established": False,
    }
    write_json(output / "acceptance.json", acceptance)
    print(json.dumps(acceptance, indent=2), flush=True)
    return acceptance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.session.resolve(), args.output.resolve())
    raise SystemExit(0 if result["engineering_status"] == "PASS" else 2)
