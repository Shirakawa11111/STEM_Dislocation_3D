"""Rerun the declared Mo image-to-3D workflow from native images."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from stem3d.io.image_route_session import run_image_route_session, write_json
from stem3d.resources import DEMO_SESSION
from stem3d.workflows.mo_fold_topology import run as run_fold_topology
from stem3d.workflows.mo_integration_acceptance import check as check_integration
from stem3d.workflows.mo_quantitative_validation import run as run_quantitative
from stem3d.workflows.mo_route_decision import run as run_decision

ROOT = Path(__file__).resolve().parents[2]


STAGES = ("01_integration", "02_decision", "03_fold_topology", "04_quantitative")
PARTIAL_EDGES = ("C03_upper", "C03_lower", "C05_right")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def snapshots(paths):
    output = {}
    for path in map(Path, paths):
        members = (
            sorted(p for p in path.rglob("*") if p.is_file())
            if path.is_dir()
            else [path]
        )
        for member in members:
            if member.is_file():
                output[str(member.resolve())] = digest(member)
    return output


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def geometry_sources(root, declared_edges):
    integration = root / "01_integration/reconstruction_session.json"
    integrated = read(integration) if integration.is_file() else {}
    controls = integrated.get("result", {}).get("edge_control_points", {})
    rows = []
    for edge in declared_edges:
        eid = edge["edge_id"]
        source = integration
        status = (
            "AVAILABLE_CONDITIONAL_GEOMETRY"
            if eid in controls
            else "NO_AVAILABLE_GEOMETRY"
        )
        fit_status = integrated.get("result", {}).get("geometry_status")
        support_source, support_summary = None, None
        if eid in PARTIAL_EDGES:
            source = root / f"02_decision/{eid}_partial_session.json"
            record_path = root / f"02_decision/{eid}_partial_fit.json"
            support_source = root / f"02_decision/{eid}_supported_geometry.json"
            payload = read(source) if source.is_file() else {}
            record = read(record_path) if record_path.is_file() else {}
            fit_status = record.get("status", "NOT_EVALUATED")
            available = eid in payload.get("result", {}).get("edge_control_points", {})
            status = (
                "AVAILABLE_CONDITIONAL_GEOMETRY"
                if available and fit_status in {"ok", "ok_calibration_rollback"}
                else "NO_AVAILABLE_GEOMETRY"
            )
            if support_source.is_file():
                support = read(support_source).get("edges", [])
                if support:
                    mask = support[0].get("resolved_mask", [])
                    support_summary = {
                        "resolved_samples": sum(bool(value) for value in mask),
                        "total_samples": len(mask),
                        "full_sample_domain_resolved": bool(mask) and all(mask),
                    }
        rows.append(
            {
                "edge_id": eid,
                "roi_id": eid.split("_")[0],
                "periodic": bool(edge.get("periodic", False)),
                "status": status,
                "solver_status": fit_status,
                "geometry_source_session": str(source) if source.is_file() else None,
                "geometry_source_sha256": digest(source) if source.is_file() else None,
                "supported_geometry_source": (
                    str(support_source)
                    if support_source is not None and support_source.is_file()
                    else None
                ),
                "support_summary": support_summary,
                "integration_geometry_also_available": eid in controls,
                "source_role": "conditional component visualization; not an independently validated global graph",
            }
        )
    return rows


def update_summary(state, output, declared_edges):
    state["geometry_components"] = geometry_sources(output, declared_edges)
    completed = [r for r in state["stages"] if r.get("execution_status") == "COMPLETED"]
    all_executed = len(completed) == len(STAGES)
    state["engineering_result"] = {
        "status": (
            "PASS"
            if all_executed and all(r.get("status") == "PASS" for r in completed)
            else "INCOMPLETE_OR_FAILED_CHECKS"
        ),
        "completed_stages": len(completed),
        "required_stages": len(STAGES),
    }
    available = [
        r["edge_id"]
        for r in state["geometry_components"]
        if r["status"] == "AVAILABLE_CONDITIONAL_GEOMETRY"
    ]
    state["conditional_geometry_result"] = {
        "status": "CONDITIONAL_COMPONENTS_AVAILABLE" if available else "NOT_AVAILABLE",
        "available_edge_ids": available,
        "all_declared_edges_have_geometry": len(available) == len(declared_edges),
        "components_are_one_joint_fit": False,
        "global_joint_covariance_emitted": False,
        "physical_endpoint_or_topology_confirmation": False,
    }
    quantitative_path = output / "04_quantitative/acceptance.json"
    quantitative = read(quantitative_path) if quantitative_path.is_file() else {}
    state["scientific_quantitative_result"] = {
        "status": quantitative.get("experimental_quantitative_status", "NOT_EVALUATED"),
        "calibration_status": quantitative.get("calibration_status", "NOT_EVALUATED"),
        "independent_validation_status": quantitative.get(
            "independent_validation_status", "NOT_EVALUATED"
        ),
        "scientific_confirmation_established": False,
    }
    write_json(output / "workflow_run.json", state)


def run(
    output,
    *,
    session=None,
    metadata_dependency_dir=None,
    draws=64,
    repeats=16,
    resume=False,
    progress=None,
    quantitative_inputs=None,
):
    output = Path(output).resolve()
    session = Path(session or DEMO_SESSION).resolve()
    raw = read(session)
    image_paths = [
        (
            (session.parent / view["img"]).resolve()
            if not Path(view["img"]).is_absolute()
            else Path(view["img"])
        )
        for view in raw["views"]
    ]
    if not all(path.is_file() for path in image_paths):
        raise FileNotFoundError("a declared native input image is unavailable")
    declared_edges = raw["edges"]
    if (
        len(declared_edges) != 7
        or len({e["edge_id"].split("_")[0] for e in declared_edges}) != 6
    ):
        raise ValueError(
            "this Mo workflow requires the unchanged seven declared edges and six ROI groups"
        )
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "workflow_run.json"
    source_hashes = snapshots([session, *image_paths])
    if resume:
        state = read(manifest_path)
        if state["original_input_sha256"] != source_hashes:
            raise ValueError(
                "cannot resume with changed native images or input session"
            )
    else:
        if any(
            (output / name).exists() and any((output / name).iterdir())
            for name in STAGES
        ):
            raise ValueError(
                "stage directories already contain results; use --resume for this same workflow"
            )
        state = {
            "schema": "mo-full-workflow-run-v1",
            "status": "RUNNING",
            "started_utc": now(),
            "input_session": str(session),
            "original_input_sha256": source_hashes,
            "input_view_ids": [r["id"] for r in raw["views"]],
            "declared_edge_ids": [e["edge_id"] for e in declared_edges],
            "roi_ids": sorted({e["edge_id"].split("_")[0] for e in declared_edges}),
            "human_seed_policy": "preserve declared route seeds and open/closed hypotheses; no automatic-discovery claim",
            "calibration_policy": "preserve original nominal geometry; recovered microscope metadata remains unverified",
            "source_extraction_policy": "native images reread; image evidence and fold caches are created only inside this workflow",
            "environment": {
                key: os.environ.get(key)
                for key in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                    "MPLCONFIGDIR",
                )
            },
            "metadata_dependency_dir": (
                str(metadata_dependency_dir) if metadata_dependency_dir else None
            ),
            "stages": [],
        }
    state["status"] = "RUNNING"
    update_summary(state, output, declared_edges)
    integration, decision, fold, quantitative = [output / name for name in STAGES]

    def integration_stage():
        run_image_route_session(
            session, integration, progress=lambda message: print(message, flush=True)
        )
        return check_integration(integration)

    common = [
        ROOT / "stem3d/core/curves/continuous_curve_graph.py",
        ROOT / "stem3d/core/curves/image_routes.py",
        ROOT / "stem3d/core/curves/image_route_integration.py",
        ROOT / "stem3d/io/session.py",
    ]
    specifications = [
        (
            STAGES[0],
            integration_stage,
            [
                session,
                *image_paths,
                *common,
                ROOT / "stem3d/io/image_route_session.py",
                ROOT / "stem3d/workflows/mo_integration_acceptance.py",
            ],
            [],
        ),
        (
            STAGES[1],
            lambda: run_decision(
                integration, decision, current_baseline_directory=integration
            ),
            [integration, *common, ROOT / "stem3d/workflows/mo_route_decision.py"],
            [integration / "acceptance.json"],
        ),
        (
            STAGES[2],
            lambda: run_fold_topology(integration / "input_session.json", fold),
            [
                integration / "input_session.json",
                *image_paths,
                *common,
                ROOT / "stem3d/workflows/mo_fold_topology.py",
                ROOT / "stem3d/io/fold_route_evidence.py",
                ROOT / "stem3d/core/curves/fold_route_topology.py",
            ],
            [integration / "input_session.json"],
        ),
        (
            STAGES[3],
            lambda: run_quantitative(
                quantitative,
                upstream_dirs={
                    "integration": integration,
                    "decision": decision,
                    "fold_topology": fold,
                },
                metadata_dependency_dir=metadata_dependency_dir,
                draws=draws,
                repeats=repeats,
                **(quantitative_inputs or {}),
            ),
            [
                integration,
                decision,
                fold,
                ROOT / "stem3d/workflows/mo_quantitative_validation.py",
                ROOT / "stem3d/io/quantitative_calibration.py",
                ROOT / "stem3d/core/curves/quantitative_validation.py",
            ],
            [
                decision / "layered_decisions.json",
                decision / "periodic_identifiability.json",
                fold / "acceptance.json",
                *[decision / f"{eid}_supported_geometry.json" for eid in PARTIAL_EDGES],
            ],
        ),
    ]
    for name, callback, inputs, prerequisites in specifications:
        if progress:
            progress(STAGES.index(name) / len(STAGES), name)
        directory = output / name
        directory.mkdir(parents=True, exist_ok=True)
        previous = next((r for r in state["stages"] if r["stage_id"] == name), None)
        input_hashes = snapshots(inputs)
        if previous and previous.get("execution_status") == "COMPLETED":
            if previous["input_sha256"] != input_hashes or previous[
                "output_sha256"
            ] != snapshots([directory]):
                raise ValueError(f"cannot reuse changed completed stage {name}")
            print(f"{name}: verified same-workflow outputs retained", flush=True)
            continue
        row = {
            "stage_id": name,
            "output_dir": str(directory),
            "execution_status": "RUNNING",
            "status": "RUNNING",
            "started_utc": now(),
            "input_sha256": input_hashes,
            "entrypoint": {
                STAGES[
                    0
                ]: "run_image_route_session + check_mo_image_route_integration.check",
                STAGES[1]: "run_mo_route_decision.run",
                STAGES[2]: "run_mo_fold_topology.run",
                STAGES[3]: "run_mo_quantitative_validation.run",
            }[name],
        }
        if previous:
            row["previous_attempts"] = [
                *previous.get("previous_attempts", []),
                {k: v for k, v in previous.items() if k != "previous_attempts"},
            ]
            state["stages"].remove(previous)
        if name == STAGES[2]:
            row["archival_hash_regression_only"] = [
                "LATEST/230_mo_image_route_integration",
                "LATEST/231_mo_route_decision",
            ]
            row["archival_selected_paths_or_geometry_used_for_training"] = False
        state["stages"].append(row)
        update_summary(state, output, declared_edges)
        start = perf_counter()
        missing = [str(p) for p in prerequisites if not p.is_file()]
        if missing:
            row.update(
                execution_status="SKIPPED_MISSING_UPSTREAM",
                status="BLOCKED",
                missing_upstream=missing,
            )
        else:
            print(f"{name}: starting actual computation", flush=True)
            with (directory / "stage.log").open("a", encoding="utf-8") as log:
                try:
                    with (
                        redirect_stdout(Tee(sys.stdout, log)),
                        redirect_stderr(Tee(sys.stderr, log)),
                    ):
                        result = callback()
                    row.update(
                        execution_status="COMPLETED",
                        status=result.get(
                            "engineering_status",
                            result.get(
                                "integration_acceptance",
                                result.get("status", "UNKNOWN"),
                            ),
                        ),
                        result=result,
                    )
                except Exception as exc:
                    row.update(
                        execution_status="FAILED",
                        status="FAILED",
                        error_type=type(exc).__name__,
                        error=str(exc),
                    )
                    error = {
                        "stage_id": name,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                    write_json(directory / "stage_error.json", error)
                    print(error["traceback"], file=log)
                    print(
                        f"{name}: failed; retaining all generated components: {exc}",
                        flush=True,
                    )
        row["elapsed_seconds"] = perf_counter() - start
        row["finished_utc"] = now()
        row["output_sha256"] = snapshots([directory])
        update_summary(state, output, declared_edges)
        print(
            f"{name}: {row['execution_status']} / {row['status']} in {row['elapsed_seconds']:.1f}s",
            flush=True,
        )
    state["status"] = (
        "COMPLETED"
        if all(r["execution_status"] == "COMPLETED" for r in state["stages"])
        else "COMPLETED_WITH_STAGE_FAILURES"
    )
    state["finished_utc"] = now()
    state["elapsed_stage_seconds"] = sum(
        r.get("elapsed_seconds", 0) for r in state["stages"]
    )
    state["original_inputs_unchanged"] = (
        snapshots([session, *image_paths]) == source_hashes
    )
    update_summary(state, output, declared_edges)
    if progress:
        progress(1.0, state["status"])
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--session",
        type=Path,
        default=DEMO_SESSION,
    )
    parser.add_argument("--metadata-dependency-dir", type=Path)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run(
        args.output,
        session=args.session,
        metadata_dependency_dir=args.metadata_dependency_dir,
        draws=args.draws,
        repeats=args.repeats,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "engineering_result",
                    "conditional_geometry_result",
                    "scientific_quantitative_result",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    raise SystemExit(
        0
        if result["status"] == "COMPLETED"
        and result["engineering_result"]["status"] == "PASS"
        else 2
    )
