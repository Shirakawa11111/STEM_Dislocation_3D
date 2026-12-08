"""Build independent centerline-validation evidence without 3-D outcomes."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

TRACE_SCHEMA = "osm-cgi-mo-centerline-traces-v1"
PLAN_SCHEMA = "osm-cgi-mo-centerline-validation-plan-v1"
EVIDENCE_SCHEMA = "osm-cgi-mo-centerline-validation-evidence-v1"
METRIC_KEYS = (
    "symmetric_mean_centerline_error_px",
    "symmetric_hd95_centerline_error_px",
    "view_level_failure_fraction",
    "missing_evidence_fraction",
)


def _canonical_hash(payload):
    cleaned = {
        key: value
        for key, value in payload.items()
        if key not in {"frozen_copy_sha256", "evidence_file"}
    }
    encoded = json.dumps(
        cleaned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def centerline_evidence_freeze_sha256(payload):
    return _canonical_hash(dict(payload))


def _read_lock(lock, root):
    if not isinstance(lock, Mapping):
        raise ValueError("trace file lock is missing")
    path = Path(str(lock.get("path", "")))
    path = path if path.is_absolute() else Path(root) / path
    if not path.is_file():
        raise ValueError(f"locked trace file does not exist: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != lock.get("sha256"):
        raise ValueError(f"locked trace SHA-256 mismatch: {path}")
    if lock.get("verification_status") != "verified":
        raise ValueError(f"trace file is not marked verified: {path}")
    return path, json.loads(path.read_text(encoding="utf-8"))


def _trace_map(payload, *, expected_role):
    if payload.get("schema") != TRACE_SCHEMA:
        raise ValueError("unsupported centerline trace schema")
    if payload.get("role") != expected_role:
        raise ValueError(
            f"expected trace role {expected_role!r}, got {payload.get('role')!r}"
        )
    output = {}
    for row in payload.get("traces", []):
        key = (str(row["roi_id"]), str(row["view_id"]), str(row["edge_id"]))
        points = np.asarray(row["points_xy"], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError(f"trace {key!r} must have shape (N>=2,2)")
        if not np.all(np.isfinite(points)) or key in output:
            raise ValueError(f"trace {key!r} is non-finite or duplicated")
        output[key] = points
    return output


def _curve_metrics(left, right):
    distances = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2)
    directed = np.concatenate(
        (
            np.min(distances, axis=1),
            np.min(distances, axis=0),
        )
    )
    return float(
        0.5 * (np.mean(np.min(distances, axis=1)) + np.mean(np.min(distances, axis=0)))
    ), float(np.quantile(directed, 0.95))


def build_centerline_validation_evidence(plan, *, root):
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("unsupported centerline validation plan schema")
    if plan.get("status") != "PREFROZEN_VALIDATION_PLAN":
        raise ValueError("centerline validation plan is not prefrozen")
    if plan.get("selection_uses_reconstruction_outcomes") is not False:
        raise ValueError("centerline validation plan leaks 3-D outcomes")
    reference_locks = plan.get("reference_files", [])
    if len(reference_locks) != 2:
        raise ValueError("exactly two independent expert reference files are required")
    method_locks = plan.get("method_files", [])
    if len(method_locks) < 1:
        raise ValueError("at least one locked method output file is required")
    references = []
    annotators = []
    for lock in reference_locks:
        _, payload = _read_lock(lock, root)
        references.append(_trace_map(payload, expected_role="expert_reference"))
        annotators.append(str(payload.get("annotator_id", "")))
    if any(not value for value in annotators) or len(set(annotators)) != 2:
        raise ValueError("expert centerline references are not independent")
    _, method_payload = _read_lock(method_locks[0], root)
    method = _trace_map(method_payload, expected_role="method_output")

    union = set(references[0]) | set(references[1])
    shared = set(references[0]) & set(references[1])
    if not union:
        raise ValueError("expert centerline references are empty")
    missing_reference = len(union - shared)
    method_failures = len(shared - set(method))
    unit_rows = []
    pooled_hd95 = []
    for key in sorted(shared & set(method)):
        expert_metrics = [
            _curve_metrics(method[key], reference[key]) for reference in references
        ]
        mean_error = float(np.mean([value[0] for value in expert_metrics]))
        hd95_error = float(np.mean([value[1] for value in expert_metrics]))
        expert_disagreement = _curve_metrics(references[0][key], references[1][key])
        pooled_hd95.append(hd95_error)
        unit_rows.append(
            {
                "roi_id": key[0],
                "view_id": key[1],
                "edge_id": key[2],
                "method_mean_error_px": mean_error,
                "method_hd95_error_px": hd95_error,
                "expert_mean_disagreement_px": expert_disagreement[0],
                "expert_hd95_disagreement_px": expert_disagreement[1],
            }
        )
    metrics = {
        "symmetric_mean_centerline_error_px": (
            float(np.mean([row["method_mean_error_px"] for row in unit_rows]))
            if unit_rows
            else 0.0
        ),
        "symmetric_hd95_centerline_error_px": (
            float(np.quantile(pooled_hd95, 0.95)) if pooled_hd95 else 0.0
        ),
        "view_level_failure_fraction": method_failures / max(len(shared), 1),
        "missing_evidence_fraction": missing_reference / len(union),
    }
    limits = dict(plan.get("prefrozen_limits", {}))
    if set(limits) != {f"{key}_max" for key in METRIC_KEYS}:
        raise ValueError("centerline prefrozen limits are incomplete or reordered")
    for key in METRIC_KEYS:
        limit = limits[f"{key}_max"]
        if not isinstance(limit, (int, float)) or not math.isfinite(float(limit)):
            raise ValueError(f"centerline limit {key!r} is not finite")
        if float(limit) < 0.0:
            raise ValueError(f"centerline limit {key!r} is negative")
    passed = bool(unit_rows) and all(
        metrics[key] <= float(limits[f"{key}_max"]) for key in METRIC_KEYS
    )
    evidence = {
        "schema": EVIDENCE_SCHEMA,
        "status": "FROZEN_VALIDATION_COMPLETE",
        "method": plan["method"],
        "reference_role": "two_expert_frozen_annotations",
        "validation_status": "passed" if passed else "failed",
        "selection_uses_reconstruction_outcomes": False,
        "known_truth_or_expert_reference": True,
        "frozen_roi_ids": sorted({key[0] for key in union}),
        "frozen_view_ids": sorted({key[1] for key in union}),
        "independent_annotator_ids": annotators,
        "metrics": metrics,
        "prefrozen_limits": limits,
        "aggregation_contract": {
            "statistical_unit": "roi_view_edge_trace",
            "curve_points_are_replicates": False,
            "symmetric_mean": "mean of per-unit errors averaged over two experts",
            "symmetric_hd95": "95th percentile of per-unit HD95 averaged over two experts",
            "failure_fraction": "missing method units divided by shared expert units",
            "missing_fraction": "expert key disagreement divided by expert key union",
        },
        "unit_rows": unit_rows,
        "reference_files": list(reference_locks),
        "method_files": list(method_locks),
        "registered_utc": plan["registered_utc"],
        "registrar_id": plan["registrar_id"],
        "frozen_copy_sha256": None,
        "claim_boundary": (
            "Centerline validation is independent of 3-D outcomes. Passing "
            "permits the centerline evidence gate only; it does not establish "
            "experimental 3-D accuracy."
        ),
    }
    evidence["frozen_copy_sha256"] = centerline_evidence_freeze_sha256(evidence)
    return evidence


def write_centerline_evidence(evidence, output, inline_output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding="utf-8")
    inline = dict(evidence)
    inline["evidence_file"] = {
        "path": str(output),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "verification_status": "verified",
    }
    inline_output = Path(inline_output).resolve()
    inline_output.parent.mkdir(parents=True, exist_ok=True)
    inline_output.write_text(
        json.dumps(inline, indent=2, allow_nan=False), encoding="utf-8"
    )
    return inline
