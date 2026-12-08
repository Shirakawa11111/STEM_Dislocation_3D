"""Compare a Mo workflow run with the reference results of the paper.

Two comparisons are made:

* a digest of every result number, flag and status in the run's JSON files
  (paths, timestamps, timings and file hashes excluded). Equal digests mean
  the run reproduces the reference run exactly;
* a summary of the outcome: workflow status, the outcome and evidence layers
  of each object, topology states, source-pixel use, reconstructed curves and
  leave-one-view-out scores. Builds of the numerical
  libraries other than the recorded Conda environment change the image
  filtering slightly, so their runs are judged on this summary instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from stem3d.core.curves.continuous_curve_graph import evaluate_edge
from stem3d.resources import DATA

REFERENCE = DATA / "reference" / "mo_demo_reference.json"
REFERENCE_SCHEMA = "stem3d-mo-reference-v1"
EXCLUDED_FILES = {"workflow_progress.json"}
EXCLUDED_KEYS = re.compile(r"elapsed|_bytes$|^environment$")
STATUS = re.compile(r"^[A-Z][A-Z0-9_]*$")
CURVE_SAMPLES = 401


def _relative_name(path: Path, run: Path) -> str:
    name = path.relative_to(run).as_posix()
    return re.sub(r"[0-9a-f]{16}", "*", name)


def _result_values(value, out: list[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not EXCLUDED_KEYS.search(str(key)):
                _result_values(item, out)
    elif isinstance(value, list):
        for item in value:
            _result_values(item, out)
    elif isinstance(value, bool) or value is None:
        out.append(json.dumps(value))
    elif isinstance(value, (int, float)):
        out.append(repr(value))
    elif isinstance(value, str) and STATUS.match(value):
        out.append(value)


def result_digest(run: Path) -> tuple[str, int]:
    """SHA-256 over the result values of all JSON outputs, and their count."""
    run = Path(run).resolve()
    files = sorted(
        (p for p in run.rglob("*.json") if "matplotlib" not in p.parts),
        key=lambda p: _relative_name(p, run),
    )
    digest, count = hashlib.sha256(), 0
    for path in files:
        if path.name in EXCLUDED_FILES:
            continue
        values: list[str] = []
        _result_values(json.loads(path.read_text(encoding="utf-8")), values)
        digest.update(f"{_relative_name(path, run)}\n".encode())
        digest.update("\n".join(values).encode())
        count += len(values)
    return digest.hexdigest(), count


def summary(run: Path) -> dict:
    """Outcome of a run in a form that can be compared across platforms.

    Only the run's JSON files are read, so the input images are not needed.
    """
    run = Path(run).resolve()

    def read(relative):
        return json.loads((run / relative).read_text(encoding="utf-8"))

    manifest = read("workflow_run.json")
    capacity = read("01_integration/integration_report.json")["capacity_audit"]
    curves = {}
    for component in manifest["geometry_components"]:
        eid = component["edge_id"]
        recorded = Path(component["geometry_source_session"])
        session = read(Path(recorded.parent.name) / recorded.name)
        edge = next(e for e in session["edges"] if e["edge_id"] == eid)
        curve = evaluate_edge(
            session["result"]["edge_control_points"][eid],
            np.linspace(0.0, 1.0, CURVE_SAMPLES),
            edge["periodic"],
        )
        curves[eid] = np.round(curve, 3).tolist()
    folds = read("03_fold_topology/fold_summary.json")
    comparisons = {}
    for comparison in read("03_fold_topology/topology_comparison.json")["comparisons"]:
        cid = comparison["comparison_id"]
        scores = {}
        for row in comparison["summary"]:
            hid = row["hypothesis_id"]
            by_view = {}
            for fold in folds:
                hypotheses = next(
                    c for c in fold["comparisons"] if c["comparison_id"] == cid
                )["hypotheses"]
                h = next(h for h in hypotheses if h["hypothesis_id"] == hid)
                by_view[fold["held_view_id"]] = (
                    h["rmse_px"] if h["held_score_status"] == "PASS" else None
                )
            scores[hid] = [by_view[v] for v in sorted(by_view)]
        comparisons[cid] = {"state": comparison["state"], "heldout_rmse_px": scores}
    return {
        "workflow_status": {
            "engineering": manifest["engineering_result"]["status"],
            "geometry": manifest["conditional_geometry_result"]["status"],
            "quantitative": manifest["scientific_quantitative_result"]["status"],
            "stages": {s["stage_id"]: s["status"] for s in manifest["stages"]},
        },
        "source_pixels": capacity["n_source_pixels_consumed"],
        "illegal_duplicate_pixels": capacity["n_illegal_duplicate_pixels"],
        "object_status": {
            o["edge_id"]: {
                "overall": o["overall"],
                "layers": {k: v["state"] for k, v in o["layers"].items()},
            }
            for o in read("02_decision/layered_decisions.json")["objects"]
        },
        "curves": curves,
        "comparisons": comparisons,
    }


def write_reference(run: Path, path: Path = REFERENCE) -> dict:
    digest, count = result_digest(run)
    reference = {
        "schema": REFERENCE_SCHEMA,
        "description": "Mo example run reproducing the results reported in the paper",
        "environment": "macOS arm64, environment/conda-osx-arm64.txt",
        "result_digest": digest,
        "result_values": count,
        "summary": summary(run),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference, indent=1) + "\n", encoding="utf-8")
    return reference


def _distance_to_polyline(points, polyline) -> np.ndarray:
    """Distance from each point to the nearest segment of ``polyline``."""
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    t = np.einsum("ijk,jk->ij", points[:, None, :] - a[None], ab) / np.maximum(
        np.einsum("jk,jk->j", ab, ab), 1e-12
    )
    nearest = a[None] + np.clip(t, 0.0, 1.0)[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - nearest, axis=2).min(axis=1)


def curve_distance(a, b) -> float:
    """Symmetric (Hausdorff) distance between two sampled curves, in pixels.

    Independent of where a closed curve starts.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(
        max(_distance_to_polyline(a, b).max(), _distance_to_polyline(b, a).max())
    )


def _score_change(a, b) -> float:
    a = np.array([np.nan if v is None else v for v in a], dtype=float)
    b = np.array([np.nan if v is None else v for v in b], dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    return float(np.nanmax(np.abs(a - b), initial=0.0))


def compare(run: Path, reference_path: Path = REFERENCE, tolerance_px=5.0) -> dict:
    """Return the verdict EXACT, CONSISTENT or DIFFERENT with its evidence."""
    reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    if reference.get("schema") != REFERENCE_SCHEMA:
        raise ValueError(f"not a {REFERENCE_SCHEMA} file: {reference_path}")
    digest, count = result_digest(run)
    current, expected = summary(run), reference["summary"]
    status_differences = []
    if current["workflow_status"] != expected["workflow_status"]:
        status_differences.append("workflow status")
    layer_differences = []
    for oid, status in expected["object_status"].items():
        found = current["object_status"].get(oid, {})
        if found.get("overall") != status["overall"]:
            status_differences.append(f"{oid} outcome")
        for layer, state in status["layers"].items():
            if found.get("layers", {}).get(layer) != state:
                layer_differences.append(
                    f"{oid} {layer}: {found.get('layers', {}).get(layer)} "
                    f"(reference {state})"
                )
    for cid, comparison in expected["comparisons"].items():
        if current["comparisons"].get(cid, {}).get("state") != comparison["state"]:
            status_differences.append(f"{cid} topology state")
    curve_shift = {
        oid: curve_distance(current["curves"][oid], curve)
        if oid in current["curves"]
        else float("inf")
        for oid, curve in expected["curves"].items()
    }
    score_shift = {}
    for cid, comparison in expected["comparisons"].items():
        scores = current["comparisons"].get(cid, {}).get("heldout_rmse_px", {})
        score_shift[cid] = max(
            (
                _score_change(scores[hid], values) if hid in scores else float("inf")
                for hid, values in comparison["heldout_rmse_px"].items()
            ),
            default=0.0,
        )
    if digest == reference["result_digest"]:
        verdict = "EXACT"
    elif (
        not status_differences
        and current["illegal_duplicate_pixels"] == 0
        and max(curve_shift.values()) <= tolerance_px
        and max(score_shift.values()) <= tolerance_px
    ):
        verdict = "CONSISTENT"
    else:
        verdict = "DIFFERENT"
    return {
        "verdict": verdict,
        "result_values": count,
        "result_digest_matches": digest == reference["result_digest"],
        "status_differences": status_differences,
        "layer_differences": layer_differences,
        "source_pixels": [current["source_pixels"], expected["source_pixels"]],
        "curve_distance_px": curve_shift,
        "heldout_rmse_change_px": score_shift,
        "tolerance_px": tolerance_px,
    }


def format_report(result: dict) -> str:
    lines = [f"Verdict: {result['verdict']}"]
    if result["result_digest_matches"]:
        lines.append(
            f"All {result['result_values']:,} result values match the reference run exactly."
        )
    else:
        lines.append("Result values differ from the reference run.")
        status = result["status_differences"]
        lines.append(
            "Workflow, object and topology outcomes: "
            + ("identical" if not status else "differ in " + ", ".join(status))
        )
        if result["layer_differences"]:
            lines.append("Evidence layers that differ:")
            lines += [f"  {item}" for item in result["layer_differences"]]
        used, expected = result["source_pixels"]
        lines.append(f"Source pixels used: {used:,} (reference {expected:,})")
        lines.append("Largest distance between reconstructed curves (px):")
        lines += [f"  {k:<10} {v:8.3f}" for k, v in result["curve_distance_px"].items()]
        lines.append("Largest held-out RMSE change (px):")
        lines += [
            f"  {k:<20} {v:8.3f}" for k, v in result["heldout_rmse_change_px"].items()
        ]
        lines.append(f"Tolerance: {result['tolerance_px']:g} px")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="workflow output directory")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--tolerance-px", type=float, default=5.0)
    parser.add_argument(
        "--write-reference",
        action="store_true",
        help="store RUN as the reference instead of checking it",
    )
    args = parser.parse_args(argv)
    if args.write_reference:
        reference = write_reference(args.run, args.reference)
        print(f"{args.reference}: {reference['result_values']:,} result values")
        return 0
    result = compare(args.run, args.reference, args.tolerance_px)
    print(format_report(result))
    return 1 if result["verdict"] == "DIFFERENT" else 0


if __name__ == "__main__":
    raise SystemExit(main())
