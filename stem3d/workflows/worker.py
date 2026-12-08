"""Isolated desktop worker; also callable from a frozen (bundled) executable."""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import traceback
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None or sys.stderr is None:
        sink = (args.output / "worker-runtime.log").open(
            "a", encoding="utf-8", buffering=1
        )
        sys.stdout = sink
        sys.stderr = sink
    os.environ["MPLBACKEND"] = "Agg"
    from stem3d.app.mo_workflow import MoWorkflowConfig
    from stem3d.workflows.mo_full_workflow import run
    from stem3d.workflows.mo_visualization import build

    config = MoWorkflowConfig(
        args.session, args.output.parent, args.draws, args.repeats
    )
    problems = config.validate()
    if problems:
        raise ValueError("; ".join(problems))
    args.output.mkdir(parents=True, exist_ok=True)

    def progress(value, message):
        labels = {
            "01_integration": "Image extraction, source assignment and full curve fitting",
            "02_decision": "Partial visibility and layered decisions",
            "03_fold_topology": "Per-fold source assignment, parameter mapping and leave-one-view-out topology comparison",
            "04_quantitative": "Error propagation, matched baselines and quantitative checks",
        }
        payload = {"progress": value * 0.92, "message": labels.get(message, message)}
        temporary = args.output / "workflow_progress.tmp"
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(args.output / "workflow_progress.json")

    raw = json.loads(args.session.read_text(encoding="utf-8"))
    quantitative = {
        key: (args.session.parent / value).resolve()
        for key, value in raw.get("quantitative_inputs", {}).items()
    }
    result = run(
        args.output,
        session=args.session,
        draws=args.draws,
        repeats=args.repeats,
        progress=progress,
        quantitative_inputs=quantitative,
    )
    progress(1.0, "Building the offline workflow report")
    try:
        build(args.output, args.output / "workflow.html", standalone=True)
    except Exception:
        # A visualization failure must not erase partial numerical results.
        (args.output / "report_error.log").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        summary = html.escape(json.dumps(result, ensure_ascii=False, indent=2))
        (args.output / "workflow.html").write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8"><title>Mo workflow result</title><h1>Mo workflow result</h1><p>One or more stages or the visualization failed; the recorded status is shown below.</p><pre>'
            + summary
            + "</pre></html>",
            encoding="utf-8",
        )
        return 2
    return 0 if result["engineering_result"]["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
