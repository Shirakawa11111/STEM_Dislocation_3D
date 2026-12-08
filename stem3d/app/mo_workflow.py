"""Desktop boundary for the registered eight-view Mo workflow."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from stem3d import BLAS_THREAD_VARIABLES
from stem3d.app.tasks import TaskCancelled
from stem3d.parallel import WORKERS_ENV
from stem3d.resources import DEMO_IMAGES, DEMO_SESSION

ROOT = Path(__file__).resolve().parents[2]
EDGE_IDS = {"C01", "C02", "C03_lower", "C03_upper", "C04", "C05_right", "C06"}
QUANTITATIVE_INPUTS = {
    "calibration_path",
    "independent_path",
    "predictions_path",
    "fiducials_path",
    "development_registry_path",
}


@dataclass(frozen=True)
class MoWorkflowConfig:
    session: Path
    output_dir: Path
    draws: int = 64
    repeats: int = 16
    workers: int | None = None

    def validate(self):
        errors = []
        try:
            raw = json.loads(self.session.read_text(encoding="utf-8"))
            if raw.get("version") != 2 or "image_routes" not in raw:
                errors.append(
                    "Select a version-2 Mo session with image_routes evidence initialization"
                )
            if {e["edge_id"] for e in raw["edges"]} != EDGE_IDS or len(
                raw["edges"]
            ) != 7:
                errors.append(
                    "This registered Mo protocol requires C01-C06, including C03_lower/upper and C05_right"
                )
            if {v["id"] for v in raw["views"]} != set(range(8)) or len(
                raw["views"]
            ) != 8:
                errors.append(
                    "This Mo validation protocol requires eight views numbered 0-7"
                )
            for view in raw["views"]:
                image = self.session.parent / view["img"]
                if not image.is_file():
                    errors.append(f"View {view['id']}: image unavailable: {image}")
            inputs = raw.get("quantitative_inputs", {})
            if not isinstance(inputs, dict) or set(inputs) - QUANTITATIVE_INPUTS:
                errors.append("Unsupported quantitative_inputs fields")
            else:
                for name, value in inputs.items():
                    if (
                        not isinstance(value, str)
                        or not (self.session.parent / value).is_file()
                    ):
                        errors.append(f"Quantitative input unavailable: {name}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"Cannot read Mo session: {exc}")
        if self.draws < 16 or self.repeats < 2:
            errors.append(
                "Uncertainty propagation requires at least 16 draws and 2 repeats"
            )
        return tuple(errors)


@dataclass(frozen=True)
class MoWorkflowRun:
    output_dir: Path
    manifest: dict
    report_path: Path | None

    @property
    def engineering_passed(self):
        return self.manifest.get("engineering_result", {}).get("status") == "PASS"

    @property
    def available_components(self):
        return tuple(
            row
            for row in self.manifest.get("geometry_components", [])
            if row["status"] == "AVAILABLE_CONDITIONAL_GEOMETRY"
        )


def load_mo_workflow(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "workflow_run.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "mo-full-workflow-run-v1":
        raise ValueError("Not a Mo full-workflow result")
    for stage in manifest.get("stages", []):
        for filename, expected in stage.get("output_sha256", {}).items():
            original = Path(filename)
            # Results may have been moved with their complete output directory.
            candidate = (
                directory
                / stage["stage_id"]
                / original.relative_to(stage["output_dir"])
            )
            if (
                not candidate.is_file()
                or hashlib.sha256(candidate.read_bytes()).hexdigest() != expected
            ):
                raise ValueError(
                    f"Recorded output was changed or is missing: {candidate}"
                )
    for component in manifest.get("geometry_components", []):
        for field in ("geometry_source_session", "supported_geometry_source"):
            if component.get(field):
                original = Path(component[field])
                component[field] = str(directory / original.parent.name / original.name)
    report = directory / "workflow.html"
    return MoWorkflowRun(directory, manifest, report if report.is_file() else None)


def prepare_mo_demo(output_dir):
    """Write an editable session with explicit paths to the bundled native images."""
    template = DEMO_SESSION
    raw = json.loads(template.read_text(encoding="utf-8"))
    for view in raw["views"]:
        bundled = DEMO_IMAGES / Path(view["img"]).name
        image = (
            bundled if bundled.is_file() else (template.parent / view["img"]).resolve()
        )
        if not image.is_file():
            raise FileNotFoundError(image)
        view["img"] = str(image)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"mo_session_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    destination.write_text(
        json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


# The worker starts its own processes; it gets a separate process group so a
# cancellation can stop all of them together.
_PROCESS_GROUP = (
    {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    if sys.platform == "win32"
    else {"start_new_session": True}
)


def _stop_process_tree(process):
    """Stop the worker process and every process it started."""
    if sys.platform == "win32":
        if process.poll() is None:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                capture_output=True,
                check=False,
            )
            process.wait(timeout=10)
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def worker_environment(output, workers=None):
    """Environment of the worker process that runs the workflow in ``output``.

    Linear algebra runs single-threaded unless a thread count is already set,
    the same rule as for commands that run in this process.
    """
    environment = os.environ.copy()
    environment.update(
        {"MPLBACKEND": "Agg", "MPLCONFIGDIR": str(Path(output) / "matplotlib")}
    )
    for name in BLAS_THREAD_VARIABLES:
        environment.setdefault(name, "1")
    if workers is not None:
        environment[WORKERS_ENV] = str(workers)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT), environment.get("PYTHONPATH")))
    )
    return environment


def run_mo_workflow(config, token, progress):
    problems = config.validate()
    if problems:
        raise ValueError("; ".join(problems))
    token.check()
    output = config.output_dir / f"mo_workflow_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable]
    if getattr(sys, "frozen", False):
        command += ["--mo-workflow-worker"]
    else:
        command += ["-m", "stem3d.workflows.worker"]
    command += [
        "--session",
        str(config.session.resolve()),
        "--output",
        str(output.resolve()),
        "--draws",
        str(config.draws),
        "--repeats",
        str(config.repeats),
    ]
    environment = worker_environment(output, config.workers)
    progress(0.01, "Starting the Mo workflow")
    previous = None
    with (output / "worker.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=output,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            **_PROCESS_GROUP,
        )
        try:
            while process.poll() is None:
                token.check()
                try:
                    event = json.loads(
                        (output / "workflow_progress.json").read_text(encoding="utf-8")
                    )
                except (OSError, ValueError):
                    event = None
                if event and event != previous:
                    progress(event["progress"], event["message"])
                    previous = event
                time.sleep(0.2)
            token.check()
        except BaseException as exc:
            _stop_process_tree(process)
            if isinstance(exc, TaskCancelled):
                manifest_path = output / "workflow_run.json"
                if manifest_path.is_file():
                    state = json.loads(manifest_path.read_text(encoding="utf-8"))
                    state["status"] = "CANCELLED"
                    for stage in state["stages"]:
                        if stage["execution_status"] == "RUNNING":
                            stage.update(
                                execution_status="CANCELLED", status="CANCELLED"
                            )
                    state["engineering_result"]["status"] = (
                        "INCOMPLETE_OR_FAILED_CHECKS"
                    )
                    manifest_path.write_text(
                        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                (output / "cancelled.json").write_text(
                    json.dumps(
                        {
                            "status": "CANCELLED",
                            "process_reaped": process.poll() is not None,
                        }
                    ),
                    encoding="utf-8",
                )
            raise
    if process.returncode not in (0, 2) or not (output / "workflow_run.json").is_file():
        raise RuntimeError(
            f"Mo worker failed (exit {process.returncode}); details: {output / 'worker.log'}"
        )
    result = load_mo_workflow(output)
    progress(
        1.0,
        "Conditional reconstruction complete; experimental quantitative accuracy not confirmed"
        if result.engineering_passed
        else "Workflow finished with failed stages",
    )
    return result
