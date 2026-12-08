"""Typed application state shared by the GUI and command-line controller."""

from __future__ import annotations

import dataclasses
import enum
import math
from collections.abc import Hashable, Sequence
from pathlib import Path


class AppPhase(str, enum.Enum):
    """Finite set of product-level workstation phases."""

    EMPTY = "empty"
    READY = "ready"
    RUNNING = "running"
    COMPLETE = "complete"
    WARNING = "warning"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclasses.dataclass(frozen=True)
class RunConfig:
    """Validated inputs for one automatic two-view reconstruction."""

    image1: Path
    image2: Path
    output_dir: Path
    output_name: str = "run"
    tilt_deg: float = 10.0
    tilt_axis_deg: float = 0.0
    pixel_size: float = 1.0
    step_px: int = 30
    max_dim: int = 1600
    align: bool = True
    prefer_loop: bool = False
    clip_limit: float = 2.0
    tile_grid: int = 8
    block_size: int = 21
    c_offset: int = 5
    prune_len: int = 6
    denoise_method: str = "none"
    denoise_sigma: float = 12.0

    def validate(self) -> tuple[str, ...]:
        """Return all actionable input problems without touching the files."""
        errors = []
        if not self.image1.is_file():
            errors.append(f"Image 1 does not exist: {self.image1}")
        if not self.image2.is_file():
            errors.append(f"Image 2 does not exist: {self.image2}")
        if not self.output_name.strip():
            errors.append("Output name must not be empty")
        if not math.isfinite(self.tilt_deg):
            errors.append("Tilt must be finite")
        if abs(math.sin(math.radians(self.tilt_deg))) < 1.0e-3:
            errors.append("Tilt is too close to zero for observable depth")
        if self.pixel_size <= 0 or not math.isfinite(self.pixel_size):
            errors.append("Pixel size must be positive and finite")
        if self.step_px < 2:
            errors.append("Anchor spacing must be at least 2 px")
        if self.max_dim < 64:
            errors.append("Maximum preprocessing size must be at least 64 px")
        if self.tile_grid < 1:
            errors.append("CLAHE tile size must be positive")
        if self.block_size < 3:
            errors.append("Adaptive threshold block size must be at least 3")
        if self.denoise_method not in {"none", "nlm", "bm3d"}:
            errors.append(f"Unsupported denoiser: {self.denoise_method}")
        return tuple(errors)


@dataclasses.dataclass(frozen=True)
class MultiViewImageSpec:
    """One independently angled image in a variable-size reconstruction."""

    view_id: Hashable
    image: Path
    tilt_deg: float
    enabled: bool = True

    def validate(self) -> tuple[str, ...]:
        errors = []
        if self.enabled and not self.image.is_file():
            errors.append(f"View {self.view_id}: image does not exist: {self.image}")
        if not math.isfinite(float(self.tilt_deg)):
            errors.append(f"View {self.view_id}: tilt must be finite")
        return tuple(errors)


@dataclasses.dataclass(frozen=True)
class MultiViewRunConfig:
    """Validated 2..N view input contract; there is no software maximum."""

    views: Sequence[MultiViewImageSpec]
    tilt_axis_deg: float = 0.0
    reference_view_id: Hashable | None = None

    @property
    def enabled_views(self) -> tuple[MultiViewImageSpec, ...]:
        return tuple(view for view in self.views if view.enabled)

    def validate(self) -> tuple[str, ...]:
        errors = []
        enabled = self.enabled_views
        if len(enabled) < 2:
            errors.append("At least two enabled views are required")
        ids = [view.view_id for view in enabled]
        if len(ids) != len(set(ids)):
            errors.append("Enabled view identifiers must be unique")
        if not math.isfinite(float(self.tilt_axis_deg)):
            errors.append("Tilt-axis azimuth must be finite")
        if self.reference_view_id is not None and self.reference_view_id not in ids:
            errors.append("Reference view must be one of the enabled views")
        for view in enabled:
            errors.extend(view.validate())
        if len(enabled) >= 2:
            tilts = [float(view.tilt_deg) for view in enabled]
            if all(math.isfinite(value) for value in tilts):
                maximum_depth_baseline = max(
                    abs(math.sin(math.radians(a - b)))
                    for index, a in enumerate(tilts)
                    for b in tilts[index + 1 :]
                )
                if maximum_depth_baseline < 1.0e-3:
                    errors.append(
                        "Enabled views have no observable angular depth baseline"
                    )
        return tuple(errors)


@dataclasses.dataclass(frozen=True)
class EvaluationSummary:
    """Compact evaluation values shown by the GUI and written to reports."""

    raw_matches: int
    inlier_matches: int
    s_match: float
    mean_abs_dx: float
    mean_abs_dy: float
    max_abs_error: float
    units: str


@dataclasses.dataclass
class WorkstationState:
    """Mutable view-model state; Tk variables are not stored here."""

    phase: AppPhase = AppPhase.EMPTY
    message: str = "Select two images to begin"
    progress: float = 0.0
    active_task: str | None = None
    last_output_dir: Path | None = None
    last_report: Path | None = None
    evaluation: EvaluationSummary | None = None

    def begin(self, task_name: str) -> None:
        self.phase = AppPhase.RUNNING
        self.message = task_name
        self.progress = 0.0
        self.active_task = task_name

    def finish(
        self, output_dir: Path, report: Path, evaluation: EvaluationSummary
    ) -> None:
        self.phase = AppPhase.COMPLETE
        self.message = "Reconstruction complete"
        self.progress = 1.0
        self.active_task = None
        self.last_output_dir = output_dir
        self.last_report = report
        self.evaluation = evaluation

    def fail(self, message: str) -> None:
        self.phase = AppPhase.ERROR
        self.message = message
        self.active_task = None

    def cancel(self) -> None:
        self.phase = AppPhase.CANCELLED
        self.message = "Operation cancelled"
        self.active_task = None
