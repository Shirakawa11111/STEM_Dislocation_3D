"""Application controller: validated runs, exports, evaluation and reports."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure

from stem3d.app.models import EvaluationSummary, RunConfig
from stem3d.app.tasks import CancellationToken
from stem3d.core.geometry import triangulate_two_view
from stem3d.core.matching import filter_matches_ransac, generate_matches_by_sampling
from stem3d.core.metrics import compute_reproj_errors_ortho
from stem3d.core.preprocess import preprocess
from stem3d.core.registration import align_images, scale_images_max_dim
from stem3d.io.manifest import write_run_manifest
from stem3d.io.report import write_html_report

Progress = Callable[[float, str], None]


@dataclasses.dataclass(frozen=True)
class AutomaticRun:
    """Controller output consumed by both the desktop view and CLI."""

    image1: np.ndarray
    image2: np.ndarray
    points1: np.ndarray
    points2: np.ndarray
    matches: list[tuple[int, int]]
    points3d: np.ndarray
    skeleton1: np.ndarray
    skeleton2: np.ndarray
    output_dir: Path
    prefix: Path
    report_path: Path
    preview_path: Path
    reconstruction_path: Path
    evaluation: EvaluationSummary


def _draw_preview(
    image1: np.ndarray,
    image2: np.ndarray,
    points1: np.ndarray,
    points2: np.ndarray,
    matches: list[tuple[int, int]],
    path: Path,
) -> None:
    h = max(image1.shape[0], image2.shape[0])
    w1 = image1.shape[1]
    canvas = np.zeros((h, w1 + image2.shape[1], 3), dtype=np.uint8)
    canvas[: image1.shape[0], :w1] = image1
    canvas[: image2.shape[0], w1:] = image2
    palette = ((89, 89, 255), (255, 194, 0), (38, 201, 138), (181, 91, 241))
    for index, (i1, i2) in enumerate(matches):
        color = palette[index % len(palette)]
        p1 = tuple(np.rint(points1[i1]).astype(int))
        p2_raw = np.rint(points2[i2]).astype(int)
        p2 = (int(p2_raw[0] + w1), int(p2_raw[1]))
        cv2.circle(canvas, p1, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 3, color, -1, cv2.LINE_AA)
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"failed to write preview: {path}")


def _draw_reconstruction(points3d: np.ndarray, path: Path) -> None:
    figure = Figure(figsize=(6.0, 4.8), dpi=140, facecolor="#f5f7f9")
    axis = figure.add_subplot(111, projection="3d")
    xyz = points3d.T
    axis.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color="#1769aa", linewidth=2.2)
    axis.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], color="#d95852", s=9)
    axis.set(xlabel="X (px)", ylabel="Y (px)", zlabel="Z (px)")
    axis.set_title("3D reconstruction")
    axis.view_init(elev=22, azim=-58)
    figure.tight_layout()
    figure.savefig(path, facecolor=figure.get_facecolor())


class WorkstationController:
    """UI-independent implementation of the automatic reconstruction workflow."""

    def run_mo(self, config, token, progress):
        from stem3d.app.mo_workflow import run_mo_workflow

        return run_mo_workflow(config, token, progress)

    def run_general(self, config, token, progress):
        from stem3d.workflows.general_workflow import run_general_workflow

        return run_general_workflow(config, token, progress)

    def run_pair(
        self,
        config: RunConfig,
        token: CancellationToken,
        progress: Progress,
    ) -> AutomaticRun:
        problems = config.validate()
        if problems:
            raise ValueError("; ".join(problems))

        progress(0.04, "Loading images")
        image1 = cv2.imread(str(config.image1), cv2.IMREAD_COLOR)
        image2 = cv2.imread(str(config.image2), cv2.IMREAD_COLOR)
        if image1 is None or image2 is None:
            raise ValueError("OpenCV could not decode one or both input images")
        token.check()

        if config.align:
            progress(0.12, "Registering views")
            image2, shift = align_images(image1, image2)
        else:
            shift = (0.0, 0.0)
        token.check()

        scaled1, scaled2, scale = scale_images_max_dim(image1, image2, config.max_dim)
        preprocess_kwargs = {
            "clip_limit": config.clip_limit,
            "tile_grid": config.tile_grid,
            "block_size": config.block_size,
            "c_offset": config.c_offset,
            "prune_len": config.prune_len,
            "denoise_method": config.denoise_method,
            "denoise_sigma": config.denoise_sigma,
        }
        progress(0.24, "Preprocessing view 1")
        _, _, skeleton1_scaled = preprocess(scaled1, **preprocess_kwargs)
        token.check()
        progress(0.38, "Preprocessing view 2")
        _, _, skeleton2_scaled = preprocess(scaled2, **preprocess_kwargs)
        token.check()

        step_scaled = max(2, int(round(config.step_px * scale)))
        progress(0.52, "Matching centre-lines")
        points1, points2, raw_matches = generate_matches_by_sampling(
            skeleton1_scaled,
            skeleton2_scaled,
            step_px=step_scaled,
            max_pts=400,
            prefer_loop=config.prefer_loop,
        )
        if scale != 1.0:
            points1 = points1 / scale
            points2 = points2 / scale
        matches, _ = filter_matches_ransac(
            points1, points2, raw_matches, reproj_thresh=1.0
        )
        if not matches:
            raise RuntimeError("No valid matches survived reconstruction")
        token.check()

        progress(0.62, "Triangulating")
        points3d = triangulate_two_view(
            points1,
            points2,
            matches,
            config.tilt_deg,
            config.tilt_axis_deg,
            degenerate="raise",
        )
        skeleton1 = cv2.resize(
            skeleton1_scaled,
            (image1.shape[1], image1.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        skeleton2 = cv2.resize(
            skeleton2_scaled,
            (image2.shape[1], image2.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        errors1, errors2 = compute_reproj_errors_ortho(
            points1,
            points2,
            points3d,
            matches,
            config.tilt_deg,
            config.tilt_axis_deg,
            skel1=skeleton1,
            skel2=skeleton2,
            pixel_size=config.pixel_size,
        )
        absolute = np.abs(np.vstack([errors1, errors2]))
        evaluation = EvaluationSummary(
            raw_matches=len(raw_matches),
            inlier_matches=len(matches),
            s_match=len(matches) / len(raw_matches) if raw_matches else 0.0,
            mean_abs_dx=float(np.nanmean(absolute[:, 0])),
            mean_abs_dy=float(np.nanmean(absolute[:, 1])),
            max_abs_error=float(np.nanmax(absolute)),
            units="px" if math.isclose(config.pixel_size, 1.0) else "calibrated units",
        )
        token.check()

        progress(0.73, "Writing reconstruction evidence")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = config.output_dir / f"{config.output_name}_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=False)
        prefix = output_dir / config.output_name
        np.savetxt(f"{prefix}_points3d.txt", points3d.T, fmt="%.6f")
        with Path(f"{prefix}_matches.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(("match_id", "x1", "y1", "x2", "y2"))
            for index, (i1, i2) in enumerate(matches):
                writer.writerow((index, *points1[i1].tolist(), *points2[i2].tolist()))
        with Path(f"{prefix}_reprojection_errors.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(("match_id", "view", "dx", "dy", "units"))
            for view, errors in ((1, errors1), (2, errors2)):
                for index, (dx, dy) in enumerate(errors):
                    writer.writerow(
                        (index, view, float(dx), float(dy), evaluation.units)
                    )
        preview_path = Path(f"{prefix}_preview.png")
        reconstruction_path = Path(f"{prefix}_points3d.png")
        _draw_preview(image1, image2, points1, points2, matches, preview_path)
        _draw_reconstruction(points3d, reconstruction_path)
        token.check()

        params = dataclasses.asdict(config)
        params.update(
            {"alignment_shift_x": float(shift[0]), "alignment_shift_y": float(shift[1])}
        )
        params = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in params.items()
        }
        manifest_path = Path(
            write_run_manifest(
                str(prefix), params, [str(config.image1), str(config.image2)]
            )
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metrics = dataclasses.asdict(evaluation)
        report_path = output_dir / f"{config.output_name}_report.html"
        write_html_report(
            report_path,
            title=f"STEM3D reconstruction: {config.output_name}",
            inputs=(config.image1, config.image2),
            params=params,
            metrics=metrics,
            preview_image=preview_path,
            reconstruction_image=reconstruction_path,
            manifest=manifest,
        )
        progress(1.0, "Complete")
        return AutomaticRun(
            image1=image1,
            image2=image2,
            points1=points1,
            points2=points2,
            matches=matches,
            points3d=points3d,
            skeleton1=skeleton1,
            skeleton2=skeleton2,
            output_dir=output_dir,
            prefix=prefix,
            report_path=report_path,
            preview_path=preview_path,
            reconstruction_path=reconstruction_path,
            evaluation=evaluation,
        )


__all__ = ["AutomaticRun", "WorkstationController"]
