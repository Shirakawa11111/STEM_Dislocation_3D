"""Unit tests for multi-vendor tilt-stack import and markerless COM-CL / PC alignment."""

from __future__ import annotations

import cv2
import numpy as np

from stem3d.cli import main as cli_main
from stem3d.core.geometry import project_ortho
from stem3d.core.tilt_alignment import (
    align_stack_com_cl,
    align_stack_phase_correlation,
    estimate_tilt_axis,
    save_aligned_stack_and_session,
)
from stem3d.io.stack_import import load_imod_tlt, load_imod_xf, load_tilt_stack
from stem3d.resources import DEMO_IMAGES


def _synthetic_orthographic_stack(true_phi_deg: float = 14.0):
    rng = np.random.default_rng(7)
    h, w = 160, 160
    cx, cy = w / 2.0, h / 2.0
    tilts = np.linspace(-28.0, 28.0, 9)
    t = np.linspace(0.0, 1.0, 160)
    c1 = np.column_stack(
        [30 * (t - 0.5), 22 * np.sin(2 * np.pi * t), 18 * np.cos(np.pi * t)]
    )
    c2 = np.column_stack([-18 + 36 * t, -24 + 46 * t, -14 + 28 * t])
    pts3d = np.vstack([c1, c2])

    true_shifts = rng.uniform(-8.0, 8.0, size=(len(tilts), 2))
    true_shifts[4] = [0.0, 0.0]

    frames = []
    for ang, (dx, dy) in zip(tilts, true_shifts):
        mass = np.zeros((h, w), dtype=np.float64)
        proj = project_ortho(pts3d, float(ang), float(true_phi_deg))
        xs = proj[:, 0] + cx + dx
        ys = proj[:, 1] + cy + dy
        for x, y in zip(xs, ys):
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            fx, fy = x - x0, y - y0
            if 1 <= x0 < w - 2 and 1 <= y0 < h - 2:
                mass[y0, x0] += (1 - fx) * (1 - fy)
                mass[y0, x0 + 1] += fx * (1 - fy)
                mass[y0 + 1, x0] += (1 - fx) * fy
                mass[y0 + 1, x0 + 1] += fx * fy
        mass = cv2.GaussianBlur(mass, (0, 0), 1.5)
        frames.append(220.0 - 120.0 * mass / 4.0)
    return frames, tilts, true_shifts


def test_estimate_tilt_axis_and_com_cl_parallel_shift_accuracy():
    true_phi = 14.0
    frames, tilts, true_shifts = _synthetic_orthographic_stack(true_phi)

    est = estimate_tilt_axis(
        frames,
        tilts,
        angle_range_deg=(-35.0, 35.0),
        coarse_step_deg=2.0,
        fine_step_deg=0.25,
    )
    assert abs(est["estimated_tilt_axis_deg"] - true_phi) < 1.5

    res = align_stack_com_cl(
        frames, tilts, tilt_axis_deg=true_phi, perp_mode="com", highpass_sigma=0.0
    )
    # Parallel component along tilt axis is gauge-free and strictly invariant!
    axis_vec = np.array([np.cos(np.deg2rad(true_phi)), np.sin(np.deg2rad(true_phi))])
    du_true = true_shifts @ axis_vec
    du_est = res.shifts_xy @ axis_vec
    assert float(np.max(np.abs(du_est - du_true))) < 0.5
    assert (
        res.diagnostics["post_alignment_mean_ncc"]
        > res.diagnostics["pre_alignment_mean_ncc"]
    )


def test_phase_correlation_alignment_improves_correlation():
    frames, tilts, _ = _synthetic_orthographic_stack(0.0)
    res = align_stack_phase_correlation(frames, tilts, tilt_axis_deg=0.0)
    assert (
        res.diagnostics["post_alignment_mean_ncc"]
        > res.diagnostics["pre_alignment_mean_ncc"]
    )
    assert np.allclose(res.shifts_xy[res.reference_index], [0.0, 0.0])


def test_imod_tlt_xf_and_cli_align_stack(tmp_path):
    tlt = tmp_path / "series.tlt"
    tlt.write_text("# IMOD tilts\n-6.0\n0.0\n6.0\n", encoding="utf-8")
    assert np.allclose(load_imod_tlt(tlt), [-6.0, 0.0, 6.0])

    xf = tmp_path / "series.xf"
    xf.write_text("1 0 0 1 1.5 -2.0\n1 0 0 1 0 0\n", encoding="utf-8")
    rows = load_imod_xf(xf)
    assert len(rows) == 2 and rows[0]["offset_xy"] == [1.5, -2.0]

    # End-to-end directory load + CLI align-stack on bundled Mo demo
    stack = load_tilt_stack(DEMO_IMAGES, fallback_tilts=[-6, -4, -2, 0, 2, 4, 6, 8])
    assert stack.n_frames == 8
    assert stack.calibration_status == "NOMINAL_UNVERIFIED"

    tlt_mo = tmp_path / "mo.tlt"
    tlt_mo.write_text(
        "\n".join(str(a) for a in [-6, -4, -2, 0, 2, 4, 6, 8]) + "\n", encoding="utf-8"
    )
    out_dir = tmp_path / "aligned"
    rc = cli_main(
        [
            "align-stack",
            str(DEMO_IMAGES),
            "--tilts",
            str(tlt_mo),
            "--method",
            "com-cl",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "alignment_report.json").is_file()
    assert (out_dir / "session_skeleton.json").is_file()

    # Verify save_aligned_stack_and_session helper directly
    res = align_stack_com_cl(stack.frames[:3], [-6.0, -4.0, -2.0])
    saved = save_aligned_stack_and_session(res, tmp_path / "direct")
    assert saved["session_skeleton"].is_file()
