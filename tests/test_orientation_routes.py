"""Unit tests for orientation-lifted R^2 x S^1 routing and feedback cycle diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from stem3d.core.curves.image_routes import open_image_route
from stem3d.core.curves.orientation_routes import (
    DampedFeedbackConfig,
    OrientationRouteConfig,
    _blend_control_points,
    compute_orientation_score,
    diagnose_feedback_history,
    orientation_lifted_open_route,
)


def _crossing_decoy_response() -> np.ndarray:
    """Horizontal dislocation with a local contrast dip crossed by a brighter V-bridge."""
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w]
    horiz = 0.45 * np.exp(-0.5 * ((yy - 60.0) / 1.4) ** 2)
    horiz *= 1.0 - 0.55 * np.exp(-0.5 * ((xx - 80.0) / 8.0) ** 2)
    t1 = ((xx - 60.0) * 20.0 + (yy - 60.0) * (-18.0)) / (20**2 + 18**2)
    d1 = np.hypot(
        xx - (60.0 + np.clip(t1, -0.5, 1.0) * 20.0),
        yy - (60.0 + np.clip(t1, -0.5, 1.0) * (-18.0)),
    )
    t2 = ((xx - 80.0) * 20.0 + (yy - 42.0) * 18.0) / (20**2 + 18**2)
    d2 = np.hypot(
        xx - (80.0 + np.clip(t2, 0.0, 1.5) * 20.0),
        yy - (42.0 + np.clip(t2, 0.0, 1.5) * 18.0),
    )
    decoy = 0.98 * np.maximum(
        np.exp(-0.5 * (d1 / 1.5) ** 2),
        np.exp(-0.5 * (d2 / 1.5) ** 2),
    )
    return np.clip(np.maximum(0.02, np.maximum(horiz, decoy)), 0.0, 1.0)


def test_orientation_lifted_resists_crossing_decoy():
    resp = _crossing_decoy_response()
    roi = (0, 0, resp.shape[1], resp.shape[0])
    wps = [(15.0, 60.0), (145.0, 60.0)]

    p_iso = open_image_route(resp, roi, wps, method="isotropic")
    p_ori = open_image_route(resp, roi, wps, method="orientation_lifted")

    err_iso = float(np.max(np.abs(p_iso[:, 1] - 60.0)))
    err_ori = float(np.max(np.abs(p_ori[:, 1] - 60.0)))
    assert err_iso > 10.0, "fixture should trigger isotropic detour onto bright decoy"
    assert err_ori < 2.0, (
        f"orientation-lifted route should stay on target line, got {err_ori:.2f}px"
    )


def test_orientation_lifted_tracks_smooth_s_curve():
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w]
    s_y = 60.0 + 22.0 * np.sin(2.0 * np.pi * (xx - 15.0) / 130.0)
    resp = np.clip(
        np.maximum(0.02, 0.85 * np.exp(-0.5 * ((yy - s_y) / 1.6) ** 2)), 0.0, 1.0
    )

    pts = orientation_lifted_open_route(
        resp, (0, 0, w, h), [(15.0, 60.0), (145.0, 60.0)]
    )
    true_y = 60.0 + 22.0 * np.sin(2.0 * np.pi * (pts[:, 0] - 15.0) / 130.0)
    assert float(np.max(np.abs(pts[:, 1] - true_y))) < 2.0


def test_orientation_score_separates_orthogonal_channels():
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w]
    horiz = np.exp(-0.5 * ((yy - 32.0) / 1.4) ** 2)
    score = compute_orientation_score(horiz, OrientationRouteConfig())
    assert score.shape == (8, h, w)
    # Channel 0 is 0 deg (horizontal), channel 4 is 90 deg (vertical)
    assert float(score[0, 32, 32]) > float(score[4, 32, 32]) * 1.5


def test_diagnose_feedback_history_detects_period_3_cycle_and_convergence():
    cyclic_history = [
        {
            "outer": 1,
            "geometry_shift_px": 6.4,
            "k_runs": [{"signature": "s0", "margin": 0.001}],
        },
        {
            "outer": 2,
            "geometry_shift_px": 5.8,
            "k_runs": [{"signature": "sA", "margin": 0.0002}],
        },
        {
            "outer": 3,
            "geometry_shift_px": 4.9,
            "k_runs": [{"signature": "sB", "margin": 0.0003}],
        },
        {
            "outer": 4,
            "geometry_shift_px": 6.6,
            "k_runs": [{"signature": "sC", "margin": 0.0001}],
        },
        {
            "outer": 5,
            "geometry_shift_px": 5.3,
            "k_runs": [{"signature": "sA", "margin": 0.0002}],
        },
    ]
    diag = diagnose_feedback_history(cyclic_history)
    assert diag.cycle_detected is True
    assert diag.cycle_period == 3
    assert diag.cycle_start_round == 2
    assert diag.status == "LIMIT_CYCLE_PERIOD_3"

    converged_history = [
        {
            "outer": 1,
            "geometry_shift_px": 1.2,
            "k_runs": [{"signature": "s1", "margin": 0.15}],
        },
        {
            "outer": 2,
            "geometry_shift_px": 0.04,
            "k_runs": [{"signature": "s1", "margin": 0.25}],
        },
    ]
    diag_ok = diagnose_feedback_history(converged_history)
    assert diag_ok.converged is True
    assert diag_ok.cycle_detected is False
    assert diag_ok.status == "CONVERGED_STABLE"


def test_open_image_route_rejects_unknown_method():
    resp = np.ones((20, 20), dtype=float)
    with pytest.raises(ValueError, match="unsupported open route method"):
        open_image_route(resp, (0, 0, 20, 20), [(2, 2), (15, 15)], method="invalid")


def test_damped_feedback_config_and_control_point_blending():
    cfg = DampedFeedbackConfig()
    assert 0.0 < cfg.geometry_relaxation <= 1.0
    assert cfg.proximal_penalty_max >= cfg.proximal_penalty_initial >= 0.0

    with pytest.raises(ValueError, match="geometry_relaxation"):
        DampedFeedbackConfig(geometry_relaxation=0.0)
    with pytest.raises(ValueError, match="proximal penalties"):
        DampedFeedbackConfig(proximal_penalty_initial=1.0, proximal_penalty_max=0.5)

    prev = {"C01": np.zeros((4, 3))}
    curr = {"C01": np.ones((4, 3)) * 10.0, "C02": np.ones((5, 3)) * 2.0}
    blended = _blend_control_points(prev, curr, alpha=0.6)
    assert np.allclose(blended["C01"], 6.0)
    assert np.allclose(blended["C02"], 2.0)
