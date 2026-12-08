import json

import numpy as np

from stem3d.verify import curve_distance, result_digest


def _run(
    tmp_path, name, *, value=1.25, path="/a/run", elapsed=3.0, cache="0123456789abcdef"
):
    run = tmp_path / name
    (run / "stage").mkdir(parents=True)
    (run / "stage" / f"view_0_{cache}.json").write_text(
        json.dumps(
            {"status": "PASS", "value": value, "path": path, "elapsed_seconds": elapsed}
        ),
        encoding="utf-8",
    )
    (run / "workflow_progress.json").write_text(
        json.dumps({"progress": elapsed}), encoding="utf-8"
    )
    return run


def test_digest_ignores_paths_timings_and_hashed_names(tmp_path):
    reference = result_digest(_run(tmp_path, "a"))
    assert (
        result_digest(
            _run(
                tmp_path,
                "b",
                path="/other/place",
                elapsed=9.0,
                cache="fedcba9876543210",
            )
        )
        == reference
    )


def test_digest_detects_a_changed_result(tmp_path):
    assert result_digest(_run(tmp_path, "a")) != result_digest(
        _run(tmp_path, "b", value=1.2500000000000002)
    )


def test_curve_distance_ignores_where_a_loop_starts():
    s = np.linspace(0, 2 * np.pi, 401)
    loop = np.c_[np.cos(s), np.sin(s), 0 * s] * 50
    assert curve_distance(loop, np.roll(loop[:-1], 97, axis=0)) < 1e-6
    assert abs(curve_distance(loop, loop + [0, 0, 2.0]) - 2.0) < 1e-9
