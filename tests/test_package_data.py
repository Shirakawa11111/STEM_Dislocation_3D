import json
from pathlib import Path

import numpy as np
import pytest

from stem3d.app.mo_workflow import MoWorkflowConfig, prepare_mo_demo
from stem3d.io.crystal_context import (
    crystal_to_reference,
    load_display_context,
    reference_to_crystal,
)
from stem3d.resources import CRYSTAL_DISPLAY, DEMO_IMAGES, DEMO_SESSION, TEMPLATES


def test_bundled_files_exist():
    assert DEMO_SESSION.is_file()
    assert len(sorted(DEMO_IMAGES.glob("*.tif"))) == 8
    assert (TEMPLATES / "mo_workflow_visualization.html").is_file()
    assert (TEMPLATES / "vendor" / "three.min.js").is_file()


def test_demo_session_is_valid(tmp_path):
    session = prepare_mo_demo(tmp_path)
    views = json.loads(session.read_text(encoding="utf-8"))["views"]
    assert all(Path(v["img"]).is_absolute() and Path(v["img"]).is_file() for v in views)
    assert MoWorkflowConfig(session, tmp_path).validate() == ()


def test_crystal_transform_round_trip():
    context = load_display_context(CRYSTAL_DISPLAY)
    points = np.random.default_rng(2).normal(size=(10, 3)) * 100
    back = crystal_to_reference(reference_to_crystal(points, context), context)
    np.testing.assert_allclose(back, points, atol=1e-9)


def test_crystal_transform_rejects_improper_rotation(tmp_path):
    record = json.loads(CRYSTAL_DISPLAY.read_text(encoding="utf-8"))
    record["context"]["rotation_reference_to_crystal"][0][0] = -1.0
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        load_display_context(path)
