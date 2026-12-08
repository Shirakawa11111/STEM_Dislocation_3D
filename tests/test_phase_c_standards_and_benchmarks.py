"""Tests for release metadata standards: CITATION.cff, .zenodo.json, and CI workflows."""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_citation_cff_and_zenodo_metadata_valid() -> None:
    cff_path = REPO / "CITATION.cff"
    assert cff_path.is_file()
    cff_txt = cff_path.read_text(encoding="utf-8")
    for token in (
        "cff-version: 1.2.0",
        "title:",
        "version:",
        "license: MIT",
        "family-names: Bo",
        "family-names: Zhao",
        "family-names: Gao",
        "family-names: Morikawa",
        "family-names: Hata",
        "family-names: Lei",
        "preferred-citation:",
        "Three-dimensional reconstruction of partially visible dislocations in molybdenum from sparse-tilt bright-field STEM images",
    ):
        assert token in cff_txt

    zenodo_path = REPO / ".zenodo.json"
    assert zenodo_path.is_file()
    zenodo = json.loads(zenodo_path.read_text(encoding="utf-8"))
    assert zenodo["upload_type"] == "software"
    assert zenodo["license"] == "MIT"
    assert len(zenodo["creators"]) == 6
    assert len(zenodo["keywords"]) >= 5


def test_github_workflows_use_current_runners_and_node24_actions() -> None:
    wf_dir = REPO / ".github" / "workflows"
    for name in ("ci.yml", "release.yml"):
        p = wf_dir / name
        assert p.is_file(), f"Missing workflow {name}"
        txt = p.read_text(encoding="utf-8")
        assert "macos-14" not in txt, f"Retired macos-14 runner found in {name}"
        assert "actions/checkout@v4" not in txt
        assert "actions/setup-python@v5" not in txt
        assert "actions/upload-artifact@v4" not in txt
        assert "actions/download-artifact@v4" not in txt
