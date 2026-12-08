import cv2

from stem3d import parallel
from stem3d.core.curves.fold_route_topology import fingerprint, view_evidence_record
from stem3d.core.curves.image_routes import extract_complete_image_routes
from stem3d.io.image_route_session import _seed_mapping
from stem3d.io.session import load_graph_session
from stem3d.resources import DEMO_SESSION


def _extract(views):
    loaded = load_graph_session(str(DEMO_SESSION))
    raw, design = loaded["raw"], loaded["graph_spec"]
    seeds, spec = _seed_mapping(raw, design)
    images = {
        v["id"]: cv2.imread(str(DEMO_SESSION.parent / v["img"]), cv2.IMREAD_UNCHANGED)
        for v in raw["views"]
        if v["id"] in views
    }
    return extract_complete_image_routes(images, seeds, spec["image_evidence_config"])


def test_parallel_extraction_matches_serial(monkeypatch):
    monkeypatch.setenv(parallel.WORKERS_ENV, "1")
    serial = _extract({2, 5})
    monkeypatch.setenv(parallel.WORKERS_ENV, "2")
    parallel.shutdown()
    concurrent = _extract({2, 5})
    parallel.shutdown()
    assert fingerprint(view_evidence_record(serial)) == fingerprint(
        view_evidence_record(concurrent)
    )
    assert serial.proposals[2] and serial.proposals[5]
