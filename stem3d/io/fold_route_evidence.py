"""View-local raw-image evidence provider for fold-local topology validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from ..core.curves.fold_route_topology import fingerprint, view_evidence_record
from ..core.curves.image_routes import (
    ImageRouteEvidence,
    ImageRouteProposal,
    extract_complete_image_routes,
)
from ..parallel import parallel_map
from .image_route_session import _seed_mapping, write_json
from .session import load_graph_session


def evidence_from_record(record, *, declared_view_ids=None):
    if declared_view_ids is None:
        declared_view_ids = [row["view_id"] for row in record["proposals"]] or [
            v for _, v, _ in record["primary"]
        ]
    view_ids = {str(v): v for v in declared_view_ids}
    for v in record["source_shapes"]:
        view_ids.setdefault(str(v), v)
    shapes = {
        view_ids[str(v)]: tuple(shape) for v, shape in record["source_shapes"].items()
    }
    proposals = {v: {} for v in shapes}
    for row in record["proposals"]:
        v = view_ids[str(row["view_id"])]
        proposals[v][row["fragment_id"]] = ImageRouteProposal(
            row["fragment_id"],
            np.asarray(row["points"]),
            np.asarray(row["response"]),
            row["closed"],
            frozenset(map(tuple, row["pixels"])),
            row["sigma_px"],
        )
    primary = {(e, view_ids[str(v)]): fid for e, v, fid in record["primary"]}
    return ImageRouteEvidence(
        {}, proposals, primary, shapes, record["extraction_failures"]
    )


class ViewLocalImageProvider:
    """Cache image-local extraction only; never cache multi-view assignments.

    Each cache key contains the image bytes, that view's manual seeds, detector
    options, jitter schedule and extractor code. Other views cannot affect it.
    """

    def __init__(self, session_path, cache_dir, *, progress=None, extracted=None):
        self.session_path = Path(session_path).resolve()
        loaded = load_graph_session(str(self.session_path))
        self.design, self.raw = loaded["graph_spec"], loaded["raw"]
        self.seeds, self.spec = _seed_mapping(self.raw, self.design)
        self.views = {str(v["id"]): v for v in self.raw["views"]}
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.progress = progress or (lambda message: None)
        self.events = []
        self.input_manifest = {}
        # Evidence extracted by this run but not yet used: {view_id: (key, evidence, payload)}.
        self.extracted = dict(extracted or {})
        root = Path(__file__).resolve().parents[1]
        self.extractor_sha256 = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                root / "core/curves/image_routes.py",
                root / "core/curves/image_evidence.py",
            )
        }

    def _request(self, view_id):
        row = self.views[str(view_id)]
        path = Path(row["img"])
        if not path.is_absolute():
            path = self.session_path.parent / path
        encoded = path.read_bytes()
        local_seeds = {
            eid: {view_id: by_view[view_id]}
            for eid, by_view in self.seeds.items()
            if view_id in by_view
        }
        recipe = {
            "view_id": view_id,
            "image_sha256": hashlib.sha256(encoded).hexdigest(),
            "seeds": local_seeds,
            "image_evidence_config": self.spec["image_evidence_config"],
            "candidate_jitters": self.spec.get(
                "candidate_jitters", [[0, 0], [-1, 0], [1, 0]]
            ),
            "extractor_sha256": self.extractor_sha256,
        }
        key = fingerprint(recipe)
        cache = self.cache_dir / f"view_{view_id}_{key[:16]}.json"
        task = (
            view_id,
            str(path),
            encoded,
            local_seeds,
            self.spec["image_evidence_config"],
            tuple(tuple(x) for x in recipe["candidate_jitters"]),
        )
        return recipe, key, cache, task

    def _store(self, recipe, key, cache, evidence):
        record = view_evidence_record(evidence)
        payload = {
            "recipe": recipe,
            "recipe_sha256": key,
            "evidence": record,
            "evidence_sha256": fingerprint(record),
        }
        write_json(cache, payload)
        return payload

    def _record_access(self, view_id, purpose, recipe, key, cache, payload, cached):
        self.events.append(
            {
                "view_id": view_id,
                "purpose": purpose,
                "recipe_sha256": key,
                "evidence_sha256": payload["evidence_sha256"],
                "cache_hit": cached,
            }
        )
        self.input_manifest[str(view_id)] = {
            "recipe_sha256": key,
            "image_sha256": recipe["image_sha256"],
            "evidence_sha256": payload["evidence_sha256"],
            "cache_file": cache.name,
        }

    def extract(self, view_ids):
        """Extract and cache uncached views in parallel, in the order given.

        Extracted evidence is kept for the first request of each view, which is
        recorded as an extraction rather than a cache hit. Returns the kept
        evidence for passing to another provider.
        """
        pending = []
        for view_id in view_ids:
            recipe, key, cache, task = self._request(view_id)
            if not cache.exists() and view_id not in self.extracted:
                pending.append((view_id, recipe, key, cache, task))
        for view_id, *_ in pending:
            self.progress(f"Extracting view {view_id} from raw image")
        evidence = parallel_map(_extract_view, [task for *_, task in pending])
        for (view_id, recipe, key, cache, _), result in zip(pending, evidence):
            payload = self._store(recipe, key, cache, result)
            self.extracted[view_id] = (key, result, payload)
            self.input_manifest[str(view_id)] = {
                "recipe_sha256": key,
                "image_sha256": recipe["image_sha256"],
                "evidence_sha256": payload["evidence_sha256"],
                "cache_file": cache.name,
            }
        return dict(self.extracted)

    def __call__(self, view_id, purpose):
        if purpose not in {"training", "scoring"}:
            raise ValueError(
                "image evidence must have an explicit training/scoring purpose"
            )
        recipe, key, cache, task = self._request(view_id)
        fresh = self.extracted.pop(view_id, None)
        if fresh is not None and fresh[0] == key:
            cached = False
            _, evidence, payload = fresh
        elif cache.exists():
            cached = True
            payload = json.loads(cache.read_text(encoding="utf-8"))
            if (
                payload["recipe_sha256"] != key
                or fingerprint(payload["evidence"]) != payload["evidence_sha256"]
            ):
                raise ValueError(
                    "view-local evidence cache failed content verification"
                )
            evidence = evidence_from_record(
                payload["evidence"], declared_view_ids=(view_id,)
            )
        else:
            cached = False
            self.progress(f"Extracting view {view_id} from raw image ({purpose})")
            evidence = _extract_view(task)
            payload = self._store(recipe, key, cache, evidence)
        self._record_access(view_id, purpose, recipe, key, cache, payload, cached)
        return evidence


def _extract_view(task):
    """Decode one image and extract its complete-route evidence."""
    view_id, path, encoded, local_seeds, config, jitters = task
    image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"could not decode {path}")
    return extract_complete_image_routes(
        {view_id: image}, local_seeds, config, jitters=jitters
    )
