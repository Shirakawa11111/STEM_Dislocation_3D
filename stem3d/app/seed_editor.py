"""Interactive SNT-style seed & ROI editor for version-2 ``stem3d`` sessions.

Separates a pure-Python headless model (:class:`SeedDraftSession`) from the
CustomTkinter + Matplotlib window (:class:`SeedEditorWindow`) so session
construction, live geodesic ridge snapping (isotropic or orientation-lifted),
and version-2 JSON round-trip serialization are fully unit-testable headless.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from stem3d.core.curves.image_routes import (
    closed_image_route,
    open_image_route,
    resample_route,
    route_responses,
    route_responses_roi,
)
from stem3d.io.images import read_display_image
from stem3d.io.session import load_graph_session
from stem3d.io.stack_import import load_tilt_stack


def compute_auto_roi(
    waypoints_xy: np.ndarray,
    image_shape: tuple[int, int],
    *,
    pad_px: int = 28,
) -> list[int]:
    """Compute a padded ``[x0, y0, x1, y1]`` ROI enclosing all waypoints."""
    h, w = int(image_shape[0]), int(image_shape[1])
    pts = np.asarray(waypoints_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
        return [0, 0, w, h]
    x0 = max(0, int(np.floor(pts[:, 0].min())) - int(pad_px))
    y0 = max(0, int(np.floor(pts[:, 1].min())) - int(pad_px))
    x1 = min(w, int(np.ceil(pts[:, 0].max())) + int(pad_px) + 1)
    y1 = min(h, int(np.ceil(pts[:, 1].max())) + int(pad_px) + 1)
    if x1 <= x0 + 2:
        x0, x1 = max(0, x0 - 4), min(w, x1 + 4)
    if y1 <= y0 + 2:
        y0, y1 = max(0, y0 - 4), min(h, y1 + 4)
    return [x0, y0, x1, y1]


class SeedDraftSession:
    """Headless authoring model for multi-view dislocation route seeds."""

    def __init__(
        self,
        views: list[dict[str, Any]],
        images: dict[int, np.ndarray],
        *,
        reference_view_id: int | None = None,
        image_evidence_config: dict[str, Any] | None = None,
        base_dir: Path | None = None,
    ) -> None:
        if not views:
            raise ValueError("SeedDraftSession requires at least one view")
        self.views: list[dict[str, Any]] = [copy.deepcopy(v) for v in views]
        self.images: dict[int, np.ndarray] = dict(images)
        self.base_dir: Path | None = Path(base_dir).resolve() if base_dir else None
        if reference_view_id is not None:
            self.reference_view_id = int(reference_view_id)
        else:
            ref_v = min(self.views, key=lambda v: abs(float(v.get("tilt_deg", 0.0))))
            self.reference_view_id = int(ref_v["id"])
        self.image_evidence_config: dict[str, Any] = dict(
            image_evidence_config
            or {
                "polarity": "dark",
                "route_method": "orientation_lifted",
            }
        )
        # edge_id -> {"kind": "open"|"closed", "seeds": {view_id: seed_dict}}
        self.edges: dict[str, dict[str, Any]] = {}
        # junction_id -> list[(edge_id, "start"|"end")]
        self.junctions: dict[str, list[tuple[str, str]]] = {}
        self._response_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._undo_stack: list[
            tuple[dict[str, dict[str, Any]], dict[str, list[tuple[str, str]]]]
        ] = []
        self._redo_stack: list[
            tuple[dict[str, dict[str, Any]], dict[str, list[tuple[str, str]]]]
        ] = []
        self._max_history: int = 50
        self.autosave_path: Path | None = None

    def _snapshot(self) -> None:
        self._undo_stack.append(
            (copy.deepcopy(self.edges), copy.deepcopy(self.junctions))
        )
        if len(self._undo_stack) > self._max_history:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _maybe_autosave(self) -> None:
        if self.autosave_path is not None:
            try:
                self.save_session(self.autosave_path, atomic=True)
            except OSError:
                pass

    def enable_autosave(self, path: str | Path | None) -> None:
        """Enable (or disable when ``None``) crash-safe atomic JSON autosave."""
        self.autosave_path = Path(path).resolve() if path is not None else None

    @property
    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def undo(self) -> bool:
        """Restore the previous seed editing state."""
        if not self._undo_stack:
            return False
        self._redo_stack.append(
            (copy.deepcopy(self.edges), copy.deepcopy(self.junctions))
        )
        self.edges, self.junctions = self._undo_stack.pop()
        self._maybe_autosave()
        return True

    def redo(self) -> bool:
        """Re-apply an undone seed editing state."""
        if not self._redo_stack:
            return False
        self._undo_stack.append(
            (copy.deepcopy(self.edges), copy.deepcopy(self.junctions))
        )
        self.edges, self.junctions = self._redo_stack.pop()
        self._maybe_autosave()
        return True

    @classmethod
    def from_session_file(cls, session_path: str | Path) -> SeedDraftSession:
        """Load an existing version-2 session (with or without seeds) for editing."""
        path = Path(session_path).resolve()
        loaded = load_graph_session(str(path))
        raw = loaded["raw"]
        images: dict[int, np.ndarray] = {}
        views_clean: list[dict[str, Any]] = []
        for v in raw["views"]:
            vid = int(v["id"])
            img_path = Path(v["img"])
            if not img_path.is_absolute():
                img_path = (path.parent / img_path).resolve()
            img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(f"cannot read view {vid} image: {img_path}")
            images[vid] = img
            vc = copy.deepcopy(v)
            vc["img"] = str(img_path)
            views_clean.append(vc)

        ir = raw.get("image_routes", {})
        draft = cls(
            views_clean,
            images,
            reference_view_id=int(raw.get("reference_view_id", views_clean[0]["id"])),
            image_evidence_config=ir.get("image_evidence_config"),
            base_dir=path.parent,
        )
        for edge in raw.get("edges", []):
            eid = str(edge["edge_id"])
            kind = "closed" if edge.get("periodic", False) else "open"
            draft.add_edge(eid, kind=kind)
        # Reconstruct shared junction nodes from version-2 node/edge connectivity
        node_kinds = {
            str(n.get("node_id", "")): str(n.get("kind", ""))
            for n in raw.get("nodes", [])
        }
        j_map: dict[str, list[tuple[str, str]]] = {}
        for edge in raw.get("edges", []):
            if edge.get("periodic", False):
                continue
            eid = str(edge["edge_id"])
            for ep, key in (("start", "start_node_id"), ("end", "end_node_id")):
                nid = str(edge.get(key, ""))
                if node_kinds.get(nid) == "junction":
                    j_map.setdefault(nid, []).append((eid, ep))
        draft.junctions = {jid: atts for jid, atts in j_map.items() if len(atts) >= 2}
        for eid, by_v in ir.get("seeds", {}).items():
            eid_str = str(eid)
            if eid_str not in draft.edges:
                first_kind = next(iter(by_v.values()), {}).get("kind", "open")
                draft.add_edge(eid_str, kind=first_kind)
            for raw_vid, seed in by_v.items():
                draft.edges[eid_str]["seeds"][int(raw_vid)] = copy.deepcopy(seed)
        draft._undo_stack.clear()
        draft._redo_stack.clear()
        return draft

    @classmethod
    def from_stack(
        cls,
        source: str | Path,
        *,
        tilts_path: str | Path | None = None,
        fallback_tilts: list[float] | None = None,
    ) -> SeedDraftSession:
        """Initialize a fresh authoring session from an image directory or EM stack."""
        stack = load_tilt_stack(
            source, tilts_path=tilts_path, fallback_tilts=fallback_tilts
        )
        views: list[dict[str, Any]] = []
        images: dict[int, np.ndarray] = {}
        for idx, (frame, tilt, name, fpath) in enumerate(
            zip(
                stack.frames,
                stack.tilt_angles_deg,
                stack.frame_names,
                stack.frame_paths,
            )
        ):
            images[idx] = frame
            views.append(
                {
                    "id": idx,
                    "tilt_deg": float(tilt) if np.isfinite(tilt) else float(idx),
                    "phi_deg": float(stack.nominal_tilt_axis_deg or 0.0),
                    "affine_2x2": [[1.0, 0.0], [0.0, 1.0]],
                    "offset_xy": [0.0, 0.0],
                    "img": fpath or name,
                }
            )
        src_path = Path(source).resolve()
        draft = cls(
            views,
            images,
            base_dir=src_path if src_path.is_dir() else src_path.parent,
        )
        draft.add_edge("C01", kind="open")
        return draft

    def add_edge(self, edge_id: str, *, kind: str = "open") -> None:
        if kind not in {"open", "closed"}:
            raise ValueError("edge kind must be 'open' or 'closed'")
        eid = str(edge_id).strip()
        if not eid:
            raise ValueError("edge_id must be non-empty")
        if eid not in self.edges:
            self._snapshot()
            self.edges[eid] = {"kind": kind, "seeds": {}}
            self._maybe_autosave()

    def remove_edge(self, edge_id: str) -> None:
        eid = str(edge_id)
        if eid in self.edges:
            self._snapshot()
            self.edges.pop(eid, None)
            for jid in list(self.junctions):
                kept = [att for att in self.junctions[jid] if att[0] != eid]
                if len(kept) >= 2:
                    self.junctions[jid] = kept
                else:
                    self.junctions.pop(jid, None)
            self._maybe_autosave()

    def clear_view_seed(self, edge_id: str, view_id: int) -> None:
        eid = str(edge_id)
        vid = int(view_id)
        if vid in self.edges.get(eid, {}).get("seeds", {}):
            self._snapshot()
            self.edges[eid]["seeds"].pop(vid, None)
            self._maybe_autosave()

    def get_response(self, view_id: int, *, dark_weight: float = 0.65) -> np.ndarray:
        vid = int(view_id)
        if vid not in self._response_cache:
            self._response_cache[vid] = route_responses(
                self.images[vid], self.image_evidence_config
            )
        ridge, dark = self._response_cache[vid]
        return np.maximum(ridge, float(dark_weight) * dark)

    def add_open_waypoint(
        self,
        edge_id: str,
        view_id: int,
        xy: tuple[float, float],
        *,
        pad_px: int = 28,
        dark_weight: float = 0.65,
    ) -> dict[str, Any]:
        eid = str(edge_id)
        vid = int(view_id)
        self._snapshot()
        self.edges.setdefault(eid, {"kind": "open", "seeds": {}})
        seed = self.edges[eid]["seeds"].setdefault(
            vid,
            {
                "kind": "open",
                "waypoints": [],
                "roi": [0, 0, self.images[vid].shape[1], self.images[vid].shape[0]],
                "dark_weight": float(dark_weight),
                "snap_radius": 4,
            },
        )
        seed["kind"] = "open"
        seed.setdefault("waypoints", []).append([float(xy[0]), float(xy[1])])
        seed["roi"] = compute_auto_roi(
            np.asarray(seed["waypoints"], dtype=np.float64),
            self.images[vid].shape[:2],
            pad_px=pad_px,
        )
        self._maybe_autosave()
        return seed

    def undo_open_waypoint(
        self, edge_id: str, view_id: int, *, pad_px: int = 28
    ) -> None:
        seed = self.edges.get(str(edge_id), {}).get("seeds", {}).get(int(view_id))
        if not seed or not seed.get("waypoints"):
            return
        self._snapshot()
        seed = self.edges[str(edge_id)]["seeds"][int(view_id)]
        seed["waypoints"].pop()
        if seed["waypoints"]:
            seed["roi"] = compute_auto_roi(
                np.asarray(seed["waypoints"], dtype=np.float64),
                self.images[int(view_id)].shape[:2],
                pad_px=pad_px,
            )
        else:
            self.edges[str(edge_id)]["seeds"].pop(int(view_id), None)
        self._maybe_autosave()

    def set_closed_seed(
        self,
        edge_id: str,
        view_id: int,
        center_xy: tuple[float, float],
        rx: float,
        ry: float,
        *,
        radial_min: float = 0.45,
        dark_weight: float = 0.65,
    ) -> dict[str, Any]:
        eid = str(edge_id)
        vid = int(view_id)
        self._snapshot()
        self.edges.setdefault(eid, {"kind": "closed", "seeds": {}})
        self.edges[eid]["kind"] = "closed"
        h, w = self.images[vid].shape[:2]
        cx, cy = float(center_xy[0]), float(center_xy[1])
        rx_f, ry_f = max(4.0, float(rx)), max(4.0, float(ry))
        roi = [
            max(0, int(np.floor(cx - 1.7 * rx_f))),
            max(0, int(np.floor(cy - 1.7 * ry_f))),
            min(w, int(np.ceil(cx + 1.7 * rx_f)) + 1),
            min(h, int(np.ceil(cy + 1.7 * ry_f)) + 1),
        ]
        seed = {
            "kind": "closed",
            "center": [cx, cy],
            "rx": rx_f,
            "ry": ry_f,
            "radial_min": float(radial_min),
            "roi": roi,
            "dark_weight": float(dark_weight),
        }
        self.edges[eid]["seeds"][vid] = seed
        self._maybe_autosave()
        return seed

    def _transform_seed_for_view(
        self,
        src: dict[str, Any],
        src_view_id: int,
        dst_view_id: int,
        *,
        shift_xy: tuple[float, float] = (0.0, 0.0),
        apply_foreshortening: bool = False,
    ) -> dict[str, Any]:
        dst = copy.deepcopy(src)
        dx, dy = float(shift_xy[0]), float(shift_xy[1])
        h, w = self.images[int(dst_view_id)].shape[:2]
        cx_img, cy_img = 0.5 * (w - 1), 0.5 * (h - 1)

        ratio = 1.0
        phi_rad = 0.0
        if apply_foreshortening:
            v_src = next(
                (v for v in self.views if int(v["id"]) == int(src_view_id)), None
            )
            v_dst = next(
                (v for v in self.views if int(v["id"]) == int(dst_view_id)), None
            )
            if v_src is not None and v_dst is not None:
                c_src = max(
                    abs(float(np.cos(np.deg2rad(float(v_src.get("tilt_deg", 0.0)))))),
                    0.25,
                )
                c_dst = max(
                    abs(float(np.cos(np.deg2rad(float(v_dst.get("tilt_deg", 0.0)))))),
                    0.25,
                )
                ratio = float(np.clip(c_dst / c_src, 0.4, 2.5))
                phi_rad = float(np.deg2rad(float(v_dst.get("phi_deg", 0.0))))

        def _map_pt(x: float, y: float) -> list[float]:
            if abs(ratio - 1.0) > 1e-4:
                px, py = x - cx_img, y - cy_img
                ca, sa = float(np.cos(phi_rad)), float(np.sin(phi_rad))
                u = ca * px + sa * py
                v = -sa * px + ca * py
                v *= ratio
                x = cx_img + ca * u - sa * v
                y = cy_img + sa * u + ca * v
            return [float(np.clip(x + dx, 0, w - 1)), float(np.clip(y + dy, 0, h - 1))]

        if dst["kind"] == "open":
            wps = [_map_pt(x, y) for x, y in dst["waypoints"]]
            dst["waypoints"] = wps
            dst["roi"] = compute_auto_roi(np.asarray(wps, dtype=np.float64), (h, w))
        else:
            cx, cy = _map_pt(float(dst["center"][0]), float(dst["center"][1]))
            dst["center"] = [cx, cy]
            rx, ry = float(dst["rx"]), float(dst["ry"]) * ratio
            dst["rx"], dst["ry"] = max(4.0, rx), max(4.0, ry)
            dst["roi"] = [
                max(0, int(np.floor(cx - 1.7 * dst["rx"]))),
                max(0, int(np.floor(cy - 1.7 * dst["ry"]))),
                min(w, int(np.ceil(cx + 1.7 * dst["rx"])) + 1),
                min(h, int(np.ceil(cy + 1.7 * dst["ry"])) + 1),
            ]
        return dst

    def copy_seed_to_view(
        self,
        edge_id: str,
        src_view_id: int,
        dst_view_id: int,
        *,
        shift_xy: tuple[float, float] = (0.0, 0.0),
    ) -> dict[str, Any]:
        """Copy an edge seed from one tilt view to another (with optional xy shift)."""
        eid = str(edge_id)
        src = self.edges.get(eid, {}).get("seeds", {}).get(int(src_view_id))
        if src is None:
            raise KeyError(f"no seed for edge {eid!r} in view {src_view_id}")
        self._snapshot()
        dst = self._transform_seed_for_view(
            src, src_view_id, dst_view_id, shift_xy=shift_xy, apply_foreshortening=False
        )
        self.edges[eid]["seeds"][int(dst_view_id)] = dst
        self._maybe_autosave()
        return dst

    def propagate_seed_all_views(
        self,
        edge_id: str,
        src_view_id: int,
        *,
        overwrite: bool = False,
        apply_foreshortening: bool = True,
    ) -> int:
        """Propagate an edge seed across every tilt view in the session.

        Returns the number of destination views updated.
        """
        eid = str(edge_id)
        src = self.edges.get(eid, {}).get("seeds", {}).get(int(src_view_id))
        if src is None:
            raise KeyError(f"no seed for edge {eid!r} in view {src_view_id}")
        targets = [
            int(v["id"])
            for v in self.views
            if int(v["id"]) != int(src_view_id)
            and (overwrite or int(v["id"]) not in self.edges[eid]["seeds"])
        ]
        if not targets:
            return 0
        self._snapshot()
        for dst_vid in targets:
            self.edges[eid]["seeds"][dst_vid] = self._transform_seed_for_view(
                src,
                src_view_id,
                dst_vid,
                apply_foreshortening=apply_foreshortening,
            )
        self._maybe_autosave()
        return len(targets)

    def preview_route(
        self,
        edge_id: str,
        view_id: int,
        *,
        method: str | None = None,
    ) -> np.ndarray | None:
        """Run live SNT-style ridge snapping for one edge-view seed.

        Automatically uses fast ROI-clipped filtering (``route_responses_roi``)
        on large high-resolution micrographs (> 1 MP) so interactive 2K/4K STEM
        preview remains responsive without filtering the full frame.
        """
        vid = int(view_id)
        seed = self.edges.get(str(edge_id), {}).get("seeds", {}).get(vid)
        if seed is None:
            return None
        route_method = method or str(
            self.image_evidence_config.get("route_method", "orientation_lifted")
        )
        dw = float(seed.get("dark_weight", 0.65))
        img = self.images[vid]
        use_roi_fast = (
            vid not in self._response_cache
            and img.shape[0] * img.shape[1] > 1_048_576
            and "roi" in seed
        )

        if use_roi_fast:
            ridge_c, dark_c, (ox, oy) = route_responses_roi(
                img, seed["roi"], self.image_evidence_config, pad_px=32
            )
            resp = np.maximum(ridge_c, dw * dark_c)
            if seed["kind"] == "open":
                if len(seed.get("waypoints", [])) < 2:
                    return None
                x0, y0, x1, y1 = seed["roi"]
                local_roi = [x0 - ox, y0 - oy, x1 - ox, y1 - oy]
                local_wps = [[wx - ox, wy - oy] for wx, wy in seed["waypoints"]]
                pts = open_image_route(
                    resp,
                    local_roi,
                    local_wps,
                    snap_radius=int(seed.get("snap_radius", 4)),
                    method=route_method,
                )
                return resample_route(pts + np.array([ox, oy], dtype=np.float64), 1.0)
            cx, cy = seed["center"]
            pts = closed_image_route(
                resp,
                [cx - ox, cy - oy],
                seed["rx"],
                seed["ry"],
                radial_min=float(seed.get("radial_min", 0.45)),
                method=route_method,
            )
            return resample_route(pts + np.array([ox, oy], dtype=np.float64), 1.0)

        resp = self.get_response(vid, dark_weight=dw)
        if seed["kind"] == "open":
            if len(seed.get("waypoints", [])) < 2:
                return None
            pts = open_image_route(
                resp,
                seed["roi"],
                seed["waypoints"],
                snap_radius=int(seed.get("snap_radius", 4)),
                method=route_method,
            )
            return resample_route(pts, 1.0)
        pts = closed_image_route(
            resp,
            seed["center"],
            seed["rx"],
            seed["ry"],
            radial_min=float(seed.get("radial_min", 0.45)),
            method=route_method,
        )
        return resample_route(pts, 1.0)

    def connect_junction(
        self,
        attachments: list[tuple[str, str]],
        *,
        junction_id: str | None = None,
        snap_waypoints: bool = True,
    ) -> str:
        """Link >= 2 open-curve endpoints ``(edge_id, 'start'|'end')`` into a shared junction node."""
        clean: list[tuple[str, str]] = []
        for eid, ep in attachments:
            e = str(eid)
            end = str(ep).lower()
            if e not in self.edges or self.edges[e]["kind"] != "open":
                raise ValueError(f"junction attachment requires an open edge: {e!r}")
            if end not in {"start", "end"}:
                raise ValueError(f"endpoint must be 'start' or 'end', got {end!r}")
            if (e, end) not in clean:
                clean.append((e, end))
        if len(clean) < 2:
            raise ValueError("a junction requires at least 2 distinct curve endpoints")

        self._snapshot()
        # Detach any existing junction bindings for these endpoints
        for existing_jid in list(self.junctions):
            rem = [a for a in self.junctions[existing_jid] if a not in clean]
            if len(rem) >= 2:
                self.junctions[existing_jid] = rem
            else:
                self.junctions.pop(existing_jid, None)

        if junction_id is None:
            idx = 1
            while f"J{idx:02d}" in self.junctions:
                idx += 1
            jid = f"J{idx:02d}"
        else:
            jid = str(junction_id).strip()
            if not jid:
                raise ValueError("junction_id must be non-empty")

        self.junctions[jid] = clean

        if snap_waypoints:
            all_vids = {vid for e, _ in clean for vid in self.edges[e]["seeds"]}
            for vid in sorted(all_vids):
                pts = []
                for e, ep in clean:
                    seed = self.edges[e]["seeds"].get(vid)
                    if (
                        seed
                        and seed.get("kind") == "open"
                        and len(seed.get("waypoints", [])) >= 2
                    ):
                        pts.append(seed["waypoints"][0 if ep == "start" else -1])
                if len(pts) >= 2:
                    mean_xy = [
                        round(float(np.mean([p[0] for p in pts])), 2),
                        round(float(np.mean([p[1] for p in pts])), 2),
                    ]
                    for e, ep in clean:
                        seed = self.edges[e]["seeds"].get(vid)
                        if (
                            seed
                            and seed.get("kind") == "open"
                            and len(seed.get("waypoints", [])) >= 2
                        ):
                            seed["waypoints"][0 if ep == "start" else -1] = list(
                                mean_xy
                            )
                            h, w = self.images[vid].shape[:2]
                            seed["roi"] = compute_auto_roi(
                                np.asarray(seed["waypoints"], dtype=float), (h, w)
                            )

        self._maybe_autosave()
        return jid

    def remove_junction(self, junction_id: str) -> bool:
        jid = str(junction_id)
        if jid not in self.junctions:
            return False
        self._snapshot()
        self.junctions.pop(jid, None)
        self._maybe_autosave()
        return True

    def auto_snap_junctions(
        self, view_id: int, *, snap_radius_px: float = 14.0
    ) -> list[str]:
        """Cluster nearby open-curve endpoints in ``view_id`` into shared junction nodes."""
        vid = int(view_id)
        endpoints: list[tuple[str, str, np.ndarray]] = []
        for eid, edata in self.edges.items():
            if edata["kind"] != "open":
                continue
            seed = edata["seeds"].get(vid)
            if not seed or len(seed.get("waypoints", [])) < 2:
                continue
            wps = seed["waypoints"]
            endpoints.append((eid, "start", np.asarray(wps[0], dtype=np.float64)))
            endpoints.append((eid, "end", np.asarray(wps[-1], dtype=np.float64)))
        if len(endpoints) < 2:
            return []

        visited = [False] * len(endpoints)
        created: list[str] = []
        r = float(snap_radius_px)
        for i in range(len(endpoints)):
            if visited[i]:
                continue
            cluster_idx = [i]
            visited[i] = True
            queue = [i]
            while queue:
                cur = queue.pop(0)
                for j in range(len(endpoints)):
                    if visited[j]:
                        continue
                    # Don't merge start & end of the very same open curve
                    if endpoints[j][0] == endpoints[cur][0]:
                        continue
                    if float(np.linalg.norm(endpoints[cur][2] - endpoints[j][2])) <= r:
                        visited[j] = True
                        cluster_idx.append(j)
                        queue.append(j)
            if len(cluster_idx) >= 2:
                atts = [(endpoints[k][0], endpoints[k][1]) for k in cluster_idx]
                jid = self.connect_junction(atts, snap_waypoints=True)
                created.append(jid)
        return created

    def junction_positions_in_view(
        self, view_id: int
    ) -> dict[str, tuple[float, float]]:
        """Return ``{junction_id: (x, y)}`` mean marker positions in ``view_id``."""
        vid = int(view_id)
        out: dict[str, tuple[float, float]] = {}
        for jid, atts in self.junctions.items():
            pts = []
            for eid, ep in atts:
                seed = self.edges.get(eid, {}).get("seeds", {}).get(vid)
                if (
                    seed
                    and seed.get("kind") == "open"
                    and len(seed.get("waypoints", [])) >= 2
                ):
                    pts.append(seed["waypoints"][0 if ep == "start" else -1])
            if pts:
                out[jid] = (
                    float(np.mean([p[0] for p in pts])),
                    float(np.mean([p[1] for p in pts])),
                )
        return out

    def auto_suggest_curves(
        self,
        view_id: int,
        *,
        max_curves: int = 8,
        min_length_px: float = 24.0,
        response_percentile: float = 92.0,
        prefix: str = "Auto",
    ) -> list[str]:
        """Semi-automatically detect candidate dislocation curves in ``view_id``.

        Uses multi-scale ridge hysteresis thresholding + skeletonization + branch
        splitting, scores non-overlapping chains by ``mean_response * sqrt(length)``,
        and registers up to ``max_curves`` new seeds in a single undoable batch.
        """
        from skimage.filters import apply_hysteresis_threshold
        from skimage.morphology import skeletonize

        vid = int(view_id)
        img = self.images[vid]
        h0, w0 = img.shape[:2]
        scale = 1.0
        if max(h0, w0) > 1024:
            scale = max(h0, w0) / 1024.0
            new_w = max(64, int(round(w0 / scale)))
            new_h = max(64, int(round(h0 / scale)))
            small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            ridge_s, dark_s = route_responses(small, self.image_evidence_config)
            resp = np.maximum(ridge_s, 0.65 * dark_s)
        else:
            resp = self.get_response(vid)

        high = max(float(np.percentile(resp, response_percentile)), 0.22)
        low = max(0.5 * high, 0.10)
        mask = apply_hysteresis_threshold(resp, low, high)
        skel = skeletonize(mask)
        ys, xs = np.nonzero(skel)
        if len(xs) < 6:
            return []

        pts_set = set(zip(ys.tolist(), xs.tolist()))
        neighbors: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for y, x in pts_set:
            nbrs = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nb = (y + dy, x + dx)
                    if nb in pts_set:
                        nbrs.append(nb)
            neighbors[(y, x)] = nbrs

        # Remove branch nodes (degree >= 3) to decompose into clean chains
        branch_nodes = {p for p, nbrs in neighbors.items() if len(nbrs) >= 3}
        chain_nodes = pts_set - branch_nodes
        visited: set[tuple[int, int]] = set()
        candidates: list[tuple[float, str, np.ndarray]] = []

        def _chain_nbrs(p: tuple[int, int]) -> list[tuple[int, int]]:
            return [nb for nb in neighbors[p] if nb in chain_nodes]

        # 1. Open chains starting from degree <= 1 endpoints
        endpoints = [p for p in chain_nodes if len(_chain_nbrs(p)) <= 1]
        for start in endpoints:
            if start in visited:
                continue
            chain = [start]
            visited.add(start)
            cur = start
            while True:
                nxt_list = [nb for nb in _chain_nbrs(cur) if nb not in visited]
                if not nxt_list:
                    break
                cur = nxt_list[0]
                visited.add(cur)
                chain.append(cur)
            if len(chain) >= 5:
                arr_xy = np.asarray([[x * scale, y * scale] for y, x in chain], float)
                arc = float(np.sum(np.linalg.norm(np.diff(arr_xy, axis=0), axis=1)))
                if arc >= float(min_length_px):
                    mean_r = float(np.mean([resp[y, x] for y, x in chain]))
                    candidates.append((mean_r * float(np.sqrt(arc)), "open", arr_xy))

        # 2. Pure closed cycles remaining (all degree 2)
        for start in list(chain_nodes):
            if start in visited:
                continue
            ring = [start]
            visited.add(start)
            cur = start
            while True:
                nxt_list = [nb for nb in _chain_nbrs(cur) if nb not in visited]
                if not nxt_list:
                    break
                cur = nxt_list[0]
                visited.add(cur)
                ring.append(cur)
            if len(ring) >= 12:
                arr_xy = np.asarray([[x * scale, y * scale] for y, x in ring], float)
                arc = float(np.sum(np.linalg.norm(np.diff(arr_xy, axis=0), axis=1)))
                if arc >= float(min_length_px):
                    mean_r = float(np.mean([resp[y, x] for y, x in ring]))
                    candidates.append((mean_r * float(np.sqrt(arc)), "closed", arr_xy))

        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates:
            return []

        # Collect existing seed waypoints/centers in this view for deduplication
        existing_pts: list[np.ndarray] = []
        for edata in self.edges.values():
            s = edata["seeds"].get(vid)
            if not s:
                continue
            if s.get("kind") == "open" and s.get("waypoints"):
                existing_pts.append(np.asarray(s["waypoints"], dtype=float))
            elif s.get("kind") == "closed" and "center" in s:
                existing_pts.append(np.asarray([s["center"]], dtype=float))

        selected: list[tuple[str, np.ndarray]] = []
        for _, kind, arr_xy in candidates:
            if len(selected) >= int(max_curves):
                break
            mid = arr_xy[len(arr_xy) // 2]
            overlaps = False
            for ex in existing_pts:
                if float(np.min(np.linalg.norm(ex - mid[None, :], axis=1))) < 10.0:
                    overlaps = True
                    break
            if overlaps:
                continue
            selected.append((kind, arr_xy))
            existing_pts.append(arr_xy[:: max(1, len(arr_xy) // 6)])

        if not selected:
            return []

        self._snapshot()
        created: list[str] = []
        idx = 1
        for kind, arr_xy in selected:
            while f"{prefix}_{idx:02d}" in self.edges:
                idx += 1
            eid = f"{prefix}_{idx:02d}"
            idx += 1
            if kind == "open":
                wps = [
                    [round(float(arr_xy[0, 0]), 2), round(float(arr_xy[0, 1]), 2)],
                    [
                        round(float(arr_xy[len(arr_xy) // 2, 0]), 2),
                        round(float(arr_xy[len(arr_xy) // 2, 1]), 2),
                    ],
                    [round(float(arr_xy[-1, 0]), 2), round(float(arr_xy[-1, 1]), 2)],
                ]
                seed_obj: dict[str, Any] = {
                    "kind": "open",
                    "waypoints": wps,
                    "roi": compute_auto_roi(arr_xy, (h0, w0)),
                    "dark_weight": 0.65,
                    "snap_radius": 4,
                }
            else:
                cx = float(np.mean(arr_xy[:, 0]))
                cy = float(np.mean(arr_xy[:, 1]))
                rx = max(8.0, float(np.ptp(arr_xy[:, 0]) * 0.52))
                ry = max(8.0, float(np.ptp(arr_xy[:, 1]) * 0.52))
                seed_obj = {
                    "kind": "closed",
                    "center": [round(cx, 2), round(cy, 2)],
                    "rx": round(rx, 2),
                    "ry": round(ry, 2),
                    "radial_min": 0.45,
                    "roi": compute_auto_roi(arr_xy, (h0, w0), pad_px=24),
                    "dark_weight": 0.65,
                }
            self.edges[eid] = {"kind": kind, "seeds": {vid: seed_obj}}
            created.append(eid)

        self._maybe_autosave()
        return created

    def to_session_dict(
        self,
        output_session_path: str | Path | None = None,
        *,
        route_method: str | None = None,
    ) -> dict[str, Any]:
        """Serialize the authored seeds into a valid version-2 ``stem3d`` session dict."""
        out_dir = (
            Path(output_session_path).resolve().parent
            if output_session_path
            else self.base_dir
        )
        views_out: list[dict[str, Any]] = []
        for v in self.views:
            vc = copy.deepcopy(v)
            if out_dir is not None and vc.get("img"):
                p = Path(vc["img"])
                if p.is_absolute():
                    try:
                        vc["img"] = os.path.relpath(p, out_dir)
                    except ValueError:
                        vc["img"] = str(p)
            views_out.append(vc)

        nodes_out: list[dict[str, Any]] = []
        edges_out: list[dict[str, Any]] = []
        seeds_out: dict[str, dict[str, Any]] = {}
        method = route_method or str(
            self.image_evidence_config.get("route_method", "orientation_lifted")
        )

        # Map (edge_id, "start"|"end") -> junction_id for shared topology junctions
        endpoint_to_junction: dict[tuple[str, str], str] = {}
        for jid, atts in self.junctions.items():
            valid_atts = [
                (e, ep)
                for e, ep in atts
                if e in self.edges
                and self.edges[e]["kind"] == "open"
                and self.edges[e]["seeds"]
            ]
            if len(valid_atts) >= 2:
                for att in valid_atts:
                    endpoint_to_junction[att] = jid
        junction_obs_accum: dict[str, dict[str, list[list[float]]]] = {}

        for eid, edata in self.edges.items():
            kind = edata["kind"]
            periodic = kind == "closed"
            seed_map = edata["seeds"]
            if not seed_map:
                continue

            observations: dict[str, Any] = {}
            for vid, seed in sorted(seed_map.items()):
                try:
                    pts = self.preview_route(eid, vid, method=method)
                except Exception:
                    pts = None
                if (
                    pts is None
                    and kind == "open"
                    and len(seed.get("waypoints", [])) >= 2
                ):
                    pts = resample_route(
                        np.asarray(seed["waypoints"], dtype=float), 2.0
                    )
                if pts is not None and len(pts) >= 2:
                    observations[str(vid)] = {
                        "polyline": np.round(pts, 3).tolist(),
                        "sigma_px": float(seed.get("sigma_px", 1.0)),
                    }

            if periodic:
                seam_id = f"{eid}_seam"
                nodes_out.append(
                    {"node_id": seam_id, "kind": "periodic_seam", "observations": {}}
                )
                start_nid = end_nid = seam_id
            else:
                start_obs = {
                    vid: obs["polyline"][0]
                    for vid, obs in observations.items()
                    if obs["polyline"]
                }
                end_obs = {
                    vid: obs["polyline"][-1]
                    for vid, obs in observations.items()
                    if obs["polyline"]
                }
                j_start = endpoint_to_junction.get((eid, "start"))
                if j_start is not None:
                    start_nid = j_start
                    acc = junction_obs_accum.setdefault(j_start, {})
                    for vid_s, pt in start_obs.items():
                        acc.setdefault(vid_s, []).append(pt)
                else:
                    start_nid = f"{eid}_start"
                    nodes_out.append(
                        {
                            "node_id": start_nid,
                            "kind": "free_endpoint",
                            "observations": start_obs,
                        }
                    )

                j_end = endpoint_to_junction.get((eid, "end"))
                if j_end is not None:
                    end_nid = j_end
                    acc = junction_obs_accum.setdefault(j_end, {})
                    for vid_s, pt in end_obs.items():
                        acc.setdefault(vid_s, []).append(pt)
                else:
                    end_nid = f"{eid}_end"
                    nodes_out.append(
                        {
                            "node_id": end_nid,
                            "kind": "free_endpoint",
                            "observations": end_obs,
                        }
                    )

            edges_out.append(
                {
                    "edge_id": eid,
                    "start_node_id": start_nid,
                    "end_node_id": end_nid,
                    "periodic": periodic,
                    "n_control_points": 12 if periodic else 10,
                    "observations": observations,
                }
            )
            seeds_out[eid] = {
                str(vid): copy.deepcopy(s) for vid, s in sorted(seed_map.items())
            }

        for jid in sorted(junction_obs_accum):
            merged_obs = {
                vid_s: [
                    round(float(np.mean([p[0] for p in pts])), 3),
                    round(float(np.mean([p[1] for p in pts])), 3),
                ]
                for vid_s, pts in sorted(junction_obs_accum[jid].items())
                if pts
            }
            nodes_out.append(
                {
                    "node_id": jid,
                    "kind": "junction",
                    "observations": merged_obs,
                }
            )

        evidence_cfg = dict(self.image_evidence_config)
        evidence_cfg["route_method"] = method

        return {
            "version": 2,
            "schema": "fixed-topology-continuous-curve-graph",
            "topology_version": "interactive-seeded-v1",
            "reference_view_id": self.reference_view_id,
            "views": views_out,
            "nodes": nodes_out,
            "edges": edges_out,
            "image_routes": {
                "schema": "image-route-seeds-v1",
                "image_evidence_config": evidence_cfg,
                "seeds": seeds_out,
            },
        }

    def save_session(
        self,
        path: str | Path,
        *,
        route_method: str | None = None,
        atomic: bool = False,
    ) -> Path:
        out = Path(path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_session_dict(out, route_method=route_method)
        serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        if atomic:
            tmp = out.with_suffix(out.suffix + ".tmp")
            tmp.write_text(serialized, encoding="utf-8")
            os.replace(tmp, out)
        else:
            out.write_text(serialized, encoding="utf-8")
        return out


def launch_seed_editor(
    source: str | Path | None = None,
    *,
    master: Any = None,
    on_saved: Any = None,
) -> Any:
    """Open the interactive SNT-style seed editor GUI window."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog

    import customtkinter as ctk
    from matplotlib.backends.backend_tkagg import (
        FigureCanvasTkAgg,
        NavigationToolbar2Tk,
    )
    from matplotlib.figure import Figure
    from matplotlib.patches import Ellipse, Rectangle

    from stem3d.app.theme import (
        COLORS,
        RADIUS,
        style_dark_2d_axes,
        style_dark_figure,
    )

    class SeedEditorWindow(ctk.CTkToplevel):
        def __init__(
            self, parent: Any, initial_source: str | Path | None = None
        ) -> None:
            super().__init__(parent)
            self.configure(fg_color=COLORS["canvas"])
            self.title("STEM3D Interactive Seed Editor (SNT-style Geodesic Snapping)")
            self.geometry("1220x840")
            self.minsize(980, 680)
            self.draft: SeedDraftSession | None = None
            self._on_saved = on_saved
            self.view_var = tk.StringVar(value="0")
            self.edge_var = tk.StringVar(value="C01")
            self.kind_var = tk.StringVar(value="open")
            self.method_var = tk.StringVar(value="orientation_lifted")
            self.show_response = tk.BooleanVar(value=False)
            self.contrast_clip = tk.DoubleVar(value=0.0)
            self.status_var = tk.StringVar(
                value="Load a tilt-series folder or session.json to start seeding"
            )
            self._drag_center: tuple[float, float] | None = None
            self._view_labels: dict[str, int] = {}

            self.grid_columnconfigure(0, weight=1)
            self.grid_rowconfigure(2, weight=1)

            bar1 = ctk.CTkFrame(
                self,
                fg_color=COLORS["surface"],
                corner_radius=RADIUS,
                border_width=1,
                border_color=COLORS["border"],
            )
            bar1.grid(row=0, column=0, padx=12, pady=(10, 4), sticky="ew")
            ctk.CTkButton(
                bar1, text="Open images/stack", width=135, command=self.open_dir
            ).pack(side="left", padx=3)
            ctk.CTkButton(
                bar1, text="Open session", width=110, command=self.open_session
            ).pack(side="left", padx=3)
            ctk.CTkButton(
                bar1, text="Save session.json", width=130, command=self.save_session
            ).pack(side="left", padx=3)
            ctk.CTkButton(
                bar1,
                text="Auto-suggest",
                width=105,
                command=self.auto_suggest_action,
            ).pack(side="left", padx=3)
            ctk.CTkButton(
                bar1,
                text="Snap junctions",
                width=110,
                command=self.snap_junctions_action,
            ).pack(side="left", padx=3)
            ctk.CTkLabel(bar1, text="Route:").pack(side="left", padx=(10, 3))
            ctk.CTkOptionMenu(
                bar1,
                variable=self.method_var,
                values=["orientation_lifted", "isotropic"],
                width=145,
                command=lambda _: self.redraw(),
            ).pack(side="left", padx=3)
            ctk.CTkCheckBox(
                bar1,
                text="Ridge response (R)",
                variable=self.show_response,
                command=self.redraw,
            ).pack(side="left", padx=8)
            ctk.CTkLabel(bar1, text="Clip %:").pack(side="left", padx=(8, 2))
            ctk.CTkSlider(
                bar1,
                from_=0.0,
                to=8.0,
                number_of_steps=16,
                width=95,
                variable=self.contrast_clip,
                command=lambda _: self.redraw(),
            ).pack(side="left", padx=3)

            bar2 = ctk.CTkFrame(
                self,
                fg_color=COLORS["surface"],
                corner_radius=RADIUS,
                border_width=1,
                border_color=COLORS["border"],
            )
            bar2.grid(row=1, column=0, padx=12, pady=4, sticky="ew")
            ctk.CTkLabel(bar2, text="View:").pack(side="left", padx=3)
            ctk.CTkButton(
                bar2, text="←", width=30, command=lambda: self.step_view(-1)
            ).pack(side="left", padx=2)
            self.view_menu = ctk.CTkOptionMenu(
                bar2,
                variable=self.view_var,
                values=["0"],
                width=165,
                command=lambda _: self.redraw(),
            )
            self.view_menu.pack(side="left", padx=3)
            ctk.CTkButton(
                bar2, text="→", width=30, command=lambda: self.step_view(1)
            ).pack(side="left", padx=2)

            ctk.CTkLabel(bar2, text="Edge:").pack(side="left", padx=(10, 3))
            self.edge_menu = ctk.CTkOptionMenu(
                bar2,
                variable=self.edge_var,
                values=["C01"],
                width=110,
                command=lambda _: self._sync_edge_kind(),
            )
            self.edge_menu.pack(side="left", padx=3)
            ctk.CTkButton(bar2, text="+ Edge", width=65, command=self.new_edge).pack(
                side="left", padx=2
            )
            ctk.CTkButton(bar2, text="− Edge", width=65, command=self.delete_edge).pack(
                side="left", padx=2
            )
            ctk.CTkOptionMenu(
                bar2,
                variable=self.kind_var,
                values=["open", "closed"],
                width=82,
                command=self._change_kind,
            ).pack(side="left", padx=3)
            ctk.CTkButton(
                bar2, text="Copy → next", width=95, command=self.copy_to_next
            ).pack(side="left", padx=3)
            ctk.CTkButton(
                bar2, text="Propagate all", width=100, command=self.propagate_all
            ).pack(side="left", padx=3)
            ctk.CTkButton(bar2, text="Undo", width=60, command=self.undo_action).pack(
                side="left", padx=2
            )
            ctk.CTkButton(bar2, text="Redo", width=60, command=self.redo_action).pack(
                side="left", padx=2
            )
            ctk.CTkButton(
                bar2, text="Clear view", width=80, command=self.clear_view_seed
            ).pack(side="left", padx=2)

            canvas_frame = ctk.CTkFrame(
                self,
                fg_color=COLORS["surface"],
                corner_radius=RADIUS,
                border_width=1,
                border_color=COLORS["border"],
            )
            canvas_frame.grid(row=2, column=0, padx=12, pady=4, sticky="nsew")
            canvas_frame.grid_rowconfigure(0, weight=1)
            canvas_frame.grid_columnconfigure(0, weight=1)

            self.fig = Figure(figsize=(9.5, 6.2), dpi=100, layout="constrained")
            style_dark_figure(self.fig)
            self.ax = self.fig.add_subplot(111)
            style_dark_2d_axes(self.ax)
            self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_frame)
            self.canvas.get_tk_widget().configure(
                bg=COLORS["surface"], highlightthickness=0
            )
            self.canvas.get_tk_widget().grid(
                row=0, column=0, padx=4, pady=(4, 0), sticky="nsew"
            )
            nav_frame = tk.Frame(canvas_frame, bg=COLORS["surface_alt"])
            nav_frame.grid(row=1, column=0, padx=4, pady=(0, 4), sticky="ew")
            self.nav_toolbar = NavigationToolbar2Tk(
                self.canvas, nav_frame, pack_toolbar=False
            )
            self.nav_toolbar.update()
            self.nav_toolbar.pack(side="left", fill="x")

            self.canvas.mpl_connect("button_press_event", self._on_press)
            self.canvas.mpl_connect("button_release_event", self._on_release)

            # Keyboard shortcuts for fast multi-view tracing
            self.bind("<Left>", lambda _: self.step_view(-1))
            self.bind("<Right>", lambda _: self.step_view(1))
            self.bind("<Control-z>", lambda _: self.undo_action())
            self.bind("<Command-z>", lambda _: self.undo_action())
            self.bind("<Control-y>", lambda _: self.redo_action())
            self.bind("<Command-Shift-Z>", lambda _: self.redo_action())
            self.bind(
                "r",
                lambda _: (
                    self.show_response.set(not self.show_response.get()),
                    self.redraw(),
                ),
            )
            self.bind("j", lambda _: self.snap_junctions_action())

            ctk.CTkLabel(self, textvariable=self.status_var, anchor="w").grid(
                row=3, column=0, padx=14, pady=(2, 10), sticky="ew"
            )

            if initial_source is not None:
                try:
                    p = Path(initial_source)
                    if p.is_file() and p.suffix.lower() == ".json":
                        draft = SeedDraftSession.from_session_file(p)
                        draft.enable_autosave(p.with_suffix(".autosave.json"))
                        self.load_draft(draft)
                    else:
                        self.load_draft(SeedDraftSession.from_stack(p))
                except Exception as exc:
                    messagebox.showerror("Load error", str(exc), parent=self)

        def load_draft(self, draft: SeedDraftSession) -> None:
            self.draft = draft
            self._view_labels = {
                f"v{v['id']}: {Path(v['img']).name} ({v['tilt_deg']:g}°)": int(v["id"])
                for v in draft.views
            }
            labels = list(self._view_labels)
            self.view_menu.configure(values=labels)
            self.view_var.set(labels[0])
            edges = list(draft.edges) or ["C01"]
            if not draft.edges:
                draft.add_edge("C01", kind="open")
            self.edge_menu.configure(values=edges)
            self.edge_var.set(edges[0])
            self._sync_edge_kind()
            self.status_var.set(
                "Left-click adds waypoints (snaps along ridges); closed mode drags center->radius; right-click undoes point; Ctrl/Cmd+Z undoes."
            )
            self.redraw()

        def _current_view_id(self) -> int:
            return self._view_labels[self.view_var.get()]

        def _sync_edge_kind(self) -> None:
            if self.draft and self.edge_var.get() in self.draft.edges:
                self.kind_var.set(self.draft.edges[self.edge_var.get()]["kind"])
            self.redraw()

        def _change_kind(self, value: str) -> None:
            if self.draft and self.edge_var.get() in self.draft.edges:
                self.draft._snapshot()
                self.draft.edges[self.edge_var.get()]["kind"] = value
                self.redraw()

        def open_dir(self) -> None:
            folder = filedialog.askdirectory(
                parent=self, title="Select tilt-series folder"
            )
            if folder:
                try:
                    self.load_draft(SeedDraftSession.from_stack(folder))
                except Exception as exc:
                    messagebox.showerror("Cannot open stack", str(exc), parent=self)

        def open_session(self) -> None:
            fname = filedialog.askopenfilename(
                parent=self,
                title="Open version-2 session.json",
                filetypes=[("JSON", "*.json")],
            )
            if fname:
                try:
                    p = Path(fname)
                    draft = SeedDraftSession.from_session_file(p)
                    draft.enable_autosave(p.with_suffix(".autosave.json"))
                    self.load_draft(draft)
                except Exception as exc:
                    messagebox.showerror("Cannot open session", str(exc), parent=self)

        def save_session(self) -> None:
            if not self.draft:
                return
            fname = filedialog.asksaveasfilename(
                parent=self,
                title="Save version-2 session.json",
                defaultextension=".json",
                filetypes=[("JSON", "*.json")],
            )
            if fname:
                try:
                    out = self.draft.save_session(
                        fname, route_method=self.method_var.get(), atomic=True
                    )
                    self.draft.enable_autosave(out.with_suffix(".autosave.json"))
                    self.status_var.set(f"Saved session: {out}")
                    if callable(self._on_saved):
                        self._on_saved(out)
                except Exception as exc:
                    messagebox.showerror("Save failed", str(exc), parent=self)

        def new_edge(self) -> None:
            if not self.draft:
                return
            name = simpledialog.askstring(
                "New edge", "Edge ID (e.g. D01, C07):", parent=self
            )
            if name and name.strip():
                eid = name.strip()
                self.draft.add_edge(eid, kind=self.kind_var.get())
                self.edge_menu.configure(values=list(self.draft.edges))
                self.edge_var.set(eid)
                self.redraw()

        def delete_edge(self) -> None:
            if not self.draft or not self.draft.edges:
                return
            eid = self.edge_var.get()
            self.draft.remove_edge(eid)
            if not self.draft.edges:
                self.draft.add_edge("C01", kind="open")
            edges = list(self.draft.edges)
            self.edge_menu.configure(values=edges)
            self.edge_var.set(edges[0])
            self._sync_edge_kind()
            self.status_var.set(f"Removed edge {eid} (Undo restores)")

        def step_view(self, delta: int) -> None:
            labels = list(self._view_labels)
            if not labels:
                return
            idx = labels.index(self.view_var.get())
            self.view_var.set(labels[max(0, min(len(labels) - 1, idx + delta))])
            self.redraw()

        def copy_to_next(self) -> None:
            if not self.draft:
                return
            labels = list(self._view_labels)
            idx = labels.index(self.view_var.get())
            if idx + 1 >= len(labels):
                return
            src_v = self._view_labels[labels[idx]]
            dst_v = self._view_labels[labels[idx + 1]]
            try:
                self.draft.copy_seed_to_view(self.edge_var.get(), src_v, dst_v)
                self.view_var.set(labels[idx + 1])
                self.status_var.set(
                    f"Copied {self.edge_var.get()} seed to view {dst_v}"
                )
                self.redraw()
            except KeyError as exc:
                self.status_var.set(str(exc))

        def propagate_all(self) -> None:
            if not self.draft:
                return
            eid = self.edge_var.get()
            src_v = self._current_view_id()
            try:
                count = self.draft.propagate_seed_all_views(eid, src_v, overwrite=False)
                self.status_var.set(
                    f"Propagated {eid} from view {src_v} to {count} unseeded view(s)"
                )
                self.redraw()
            except KeyError as exc:
                self.status_var.set(str(exc))

        def undo_action(self) -> None:
            if not self.draft or not self.draft.undo():
                return
            edges = list(self.draft.edges) or ["C01"]
            self.edge_menu.configure(values=edges)
            if self.edge_var.get() not in edges:
                self.edge_var.set(edges[0])
            self._sync_edge_kind()
            self.status_var.set("Undid last edit")

        def redo_action(self) -> None:
            if not self.draft or not self.draft.redo():
                return
            edges = list(self.draft.edges) or ["C01"]
            self.edge_menu.configure(values=edges)
            if self.edge_var.get() not in edges:
                self.edge_var.set(edges[0])
            self._sync_edge_kind()
            self.status_var.set("Redid edit")

        def clear_view_seed(self) -> None:
            if not self.draft:
                return
            self.draft.clear_view_seed(self.edge_var.get(), self._current_view_id())
            self.redraw()

        def auto_suggest_action(self) -> None:
            if not self.draft:
                return
            vid = self._current_view_id()
            try:
                created = self.draft.auto_suggest_curves(vid)
            except Exception as exc:
                messagebox.showerror("Auto-suggest failed", str(exc), parent=self)
                return
            if not created:
                self.status_var.set(
                    f"Auto-suggest found no new candidate curves in view {vid}"
                )
                return
            edges = list(self.draft.edges)
            self.edge_menu.configure(values=edges)
            self.edge_var.set(created[0])
            self._sync_edge_kind()
            self.status_var.set(
                f"Auto-suggested {len(created)} candidate curve(s) in view {vid}: "
                f"{', '.join(created)} (Ctrl/Cmd+Z undoes batch)"
            )

        def snap_junctions_action(self) -> None:
            if not self.draft:
                return
            vid = self._current_view_id()
            created = self.draft.auto_snap_junctions(vid, snap_radius_px=14.0)
            if created:
                self.status_var.set(
                    f"Snapped {len(created)} shared junction node(s) in view {vid}: "
                    f"{', '.join(created)}"
                )
            else:
                self.status_var.set(
                    f"No open-curve endpoints within 14 px to snap as a junction in view {vid}"
                )
            self.redraw()

        def _on_press(self, event: Any) -> None:
            if self.nav_toolbar.mode:
                return
            if (
                self.draft is None
                or event.inaxes is not self.ax
                or event.xdata is None
                or event.ydata is None
            ):
                return
            eid = self.edge_var.get()
            vid = self._current_view_id()
            if event.button == 3:
                self.draft.undo_open_waypoint(eid, vid)
                self.redraw()
                return
            if event.button != 1:
                return
            if self.kind_var.get() == "open":
                self.draft.add_open_waypoint(eid, vid, (event.xdata, event.ydata))
                self.redraw()
            else:
                self._drag_center = (float(event.xdata), float(event.ydata))

        def _on_release(self, event: Any) -> None:
            if self.nav_toolbar.mode:
                self._drag_center = None
                return
            if (
                self.draft is None
                or self._drag_center is None
                or event.xdata is None
                or event.ydata is None
            ):
                self._drag_center = None
                return
            cx, cy = self._drag_center
            self._drag_center = None
            rx = max(10.0, abs(float(event.xdata) - cx))
            ry = max(10.0, abs(float(event.ydata) - cy))
            self.draft.set_closed_seed(
                self.edge_var.get(), self._current_view_id(), (cx, cy), rx, ry
            )
            self.redraw()

        def redraw(self) -> None:
            if self.draft is None:
                return
            vid = self._current_view_id()
            eid = self.edge_var.get()
            self.ax.clear()
            style_dark_figure(self.fig)
            style_dark_2d_axes(self.ax)
            if self.show_response.get():
                bg = self.draft.get_response(vid)
                self.ax.imshow(bg, cmap="magma", vmin=0.0, vmax=1.0)
            else:
                img = self.draft.images[vid]
                disp = read_display_image(
                    next(v["img"] for v in self.draft.views if int(v["id"]) == vid)
                )
                arr = np.asarray(disp if disp is not None else img, dtype=np.float64)
                clip = float(self.contrast_clip.get())
                if clip > 0.0:
                    lo, hi = np.percentile(arr, [clip, 100.0 - clip])
                    self.ax.imshow(
                        arr,
                        cmap="gray",
                        vmin=float(lo),
                        vmax=max(float(hi), float(lo) + 1e-3),
                    )
                else:
                    self.ax.imshow(arr, cmap="gray")

            # Draw seeds for all edges in this view
            for cur_eid, edata in self.draft.edges.items():
                seed = edata["seeds"].get(vid)
                if seed is None:
                    continue
                is_active = cur_eid == eid
                color = "#00d4ff" if is_active else "#ffaa33"
                alpha = 1.0 if is_active else 0.45
                if "roi" in seed:
                    x0, y0, x1, y1 = seed["roi"]
                    self.ax.add_patch(
                        Rectangle(
                            (x0, y0),
                            x1 - x0,
                            y1 - y0,
                            fill=False,
                            ec=color,
                            ls="--",
                            lw=1.0,
                            alpha=alpha,
                        )
                    )
                if seed["kind"] == "open":
                    wps = np.asarray(seed.get("waypoints", []), dtype=float)
                    if len(wps):
                        self.ax.plot(
                            wps[:, 0], wps[:, 1], "o", color=color, ms=5, alpha=alpha
                        )
                else:
                    cx, cy = seed["center"]
                    self.ax.add_patch(
                        Ellipse(
                            (cx, cy),
                            2 * seed["rx"],
                            2 * seed["ry"],
                            fill=False,
                            ec=color,
                            ls=":",
                            lw=1.1,
                            alpha=alpha,
                        )
                    )
                try:
                    pts = self.draft.preview_route(
                        cur_eid, vid, method=self.method_var.get()
                    )
                    if pts is not None:
                        self.ax.plot(
                            pts[:, 0],
                            pts[:, 1],
                            "-",
                            color=color,
                            lw=2.0 if is_active else 1.2,
                            alpha=alpha,
                        )
                except Exception as exc:
                    if is_active:
                        self.status_var.set(f"Preview error: {exc}")

            # Overlay shared topology junction markers
            for jid, (jx, jy) in self.draft.junction_positions_in_view(vid).items():
                self.ax.plot(
                    jx,
                    jy,
                    marker="D",
                    color="#ffe600",
                    mec="#111111",
                    mew=1.0,
                    ms=8,
                    zorder=10,
                )
                self.ax.text(
                    jx + 6,
                    jy - 6,
                    jid,
                    color="#ffe600",
                    fontsize=9,
                    fontweight="bold",
                    zorder=11,
                )

            self.ax.set_title(
                f"{self.view_var.get()} | Active edge: {eid} ({self.kind_var.get()}) | Junctions: {len(self.draft.junctions)}"
            )
            self.canvas.draw_idle()

    standalone = master is None
    if standalone:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")
        root = ctk.CTk()
        root.withdraw()
        win = SeedEditorWindow(root, source)
        win.bind(
            "<Destroy>", lambda e: root.quit() if e.widget is win else None, add="+"
        )
        root.mainloop()
        root.destroy()
        return None
    return SeedEditorWindow(master, source)


__all__ = [
    "SeedDraftSession",
    "compute_auto_roi",
    "launch_seed_editor",
]
