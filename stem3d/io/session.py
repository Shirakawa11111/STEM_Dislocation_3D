"""
JSON I/O for legacy polyline sessions and fixed-topology curve graphs.

Schema (human-editable, easy to inspect):

    {
      "version": 1,
      "comment": "free-form notes",
      "tilt_axis_phi_deg_default": 0.0,
      "n_anchors_default": 10,
      "views": [
        {
          "id": 0,
          "img": "/path/to/raw/36.tif",
          "tilt_deg": 0.0,
          "phi_deg": 0.0,
          "img_clahe": null,
          "img_resnet": "/path/to/resnet/36.tif"
        },
        ...
      ],
      "lines": [
        {
          "line_id": 0,
          "comment": "primary slip-band dislocation",
          "polylines": {
            "0": [[120, 200], [180, 250], [240, 280]],
            "1": [[125, 198], [185, 248], [245, 282]]
          }
        },
        ...
      ]
    }

Each ``polylines`` mapping is keyed by view id (string in JSON, int in
Python). Different lines may use different *subsets* of views.

Version 1 is retained for the independent-line workflow. Version 2
stores a lossless fixed-topology graph: nodes, half-edge endpoints, periodic
edges, local visibility, the unique reference view, and restricted calibration
configuration. The continuous graph solver does not infer topology.
"""

from __future__ import annotations

import json
import os
from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from stem3d.core.curves.continuous_curve_graph import (
    CalibrationObservation,
    EdgeObservation,
    EdgeSpec,
    GraphResult,
    GraphSpec,
    GraphViewSpec,
    NodeSpec,
)
from stem3d.core.uncertainty import LineSpec, ViewSpec

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def load_session(
    json_path: str, base_dir: str | None = None, lazy_images: bool = False
) -> dict:
    """Load a multi-view session JSON.

    Parameters
    ----------
    json_path : str
        Path to the session file.
    base_dir : str, optional
        Resolve relative ``img`` paths against this directory; defaults to
        the directory containing ``json_path``.
    lazy_images : bool, default False
        If True, do not call ``cv2.imread`` (returns ViewSpec with
        ``img_raw=None``). Useful for inspecting the JSON without loading
        large stacks.

    Returns
    -------
    dict
        ``{"views_by_id": dict[int, ViewSpec],
           "lines": list[LineSpec],
           "raw": dict (the parsed JSON)}``
    """
    json_path = os.fspath(json_path)
    base = base_dir or os.path.dirname(os.path.abspath(json_path))
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)

    if data.get("version", 0) != 1:
        raise ValueError(f"unsupported session version: {data.get('version')}")

    views_by_id: dict = {}
    for v in data.get("views", []):
        view_id = int(v["id"])
        img_path = _resolve(v["img"], base)
        img_raw = None if lazy_images else _imread_unicode(img_path)
        if not lazy_images and img_raw is None:
            raise FileNotFoundError(f"failed to load view {view_id}: {img_path}")
        if img_raw is not None and img_raw.ndim == 3:
            img_raw = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY)

        clahe = None
        if v.get("img_clahe"):
            cp = _resolve(v["img_clahe"], base)
            clahe = None if lazy_images else _imread_unicode(cp)
            if not lazy_images and clahe is None:
                raise FileNotFoundError(
                    f"failed to load CLAHE for view {view_id}: {cp}"
                )
            if clahe is not None and clahe.ndim == 3:
                clahe = cv2.cvtColor(clahe, cv2.COLOR_BGR2GRAY)

        resnet = None
        if v.get("img_resnet"):
            rp = _resolve(v["img_resnet"], base)
            resnet = None if lazy_images else _imread_unicode(rp)
            if not lazy_images and resnet is None:
                raise FileNotFoundError(
                    f"failed to load ResNet for view {view_id}: {rp}"
                )
            if resnet is not None and resnet.ndim == 3:
                resnet = cv2.cvtColor(resnet, cv2.COLOR_BGR2GRAY)

        views_by_id[view_id] = ViewSpec(
            view_id=view_id,
            img_raw=img_raw,
            tilt_deg=float(v["tilt_deg"]),
            phi_deg=float(v.get("phi_deg", data.get("tilt_axis_phi_deg_default", 0.0))),
            img_clahe=clahe,
            img_resnet=resnet,
        )

    lines = []
    for L in data.get("lines", []):
        polylines: dict = {}
        for k, pts in L.get("polylines", {}).items():
            vid = int(k)
            arr = np.asarray(pts, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2:
                raise ValueError(
                    f"line {L['line_id']} view {vid}: polyline must be (M>=2, 2)"
                )
            polylines[vid] = arr
        lines.append(
            LineSpec(
                line_id=int(L["line_id"]),
                polylines_by_view=polylines,
                comment=str(L.get("comment", "")),
            )
        )

    return {"views_by_id": views_by_id, "lines": lines, "raw": data}


# ---------------------------------------------------------------------------
# Fixed-topology graph schema (version 2)
# ---------------------------------------------------------------------------


def load_graph_session(
    json_path: str,
    *,
    endpoint_snap_tolerance_px: float = 3.0,
    include_legacy_node_observations: bool = False,
) -> dict:
    """Load a version-2 graph or conservatively convert a version-1 session.

    Legacy conversion only merges *edge endpoints* that agree within
    ``endpoint_snap_tolerance_px`` over their common views. A branch attached
    to the interior of an unsplit parent edge is reported as a warning rather
    than guessed.
    """

    with open(os.fspath(json_path), encoding="utf-8") as fh:
        data = json.load(fh)
    version = int(data.get("version", 0))
    if version == 2:
        return {
            "graph_spec": _graph_spec_from_v2_payload(data),
            "raw": data,
            "warnings": [],
        }
    if version == 1:
        graph, warnings = legacy_session_to_graph_spec(
            data,
            endpoint_snap_tolerance_px=endpoint_snap_tolerance_px,
            include_node_observations=include_legacy_node_observations,
        )
        return {"graph_spec": graph, "raw": data, "warnings": warnings}
    raise ValueError(f"unsupported graph session version: {version}")


def legacy_session_to_graph_spec(
    data: Mapping[str, Any],
    *,
    endpoint_snap_tolerance_px: float = 3.0,
    include_node_observations: bool = False,
) -> tuple[GraphSpec, list[str]]:
    """Convert legacy line polylines into an explicit endpoint graph.

    The conversion is suitable when every physical junction has already split
    its incident curves into separate edges. It never invents an attachment
    point in the interior of a parent polyline.
    """

    if int(data.get("version", 0)) != 1:
        raise ValueError("legacy_session_to_graph_spec expects version 1")
    if endpoint_snap_tolerance_px < 0:
        raise ValueError("endpoint_snap_tolerance_px must be nonnegative")

    views: dict[Hashable, GraphViewSpec] = {}
    for raw_view in data.get("views", []):
        view_id = raw_view["id"]
        calibration = raw_view.get("calibration", {})
        views[view_id] = GraphViewSpec(
            view_id=view_id,
            tilt_deg=float(raw_view["tilt_deg"]),
            phi_deg=float(
                raw_view.get("phi_deg", data.get("tilt_axis_phi_deg_default", 0.0))
            ),
            affine=np.asarray(raw_view.get("affine_2x2", np.eye(2)), dtype=np.float64),
            offset=np.asarray(raw_view.get("offset_xy", [0.0, 0.0]), dtype=np.float64),
            refine_translation=bool(calibration.get("refine_translation", False)),
            translation_prior_sigma_px=float(
                calibration.get("translation_prior_sigma_px", 2.0)
            ),
            translation_limit_px=float(calibration.get("translation_limit_px", 5.0)),
            refine_tilt=bool(calibration.get("refine_tilt", False)),
            tilt_prior_sigma_deg=float(calibration.get("tilt_prior_sigma_deg", 0.5)),
            tilt_limit_deg=float(calibration.get("tilt_limit_deg", 2.0)),
            initial_translation_px=np.asarray(
                calibration.get("initial_translation_px", [0.0, 0.0]),
                dtype=np.float64,
            ),
            initial_tilt_correction_deg=float(
                calibration.get("initial_tilt_correction_deg", 0.0)
            ),
            calibration_observations=tuple(
                CalibrationObservation(
                    point3d=np.asarray(item["point3d"], dtype=np.float64),
                    xy=np.asarray(item["xy"], dtype=np.float64),
                    sigma_px=float(item.get("sigma_px", 1.0)),
                    confidence=float(item.get("confidence", 1.0)),
                )
                for item in calibration.get("observations", ())
            ),
            allow_target_driven_calibration=bool(
                calibration.get("allow_target_driven_calibration", False)
            ),
        )
    if not views:
        raise ValueError("legacy session contains no views")

    raw_lines = list(data.get("lines", []))
    if not raw_lines:
        raise ValueError("legacy session contains no lines")

    tokens: list[tuple[Hashable, int]] = []
    endpoint_observations: dict[tuple[Hashable, int], dict[Hashable, np.ndarray]] = {}
    explicit_node_ids: dict[tuple[Hashable, int], Hashable | None] = {}
    line_by_id: dict[Hashable, Mapping[str, Any]] = {}
    warnings: list[str] = []
    for raw_line in raw_lines:
        edge_id = raw_line["line_id"]
        if edge_id in line_by_id:
            raise ValueError(f"duplicate legacy line_id {edge_id!r}")
        line_by_id[edge_id] = raw_line
        poly_by_view = raw_line.get("polylines", {})
        if len(poly_by_view) < 2:
            raise ValueError(
                f"legacy line {edge_id!r} needs at least two observed views"
            )
        for end_index in (0, 1):
            token = (edge_id, end_index)
            tokens.append(token)
            endpoint_observations[token] = {}
            for raw_vid, points in poly_by_view.items():
                view_id = _coerce_view_id(raw_vid, views)
                polyline = np.asarray(points, dtype=np.float64)
                if polyline.ndim != 2 or polyline.shape[1] != 2 or len(polyline) < 2:
                    raise ValueError(
                        f"line {edge_id!r}, view {view_id!r}: "
                        "polyline must be (M>=2, 2)"
                    )
                endpoint_observations[token][view_id] = (
                    polyline[0] if end_index == 0 else polyline[-1]
                )
            explicit_node_ids[token] = raw_line.get(
                "start_node_id" if end_index == 0 else "end_node_id"
            )

    parent = {token: token for token in tokens}

    def find(token):
        while parent[token] != token:
            parent[token] = parent[parent[token]]
            token = parent[token]
        return token

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    explicit_groups: dict[Hashable, tuple[Hashable, int]] = {}
    for token, node_id in explicit_node_ids.items():
        if node_id is None:
            continue
        if node_id in explicit_groups:
            union(token, explicit_groups[node_id])
        else:
            explicit_groups[node_id] = token

    for raw_line in raw_lines:
        edge_id = raw_line["line_id"]
        if bool(raw_line.get("is_loop", False)):
            union((edge_id, 0), (edge_id, 1))

    for index, left in enumerate(tokens):
        for right in tokens[index + 1 :]:
            if left[0] == right[0]:
                continue
            if (
                explicit_node_ids[left] is not None
                or explicit_node_ids[right] is not None
            ):
                continue
            common = set(endpoint_observations[left]) & set(
                endpoint_observations[right]
            )
            if not common:
                continue
            distances = [
                float(
                    np.linalg.norm(
                        endpoint_observations[left][view_id]
                        - endpoint_observations[right][view_id]
                    )
                )
                for view_id in common
            ]
            if float(np.median(distances)) <= endpoint_snap_tolerance_px:
                union(left, right)

    groups: dict[tuple[Hashable, int], list[tuple[Hashable, int]]] = {}
    for token in tokens:
        groups.setdefault(find(token), []).append(token)

    token_to_node: dict[tuple[Hashable, int], Hashable] = {}
    nodes: dict[Hashable, NodeSpec] = {}
    for node_index, members in enumerate(
        sorted(groups.values(), key=lambda group: repr(group[0]))
    ):
        explicit = {
            explicit_node_ids[token]
            for token in members
            if explicit_node_ids[token] is not None
        }
        if len(explicit) > 1:
            raise ValueError(
                f"endpoint cluster contains conflicting node ids: {explicit}"
            )
        node_id = next(iter(explicit)) if explicit else f"node_{node_index}"
        for token in members:
            token_to_node[token] = node_id

        degree = len(members)
        periodic_only = (
            degree == 2
            and members[0][0] == members[1][0]
            and bool(line_by_id[members[0][0]].get("is_loop", False))
        )
        kind = (
            "virtual_seam"
            if periodic_only
            else "endpoint"
            if degree == 1
            else "junction"
        )
        node_observations = {}
        if include_node_observations:
            for view_id in views:
                samples = [
                    endpoint_observations[token][view_id]
                    for token in members
                    if view_id in endpoint_observations[token]
                ]
                if samples:
                    node_observations[view_id] = np.mean(samples, axis=0)
        nodes[node_id] = NodeSpec(
            node_id=node_id,
            kind=kind,
            observations=node_observations,
        )

    edges: list[EdgeSpec] = []
    for raw_line in raw_lines:
        edge_id = raw_line["line_id"]
        observations = {}
        confidence_by_view = raw_line.get("confidence", {})
        presence_by_view = raw_line.get("presence_score", {})
        visibility_prior_by_view = raw_line.get("visibility_prior_intervals", {})
        visibility_by_view = raw_line.get("visible_intervals", {})
        sigma_by_view = raw_line.get("sigma_px", {})
        for raw_vid, points in raw_line.get("polylines", {}).items():
            view_id = _coerce_view_id(raw_vid, views)
            observations[view_id] = EdgeObservation(
                polyline=np.asarray(points, dtype=np.float64),
                confidence=_mapping_or_scalar(
                    confidence_by_view, raw_vid, view_id, 1.0
                ),
                presence_score=_mapping_or_scalar(
                    presence_by_view, raw_vid, view_id, 1.0
                ),
                visibility_prior_intervals=_mapping_or_scalar(
                    visibility_prior_by_view,
                    raw_vid,
                    view_id,
                    None,
                ),
                visible_intervals=_mapping_or_scalar(
                    visibility_by_view, raw_vid, view_id, ((0.0, 1.0),)
                ),
                sigma_px=_mapping_or_scalar(sigma_by_view, raw_vid, view_id, 1.0),
            )
        periodic = bool(raw_line.get("is_loop", False))
        edges.append(
            EdgeSpec(
                edge_id=edge_id,
                start_node_id=token_to_node[(edge_id, 0)],
                end_node_id=token_to_node[(edge_id, 1)],
                observations=observations,
                periodic=periodic,
                n_control_points=int(raw_line.get("n_control_points", 6)),
            )
        )

        branch_parent_id = raw_line.get("branch_parent_id")
        if branch_parent_id is not None:
            child_start = token_to_node[(edge_id, 0)]
            parent_nodes = {
                token_to_node.get((branch_parent_id, 0)),
                token_to_node.get((branch_parent_id, 1)),
            }
            if child_start not in parent_nodes:
                warnings.append(
                    f"line {edge_id!r} names parent {branch_parent_id!r}, but "
                    "its start endpoint was not colocated with a parent "
                    "endpoint. Split the parent at the physical junction and "
                    "assign explicit node ids before confirmatory fitting."
                )

    reference_view_id = data.get("reference_view_id")
    if reference_view_id is None:
        reference_view_id = min(views, key=lambda view_id: abs(views[view_id].tilt_deg))
    else:
        reference_view_id = _coerce_view_id(reference_view_id, views)
    graph = GraphSpec(
        views=views,
        nodes=nodes,
        edges=edges,
        reference_view_id=reference_view_id,
        topology_version=str(
            data.get("topology_version", "1.0-fixed-legacy-conversion")
        ),
    )
    incident_degree = {node_id: 0 for node_id in nodes}
    for edge in edges:
        incident_degree[edge.start_node_id] += 1
        incident_degree[edge.end_node_id] += 1
    if (
        len(edges) > 1
        and max(incident_degree.values(), default=0) <= 1
        and not warnings
    ):
        warnings.append(
            "The session contains multiple edges but no shared physical node. "
            "The graph solver will therefore reduce to independent edges. "
            "For a dendritic network, split edges at each junction and assign "
            "the same explicit node id to every incident half-edge."
        )
    return graph, warnings


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def save_session_template(
    out_path: str,
    view_specs: list,  # list of dicts: {id, img, tilt_deg, phi_deg, img_clahe?, img_resnet?}
    n_anchors_default: int = 10,
    comment: str = "",
) -> None:
    """Write a JSON template with views populated and ``lines: []`` empty.

    The user can then open the GUI (or hand-edit) to add ``lines`` entries.
    """
    payload = {
        "version": 1,
        "comment": comment,
        "tilt_axis_phi_deg_default": 0.0,
        "n_anchors_default": int(n_anchors_default),
        "views": list(view_specs),
        "lines": [],
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def save_session(
    out_path: str,
    views_by_id: dict,
    lines: list,
    n_anchors_default: int = 10,
    comment: str = "",
) -> None:
    """Serialise an in-memory session back to JSON (e.g., after GUI edits)."""
    views_payload = []
    for vid in sorted(views_by_id.keys()):
        v = views_by_id[vid]
        views_payload.append(
            {
                "id": int(vid),
                "img": v.img_raw_path if hasattr(v, "img_raw_path") else "",
                "tilt_deg": float(v.tilt_deg),
                "phi_deg": float(v.phi_deg),
                "img_clahe": None,
                "img_resnet": None,
            }
        )
    lines_payload = []
    for L in lines:
        lines_payload.append(
            {
                "line_id": int(L.line_id),
                "comment": L.comment,
                "polylines": {
                    str(vid): pts.tolist() for vid, pts in L.polylines_by_view.items()
                },
            }
        )
    payload = {
        "version": 1,
        "comment": comment,
        "tilt_axis_phi_deg_default": 0.0,
        "n_anchors_default": int(n_anchors_default),
        "views": views_payload,
        "lines": lines_payload,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def save_graph_session(out_path: str, graph_spec: GraphSpec, comment: str = "") -> None:
    """Write a lossless version-2 fixed-topology graph session."""

    payload = graph_spec_to_dict(graph_spec)
    payload["comment"] = comment
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def save_graph_result(
    out_path: str, graph_spec: GraphSpec, result: GraphResult
) -> None:
    """Write a fitted graph and result without dropping topology metadata."""

    payload = graph_spec_to_dict(graph_spec)
    payload["result"] = graph_result_to_dict(result)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def graph_spec_to_dict(graph_spec: GraphSpec) -> dict:
    """Convert :class:`GraphSpec` to the public version-2 JSON contract."""

    views = []
    for view_id, view in graph_spec.views.items():
        v_rec: dict[str, Any] = {
            "id": view_id,
            "tilt_deg": float(view.tilt_deg),
            "phi_deg": float(view.phi_deg),
            "affine_2x2": view.affine.tolist(),
            "offset_xy": view.offset.tolist(),
            "calibration": {
                "refine_translation": bool(view.refine_translation),
                "translation_prior_sigma_px": float(view.translation_prior_sigma_px),
                "translation_limit_px": float(view.translation_limit_px),
                "refine_tilt": bool(view.refine_tilt),
                "tilt_prior_sigma_deg": float(view.tilt_prior_sigma_deg),
                "tilt_limit_deg": float(view.tilt_limit_deg),
                "initial_translation_px": view.initial_translation_px.tolist(),
                "initial_tilt_correction_deg": float(view.initial_tilt_correction_deg),
                "allow_target_driven_calibration": bool(
                    view.allow_target_driven_calibration
                ),
                "observations": [
                    {
                        "point3d": observation.point3d.tolist(),
                        "xy": observation.xy.tolist(),
                        "sigma_px": float(observation.sigma_px),
                        "confidence": float(observation.confidence),
                    }
                    for observation in view.calibration_observations
                ],
            },
        }
        if abs(float(view.beta_deg)) > 0.0:
            v_rec["beta_deg"] = float(view.beta_deg)
        if view.rotation_matrix is not None:
            v_rec["rotation_3x3"] = view.rotation_matrix.tolist()
        views.append(v_rec)

    nodes = []
    for node_id, node in graph_spec.nodes.items():
        nodes.append(
            {
                "node_id": node_id,
                "kind": node.kind,
                "observations": {
                    str(view_id): xy.tolist()
                    for view_id, xy in node.observations.items()
                },
                "observation_sigma_px": _jsonable(node.observation_sigma_px),
                "observation_confidence": _jsonable(node.observation_confidence),
            }
        )

    edges = []
    for edge in graph_spec.edges:
        observations = {}
        for view_id, observation in edge.observations.items():
            observations[str(view_id)] = {
                "polyline": observation.polyline.tolist(),
                "confidence": _jsonable(observation.confidence),
                "presence_score": _jsonable(observation.presence_score),
                "visibility_prior_intervals": (
                    None
                    if observation.visibility_prior_intervals is None
                    else [
                        [float(lo), float(hi)]
                        for lo, hi in observation.visibility_prior_intervals
                    ]
                ),
                "visible_intervals": [
                    [float(lo), float(hi)] for lo, hi in observation.visible_intervals
                ],
                "sigma_px": _jsonable(observation.sigma_px),
            }
            if observation.fixed_curve_parameters is not None:
                observations[str(view_id)]["fixed_curve_parameters"] = _jsonable(
                    observation.fixed_curve_parameters
                )
                observations[str(view_id)]["fit_mask"] = _jsonable(observation.fit_mask)
        edges.append(
            {
                "edge_id": edge.edge_id,
                "start_node_id": edge.start_node_id,
                "end_node_id": edge.end_node_id,
                "periodic": bool(edge.periodic),
                "n_control_points": int(edge.n_control_points),
                "observations": observations,
            }
        )

    return {
        "version": 2,
        "schema": "fixed-topology-continuous-curve-graph",
        "topology_version": graph_spec.topology_version,
        "reference_view_id": graph_spec.reference_view_id,
        "views": views,
        "nodes": nodes,
        "edges": edges,
    }


def graph_result_to_dict(result: GraphResult) -> dict:
    """Convert a graph result, including diagnostics, to JSON-safe values."""

    return {
        "status": result.status,
        "message": result.message,
        "reference_view_id": result.reference_view_id,
        "nodes3d": {
            str(node_id): value.tolist() for node_id, value in result.nodes3d.items()
        },
        "edge_control_points": {
            str(edge_id): value.tolist()
            for edge_id, value in result.edge_control_points.items()
        },
        "covariance": result.covariance.tolist(),
        "diagnostics": _jsonable(result.diagnostics),
        "calibration": {
            str(view_id): _jsonable(value)
            for view_id, value in result.calibration.items()
        },
    }


def _graph_spec_from_v2_payload(data: Mapping[str, Any]) -> GraphSpec:
    """Parse the version-2 public JSON representation."""

    views: dict[Hashable, GraphViewSpec] = {}
    for raw_view in data.get("views", []):
        view_id = raw_view["id"]
        calibration = raw_view.get("calibration", {})
        views[view_id] = GraphViewSpec(
            view_id=view_id,
            tilt_deg=float(raw_view["tilt_deg"]),
            phi_deg=float(raw_view.get("phi_deg", 0.0)),
            beta_deg=float(raw_view.get("beta_deg", 0.0)),
            rotation_matrix=(
                np.asarray(raw_view["rotation_3x3"], dtype=np.float64)
                if raw_view.get("rotation_3x3") is not None
                else None
            ),
            affine=np.asarray(raw_view.get("affine_2x2", np.eye(2)), dtype=np.float64),
            offset=np.asarray(raw_view.get("offset_xy", [0.0, 0.0]), dtype=np.float64),
            refine_translation=bool(calibration.get("refine_translation", False)),
            translation_prior_sigma_px=float(
                calibration.get("translation_prior_sigma_px", 2.0)
            ),
            translation_limit_px=float(calibration.get("translation_limit_px", 5.0)),
            refine_tilt=bool(calibration.get("refine_tilt", False)),
            tilt_prior_sigma_deg=float(calibration.get("tilt_prior_sigma_deg", 0.5)),
            tilt_limit_deg=float(calibration.get("tilt_limit_deg", 2.0)),
            initial_translation_px=np.asarray(
                calibration.get("initial_translation_px", [0.0, 0.0]),
                dtype=np.float64,
            ),
            initial_tilt_correction_deg=float(
                calibration.get("initial_tilt_correction_deg", 0.0)
            ),
            calibration_observations=tuple(
                CalibrationObservation(
                    point3d=np.asarray(item["point3d"], dtype=np.float64),
                    xy=np.asarray(item["xy"], dtype=np.float64),
                    sigma_px=float(item.get("sigma_px", 1.0)),
                    confidence=float(item.get("confidence", 1.0)),
                )
                for item in calibration.get("observations", ())
            ),
            allow_target_driven_calibration=bool(
                calibration.get("allow_target_driven_calibration", False)
            ),
        )
    if not views:
        raise ValueError("version-2 graph contains no views")

    nodes: dict[Hashable, NodeSpec] = {}
    for raw_node in data.get("nodes", []):
        node_id = raw_node["node_id"]
        observations = {
            _coerce_view_id(raw_vid, views): np.asarray(xy, dtype=np.float64)
            for raw_vid, xy in raw_node.get("observations", {}).items()
        }
        nodes[node_id] = NodeSpec(
            node_id=node_id,
            kind=str(raw_node.get("kind", "junction")),
            observations=observations,
            observation_sigma_px=raw_node.get("observation_sigma_px", 1.0),
            observation_confidence=raw_node.get("observation_confidence", 1.0),
        )
    if not nodes:
        raise ValueError("version-2 graph contains no nodes")

    edges: list[EdgeSpec] = []
    for raw_edge in data.get("edges", []):
        observations = {}
        for raw_vid, raw_observation in raw_edge.get("observations", {}).items():
            view_id = _coerce_view_id(raw_vid, views)
            observations[view_id] = EdgeObservation(
                polyline=np.asarray(raw_observation["polyline"], dtype=np.float64),
                confidence=raw_observation.get("confidence", 1.0),
                presence_score=raw_observation.get("presence_score", 1.0),
                visibility_prior_intervals=raw_observation.get(
                    "visibility_prior_intervals"
                ),
                visible_intervals=raw_observation.get(
                    "visible_intervals", ((0.0, 1.0),)
                ),
                sigma_px=raw_observation.get("sigma_px", 1.0),
                fixed_curve_parameters=raw_observation.get("fixed_curve_parameters"),
                fit_mask=raw_observation.get("fit_mask"),
            )
        edges.append(
            EdgeSpec(
                edge_id=raw_edge["edge_id"],
                start_node_id=raw_edge["start_node_id"],
                end_node_id=raw_edge["end_node_id"],
                observations=observations,
                periodic=bool(raw_edge.get("periodic", False)),
                n_control_points=int(raw_edge.get("n_control_points", 6)),
            )
        )
    if not edges:
        raise ValueError("version-2 graph contains no edges")

    return GraphSpec(
        views=views,
        nodes=nodes,
        edges=edges,
        reference_view_id=_coerce_view_id(data["reference_view_id"], views),
        topology_version=str(data.get("topology_version", "1.0-fixed")),
    )


# ---------------------------------------------------------------------------
# Tilt-table loader
# ---------------------------------------------------------------------------


def load_tilts_txt(path: str) -> dict:
    """Parse a tilts.txt of the form ``<filename> <theta_deg> <phi_deg>``.

    Returns ``{filename -> (tilt_deg, phi_deg)}``. Lines starting with ``#``
    or empty are ignored.
    """
    out = {}
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            fname = parts[0]
            theta = float(parts[1])
            phi = float(parts[2]) if len(parts) >= 3 else 0.0
            out[fname] = (theta, phi)
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _coerce_view_id(raw_view_id: Any, views: Mapping[Hashable, Any]) -> Hashable:
    """Resolve JSON string keys without changing the declared view-id type."""

    if raw_view_id in views:
        return raw_view_id
    matches = [view_id for view_id in views if str(view_id) == str(raw_view_id)]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"unknown or ambiguous view id {raw_view_id!r}")


def _mapping_or_scalar(value: Any, raw_key: Any, coerced_key: Any, default: Any) -> Any:
    if not isinstance(value, Mapping):
        return default if value is None else value
    for key in (raw_key, str(raw_key), coerced_key, str(coerced_key)):
        if key in value:
            return value[key]
    return default


def _jsonable(value: Any) -> Any:
    """Recursively convert NumPy values and non-string mapping keys."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _resolve(p: str, base: str) -> str:
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))


def _imread_unicode(path: str) -> np.ndarray | None:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is not None:
        return img
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None


__all__ = [
    "load_session",
    "save_session",
    "save_session_template",
    "load_graph_session",
    "legacy_session_to_graph_spec",
    "save_graph_session",
    "save_graph_result",
    "graph_spec_to_dict",
    "graph_result_to_dict",
    "load_tilts_txt",
]
