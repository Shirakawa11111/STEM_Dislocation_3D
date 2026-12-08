"""Build inspectable views from recorded results without refitting geometry."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from stem3d.core.curves.continuous_curve_graph import (
    evaluate_edge,
    make_rotation_matrix,
    project_points,
)
from stem3d.core.curves.image_routes import route_responses
from stem3d.io.images import read_display_image
from stem3d.io.session import load_graph_session
from stem3d.parallel import parallel_map
from stem3d.resources import TEMPLATES

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def points(values, limit=70):
    array = np.asarray(values, dtype=float)
    if not array.size:
        return []
    indices = np.unique(
        np.linspace(0, len(array) - 1, min(limit, len(array))).round().astype(int)
    )
    return np.round(array[indices], 2).tolist()


def runs(values, mask, limit=80):
    array, mask = np.asarray(values), np.asarray(mask, dtype=bool)
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [
        points(array[a:b], limit)
        for a, b in zip(boundaries[::2], boundaries[1::2])
        if b - a >= 2
    ]


def preview(image, size=512, quality=50):
    h, w = image.shape[:2]
    small = cv2.resize(
        image,
        (round(w * size / max(h, w)), round(h * size / max(h, w))),
        interpolation=cv2.INTER_AREA,
    )
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Cannot encode image preview")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def _response_previews(task):
    """Previews of the line response at the two displayed dark-line weights."""
    image, config = task
    ridge, dark = route_responses(image, config)
    return {
        str(weight): preview(
            np.uint8(np.clip(np.maximum(ridge, weight * dark), 0, 1) * 255), 192, 42
        )
        for weight in (0.0, 0.65)
    }


def _in_run(workflow, recorded):
    """A stage output recorded by path, found inside ``workflow`` even if it moved."""
    recorded = Path(recorded)
    return workflow / recorded.parent.name / recorded.name


def report_data(workflow):
    """Collect the report payload of a finished run: views, objects and comparisons.

    Returns ``(data, provenance)``; ``data`` is the JSON embedded in the report.
    """
    workflow = Path(workflow).resolve()
    source = workflow / "01_integration"
    decision = workflow / "02_decision"
    manifest = read(workflow / "workflow_run.json")
    loaded = load_graph_session(str(source / "input_session.json"))
    raw, graph = loaded["raw"], loaded["graph_spec"]
    fragments = {
        v["view_id"]: {f["fragment_id"]: f for f in v["fragments"]}
        for v in read(source / "fragment_graphs.json")["views"]
    }
    selected = {
        (p["edge_id"], p["view_id"]): p
        for p in read(source / "selected_paths.json")["selected_paths"]
    }
    partial = {
        (p["edge_id"], p["view_id"]): p
        for p in read(decision / "partial_candidates.json")
    }
    layers = {
        o["edge_id"]: o for o in read(decision / "layered_decisions.json")["objects"]
    }
    periodic = read(decision / "periodic_identifiability.json")
    audit = read(source / "integration_report.json")
    acceptance = read(workflow / "04_quantitative/acceptance.json")
    checks = [
        value
        for stage in manifest["stages"]
        for value in read(workflow / stage["stage_id"] / "acceptance.json")[
            "checks"
        ].values()
    ]
    capacity = audit["capacity_audit"]
    baseline_summary = read(workflow / "04_quantitative/matched_baselines.json")[
        "summary"
    ]
    requested_baselines = sum(row["n_requested_folds"] for row in baseline_summary)
    valid_baselines = sum(row["n_paired_valid_folds"] for row in baseline_summary)
    synthetic = read(workflow / "04_quantitative/synthetic/coverage_validation.json")
    attribution = read(decision / "C05_failure_attribution.json")
    view_audit = {
        (r["edge_id"], r["view_id"]): r for r in audit["route_audit"]["edge_views"]
    }
    reference_tilt = graph.views[graph.reference_view_id].tilt_deg
    images, views, provenance = {}, [], []
    paths = [(source / view["img"]).resolve() for view in raw["views"]]
    for view, path in zip(raw["views"], paths):
        image = read_display_image(path)
        if image is None:
            raise FileNotFoundError(path)
        images[view["id"]] = image
    config = raw["image_routes"]["image_evidence_config"]
    responses = parallel_map(
        _response_previews, [(images[view["id"]], config) for view in raw["views"]]
    )
    for view, path, response in zip(raw["views"], paths, responses):
        vid = view["id"]
        image = images[vid]
        views.append(
            {
                "id": vid,
                "file": path.name,
                "tilt_deg": view["tilt_deg"] - reference_tilt,
                "shape": list(image.shape),
                "image": preview(image, 384, 38),
                "response": response,
                "rotation": make_rotation_matrix(
                    view["tilt_deg"] - reference_tilt, view["phi_deg"]
                ).tolist(),
                "affine": view["affine_2x2"],
                "offset": view["offset_xy"],
            }
        )
        provenance.append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "view_id": vid,
            }
        )

    objects = []
    ordered = sorted(manifest["geometry_components"], key=lambda c: c["edge_id"])
    for color_index, component in enumerate(ordered):
        eid = component["edge_id"]
        session_path = _in_run(workflow, component["geometry_source_session"])
        session = read(session_path)
        edge = next(e for e in session["edges"] if e["edge_id"] == eid)
        input_edge = next(e for e in raw["edges"] if e["edge_id"] == eid)
        control = session["result"]["edge_control_points"][eid]
        curve = evaluate_edge(control, np.linspace(0, 1, 601), edge["periodic"])
        support = (
            read(_in_run(workflow, component["supported_geometry_source"]))["edges"][0]
            if component["supported_geometry_source"]
            else None
        )
        if support:
            supported_segments = runs(support["curve3d"], support["resolved_mask"], 150)
            unknown_segments = runs(
                support["curve3d"], ~np.asarray(support["resolved_mask"], bool), 150
            )
            count = int(np.sum(support["resolved_mask"]))
            note = f"Reference-pixel coordinates · {count}/{len(support['resolved_mask'])} samples with multi-view conditional support · unresolved extensions dashed"
        else:
            supported_segments, unknown_segments = [points(curve, 180)], []
            note = "Reference-pixel coordinates · conditional geometry for fixed calibration, selected image routes and declared topology"
        alternatives = []
        if eid in periodic:
            for candidate in periodic[eid]["candidates"]:
                if (
                    candidate.get("curve3d")
                    and candidate["hypothesis_id"] != "global_phase"
                ):
                    q = candidate["curve3d"]
                    alternatives.append(
                        {
                            "id": candidate["hypothesis_id"],
                            "curve": points(q + [q[0]], 120),
                            "image_rmse_px": candidate["image_rmse_px"],
                        }
                    )
        frames = {}
        for view in views:
            vid, key = view["id"], str(view["id"])
            seed = raw["image_routes"]["seeds"][eid][key]
            primary = input_edge["observations"][key]["polyline"]
            path = selected[eid, vid]
            admitted = [
                fragments[vid][fid]["polyline"] for fid in path["fragment_sequence"]
            ]
            obs = edge["observations"].get(key)
            xy = np.asarray(obs["polyline"] if obs else [], dtype=float).reshape(-1, 2)
            mask = np.asarray(
                obs.get("fit_mask", np.ones(len(xy), bool)) if obs else [], bool
            )
            visible = runs(xy, mask)
            projection = project_points(
                curve,
                graph.views[vid],
                reference_tilt,
                session["result"].get("calibration", {}).get(key),
            )
            distances, nearest = (
                cKDTree(projection).query(xy[mask]) if np.any(mask) else ([], [])
            )
            residual_indices = (
                np.unique(
                    np.linspace(0, len(distances) - 1, min(12, len(distances)))
                    .round()
                    .astype(int)
                )
                if len(distances)
                else []
            )
            residuals = [
                np.round([xy[mask][i], projection[nearest[i]]], 2).tolist()
                for i in residual_indices
            ]
            missing, reasons = [], []
            if (eid, vid) in partial:
                record = partial[eid, vid]
                for segment in record["segments"]:
                    if segment["reason"] != "VISIBLE_SUPPORTED":
                        missing.append(points(segment["points_xy"]))
                        reasons.append(segment["reason"])
                labels = {
                    "IN_FRAME_CONTRAST_MISSING": "contrast missing in frame",
                    "FOV_BOUNDARY_CENSORED": "cut by field-of-view boundary",
                    "CORRESPONDENCE_ORDER_AMBIGUITY": "correspondence order ambiguous",
                    "INSUFFICIENT_INTERVAL_SUPPORT": "insufficient interval support",
                    "SOURCE_UNASSIGNED": "unassigned",
                }
                reason_text = (
                    ", ".join(labels.get(r, r) for r in sorted(set(reasons)))
                    or "observed intervals supported"
                )
                visibility_label = f"{int(mask.sum())}/{len(mask)} source points used in the fit · {reason_text}"
            else:
                visibility_label = "No partial-visibility refit for this object"
            roi = np.asarray(seed["roi"], float)
            crop_pad = max(8, 0.12 * max(roi[2:] - roi[:2])) + 1
            x0, y0 = np.maximum(np.floor(roi[:2] - crop_pad).astype(int), 0)
            x1, y1 = np.minimum(
                np.ceil(roi[2:] + crop_pad).astype(int),
                [images[vid].shape[1], images[vid].shape[0]],
            )
            crop = images[vid][y0:y1, x0:x1]
            # Display the recorded anonymous proposal pool within the object's ROI.
            candidates = []
            for fragment in fragments[vid].values():
                q = np.asarray(fragment["polyline"])
                inside = (
                    (q[:, 0] >= roi[0])
                    & (q[:, 0] <= roi[2])
                    & (q[:, 1] >= roi[1])
                    & (q[:, 1] <= roi[3])
                )
                if np.mean(inside) >= 0.95:
                    candidates.append(points(q, 24))
            hints = seed.get("waypoints", [])
            if not hints and "center" in seed:
                a = np.linspace(0, 2 * np.pi, 25)
                hints = np.column_stack(
                    (
                        seed["center"][0] + seed["rx"] * np.cos(a),
                        seed["center"][1] + seed["ry"] * np.sin(a),
                    )
                ).tolist()
            frames[key] = {
                "bbox": seed["roi"],
                "primary": points(primary),
                "candidates": candidates,
                "crop": {
                    "bounds": [int(x0), int(y0), int(x1), int(y1)],
                    "image": preview(crop, min(320, max(crop.shape)), 45),
                },
                "selected": [points(q) for q in admitted],
                "visible": visible,
                "missing": missing,
                "hints": points(hints),
                "projection": points(projection, 90),
                "residual_segments": residuals,
                "reprojection_rmse_px": float(np.sqrt(np.mean(np.square(distances))))
                if len(distances)
                else None,
                "assignment_label": (
                    "Unassigned"
                    if path["is_null"]
                    else f"{len(admitted)} source path(s) assigned"
                )
                + " · "
                + view_audit[eid, vid]["status"],
                "visibility_label": visibility_label,
            }
        objects.append(
            {
                "id": eid,
                "periodic": edge["periodic"],
                "color_index": color_index,
                "curve": points(curve, 180),
                "supported_segments": supported_segments,
                "unknown_segments": unknown_segments,
                "alternatives": alternatives,
                "geometry_note": note,
                "layers": {k: v["state"] for k, v in layers[eid]["layers"].items()},
                "frames": frames,
            }
        )
        provenance.append(
            {
                "edge_id": eid,
                "geometry_path": str(session_path),
                "sha256": hashlib.sha256(session_path.read_bytes()).hexdigest(),
                "supported_geometry_path": component["supported_geometry_source"],
            }
        )

    comparisons = []
    fold_rows = read(workflow / "03_fold_topology/fold_summary.json")
    labels = {
        "open_closed": "open / closed",
        "missing_continuation": "continuation across gap / separate",
        "independent_shared": "independent / shared node",
    }
    comparison_scope = {
        c["comparison_id"]: c["edge_ids"]
        for c in read(workflow / "03_fold_topology/protocol.json")["comparisons"]
    }
    edge_labels = {"C03_lower": "C03_lower", "C03_upper": "C03_upper"}
    hypothesis_labels = {
        "open": "open",
        "closed": "closed",
        "continuation": "continuation",
        "independent_segments": "separate segments",
        "independent_crossing": "independent crossing",
        "shared_node": "shared node",
    }
    for comparison in read(workflow / "03_fold_topology/topology_comparison.json")[
        "comparisons"
    ]:
        cid = comparison["comparison_id"]
        series = []
        for summary in comparison["summary"]:
            hid = summary["hypothesis_id"]
            values = [None] * len(views)
            for fold in fold_rows:
                comp = next(c for c in fold["comparisons"] if c["comparison_id"] == cid)
                hypothesis = next(
                    h for h in comp["hypotheses"] if h["hypothesis_id"] == hid
                )
                values[fold["held_view_id"]] = (
                    hypothesis["rmse_px"]
                    if hypothesis["held_score_status"] == "PASS"
                    else None
                )
            series.append({"label": hypothesis_labels[hid], "values": values})
        comparisons.append(
            {
                "id": cid,
                "label": " + ".join(
                    edge_labels.get(e, e) for e in comparison_scope[cid]
                )
                + " · "
                + labels[cid],
                "state_label": "Association ambiguous; topology not confirmed"
                if comparison["state"] == "AMBIGUOUS_ASSOCIATION"
                else comparison["state"] + " · physical topology not confirmed",
                "reason_label": "Fit support also insufficient"
                if "INSUFFICIENT_TOPOLOGY_FIT" in comparison["blocking_reasons"]
                else "Independent assignment and mapping per fold; association not stable",
                "series": series,
            }
        )
    data = {
        "summary": f"{len(views)} views · {len(objects)} conditional curves · physical topology not confirmed",
        "stage_status": [
            f"{views[0]['file']} to {views[-1]['file']} · relative tilt {min(v['tilt_deg'] for v in views):g}° to {max(v['tilt_deg'] for v in views):g}°",
            "Native image response and manual ROI initialization",
            f"{capacity['n_source_pixels_consumed']:,} source pixels · {capacity['n_illegal_duplicate_pixels']} illegal duplicates",
            "Partial-source fits for C03 / C05",
            f"{len(objects)} conditional geometries · no joint accuracy certification",
            "In-sample geometric check · not an independent accuracy",
            f"{len(fold_rows)} folds · {len(comparisons)} comparisons · physical topology not confirmed",
            f"Engineering {manifest['engineering_result']['status']} · experimental quantitative accuracy not confirmed",
        ],
        "views": views,
        "objects": objects,
        "comparisons": comparisons,
        "gates": [
            {
                "label": "Engineering checks",
                "value": f"{sum(value is True for value in checks)} / {len(checks)} passed",
            },
            {
                "label": "Source-pixel capacity",
                "value": f"{capacity['n_source_pixels_consumed']} used; {capacity['n_illegal_duplicate_pixels']} illegal duplicates",
            },
            {
                "label": "C05 numerical attribution",
                "value": "; ".join(
                    f"IRLS {r['irls_budget']} iterations: {r['status']}"
                    for r in attribution["numerical_budget_comparison"]
                )
                + f"; partial fit: {attribution['partial_solver_status']}",
            },
            {
                "label": "Matched baselines",
                "value": f"{requested_baselines} evaluations; {valid_baselines} scorable, {requested_baselines - valid_baselines} with insufficient support",
            },
            {
                "label": "Synthetic error coverage",
                "value": f"{synthetic['repeats']} repeats; "
                + " / ".join(
                    sorted(set(acceptance["synthetic_coverage_status"].values()))
                ),
            },
            {
                "label": "Raw stack and exported frames",
                "value": "8 frames traceable in this run; mapping to the full 91-frame stack not verified",
            },
            {
                "label": "Scale and localization covariance",
                "value": acceptance["calibration_status"]
                + "; nominal parameters are not a measured calibration",
            },
            {
                "label": "Material quantities",
                "value": "thickness, orientation and g/b missing; no physical material quantities reported",
            },
            {
                "label": "Independent experimental validation",
                "value": acceptance["independent_validation_status"],
            },
        ],
    }
    return data, provenance


def build(workflow, destination, *, standalone=False, crystal_context=None):
    workflow, destination = Path(workflow).resolve(), Path(destination).resolve()
    data, provenance = report_data(workflow)
    objects, views = data["objects"], data["views"]
    if crystal_context is not None:
        from stem3d.io.crystal_context import load_display_context

        data["crystallography"] = load_display_context(crystal_context)
    destination.parent.mkdir(parents=True, exist_ok=True)
    template = (TEMPLATES / "mo_workflow_visualization.html").read_text(
        encoding="utf-8"
    )
    payload = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("</", "<\\/")
    fragment = template.replace(
        "<!--__PIPELINE_DATA__-->",
        '<script type="application/json">' + payload + "</script>",
    )
    if standalone:
        from stem3d.io.workflow_report import standalone_document

        fragment = standalone_document(fragment)
    if not standalone and len(fragment.encode("utf-8")) >= 1_000_000:
        sizes = {
            k: len(
                json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            )
            for k, v in data.items()
        }
        raise ValueError(
            f"Visualization exceeds 1 MB: {len(fragment.encode('utf-8'))}; {sizes}"
        )
    destination.write_text(fragment, encoding="utf-8")
    output = destination.parent if standalone else workflow / "05_visualization"
    output.mkdir(exist_ok=True)
    validation = {
        "schema": "mo-workflow-visualization-v1",
        "source_workflow": str(workflow),
        "fragment": str(destination),
        "fragment_bytes": destination.stat().st_size,
        "objects": [o["id"] for o in objects],
        "views": len(views),
        "coordinates": "reference reconstruction pixels",
        "provenance": provenance,
        "scope": "component visualization; no combined graph fit, covariance or physical validation",
        "display_sampling": "rounded to 0.01 px; contiguous runs downsampled independently; all source results retained",
        "candidate_scope": "recorded anonymous ROI proposals; accepted assignments shown separately",
        "reprojection_metric": "source points admitted by each geometry session to dense fitted projection; in-sample nearest-curve RMSE",
        "periodic_alternative_scope": "separate primary-source correspondence sensitivity; different evidence scope from integrated selected loop",
    }
    if crystal_context is not None:
        validation["crystal_display_context"] = {
            "path": str(crystal_context),
            "sha256": hashlib.sha256(Path(crystal_context).read_bytes()).hexdigest(),
            "role": "display-only crystal-axis transform; orientation not certified",
        }
    manifest_name = (
        destination.stem + ".manifest.json"
        if standalone
        else "visualization_manifest.json"
    )
    (output / manifest_name).write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "fragment": str(destination),
                "bytes": destination.stat().st_size,
                "objects": len(objects),
                "views": len(views),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--standalone", action="store_true")
    parser.add_argument("--crystal-context", type=Path)
    args = parser.parse_args()
    build(
        args.workflow,
        args.output,
        standalone=args.standalone,
        crystal_context=args.crystal_context,
    )
