"""Check image-route integration criteria, separately from reconstruction convergence."""

import argparse
import hashlib
import json
from pathlib import Path

from stem3d.io.image_route_session import write_json
from stem3d.io.session import load_graph_session

ROOT = Path(__file__).resolve().parents[2]


def check(directory):
    directory = Path(directory)
    report = json.loads(
        (directory / "integration_report.json").read_text(encoding="utf-8")
    )
    evidence = json.loads(
        (directory / "anonymous_evidence.json").read_text(encoding="utf-8")
    )
    selected = json.loads(
        (directory / "selected_paths.json").read_text(encoding="utf-8")
    )
    footprints = {
        (str(row["view_id"]), row["fragment_id"]): row["source_pixels_xy"]
        for row in evidence["fragments"]
    }
    occupancy = {}
    for path in selected["selected_paths"]:
        if path["is_null"]:
            continue
        for fid in path["fragment_sequence"]:
            states = {
                step["state"]
                for step in path["steps"]
                if step.get("fragment_id") == fid
            }
            state = "U" if "U" in states else "O"
            for x, y in footprints[(str(path["view_id"]), fid)]:
                occupancy.setdefault((str(path["view_id"]), x, y), {})[
                    str(path["edge_id"])
                ] = state
    duplicates = [
        key
        for key, users in occupancy.items()
        if len(users) > 1
        and ("U" in users.values() or len(users) > report["config"]["overlap_capacity"])
    ]
    main = [
        row for row in report["route_audit"]["edge_views"] if row["edge_id"] == "C01"
    ]
    loaded = load_graph_session(str(directory / "reconstruction_session.json"))
    declared = set(report["declared_edge_ids"])
    expected_views = {str(v["id"]) for v in loaded["raw"]["views"]}
    segments = report["route_audit"]["segments"]
    localized = [
        s for s in segments if s.get("reason", "").startswith("GEOMETRY_FAILURE")
    ]
    checks = {
        "all_mainline_views_retained": {str(row["view_id"]) for row in main}
        == expected_views,
        "complete_mainline_extent": all(
            row.get("source_coverage", 0.0) >= 0.95
            and row.get("source_length_px", 0.0) > 600
            and row.get("projected_length_px", 0.0) > 600
            for row in main
        ),
        "no_duplicate_native_pixel_consumption": not duplicates,
        "capacity_audit_matches_independent_footprint_count": len(occupancy)
        == report["capacity_audit"]["n_source_pixels_consumed"],
        "all_declared_edges_survive_session_roundtrip": {
            e.edge_id for e in loaded["graph_spec"].edges
        }
        == declared,
        "failed_object_has_no_fabricated_3d_controls": "C05_right"
        not in loaded["raw"]["result"]["edge_control_points"],
        "solver_failures_localized": bool(localized)
        and all(
            "view_id" in s
            and len(s["s_interval"]) == 2
            and len(s["bbox_xyxy"]) == 4
            and len(s["points_xy"]) >= 2
            for s in localized
        ),
        "unstable_assignments_localized": report["converged"]
        or any(s.get("reason") == "ASSIGNMENT_NOT_CONVERGED" for s in segments),
    }
    output = {
        "schema": "mo-image-route-integration-acceptance-v1",
        "integration_acceptance": "PASS" if all(checks.values()) else "FAIL",
        "reconstruction_status": report["status"],
        "assignment_converged": report["converged"],
        "checks": checks,
        "native_pixels_consumed": len(occupancy),
        "illegal_duplicate_pixels": len(duplicates),
        "mainline_projected_length_px": [
            min(r.get("projected_length_px", 0.0) for r in main),
            max(r.get("projected_length_px", 0.0) for r in main),
        ],
        "scope": "Integration checks only. Partial geometry, association ambiguity and unconverged objects remain explicit.",
        "artifact_sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in [
                "integration_report.json",
                "anonymous_evidence.json",
                "selected_paths.json",
                "input_session.json",
                "reconstruction_session.json",
            ]
        },
    }
    write_json(directory / "acceptance.json", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = check(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["integration_acceptance"] == "PASS" else 2)
