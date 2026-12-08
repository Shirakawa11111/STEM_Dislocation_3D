"""Deterministic physically admissible bcc-Mo network cohorts, including topology-local networks."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np


def _controls_between(
    start,
    end,
    plane_normal,
    *,
    n: int = 6,
    amplitude: float = 0.0,
    phase: float = 0.0,
) -> list[list[float]]:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    normal = np.asarray(plane_normal, dtype=float)
    normal /= np.linalg.norm(normal)
    chord = end - start
    direction = np.cross(normal, chord)
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm > 1.0e-12:
        direction /= direction_norm
    parameter = np.linspace(0.0, 1.0, n)
    controls = (1.0 - parameter[:, None]) * start + parameter[:, None] * end
    controls += (
        amplitude * np.sin(np.pi * parameter + phase) * np.sin(np.pi * parameter)
    )[:, None] * direction
    controls[0] = start
    controls[-1] = end
    return controls.tolist()


def _edge(
    edge_id: str,
    start_node: str,
    end_node: str,
    burgers,
    normal,
    controls,
    *,
    role: str = "glissile",
    periodic: bool = False,
) -> dict[str, Any]:
    return {
        "id": edge_id,
        "start": start_node,
        "end": end_node,
        "periodic": periodic,
        "physical_role": role,
        "burgers_vector_lattice": list(burgers),
        "slip_plane_normal_miller": list(normal),
        "controls_nm": controls,
    }


def _payload(
    template: Mapping[str, Any],
    *,
    network_id: str,
    network_class: str,
    generator_family: str,
    seed: int,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    description: str,
    partition: str = "development",
    balanced_junction_visibility: bool = False,
) -> dict[str, Any]:
    value = {
        key: deepcopy(template[key])
        for key in ("schema", "material", "specimen", "imaging")
    }
    value.update(
        {
            "benchmark_id": network_id,
            "seed": seed,
            "description": description,
            "benchmark_partition": partition,
            "network_class": network_class,
            "generator_family": generator_family,
            "nodes": nodes,
            "edges": edges,
        }
    )
    if balanced_junction_visibility:
        balanced = {
            "m15": [1, 1, 0],
            "m10": [1, -1, 0],
            "m05": [1, 0, 1],
            "zero": [1, 0, -1],
            "p05": [0, 1, 1],
            "p10": [1, -1, 0],
            "p15": [1, 1, 0],
        }
        for view in value["imaging"]["views"]:
            view["diffraction_vector_crystal"] = balanced[str(view["id"])]
        value["imaging"]["visibility_profile"] = (
            "balanced_positive_negative_burgers_lovo_v1"
        )
    return value


def build_development_physical_networks(
    template: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return six disjoint truth networks reserved for parameter freezing."""

    b_plus = (0.5, 0.5, 0.5)
    b_minus = (0.5, -0.5, -0.5)
    b_product = (1.0, 0.0, 0.0)

    open_normal = (0, 1, -1)
    open_controls = _controls_between(
        (-120, -40, -20),
        (120, 40, 60),
        open_normal,
        amplitude=8.0,
        phase=0.3,
    )
    d01 = _payload(
        template,
        network_id="D01_open",
        network_class="single_open_curve",
        generator_family="slip_plane_open_a",
        seed=2026081911,
        nodes=[
            {"id": "left", "kind": "roi_boundary"},
            {"id": "right", "kind": "roi_boundary"},
        ],
        edges=[_edge("open-0", "left", "right", b_plus, open_normal, open_controls)],
        description="One curved bcc-Mo open dislocation on a {110} plane.",
    )

    loop_normal = np.asarray((1.0, 0.0, -1.0))
    loop_normal /= np.linalg.norm(loop_normal)
    loop_u = np.asarray((0.0, 1.0, 0.0))
    loop_v = np.cross(loop_normal, loop_u)
    center = np.asarray((-45.0, 42.0, -15.0))
    angle = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    loop_controls = (
        center
        + 24.0 * np.cos(angle)[:, None] * loop_u
        + 18.0 * np.sin(angle)[:, None] * loop_v
    ).tolist()
    d02 = _payload(
        template,
        network_id="D02_loop",
        network_class="periodic_loop",
        generator_family="planar_loop_a",
        seed=2026081912,
        nodes=[{"id": "loop-node", "kind": "loop"}],
        edges=[
            _edge(
                "loop-0",
                "loop-node",
                "loop-node",
                b_plus,
                (1, 0, -1),
                loop_controls,
                periodic=True,
            )
        ],
        description="One periodic elliptic bcc-Mo loop on a {110} plane.",
    )

    junction = (0.0, 18.0, 0.0)
    d03 = _payload(
        template,
        network_id="D03_y",
        network_class="burgers_conserving_y",
        generator_family="junction_y_a",
        seed=2026081913,
        nodes=[
            {"id": "root", "kind": "roi_boundary"},
            {"id": "junction", "kind": "junction"},
            {"id": "upper", "kind": "surface_endpoint"},
            {"id": "lower", "kind": "surface_endpoint"},
        ],
        edges=[
            _edge(
                "trunk",
                "root",
                "junction",
                b_product,
                (0, 1, -1),
                _controls_between((-120, -12, -30), junction, (0, 1, -1), amplitude=5),
                role="junction_product",
            ),
            _edge(
                "upper-branch",
                "junction",
                "upper",
                b_plus,
                (1, 0, -1),
                _controls_between(junction, (60, 78, 60), (1, 0, -1), amplitude=4),
            ),
            _edge(
                "lower-branch",
                "junction",
                "lower",
                b_minus,
                (1, 0, 1),
                _controls_between(junction, (60, -66, -60), (1, 0, 1), amplitude=6),
            ),
        ],
        description="One Burgers-conserving a<100> to 1/2<111> Y junction.",
        balanced_junction_visibility=True,
    )

    d04 = _payload(
        template,
        network_id="D04_crossing",
        network_class="projected_crossing",
        generator_family="depth_crossing_a",
        seed=2026081914,
        nodes=[
            {"id": "h-left", "kind": "roi_boundary"},
            {"id": "h-right", "kind": "roi_boundary"},
            {"id": "d-bottom", "kind": "roi_boundary"},
            {"id": "d-top", "kind": "roi_boundary"},
        ],
        edges=[
            _edge(
                "horizontal",
                "h-left",
                "h-right",
                b_plus,
                (0, 1, -1),
                _controls_between((-120, 0, 20), (120, 0, 20), (0, 1, -1), amplitude=3),
            ),
            _edge(
                "diagonal",
                "d-bottom",
                "d-top",
                b_plus,
                (1, 0, -1),
                _controls_between(
                    (-50, -90, -50), (50, 90, 50), (1, 0, -1), amplitude=3
                ),
            ),
        ],
        description="Two independent glissile lines crossing only in projection.",
    )

    merged_xy = np.column_stack(
        (
            np.linspace(-120.0, 120.0, 6),
            np.asarray((-30.0, -18.0, -4.0, 8.0, 20.0, 30.0)),
        )
    )
    merged_a = np.column_stack((merged_xy, merged_xy[:, 1])).tolist()
    merged_b = np.column_stack((merged_xy, merged_xy[:, 1] + 30.0)).tolist()
    d05 = _payload(
        template,
        network_id="D05_merged",
        network_class="long_merged_projection",
        generator_family="parallel_depth_pair_a",
        seed=2026081915,
        nodes=[
            {"id": "a-left", "kind": "roi_boundary"},
            {"id": "a-right", "kind": "roi_boundary"},
            {"id": "b-left", "kind": "roi_boundary"},
            {"id": "b-right", "kind": "roi_boundary"},
        ],
        edges=[
            _edge("front", "a-left", "a-right", b_plus, (0, 1, -1), merged_a),
            _edge("back", "b-left", "b-right", b_plus, (0, 1, -1), merged_b),
        ],
        description="Two depth-separated lines with an exactly merged zero-tilt projection.",
    )

    j0 = (-40.0, 0.0, 0.0)
    j1 = (40.0, 0.0, 0.0)
    d06 = _payload(
        template,
        network_id="D06_dendrite",
        network_class="multi_junction_dendrite",
        generator_family="dendrite_a",
        seed=2026081916,
        nodes=[
            {"id": "left-upper", "kind": "surface_endpoint"},
            {"id": "left-lower", "kind": "surface_endpoint"},
            {"id": "j0", "kind": "junction"},
            {"id": "j1", "kind": "junction"},
            {"id": "right-upper", "kind": "surface_endpoint"},
            {"id": "right-lower", "kind": "surface_endpoint"},
        ],
        edges=[
            _edge(
                "left-upper-arm",
                "left-upper",
                "j0",
                b_plus,
                (1, 0, -1),
                _controls_between((20, 60, 60), j0, (1, 0, -1), amplitude=3),
            ),
            _edge(
                "left-lower-arm",
                "left-lower",
                "j0",
                b_minus,
                (1, 0, 1),
                _controls_between((20, -60, -60), j0, (1, 0, 1), amplitude=3),
            ),
            _edge(
                "connector",
                "j0",
                "j1",
                b_product,
                (0, 1, -1),
                _controls_between(j0, j1, (0, 1, -1), amplitude=5),
                role="junction_product",
            ),
            _edge(
                "right-upper-arm",
                "j1",
                "right-upper",
                b_plus,
                (1, 0, -1),
                _controls_between(j1, (100, 60, 60), (1, 0, -1), amplitude=4),
            ),
            _edge(
                "right-lower-arm",
                "j1",
                "right-lower",
                b_minus,
                (1, 0, 1),
                _controls_between(j1, (100, -60, -60), (1, 0, 1), amplitude=4),
            ),
        ],
        description="A two-junction Burgers-conserving dendritic bcc-Mo graph.",
        balanced_junction_visibility=True,
    )

    return {item["benchmark_id"]: item for item in (d01, d02, d03, d04, d05, d06)}


def build_confirmation_physical_networks(
    template: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return eight truth networks hidden from development-policy selection."""

    b_plus = (0.5, 0.5, 0.5)
    b_minus = (0.5, -0.5, -0.5)
    b_product = (1.0, 0.0, 0.0)
    common = {"partition": "confirmation"}

    c01 = _payload(
        template,
        network_id="C01_open",
        network_class="single_open_curve",
        generator_family="slip_plane_open_b",
        seed=2026081921,
        nodes=[
            {"id": "left", "kind": "roi_boundary"},
            {"id": "right", "kind": "roi_boundary"},
        ],
        edges=[
            _edge(
                "open-0",
                "left",
                "right",
                b_plus,
                (0, 1, -1),
                _controls_between(
                    (-120, 50, 50),
                    (120, -50, -50),
                    (0, 1, -1),
                    amplitude=10,
                    phase=0.7,
                ),
            )
        ],
        description="Held-out curved open dislocation on a distinct {110} plane.",
        **common,
    )

    loop_normal = np.asarray((0.0, 1.0, -1.0))
    loop_normal /= np.linalg.norm(loop_normal)
    loop_u = np.asarray((1.0, 0.0, 0.0))
    loop_v = np.cross(loop_normal, loop_u)
    center = np.asarray((45.0, -35.0, 15.0))
    angle = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)
    loop_controls = (
        center
        + 27.0 * np.cos(angle)[:, None] * loop_u
        + 15.0 * np.sin(angle)[:, None] * loop_v
    ).tolist()
    c02 = _payload(
        template,
        network_id="C02_loop",
        network_class="periodic_loop",
        generator_family="planar_loop_b",
        seed=2026081922,
        nodes=[{"id": "loop-node", "kind": "loop"}],
        edges=[
            _edge(
                "loop-0",
                "loop-node",
                "loop-node",
                b_plus,
                (0, 1, -1),
                loop_controls,
                periodic=True,
            )
        ],
        description="Held-out non-circular periodic loop with ten truth controls.",
        **common,
    )

    junction = (-10.0, -15.0, 5.0)
    c03 = _payload(
        template,
        network_id="C03_y",
        network_class="burgers_conserving_y",
        generator_family="junction_y_b",
        seed=2026081923,
        nodes=[
            {"id": "root", "kind": "roi_boundary"},
            {"id": "junction", "kind": "junction"},
            {"id": "upper", "kind": "surface_endpoint"},
            {"id": "lower", "kind": "surface_endpoint"},
        ],
        edges=[
            _edge(
                "trunk",
                "root",
                "junction",
                b_product,
                (0, 1, -1),
                _controls_between((-120, -50, -30), junction, (0, 1, -1), amplitude=7),
                role="junction_product",
            ),
            _edge(
                "upper-branch",
                "junction",
                "upper",
                b_plus,
                (1, 0, -1),
                _controls_between(junction, (45, 78, 60), (1, 0, -1), amplitude=7),
            ),
            _edge(
                "lower-branch",
                "junction",
                "lower",
                b_minus,
                (1, 0, 1),
                _controls_between(junction, (55, -70, -60), (1, 0, 1), amplitude=5),
            ),
        ],
        description="Held-out asymmetric Burgers-conserving Y junction.",
        balanced_junction_visibility=True,
        **common,
    )

    c04 = _payload(
        template,
        network_id="C04_crossing",
        network_class="projected_crossing",
        generator_family="depth_crossing_b",
        seed=2026081924,
        nodes=[
            {"id": "h-left", "kind": "roi_boundary"},
            {"id": "h-right", "kind": "roi_boundary"},
            {"id": "d-bottom", "kind": "roi_boundary"},
            {"id": "d-top", "kind": "roi_boundary"},
        ],
        edges=[
            _edge(
                "horizontal",
                "h-left",
                "h-right",
                b_plus,
                (0, 1, -1),
                _controls_between(
                    (-120, 20, -10), (120, 20, -10), (0, 1, -1), amplitude=4
                ),
            ),
            _edge(
                "diagonal",
                "d-bottom",
                "d-top",
                b_plus,
                (1, -1, 0),
                _controls_between(
                    (-60, -90, -40), (120, 90, 40), (1, -1, 0), amplitude=4
                ),
            ),
        ],
        description="Held-out oblique projected crossing with distinct endpoints and depth.",
        **common,
    )

    x = np.linspace(-120.0, 120.0, 7)
    y = np.asarray((-35.0, -24.0, -12.0, 3.0, 18.0, 29.0, 35.0))
    xy = np.column_stack((x, y))
    merged_front = np.column_stack((xy, y - 12.0)).tolist()
    merged_back = np.column_stack((xy, y + 23.0)).tolist()
    c05 = _payload(
        template,
        network_id="C05_merged",
        network_class="long_merged_projection",
        generator_family="parallel_depth_pair_b",
        seed=2026081925,
        nodes=[
            {"id": "a-left", "kind": "roi_boundary"},
            {"id": "a-right", "kind": "roi_boundary"},
            {"id": "b-left", "kind": "roi_boundary"},
            {"id": "b-right", "kind": "roi_boundary"},
        ],
        edges=[
            _edge("front", "a-left", "a-right", b_plus, (0, 1, -1), merged_front),
            _edge("back", "b-left", "b-right", b_plus, (0, 1, -1), merged_back),
        ],
        description="Held-out exact zero-tilt overlap pair separated by 35 nm.",
        **common,
    )

    j0 = (-55.0, -5.0, 5.0)
    j1 = (30.0, 10.0, 20.0)
    c06 = _payload(
        template,
        network_id="C06_dendrite",
        network_class="multi_junction_dendrite",
        generator_family="dendrite_b",
        seed=2026081926,
        nodes=[
            {"id": "left-upper", "kind": "surface_endpoint"},
            {"id": "left-lower", "kind": "surface_endpoint"},
            {"id": "j0", "kind": "junction"},
            {"id": "j1", "kind": "junction"},
            {"id": "right-upper", "kind": "surface_endpoint"},
            {"id": "right-lower", "kind": "surface_endpoint"},
        ],
        edges=[
            _edge(
                "left-upper-arm",
                "left-upper",
                "j0",
                b_plus,
                (1, 0, -1),
                _controls_between((0, 52, 60), j0, (1, 0, -1), amplitude=5),
            ),
            _edge(
                "left-lower-arm",
                "left-lower",
                "j0",
                b_minus,
                (1, 0, 1),
                _controls_between((10, -62, -60), j0, (1, 0, 1), amplitude=4),
            ),
            _edge(
                "connector",
                "j0",
                "j1",
                b_product,
                (0, 1, -1),
                _controls_between(j0, j1, (0, 1, -1), amplitude=8),
                role="junction_product",
            ),
            _edge(
                "right-upper-arm",
                "j1",
                "right-upper",
                b_plus,
                (1, 0, -1),
                _controls_between(j1, (70, 72, 60), (1, 0, -1), amplitude=6),
            ),
            _edge(
                "right-lower-arm",
                "j1",
                "right-lower",
                b_minus,
                (1, 0, 1),
                _controls_between(j1, (110, -58, -60), (1, 0, 1), amplitude=6),
            ),
        ],
        description="Held-out asymmetric two-level Burgers-conserving dendrite.",
        balanced_junction_visibility=True,
        **common,
    )

    c07 = _payload(
        template,
        network_id="C07_wrong_topology",
        network_class="incorrect_topology_candidate",
        generator_family="negative_topology_b",
        seed=2026081927,
        nodes=[
            {"id": "main-left", "kind": "roi_boundary"},
            {"id": "main-right", "kind": "roi_boundary"},
            {"id": "branch-bottom", "kind": "roi_boundary"},
            {"id": "branch-tip", "kind": "surface_endpoint"},
        ],
        edges=[
            _edge(
                "main",
                "main-left",
                "main-right",
                b_plus,
                (0, 1, -1),
                _controls_between(
                    (-120, 10, -10), (120, 10, -10), (0, 1, -1), amplitude=3
                ),
            ),
            _edge(
                "apparent-branch",
                "branch-bottom",
                "branch-tip",
                b_plus,
                (1, 0, -1),
                _controls_between((-30, -90, 0), (30, 10, 60), (1, 0, -1), amplitude=3),
            ),
        ],
        description="A false endpoint-interior junction candidate separated by 70 nm in depth.",
        **common,
    )

    triple_x = np.linspace(-120.0, 120.0, 7)
    triple_y = np.asarray((-20.0, -15.0, -7.0, 2.0, 10.0, 16.0, 20.0))
    triple_xy = np.column_stack((triple_x, triple_y))
    offsets = (-25.0, 0.0, 25.0)
    triple_edges = []
    triple_nodes = []
    for index, offset in enumerate(offsets):
        triple_nodes.extend(
            [
                {"id": f"t{index}-left", "kind": "roi_boundary"},
                {"id": f"t{index}-right", "kind": "roi_boundary"},
            ]
        )
        triple_edges.append(
            _edge(
                f"triple-{index}",
                f"t{index}-left",
                f"t{index}-right",
                b_plus,
                (0, 1, -1),
                np.column_stack((triple_xy, triple_y + offset)).tolist(),
            )
        )
    c08 = _payload(
        template,
        network_id="C08_triple_overlap",
        network_class="three_line_overlap",
        generator_family="triple_depth_overlap_b",
        seed=2026081928,
        nodes=triple_nodes,
        edges=triple_edges,
        description="Three exact zero-tilt overlap lines on parallel planes 25 nm apart.",
        **common,
    )

    c09 = _payload(
        template,
        network_id="C09_open_replacement",
        network_class="single_open_curve",
        generator_family="slip_plane_open_c_unseen",
        seed=2026081929,
        nodes=[
            {"id": "bottom", "kind": "roi_boundary"},
            {"id": "top", "kind": "roi_boundary"},
        ],
        edges=[
            _edge(
                "open-0",
                "bottom",
                "top",
                b_plus,
                (1, -1, 0),
                _controls_between(
                    (-70, -90, -40),
                    (110, 90, 50),
                    (1, -1, 0),
                    amplitude=9,
                    phase=1.1,
                ),
            )
        ],
        description="Unseen replacement open curve reserved after C01 engineering exclusion.",
        **common,
    )

    replacement_normal = np.asarray((1.0, -1.0, 0.0))
    replacement_normal /= np.linalg.norm(replacement_normal)
    replacement_u = np.asarray((0.0, 0.0, 1.0))
    replacement_v = np.cross(replacement_normal, replacement_u)
    replacement_center = np.asarray((-20.0, -40.0, 8.0))
    replacement_angle = np.linspace(0.0, 2.0 * np.pi, 9, endpoint=False)
    replacement_controls = (
        replacement_center
        + 19.0 * np.cos(replacement_angle)[:, None] * replacement_u
        + 26.0 * np.sin(replacement_angle)[:, None] * replacement_v
    ).tolist()
    c10 = _payload(
        template,
        network_id="C10_loop_replacement",
        network_class="periodic_loop",
        generator_family="planar_loop_c_unseen",
        seed=2026081930,
        nodes=[{"id": "loop-node", "kind": "loop"}],
        edges=[
            _edge(
                "loop-0",
                "loop-node",
                "loop-node",
                b_plus,
                (1, -1, 0),
                replacement_controls,
                periodic=True,
            )
        ],
        description="Unseen replacement loop reserved after C02 engineering exclusion.",
        **common,
    )

    return {
        item["benchmark_id"]: item
        for item in (c01, c02, c03, c04, c05, c06, c07, c08, c09, c10)
    }


def _plane_preserving_variant(
    controls,
    normal,
    *,
    amplitude: float,
    phase: float,
    periodic: bool,
) -> list[list[float]]:
    points = np.asarray(controls, dtype=float).copy()
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)
    if periodic:
        center = np.mean(points, axis=0)
        relative = points - center
        angle = 0.17 + 0.03 * phase
        rotated = math.cos(angle) * relative + math.sin(angle) * np.cross(
            normal[None, :], relative
        )
        points = center + (1.0 + 0.015 * amplitude) * rotated
        return points.tolist()
    chord = points[-1] - points[0]
    direction = np.cross(normal, chord)
    norm = float(np.linalg.norm(direction))
    if norm <= 1.0e-12:
        return points.tolist()
    direction /= norm
    parameter = np.linspace(0.0, 1.0, len(points))
    displacement = (
        amplitude * np.sin(np.pi * parameter) * np.sin(2.0 * np.pi * parameter + phase)
    )
    points += displacement[:, None] * direction
    points[0] = np.asarray(controls, dtype=float)[0]
    points[-1] = np.asarray(controls, dtype=float)[-1]
    return points.tolist()


def build_v2_confirmation_physical_networks(
    template: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Build eight outcome-unseen physical truths for the v2 confirmation cohort."""

    source = build_confirmation_physical_networks(template)
    mapping = (
        ("C09_open_replacement", "V01_open", "v2_open_unseen"),
        ("C10_loop_replacement", "V02_loop", "v2_loop_unseen"),
        ("C03_y", "V03_y", "v2_y_unseen"),
        ("C04_crossing", "V04_crossing", "v2_crossing_unseen"),
        ("C05_merged", "V05_merged", "v2_merged_unseen"),
        ("C06_dendrite", "V06_dendrite", "v2_dendrite_unseen"),
        ("C07_wrong_topology", "V07_wrong_topology", "v2_negative_topology_unseen"),
        ("C08_triple_overlap", "V08_triple_overlap", "v2_triple_overlap_unseen"),
    )
    output = {}
    for network_index, (source_id, target_id, family) in enumerate(mapping):
        payload = deepcopy(source[source_id])
        payload["benchmark_id"] = target_id
        payload["benchmark_partition"] = "v2_confirmation"
        payload["generator_family"] = family
        payload["seed"] = 2026082501 + network_index
        payload["description"] = (
            "Outcome-unseen MC-v2 confirmation truth generated by a "
            "plane-preserving perturbation of a physical class template."
        )
        shared_shape = payload["network_class"] in {
            "long_merged_projection",
            "three_line_overlap",
        }
        for edge_index, edge in enumerate(payload["edges"]):
            shape_index = 0 if shared_shape else edge_index
            edge["controls_nm"] = _plane_preserving_variant(
                edge["controls_nm"],
                edge["slip_plane_normal_miller"],
                amplitude=2.5 + 0.8 * network_index + 0.4 * shape_index,
                phase=0.41 * (network_index + 1) + 0.23 * shape_index,
                periodic=bool(edge.get("periodic", False)),
            )
        output[target_id] = payload
    return output


def build_v3_confirmation_physical_networks(
    template: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Build eight outcome-unseen physical truths for the v3 confirmation cohort."""

    source = build_v2_confirmation_physical_networks(template)
    mapping = (
        ("V01_open", "W01_open", "v3_open_unseen"),
        ("V02_loop", "W02_loop", "v3_loop_unseen"),
        ("V03_y", "W03_y", "v3_y_unseen"),
        ("V04_crossing", "W04_crossing", "v3_crossing_unseen"),
        ("V05_merged", "W05_merged", "v3_merged_unseen"),
        ("V06_dendrite", "W06_dendrite", "v3_dendrite_unseen"),
        ("V07_wrong_topology", "W07_wrong_topology", "v3_negative_topology_unseen"),
        ("V08_triple_overlap", "W08_triple_overlap", "v3_triple_overlap_unseen"),
    )
    output = {}
    for network_index, (source_id, target_id, family) in enumerate(mapping):
        payload = deepcopy(source[source_id])
        payload["benchmark_id"] = target_id
        payload["benchmark_partition"] = "v3_confirmation"
        payload["generator_family"] = family
        payload["seed"] = 2026082701 + network_index
        payload["description"] = (
            "Outcome-unseen MC-v3 confirmation truth frozen after the open-spline "
            "GCV development pilot and before any W-network reconstruction."
        )
        shared_shape = payload["network_class"] in {
            "long_merged_projection",
            "three_line_overlap",
        }
        for edge_index, edge in enumerate(payload["edges"]):
            shape_index = 0 if shared_shape else edge_index
            edge["controls_nm"] = _plane_preserving_variant(
                edge["controls_nm"],
                edge["slip_plane_normal_miller"],
                amplitude=3.2 + 0.9 * network_index + 0.35 * shape_index,
                phase=0.67 * (network_index + 1) + 0.29 * shape_index,
                periodic=bool(edge.get("periodic", False)),
            )
        output[target_id] = payload
    return output


def build_v4_confirmation_physical_networks(
    template: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Build eight outcome-unseen physical truths for the v4 confirmation cohort."""

    source = build_v3_confirmation_physical_networks(template)
    mapping = (
        ("W01_open", "X01_open", "v4_open_unseen"),
        ("W02_loop", "X02_loop", "v4_loop_unseen"),
        ("W03_y", "X03_y", "v4_y_unseen"),
        ("W04_crossing", "X04_crossing", "v4_crossing_unseen"),
        ("W05_merged", "X05_merged", "v4_merged_unseen"),
        ("W06_dendrite", "X06_dendrite", "v4_dendrite_unseen"),
        (
            "W07_wrong_topology",
            "X07_wrong_topology",
            "v4_negative_topology_unseen",
        ),
        (
            "W08_triple_overlap",
            "X08_triple_overlap",
            "v4_triple_overlap_unseen",
        ),
    )
    output = {}
    for network_index, (source_id, target_id, family) in enumerate(mapping):
        payload = deepcopy(source[source_id])
        payload["benchmark_id"] = target_id
        payload["benchmark_partition"] = "v4_confirmation"
        payload["generator_family"] = family
        payload["seed"] = 2026082801 + network_index
        payload["description"] = (
            "Outcome-unseen MC-v4 confirmation truth frozen after the V3 "
            "topology, FOV and periodic-geometry development diagnostics and "
            "before any X-network image extraction or reconstruction."
        )
        # The physical specimen ROI is retained. The detector canvas is wider
        # so tilted boundary endpoints remain observable rather than being
        # clipped and scored against unobserved truth.
        payload["imaging"]["detector_fov_xy_nm"] = [300.0, 260.0]
        payload["imaging"]["projected_fov_contract"] = (
            "strict_dense_curve_inside_detector_fov_v1"
        )
        shared_shape = payload["network_class"] in {
            "long_merged_projection",
            "three_line_overlap",
        }
        for edge_index, edge in enumerate(payload["edges"]):
            shape_index = 0 if shared_shape else edge_index
            edge["controls_nm"] = _plane_preserving_variant(
                edge["controls_nm"],
                edge["slip_plane_normal_miller"],
                amplitude=4.1 + 1.0 * network_index + 0.3 * shape_index,
                phase=0.91 * (network_index + 1) + 0.37 * shape_index,
                periodic=bool(edge.get("periodic", False)),
            )
        output[target_id] = payload
    return output


def _topology_local_payload(
    template: Mapping[str, Any],
    *,
    network_id: str,
    network_class: str,
    generator_family: str,
    seed: int,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    description: str,
    partition: str,
    balanced_junction_visibility: bool = False,
) -> dict[str, Any]:
    payload = _payload(
        template,
        network_id=network_id,
        network_class=network_class,
        generator_family=generator_family,
        seed=seed,
        nodes=nodes,
        edges=edges,
        description=description,
        partition=partition,
        balanced_junction_visibility=balanced_junction_visibility,
    )
    payload["imaging"]["detector_fov_xy_nm"] = [300.0, 260.0]
    payload["imaging"]["projected_fov_contract"] = (
        "strict_dense_curve_inside_detector_fov_v1"
    )
    return payload


def _topology_local_y(
    template,
    *,
    network_id,
    seed,
    junction,
    root,
    upper,
    lower,
    amplitudes,
    partition,
    family,
):
    b_plus = (0.5, 0.5, 0.5)
    b_minus = (0.5, -0.5, -0.5)
    b_product = (1.0, 0.0, 0.0)
    return _topology_local_payload(
        template,
        network_id=network_id,
        network_class="burgers_conserving_y",
        generator_family=family,
        seed=seed,
        nodes=[
            {"id": "root", "kind": "roi_boundary"},
            {"id": "junction", "kind": "junction"},
            {"id": "upper", "kind": "surface_endpoint"},
            {"id": "lower", "kind": "surface_endpoint"},
        ],
        edges=[
            _edge(
                "trunk",
                "root",
                "junction",
                b_product,
                (0, 1, -1),
                _controls_between(root, junction, (0, 1, -1), amplitude=amplitudes[0]),
                role="junction_product",
            ),
            _edge(
                "upper-branch",
                "junction",
                "upper",
                b_plus,
                (1, 0, -1),
                _controls_between(junction, upper, (1, 0, -1), amplitude=amplitudes[1]),
            ),
            _edge(
                "lower-branch",
                "junction",
                "lower",
                b_minus,
                (1, 0, 1),
                _controls_between(junction, lower, (1, 0, 1), amplitude=amplitudes[2]),
            ),
        ],
        description=(
            "Independent topology-local Burgers-conserving a<100> to "
            "1/2<111> Y-junction geometry."
        ),
        partition=partition,
        balanced_junction_visibility=True,
    )


def _topology_local_dendrite(
    template,
    *,
    network_id,
    seed,
    j0,
    j1,
    endpoints,
    amplitudes,
    partition,
    family,
):
    b_plus = (0.5, 0.5, 0.5)
    b_minus = (0.5, -0.5, -0.5)
    b_product = (1.0, 0.0, 0.0)
    left_upper, left_lower, right_upper, right_lower = endpoints
    return _topology_local_payload(
        template,
        network_id=network_id,
        network_class="multi_junction_dendrite",
        generator_family=family,
        seed=seed,
        nodes=[
            {"id": "left-upper", "kind": "surface_endpoint"},
            {"id": "left-lower", "kind": "surface_endpoint"},
            {"id": "j0", "kind": "junction"},
            {"id": "j1", "kind": "junction"},
            {"id": "right-upper", "kind": "surface_endpoint"},
            {"id": "right-lower", "kind": "surface_endpoint"},
        ],
        edges=[
            _edge(
                "left-upper-arm",
                "left-upper",
                "j0",
                b_plus,
                (1, 0, -1),
                _controls_between(left_upper, j0, (1, 0, -1), amplitude=amplitudes[0]),
            ),
            _edge(
                "left-lower-arm",
                "left-lower",
                "j0",
                b_minus,
                (1, 0, 1),
                _controls_between(left_lower, j0, (1, 0, 1), amplitude=amplitudes[1]),
            ),
            _edge(
                "connector",
                "j0",
                "j1",
                b_product,
                (0, 1, -1),
                _controls_between(j0, j1, (0, 1, -1), amplitude=amplitudes[2]),
                role="junction_product",
            ),
            _edge(
                "right-upper-arm",
                "j1",
                "right-upper",
                b_plus,
                (1, 0, -1),
                _controls_between(j1, right_upper, (1, 0, -1), amplitude=amplitudes[3]),
            ),
            _edge(
                "right-lower-arm",
                "j1",
                "right-lower",
                b_minus,
                (1, 0, 1),
                _controls_between(j1, right_lower, (1, 0, 1), amplitude=amplitudes[4]),
            ),
        ],
        description=(
            "Independent topology-local two-node Burgers-conserving dendritic geometry."
        ),
        partition=partition,
        balanced_junction_visibility=True,
    )


def _topology_local_crossing(
    template,
    *,
    network_id,
    seed,
    horizontal,
    diagonal,
    amplitudes,
    partition,
    family,
):
    b_plus = (0.5, 0.5, 0.5)
    return _topology_local_payload(
        template,
        network_id=network_id,
        network_class="projected_crossing",
        generator_family=family,
        seed=seed,
        nodes=[
            {"id": "h-left", "kind": "roi_boundary"},
            {"id": "h-right", "kind": "roi_boundary"},
            {"id": "d-bottom", "kind": "roi_boundary"},
            {"id": "d-top", "kind": "roi_boundary"},
        ],
        edges=[
            _edge(
                "horizontal",
                "h-left",
                "h-right",
                b_plus,
                (0, 1, -1),
                _controls_between(
                    horizontal[0],
                    horizontal[1],
                    (0, 1, -1),
                    amplitude=amplitudes[0],
                ),
            ),
            _edge(
                "diagonal",
                "d-bottom",
                "d-top",
                b_plus,
                (1, -1, 0),
                _controls_between(
                    diagonal[0],
                    diagonal[1],
                    (1, -1, 0),
                    amplitude=amplitudes[1],
                ),
            ),
        ],
        description=(
            "Independent topology-local pair of glissile lines that cross "
            "only in projection."
        ),
        partition=partition,
    )


def _topology_local_merged(
    template,
    *,
    network_id,
    seed,
    xy,
    offsets,
    partition,
    family,
):
    b_plus = (0.5, 0.5, 0.5)
    xy = np.asarray(xy, dtype=float)
    first = np.column_stack((xy, xy[:, 1] + offsets[0])).tolist()
    second = np.column_stack((xy, xy[:, 1] + offsets[1])).tolist()
    return _topology_local_payload(
        template,
        network_id=network_id,
        network_class="long_merged_projection",
        generator_family=family,
        seed=seed,
        nodes=[
            {"id": "a-left", "kind": "roi_boundary"},
            {"id": "a-right", "kind": "roi_boundary"},
            {"id": "b-left", "kind": "roi_boundary"},
            {"id": "b-right", "kind": "roi_boundary"},
        ],
        edges=[
            _edge("front", "a-left", "a-right", b_plus, (0, 1, -1), first),
            _edge("back", "b-left", "b-right", b_plus, (0, 1, -1), second),
        ],
        description=(
            "Independent topology-local pair with an exactly merged zero-tilt "
            "projection and distinct depths."
        ),
        partition=partition,
    )


def _topology_local_wrong_candidate(
    template,
    *,
    network_id,
    seed,
    main,
    branch,
    amplitudes,
    partition,
    family,
):
    b_plus = (0.5, 0.5, 0.5)
    return _topology_local_payload(
        template,
        network_id=network_id,
        network_class="incorrect_topology_candidate",
        generator_family=family,
        seed=seed,
        nodes=[
            {"id": "main-left", "kind": "roi_boundary"},
            {"id": "main-right", "kind": "roi_boundary"},
            {"id": "branch-bottom", "kind": "roi_boundary"},
            {"id": "branch-tip", "kind": "surface_endpoint"},
        ],
        edges=[
            _edge(
                "main",
                "main-left",
                "main-right",
                b_plus,
                (0, 1, -1),
                _controls_between(
                    main[0], main[1], (0, 1, -1), amplitude=amplitudes[0]
                ),
            ),
            _edge(
                "apparent-branch",
                "branch-bottom",
                "branch-tip",
                b_plus,
                (1, 0, -1),
                _controls_between(
                    branch[0],
                    branch[1],
                    (1, 0, -1),
                    amplitude=amplitudes[1],
                ),
            ),
        ],
        description=(
            "Independent topology-local endpoint/interior false-junction "
            "candidate with depth separation."
        ),
        partition=partition,
    )


def _build_topology_local_physical_networks(
    template: Mapping[str, Any], *, confirmation: bool
) -> dict[str, dict[str, Any]]:
    if confirmation:
        prefix = "TLC"
        partition = "topology_local_confirmation_locked"
        seed0 = 2026090201
        y_parameters = (
            ((-5, 20, 0), (-120, -25, -45), (55, 78, 60), (55, -64, -60), (6, 5, 7)),
            ((30, -20, -5), (-120, -60, -45), (95, 70, 60), (85, -75, -60), (8, 6, 5)),
        )
        dendrite = (
            (-45, 5, 5),
            (25, -10, -10),
            ((10, 65, 60), (20, -65, -60), (95, 65, 60), (75, -70, -60)),
            (5, 6, 8, 5, 7),
        )
        crossings = (
            (((-120, 18, -24), (120, 18, -24)), ((-90, -90, 26), (90, 90, 26)), (4, 5)),
            (
                ((-120, -28, 24), (120, -28, 24)),
                ((-90, -90, -22), (90, 90, -22)),
                (6, 4),
            ),
        )
        merged_xy = np.column_stack(
            (
                np.linspace(-120.0, 120.0, 7),
                np.asarray((-32.0, -19.0, -8.0, 6.0, 18.0, 28.0, 34.0)),
            )
        )
        merged_offsets = (-24.0, 18.0)
        wrong = (
            ((-120, 25, -20), (120, 25, -20)),
            ((-70, -90, 0), (-10, 25, 60)),
            (4, 5),
        )
    else:
        prefix = "TLD"
        partition = "topology_local_development"
        seed0 = 2026090101
        y_parameters = (
            ((-25, 10, -5), (-120, -35, -50), (40, 72, 60), (30, -65, -60), (5, 4, 6)),
            ((15, -12, 8), (-120, -52, -32), (67, 68, 60), (83, -72, -60), (7, 6, 5)),
        )
        dendrite = (
            (-55, -15, -10),
            (10, 10, 15),
            ((15, 55, 60), (-5, -75, -60), (55, 75, 60), (85, -55, -60)),
            (4, 5, 7, 6, 5),
        )
        crossings = (
            (((-120, 5, -20), (120, 5, -20)), ((-80, -90, 25), (100, 90, 25)), (3, 5)),
            (
                ((-120, -18, 20), (120, -18, 20)),
                ((-90, -90, -25), (90, 90, -25)),
                (5, 4),
            ),
        )
        merged_xy = np.column_stack(
            (
                np.linspace(-120.0, 120.0, 7),
                np.asarray((-30.0, -21.0, -10.0, 4.0, 16.0, 26.0, 31.0)),
            )
        )
        merged_offsets = (-18.0, 22.0)
        wrong = (
            ((-120, -5, -15), (120, -5, -15)),
            ((-50, -90, -10), (20, -5, 60)),
            (3, 5),
        )
    networks = []
    for index, params in enumerate(y_parameters, start=1):
        junction, root, upper, lower, amplitudes = params
        networks.append(
            _topology_local_y(
                template,
                network_id=f"{prefix}{index:02d}_y",
                seed=seed0 + index - 1,
                junction=junction,
                root=root,
                upper=upper,
                lower=lower,
                amplitudes=amplitudes,
                partition=partition,
                family=f"{prefix.lower()}_junction_y_{index}",
            )
        )
    networks.append(
        _topology_local_dendrite(
            template,
            network_id=f"{prefix}03_dendrite",
            seed=seed0 + 2,
            j0=dendrite[0],
            j1=dendrite[1],
            endpoints=dendrite[2],
            amplitudes=dendrite[3],
            partition=partition,
            family=f"{prefix.lower()}_dendrite",
        )
    )
    for offset, params in enumerate(crossings, start=4):
        horizontal, diagonal, amplitudes = params
        networks.append(
            _topology_local_crossing(
                template,
                network_id=f"{prefix}{offset:02d}_crossing",
                seed=seed0 + offset - 1,
                horizontal=horizontal,
                diagonal=diagonal,
                amplitudes=amplitudes,
                partition=partition,
                family=f"{prefix.lower()}_crossing_{offset - 3}",
            )
        )
    networks.append(
        _topology_local_merged(
            template,
            network_id=f"{prefix}06_merged",
            seed=seed0 + 5,
            xy=merged_xy,
            offsets=merged_offsets,
            partition=partition,
            family=f"{prefix.lower()}_merged",
        )
    )
    networks.append(
        _topology_local_wrong_candidate(
            template,
            network_id=f"{prefix}07_wrong_topology",
            seed=seed0 + 6,
            main=wrong[0],
            branch=wrong[1],
            amplitudes=wrong[2],
            partition=partition,
            family=f"{prefix.lower()}_wrong_topology",
        )
    )
    return {payload["benchmark_id"]: payload for payload in networks}


def build_topology_local_development_physical_networks(
    template: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return seven geometry-level networks for node-weight development."""

    return _build_topology_local_physical_networks(template, confirmation=False)


def build_topology_local_confirmation_physical_networks(
    template: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return seven separately parameterized confirmation truths."""

    return _build_topology_local_physical_networks(template, confirmation=True)


__all__ = [
    "build_confirmation_physical_networks",
    "build_development_physical_networks",
    "build_v2_confirmation_physical_networks",
    "build_v3_confirmation_physical_networks",
    "build_v4_confirmation_physical_networks",
    "build_topology_local_confirmation_physical_networks",
    "build_topology_local_development_physical_networks",
]
