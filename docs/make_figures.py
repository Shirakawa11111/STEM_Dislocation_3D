"""Draw the workflow overview figure used in the README from a finished Mo run.

usage: python docs/make_figures.py RUN_DIR [--output docs/figures/workflow_overview.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

from stem3d.core.curves.image_routes import route_responses
from stem3d.resources import DEMO_IMAGES, DEMO_SESSION
from stem3d.workflows.mo_visualization import report_data

ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "C01": "#287fc0",
    "C02": "#cc7933",
    "C03_lower": "#349b70",
    "C03_upper": "#c85b8f",
    "C04": "#8b68bf",
    "C05_right": "#239c9c",
    "C06": "#cbb343",
}
COMPARISONS = {
    "open_closed": ("C03_upper: open vs closed", ("open", "closed")),
    "missing_continuation": (
        "C03_lower: continuation vs separate segments",
        ("continuation", "separate segments"),
    ),
    "independent_shared": (
        "C03_lower + C03_upper: independent vs shared node",
        ("independent crossing", "shared node"),
    ),
}
REFERENCE_VIEW = 3
PREDICTION_VIEW = 7


def gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def label(ax, letter: str, title: str) -> None:
    ax.set_title(
        f"({letter}) {title}", loc="left", fontsize=10, fontweight="bold", pad=6
    )


def image_axes(ax, image) -> None:
    ax.imshow(image, cmap="gray", interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def polyline(ax, points, **style) -> None:
    points = np.asarray(points, float)
    if len(points) >= 2:
        ax.plot(points[:, 0], points[:, 1], **style)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--images", type=Path, default=DEMO_IMAGES)
    parser.add_argument(
        "--session",
        type=Path,
        default=DEMO_SESSION,
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "docs/figures/workflow_overview.png"
    )
    args = parser.parse_args()

    data, _ = report_data(args.run)
    views = {v["id"]: v for v in data["views"]}
    images = {i: gray(args.images / v["file"]) for i, v in views.items()}
    config = json.loads(args.session.read_text(encoding="utf-8"))["image_routes"][
        "image_evidence_config"
    ]

    plt.rcParams.update(
        {"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.linewidth": 0.6}
    )
    fig = plt.figure(figsize=(12.0, 10.4), dpi=150)
    grid = fig.add_gridspec(
        3,
        3,
        height_ratios=[0.42, 1, 1],
        hspace=0.2,
        wspace=0.1,
        left=0.02,
        right=0.985,
        top=0.965,
        bottom=0.05,
    )

    # (a) input tilt series
    cell = GridSpecFromSubplotSpec(1, 8, subplot_spec=grid[0, :], wspace=0.05)
    for k, view_id in enumerate(sorted(views)):
        ax = fig.add_subplot(cell[k])
        image_axes(
            ax, cv2.resize(images[view_id], (256, 256), interpolation=cv2.INTER_AREA)
        )
        ax.set_xlabel(f"{views[view_id]['tilt_deg']:+.0f}°", fontsize=8, labelpad=2)
        if k == 0:
            label(ax, "a", "Input: eight-view tilt series")

    # (b) line response in the reference view
    ax = fig.add_subplot(grid[1, 0])
    ridge, dark = route_responses(images[REFERENCE_VIEW], config)
    ax.imshow(
        np.maximum(ridge, 0.65 * dark),
        cmap="magma",
        vmin=0,
        vmax=1,
        interpolation="lanczos",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    label(ax, "b", "Line response (0° view)")

    # (c) candidate routes and joint source assignment
    ax = fig.add_subplot(grid[1, 1])
    image_axes(ax, images[REFERENCE_VIEW])
    for obj in data["objects"]:
        frame = obj["frames"].get(str(REFERENCE_VIEW), {})
        for points in frame.get("selected", []):
            polyline(
                ax,
                points,
                color=COLORS[obj["id"]],
                lw=2.4,
                alpha=0.8,
                solid_capstyle="round",
            )
        for points in frame.get("candidates", []):
            polyline(ax, points, color="black", lw=0.6, ls=(0, (3, 1.5)))
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                color="black",
                lw=0.6,
                ls=(0, (3, 1.5)),
                label="candidate routes",
            ),
            Line2D(
                [], [], color=COLORS["C01"], lw=2.4, alpha=0.8, label="assigned sources"
            ),
        ],
        loc="lower right",
        fontsize=7,
        frameon=True,
        facecolor="white",
        edgecolor="none",
    )
    label(ax, "c", "Joint source assignment (0° view)")

    # (d) reconstructed curves
    ax = fig.add_subplot(grid[1, 2], projection="3d")
    for obj in data["objects"]:
        for segment in obj["supported_segments"]:
            p = np.asarray(segment, float)
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=COLORS[obj["id"]], lw=1.8)
        for segment in obj["unknown_segments"]:
            p = np.asarray(segment, float)
            ax.plot(
                p[:, 0],
                p[:, 1],
                p[:, 2],
                color=COLORS[obj["id"]],
                lw=1.2,
                ls=(0, (2, 1.5)),
            )
        p = np.asarray(obj["curve"], float)
        ax.text(
            *p[np.argmax(p[:, 2])],
            f"  {obj['id']}",
            fontsize=7,
            color=COLORS[obj["id"]],
            va="bottom",
        )
    points = np.concatenate([np.asarray(o["curve"], float) for o in data["objects"]])
    ax.set_box_aspect(np.ptp(points, axis=0))
    ax.invert_yaxis()
    ax.view_init(elev=24, azim=-62)
    ax.set_xlabel("X (px)", labelpad=-2)
    ax.set_ylabel("Y (px)", labelpad=-2)
    ax.set_zlabel("Z (px)", labelpad=-4)
    ax.tick_params(labelsize=6, pad=-1)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.97, 0.97, 0.97))
        axis.pane.set_edgecolor((0.8, 0.8, 0.8))
    ax.set_title(
        "(d) Continuous 3D curves", loc="left", fontsize=10, fontweight="bold", pad=0
    )
    ax.legend(
        handles=[
            Line2D([], [], color="0.3", lw=1.8, label="supported"),
            Line2D(
                [],
                [],
                color="0.3",
                lw=1.2,
                ls=(0, (2, 1.5)),
                label="unresolved extension",
            ),
        ],
        loc="upper left",
        fontsize=7,
        frameon=False,
    )

    # (e) projection of the 3D curves into the +8° view
    ax = fig.add_subplot(grid[2, 0])
    image_axes(ax, images[PREDICTION_VIEW])
    for obj in data["objects"]:
        frame = obj["frames"].get(str(PREDICTION_VIEW), {})
        for points in frame.get("visible", []):
            polyline(
                ax,
                points,
                color=COLORS[obj["id"]],
                lw=3.2,
                alpha=0.55,
                solid_capstyle="round",
            )
        polyline(ax, frame.get("projection", []), color="black", lw=0.8)
    ax.legend(
        handles=[
            Line2D(
                [], [], color=COLORS["C01"], lw=3.2, alpha=0.55, label="image sources"
            ),
            Line2D([], [], color="black", lw=0.8, label="projected 3D curve"),
        ],
        loc="lower right",
        fontsize=7,
        frameon=True,
        facecolor="white",
        edgecolor="none",
    )
    label(
        ax, "e", f"Projection into the {views[PREDICTION_VIEW]['tilt_deg']:+.0f}° view"
    )

    # (f) leave-one-view-out comparison of connectivity hypotheses
    holder = fig.add_subplot(grid[2, 1:])
    holder.axis("off")
    label(holder, "f", "Leave-one-view-out comparison")
    cell = GridSpecFromSubplotSpec(
        4, 1, subplot_spec=grid[2, 1:], height_ratios=[0.08, 1, 1, 1], hspace=0.62
    )
    comparisons = {c["id"]: c for c in data["comparisons"]}
    for k, (cid, (title, names)) in enumerate(COMPARISONS.items()):
        ax = fig.add_subplot(cell[k + 1])
        for series, name, color in zip(
            comparisons[cid]["series"], names, ("#0f7c8c", "#b03a48")
        ):
            ax.plot(
                range(len(series["values"])),
                series["values"],
                marker="o",
                ms=2.5,
                lw=1.1,
                color=color,
                label=name,
            )
        ax.set_title(title, fontsize=7.5, loc="left", pad=2)
        ax.set_xticks(range(len(views)))
        ax.tick_params(labelsize=6.5, length=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(
            fontsize=6.5, frameon=False, loc="upper right", ncol=2, handlelength=1.2
        )
        ax.set_ylim(0, max(max(s["values"]) for s in comparisons[cid]["series"]) * 1.35)
        if k == 1:
            ax.set_ylabel("held-out source RMSE (px)", fontsize=7)
        if k == 2:
            ax.set_xlabel("held-out view", fontsize=7, labelpad=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, facecolor="white")
    print(args.output)


if __name__ == "__main__":
    main()
