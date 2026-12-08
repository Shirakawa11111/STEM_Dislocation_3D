"""Central visual tokens and dark scientific-canvas styling for STEM3D."""

from __future__ import annotations

from typing import Any

COLORS = {
    "canvas": "#0F1318",
    "surface": "#161B22",
    "surface_alt": "#212832",
    "surface_elevated": "#2A3340",
    "border": "#354152",
    "text": "#EDF2F7",
    "muted": "#9AA7B8",
    "primary": "#2F81F7",
    "primary_hover": "#1F6FEB",
    "accent": "#22B8CF",
    "success": "#2EA043",
    "warning": "#D29922",
    "error": "#F85149",
    "focus": "#79C0FF",
    "grid": "#2A3442",
    "pane_3d": (0.095, 0.118, 0.150, 0.92),
}

STATUS_BADGE_COLORS = {
    "PASS": "#162A22",
    "PARTIAL": "#282419",
    "AMBIGUOUS": "#2A221B",
    "UNSTABLE": "#2B1C22",
    "INSUFFICIENT_EVIDENCE": "#1E242E",
    "NOT_ASSESSED": "#1A2029",
    "UNKNOWN": "#1A2029",
    "NUMERICAL_FAILURE": "#351A20",
}

SPACING = {"xs": 4, "sm": 8, "md": 16, "lg": 24}
RADIUS = 7


def style_dark_figure(fig: Any) -> None:
    """Apply cohesive dark scientific-studio styling to a Matplotlib ``Figure``."""
    fig.patch.set_facecolor(COLORS["surface"])


def style_dark_2d_axes(ax: Any) -> None:
    """Style a 2-D STEM image axis to blend seamlessly into the dark workstation."""
    ax.set_facecolor(COLORS["canvas"])
    ax.title.set_color(COLORS["text"])
    ax.xaxis.label.set_color(COLORS["muted"])
    ax.yaxis.label.set_color(COLORS["muted"])
    ax.tick_params(colors=COLORS["muted"], labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(COLORS["border"])


def style_dark_3d_axes(ax: Any) -> None:
    """Style a Matplotlib 3-D axis with dark translucent panes and crisp slate gridlines."""
    ax.set_facecolor(COLORS["surface"])
    ax.title.set_color(COLORS["text"])
    ax.xaxis.label.set_color(COLORS["muted"])
    ax.yaxis.label.set_color(COLORS["muted"])
    ax.zaxis.label.set_color(COLORS["muted"])
    ax.tick_params(axis="x", colors=COLORS["muted"], labelsize=8.5)
    ax.tick_params(axis="y", colors=COLORS["muted"], labelsize=8.5)
    ax.tick_params(axis="z", colors=COLORS["muted"], labelsize=8.5)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.pane.set_facecolor(COLORS["pane_3d"])
            axis.pane.set_edgecolor(COLORS["border"])
            axis._axinfo["grid"]["color"] = COLORS["grid"]
            axis._axinfo["grid"]["linewidth"] = 0.6
        except Exception:
            pass


__all__ = [
    "COLORS",
    "RADIUS",
    "SPACING",
    "STATUS_BADGE_COLORS",
    "style_dark_2d_axes",
    "style_dark_3d_axes",
    "style_dark_figure",
]
