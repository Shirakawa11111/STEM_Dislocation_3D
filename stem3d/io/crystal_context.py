"""Display-only transform from reference reconstruction coordinates to crystal axes.

It does not perform physical calibration or slip-system/Burgers-vector
inference.
"""

import json
from pathlib import Path

import numpy as np


def load_display_context(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("schema") != "crystal-display-context-v1":
        raise ValueError("Expected a crystal-display-context-v1 file")
    context = record["context"]
    rotation = np.asarray(context["rotation_reference_to_crystal"], dtype=float)
    origin = np.asarray(context["origin_reference_px"], dtype=float)
    if rotation.shape != (3, 3) or origin.shape != (3,):
        raise ValueError("Invalid display transform dimensions")
    if not np.isfinite(rotation).all() or not np.isfinite(origin).all():
        raise ValueError("Display transform contains non-finite values")
    if not np.allclose(
        rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0
    ) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-10):
        raise ValueError("Display rotation must be a proper orthogonal matrix")
    if (
        context.get("certified_orientation") is not False
        or context.get("tilt_sign_resolved") is not False
        or context.get("units") != "reference pixels"
    ):
        raise ValueError(
            "Display context must be an uncertified orientation in reference-pixel units"
        )
    return context


def reference_to_crystal(points, context):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite N by 3 coordinates")
    return (points - np.asarray(context["origin_reference_px"])) @ np.asarray(
        context["rotation_reference_to_crystal"]
    ).T


def crystal_to_reference(points, context):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite N by 3 coordinates")
    return points @ np.asarray(context["rotation_reference_to_crystal"]) + np.asarray(
        context["origin_reference_px"]
    )
