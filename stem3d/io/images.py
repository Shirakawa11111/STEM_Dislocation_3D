"""Reading tilt-series frames for figures, previews and the desktop window."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_display_image(path: str | Path) -> np.ndarray | None:
    """Read a frame as an 8-bit greyscale image for display; ``None`` if unreadable.

    8- and 16-bit unsigned frames are converted by OpenCV's greyscale reader.
    Other frames, such as floating-point TIFFs, which that reader cannot
    convert, are stretched linearly from their value range to 0-255. The
    reconstruction itself reads the stored values.
    """
    stored = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if stored is None:
        return None
    if stored.dtype in (np.uint8, np.uint16):
        converted = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if converted is not None:
            return converted
    values = np.asarray(stored, dtype=np.float64)
    if values.ndim == 3:
        values = (
            values[..., :3] @ np.array([0.114, 0.587, 0.299])  # OpenCV order: BGR
            if values.shape[2] >= 3
            else values[..., 0]
        )
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape, dtype=np.uint8)
    low, high = values[finite].min(), values[finite].max()
    scaled = (np.where(finite, values, low) - low) / max(high - low, 1e-300)
    return np.round(scaled * 255).astype(np.uint8)
