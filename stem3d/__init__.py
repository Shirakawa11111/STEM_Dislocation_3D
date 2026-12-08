"""STEM Dislocation 3D — core reconstruction library.

Quick start::

    import cv2, stem3d
    result = stem3d.reconstruct_pair(cv2.imread("left.jpg"),
                                     cv2.imread("right.jpg"), tilt_deg=10.0)
"""

import os

# Single-threaded BLAS keeps results independent of the machine's core count;
# parallel work runs in separate processes instead (see stem3d.parallel).
# Settings already present in the environment are respected.
BLAS_THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
for _name in BLAS_THREAD_VARIABLES:
    os.environ.setdefault(_name, "1")

from stem3d._version import __version__  # noqa: E402,F401
from stem3d.pipeline import PairResult, reconstruct_pair  # noqa: E402,F401
