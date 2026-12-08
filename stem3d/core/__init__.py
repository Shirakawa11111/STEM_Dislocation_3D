"""Algorithm core: geometry, preprocessing, matching, metrics."""

from stem3d.core.geometry import (  # noqa: F401
    project_ortho,
    rotation_matrix_from_axis,
    tilt_rotation,
    triangulate_multiview_ortho,
    triangulate_two_view,
)
from stem3d.core.preprocess import (  # noqa: F401
    denoise_gray,
    preprocess,
    prune_skeleton,
    remove_small_components,
    skeletonize_binary,
    suppress_border,
)
from stem3d.core.view_progression import (  # noqa: F401
    ViewProgressionReport,
    ViewProgressionStep,
    analyze_view_progression,
    geometry_aware_view_order,
)
