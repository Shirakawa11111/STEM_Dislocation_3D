import numpy as np
import pytest

from stem3d.core.geometry import (
    project_ortho,
    rotation_matrix_from_axis,
    triangulate_two_view,
)


@pytest.mark.parametrize("theta", [0.0, 0.3, -1.2])
def test_rotation_is_proper_orthogonal(theta):
    rotation = rotation_matrix_from_axis(np.array([0.3, 0.8, 0.1]), theta)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-6)


def test_two_view_triangulation_recovers_depth():
    rng = np.random.default_rng(0)
    points = rng.uniform([-50, -50, -20], [50, 50, 20], size=(40, 3))
    view1 = project_ortho(points, 0.0)
    view2 = project_ortho(points, 12.0)
    matches = [(i, i) for i in range(len(points))]
    recovered = np.asarray(triangulate_two_view(view1, view2, matches, 12.0)).T
    np.testing.assert_allclose(recovered[:, 2], points[:, 2], atol=1e-2)
