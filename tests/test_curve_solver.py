import numpy as np
import pytest
from scipy.spatial import cKDTree

from stem3d.core.curves.continuous_curve_graph import (
    EdgeObservation,
    EdgeSpec,
    GraphSpec,
    GraphViewSpec,
    NodeSpec,
    evaluate_edge,
    fit_continuous_curve_graph,
    monotone_correspondence,
    project_points,
    spline_basis,
)

TRUE_CONTROLS = np.array(
    [[0, 0, 0], [30, 20, 15], [60, 10, -10], [90, 40, 5], [120, 35, 20], [150, 60, 0]],
    dtype=float,
)


@pytest.mark.parametrize("periodic", [False, True])
def test_spline_basis_is_a_partition_of_unity(periodic):
    basis = spline_basis(np.linspace(0, 1, 50, endpoint=not periodic), 7, periodic)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, atol=1e-12)


def test_periodic_curve_is_closed():
    controls = np.random.default_rng(1).normal(size=(6, 3))
    np.testing.assert_allclose(
        evaluate_edge(controls, 0.0, periodic=True),
        evaluate_edge(controls, 1.0, periodic=True),
        atol=1e-12,
    )


def test_correspondence_is_strictly_monotone():
    observed = np.c_[np.linspace(0, 100, 80), np.sin(np.linspace(0, 3, 80)) * 10]
    predicted = observed[::4] + 0.3
    result = monotone_correspondence(predicted, observed)
    assert np.all(np.diff(result.observed_indices) > 0)


def _synthetic_graph(tilts):
    views = {i: GraphViewSpec(i, tilt) for i, tilt in enumerate(tilts)}
    reference = int(np.argmin(np.abs(tilts)))
    curve = evaluate_edge(TRUE_CONTROLS, np.linspace(0, 1, 200))
    observations = {
        i: EdgeObservation(project_points(curve, view, tilts[reference]))
        for i, view in views.items()
    }
    edge = EdgeSpec("E", "a", "b", observations, n_control_points=6)
    return GraphSpec(views, {"a": NodeSpec("a"), "b": NodeSpec("b")}, [edge], reference)


def test_solver_recovers_a_known_curve():
    # Noise-free projections into five views; the regularised fit stays within
    # a few pixels of the true curve (about 1.6 px median on this example).
    graph = _synthetic_graph(np.array([-30.0, -15.0, 0.0, 15.0, 30.0]))
    fit = fit_continuous_curve_graph(graph, calibrate=False)
    assert fit.status == "ok"
    truth = evaluate_edge(TRUE_CONTROLS, np.linspace(0, 1, 400))
    fitted = evaluate_edge(fit.edge_control_points["E"], np.linspace(0, 1, 400))
    distance = cKDTree(truth).query(fitted)[0]
    assert np.median(distance) < 2.5
    assert distance.max() < 5.0
