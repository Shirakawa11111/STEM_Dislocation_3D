"""Unit-invariant validation and factorization of measurement covariances."""

import numpy as np


def covariance_square_root(matrix):
    covariance = np.asarray(matrix, dtype=float)
    if (
        covariance.ndim != 2
        or covariance.shape[0] != covariance.shape[1]
        or not len(covariance)
        or not np.isfinite(covariance).all()
    ):
        raise ValueError("covariance must be a finite nonempty square matrix")
    diagonal = np.diag(covariance)
    if np.any(diagonal < 0):
        raise ValueError("covariance has a negative variance")
    positive = diagonal > 0
    if np.any(covariance[~positive] != 0) or np.any(covariance[:, ~positive] != 0):
        raise ValueError(
            "a zero-variance parameter cannot have nonzero cross-covariance"
        )
    factor = np.zeros_like(covariance)
    if not positive.any():
        return factor
    standard = np.sqrt(diagonal[positive])
    correlation = (
        covariance[np.ix_(positive, positive)] / standard[:, None] / standard[None, :]
    )
    if not np.allclose(correlation, correlation.T, atol=1e-12, rtol=1e-12):
        raise ValueError("covariance is not symmetric in standardized units")
    values, vectors = np.linalg.eigh((correlation + correlation.T) / 2)
    tolerance = (
        100
        * np.finfo(float).eps
        * len(values)
        * max(1.0, float(np.max(np.abs(values))))
    )
    if values.min() < -tolerance:
        raise ValueError(
            "covariance is not positive semidefinite in standardized units"
        )
    factor[np.ix_(positive, positive)] = (
        standard[:, None] * vectors * np.sqrt(np.maximum(values, 0))[None, :]
    )
    return factor
