"""Analytic regression for the direct real cone embedding."""

import numpy as np

from commopt_sionna.conic_receiver import solve_box_minimax


def test_direct_cones_respect_box_interior_and_zero_stationarity():
    y = np.array([[0.4j], [2j], [2j]])
    a = np.array([[[1.]], [[1.]], [[0.25]]])
    lam, radius = 0.25, 0.25
    estimates, zero, fallback = solve_box_minimax(y, a, lam, radius)
    interior = 0.4 * (1 - radius) / ((1 - radius)**2 + lam)
    np.testing.assert_allclose(estimates[:, 0], [1j * interior, 1j / np.sqrt(2), 0j],
                               atol=2e-5, rtol=0)
    np.testing.assert_array_equal(zero, [False, False, True])
    assert fallback == 0
