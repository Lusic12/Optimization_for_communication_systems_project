import numpy as np
import pytest

cp = pytest.importorskip("cvxpy", reason="Install requirements-rt.txt for convex receiver tests")
from commopt_sionna.convex_receiver import ConvexReceiver


def test_nominal_matches_independent_qp_and_respects_box():
    rng = np.random.default_rng(8)
    h = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    y = rng.normal(size=4) + 1j * rng.normal(size=4)
    bound, reg = 1 / np.sqrt(2), 0.2
    result = ConvexReceiver(4, 2).solve(y, h, 0, reg)
    x = cp.Variable(2, complex=True)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(h @ x - y) + reg * cp.sum_squares(x)),
                         [cp.abs(cp.real(x)) <= bound, cp.abs(cp.imag(x)) <= bound])
    problem.solve(solver=cp.CLARABEL)
    np.testing.assert_allclose(result, x.value, atol=3e-5)
    assert np.max(np.abs(result.real)) <= bound + 1e-6
    assert np.max(np.abs(result.imag)) <= bound + 1e-6


def test_worst_case_residual_formula_is_attainable():
    h = np.array([[1 + 1j, 0.3], [-0.2j, 0.7 - 0.1j]])
    x = np.array([0.5 + 0.2j, -0.3j])
    y = np.array([0.2 - 0.4j, 0.1 + 0.3j])
    eps = 0.3
    residual = y - h @ x
    delta = -eps * np.outer(residual / np.linalg.norm(residual), x.conj() / np.linalg.norm(x))
    assert np.linalg.norm(delta) == pytest.approx(eps)
    assert np.linalg.norm(y - (h + delta) @ x) == pytest.approx(
        np.linalg.norm(residual) + eps * np.linalg.norm(x))


def test_receiver_rejects_invalid_parameters():
    receiver = ConvexReceiver(4, 2)
    with pytest.raises(ValueError):
        receiver.solve(np.zeros(4), np.zeros((4, 2)), -1, 0.1)


def test_zero_uncertainty_is_nominal():
    h = np.array([[1, 0.5j], [0.3j, 1], [1 - 1j, -0.2], [0.1, 0.4j]])
    y = np.array([1 + 0.1j, -0.3j, 0.2 + 0.1j, 0.1])
    receiver = ConvexReceiver(4, 2)
    first = receiver.solve(y, h, 0.2, 0.1)
    nominal = receiver.solve(y, h, 0.0, 0.1)
    fresh_nominal = ConvexReceiver(4, 2).solve(y, h, 0.0, 0.1)
    assert np.isfinite(first).all()
    np.testing.assert_allclose(nominal, fresh_nominal, atol=1e-6)
