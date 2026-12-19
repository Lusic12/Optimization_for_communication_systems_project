"""The isolated reference solver must return valid and complete results."""
import subprocess

import numpy as np
import pytest

cp = pytest.importorskip("cvxpy")
from commopt_sionna import robust_subprocess


@pytest.fixture
def instances():
    rng = np.random.default_rng(843)
    h = (rng.normal(size=(4, 4, 2)) + 1j * rng.normal(size=(4, 4, 2))) / np.sqrt(2)
    y = (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) / np.sqrt(2)
    return y, h, np.array([0.1, 0.2, 0.05, 0.3])


def objective(y, h, x, eps, reg):
    return (np.linalg.norm(y - h @ x) + eps * np.linalg.norm(x)) ** 2 + reg * np.linalg.norm(x) ** 2


def test_worker_matches_independent_cvxpy_objectives(instances):
    y, h, nv = instances
    eps, bound = 0.23, 1 / np.sqrt(2)
    actual = robust_subprocess.solve_robust_batch(y, h, nv, eps, chunk_size=2)
    assert actual.shape == (4, 2)
    assert np.isfinite(actual).all()
    assert np.max(np.abs(actual.real)) <= bound + 1e-6
    assert np.max(np.abs(actual.imag)) <= bound + 1e-6
    for i in range(len(y)):
        x = cp.Variable(2, complex=True)
        residual = cp.norm(y[i] - h[i] @ x, 2)
        problem = cp.Problem(
            cp.Minimize(cp.square(residual + eps * cp.norm(x, 2)) + nv[i] * cp.sum_squares(x)),
            [cp.abs(cp.real(x)) <= bound, cp.abs(cp.imag(x)) <= bound],
        )
        problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7)
        assert problem.status == cp.OPTIMAL
        assert objective(y[i], h[i], actual[i], eps, nv[i]) == pytest.approx(problem.value, abs=2e-6, rel=2e-6)


def test_crashed_worker_retries_same_batch(monkeypatch, instances):
    y, h, nv = instances
    original_run = subprocess.run
    seen_commands = []

    def fail_once(*args, **kwargs):
        seen_commands.append(args[0])
        if len(seen_commands) == 1:
            return subprocess.CompletedProcess(args[0], -11, "", "simulated native crash")
        return original_run(*args, **kwargs)

    monkeypatch.setattr(robust_subprocess.subprocess, "run", fail_once)
    actual = robust_subprocess.solve_robust_batch(y, h, nv, 0.23, max_attempts=2)
    assert len(seen_commands) == 2
    assert seen_commands[0] == seen_commands[1]
    assert actual.shape == (4, 2) and np.isfinite(actual).all()


def test_crashed_worker_fails_closed_after_retries(monkeypatch, instances):
    y, h, nv = instances
    calls = []

    def crash(*args, **kwargs):
        calls.append(args[0])
        return subprocess.CompletedProcess(args[0], -11, "", "simulated native crash")

    monkeypatch.setattr(robust_subprocess.subprocess, "run", crash)
    with pytest.raises(RuntimeError, match=r"failed after 3 attempts.*samples \[0:4\]"):
        robust_subprocess.solve_robust_batch(y, h, nv, 0.23, max_attempts=3)
    assert len(calls) == 3
