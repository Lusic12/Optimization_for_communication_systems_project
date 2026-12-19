"""Batch reference solves for the QPSK box minimax problem via two SOCs."""

import math

import clarabel
import numpy as np
from scipy import sparse

from .robust_subprocess import solve_robust_batch


def solve_box_minimax(y, a, regularization, radius):
    """Solve the robust detector for each observation, with an exact zero test.

    Real variables are [Re(z), Im(z), t, s]. The two cones impose
    t >= ||y - Az|| and s >= ||z||. The quadratic objective is
    (t + radius*s)**2 + regularization*||z||**2.
    """
    y, a = np.asarray(y), np.asarray(a)
    if (a.ndim != 3 or y.shape != a.shape[:2] or min(a.shape) == 0
            or not np.isfinite(y).all() or not np.isfinite(a).all()
            or not math.isfinite(regularization) or regularization <= 0
            or not math.isfinite(radius) or radius <= 0):
        raise ValueError("Invalid batch, regularization, or positive radius")

    count, nr, nt = a.shape
    n = 2 * nt
    eye = np.eye(n)
    bound = 1 / math.sqrt(2)
    hessian = np.diag([2 * regularization] * n + [2., 2 * radius**2])
    hessian[n, n + 1] = 2 * radius
    hessian = sparse.csc_matrix(hessian)
    linear = np.zeros(n + 2)
    matrix = np.zeros((3 * n + 2 * nr + 2, n + 2))
    matrix[:n, :n] = eye
    matrix[n:2 * n, :n] = -eye
    matrix[2 * n, n] = -1
    matrix[2 * n + 1 + 2 * nr, n + 1] = -1
    matrix[-n:, :n] = -eye
    observation_rows = slice(2 * n + 1, 2 * n + 1 + 2 * nr)
    rhs = np.zeros(len(matrix))
    rhs[:2 * n] = bound
    cones = [clarabel.NonnegativeConeT(2 * n), clarabel.SecondOrderConeT(2 * nr + 1),
             clarabel.SecondOrderConeT(n + 1)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-8

    ahy = (a.conj().swapaxes(-1, -2) @ y[..., None])[..., 0]
    exact_zero = np.linalg.norm(ahy, axis=-1) <= radius * np.linalg.norm(y, axis=-1)
    estimate = np.zeros((count, nt), dtype=np.complex128)
    retry = []
    for index in np.flatnonzero(~exact_zero):
        real, imag = a[index].real, a[index].imag
        matrix[observation_rows, :n] = np.block([[real, -imag], [imag, real]])
        rhs[observation_rows] = np.concatenate([y[index].real, y[index].imag])
        solver = clarabel.DefaultSolver(
            hessian, linear, sparse.csc_matrix(matrix), rhs, cones, settings,
        )
        solution = solver.solve()
        if solution.status not in (clarabel.SolverStatus.Solved,
                                   clarabel.SolverStatus.AlmostSolved):
            retry.append(index)
            continue
        vector = np.asarray(solution.x[:n])
        if not np.isfinite(vector).all() or np.max(np.abs(vector)) > bound + 2e-6:
            retry.append(index)
            continue
        vector = np.clip(vector, -bound, bound)
        estimate[index] = vector[:nt] + 1j * vector[nt:]
    if retry:
        estimate[retry] = solve_robust_batch(
            y[retry], a[retry], np.full(len(retry), regularization), radius,
        )
    return estimate, exact_zero, len(retry)
