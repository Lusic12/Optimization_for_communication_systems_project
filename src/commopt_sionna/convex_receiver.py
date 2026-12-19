"""Box-constrained nominal and worst-case MIMO detection using CVXPY."""
import cvxpy as cp
import numpy as np


class ConvexReceiver:
    """Solve min (||y-Hx|| + eps||x||)^2 + lambda||x||^2 over a QAM box.

    The uncertainty set is {Delta: ||Delta||_F <= eps}. All quantities must
    have the same channel scaling. This is an oracle/reference CPU solver.
    """
    def __init__(self, num_rx: int, num_tx: int, bound: float = 1 / np.sqrt(2)):
        if num_rx < 1 or num_tx < 1 or bound <= 0:
            raise ValueError("Antenna counts and bound must be positive")
        self.h = cp.Parameter((num_rx, num_tx), complex=True)
        self.y = cp.Parameter(num_rx, complex=True)
        self.epsilon = cp.Parameter(nonneg=True)
        self.sqrt_reg = cp.Parameter(nonneg=True)
        self.x = cp.Variable(num_tx, complex=True)
        residual = cp.norm(self.y - self.h @ self.x, 2)
        objective = cp.square(residual + self.epsilon * cp.norm(self.x, 2))
        objective += cp.sum_squares(self.sqrt_reg * self.x)
        constraints = [cp.real(self.x) <= bound, cp.real(self.x) >= -bound,
                       cp.imag(self.x) <= bound, cp.imag(self.x) >= -bound]
        self.problem = cp.Problem(cp.Minimize(objective), constraints)

    def solve(self, y, h, epsilon: float, regularization: float):
        h, y = np.asarray(h), np.asarray(y)
        if h.shape != self.h.shape or y.shape != self.y.shape:
            raise ValueError("Incorrect H or y shape")
        if not np.isfinite(h).all() or not np.isfinite(y).all():
            raise ValueError("H and y must be finite")
        if not np.isfinite(epsilon) or not np.isfinite(regularization) or min(epsilon, regularization) < 0:
            raise ValueError("epsilon and regularization must be finite and nonnegative")
        self.h.value, self.y.value = h, y
        self.epsilon.value, self.sqrt_reg.value = epsilon, np.sqrt(regularization)
        self.problem.solve(solver=cp.CLARABEL, warm_start=True,
                           tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7)
        if self.problem.status != cp.OPTIMAL or self.x.value is None:
            raise RuntimeError(f"Convex solver failed: {self.problem.status}")
        return np.array(self.x.value, copy=True)
