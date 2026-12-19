"""Isolated CVXPY worker: private CLI used by robust_subprocess."""
import os
import sys
import resource

# A failed native library should not leave a multi-gigabyte core file behind.
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

import numpy as np

from .convex_receiver import ConvexReceiver


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m commopt_sionna.robust_worker INPUT.npz OUTPUT.npz")
    with np.load(sys.argv[1], allow_pickle=False) as data:
        y, h, nv = data["y"], data["h"], data["nv"]
        epsilon = float(data["epsilon"])
    solver = ConvexReceiver(h.shape[-2], h.shape[-1])
    z = np.stack([solver.solve(y[i], h[i], epsilon, float(nv[i])) for i in range(len(y))])
    temporary = sys.argv[2] + ".tmp.npz"
    np.savez(temporary, z=z)
    os.replace(temporary, sys.argv[2])


if __name__ == "__main__":
    main()
