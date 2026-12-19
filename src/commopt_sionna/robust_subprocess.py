"""Run the CVXPY reference solver in bounded, crash-isolated batches.

Retries after worker crashes preserve inputs; no missing result is substituted.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def solve_robust_batch(y, h, nv, epsilon, *, chunk_size=128, max_attempts=4,
                       timeout=300):
    """Return [N, Tx] solutions; raise on invalid input or repeated worker failure.

    Each attempt launches a fresh interpreter. Worker process startup and IPC are
    included in caller wall time; this is not an isolated solver benchmark.
    """
    y, h, nv = np.asarray(y), np.asarray(h), np.asarray(nv)
    if (h.ndim != 3 or y.shape != h.shape[:2] or nv.shape != (len(h),)
            or not len(h) or not np.isfinite(y).all() or not np.isfinite(h).all()
            or not np.isfinite(nv).all() or (nv < 0).any()
            or not np.isfinite(epsilon) or epsilon < 0):
        raise ValueError("invalid y, H, noise variance, or epsilon")
    if chunk_size < 1 or max_attempts < 1 or timeout <= 0:
        raise ValueError("invalid worker retry, chunk, or timeout setting")
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    solutions = []
    with tempfile.TemporaryDirectory(prefix="sionna_robust_") as work:
        input_path, output_path = Path(work) / "in.npz", Path(work) / "out.npz"
        for first in range(0, len(y), chunk_size):
            last = min(first + chunk_size, len(y))
            np.savez(input_path, y=y[first:last], h=h[first:last], nv=nv[first:last],
                     epsilon=epsilon)
            error = ""
            for attempt in range(max_attempts):
                output_path.unlink(missing_ok=True)
                try:
                    p = subprocess.run([sys.executable, "-X", "faulthandler", "-m",
                                        "commopt_sionna.robust_worker", str(input_path),
                                        str(output_path)], env=env, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       timeout=timeout, check=False)
                    if p.returncode != 0:
                        error = f"exit {p.returncode}: {p.stderr[-3000:]}"
                        print(f"robust worker samples [{first}:{last}] attempt "
                              f"{attempt + 1}/{max_attempts} exited {p.returncode}",
                              file=sys.stderr, flush=True)
                        continue
                    with np.load(output_path, allow_pickle=False) as f:
                        z = f["z"].copy()
                    if z.shape != (last-first, h.shape[-1]) or not np.isfinite(z).all():
                        raise ValueError("worker returned invalid estimate array")
                    solutions.append(z)
                    break
                except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
                    error = str(exc)
                    print(f"robust worker samples [{first}:{last}] attempt "
                          f"{attempt + 1}/{max_attempts} failed: {error}",
                          file=sys.stderr, flush=True)
            else:
                raise RuntimeError(f"robust solver failed after {max_attempts} attempts for "
                                   f"samples [{first}:{last}]: {error}")
    return np.concatenate(solutions, axis=0)
