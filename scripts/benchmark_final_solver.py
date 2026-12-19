#!/usr/bin/env python3
"""Repeat CPU inference on one fixed, pre-generated Rayleigh batch."""

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sionna.phy.ofdm import ResourceGrid

from run_final_study import DEFAULT_OUTPUT
from run_canonical_receiver import pgd_until_converged, radius95, robust_with_exact_zero, write_csv
from run_pilot_ofdm import exhaustive, generate_batch
from commopt_sionna.conic_receiver import solve_box_minimax


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    grid = ResourceGrid(num_ofdm_symbols=14, fft_size=16, subcarrier_spacing=30000,
                        num_tx=1, num_streams_per_tx=2, device="cpu")
    y, a, *_ = generate_batch("rayleigh", 10, 2, grid, "cpu", 873501,
                              amplitude=math.sqrt(.5), pilot_amplitude=1.)
    y = y.reshape(-1, 4).to(torch.complex128)
    a = a.reshape(-1, 4, 2).to(torch.complex128)
    nv = .1
    eps = radius95(nv)
    identity = torch.eye(2)
    methods = {
        "lmmse": lambda: torch.linalg.solve(a.mH @ a + nv * identity, a.mH @ y[..., None]),
        "box_pgd": lambda: pgd_until_converged(y, a, nv),
        "ml16": lambda: exhaustive(y, a),
        "robust_direct": lambda: solve_box_minimax(y.numpy(), a.numpy(), nv, eps),
        "robust_cvxpy_worker": lambda: robust_with_exact_zero(y.numpy(), a.numpy(), nv, eps),
    }
    repetitions = 7
    rows = []
    for method, run in methods.items():
        run()
        for repeat in range(repetitions):
            start = time.perf_counter_ns()
            run()
            ms = (time.perf_counter_ns() - start) / 1e6
            rows.append(dict(method=method, repeat=repeat + 1, vectors=len(y), milliseconds=ms))
    write_csv(args.results / "benchmark_runs.csv", rows)
    report = {}
    for method in methods:
        ms = np.array([row["milliseconds"] for row in rows if row["method"] == method])
        report[method] = dict(median_ms=float(np.median(ms)), min_ms=float(ms.min()),
                              max_ms=float(ms.max()))
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    meta = dict(platform=platform.platform(), cpu=cpu, torch_threads=1,
                channel="Rayleigh 10 dB", vectors=len(y), repetitions=repetitions,
                methods=report, worker_note="CVXPY worker time includes startup, IPC and solver.",
                scope="Single CPU batch. Excludes PHY/LS and post-solve hard decisions.")
    (args.results / "benchmark.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
