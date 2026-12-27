"""Paired BER and fixed-workload CPU timing for 2 to 8 QPSK streams."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from statistics import median

import numpy as np
import torch
from sionna.phy.ofdm import ResourceGrid

from analyze_paper import BOOTSTRAP_SEED, REPETITIONS, contrasts
from run_canonical_receiver import objective, pgd_until_converged, project, radius95, write_csv
from run_final_study import ROOT, components, frame_sum
from run_pilot_ofdm import generate_batch
from commopt_sionna.conic_receiver import solve_box_minimax
from commopt_sionna.convex_receiver import ConvexReceiver

SIZES = range(2, 9)
SEEDS = range(11101, 11107)
FRAMES = 64
BATCH = 4
TONES = 16
SYMBOLS = 14
NOISE = 0.1
TRIALS = 9
METHODS = ("lmmse", "box_pgd", "robust_1", "ml")
PAIRS = (("box_pgd", "lmmse"), ("box_pgd", "ml"), ("robust_1", "box_pgd"))


def qpsk_vectors(nt):
    """All 4**nt vectors in lexicographic bit order, computed once per size."""
    index = torch.arange(4**nt)[:, None]
    bits = (index >> torch.arange(2 * nt - 1, -1, -1)) & 1
    signs = (1 - 2 * bits).double().reshape(-1, nt, 2)
    return torch.view_as_complex(signs) / math.sqrt(2)


def exhaustive_by_tone(y, a, vectors):
    """Reuse Aq over payloads sharing one pilot estimate, with bounded workspace."""
    frames, data, tones, nr = y.shape
    nt = a.shape[-1]
    channel = a.reshape(-1, nr, nt)
    samples = y.transpose(1, 2).reshape(-1, data, nr)
    best = torch.full(samples.shape[:2], math.inf, dtype=torch.float64)
    chosen = torch.zeros_like(best, dtype=torch.long)
    # The omitted ||y||² is constant over candidates. Strict updates preserve ties.
    for first in range(0, len(vectors), 2048):
        predicted = channel @ vectors[first:first + 2048].T
        power = predicted.abs().square().sum(1)
        score = power[:, None] - 2 * (samples.conj() @ predicted).real
        value, index = score.min(dim=-1)
        chosen = torch.where(value < best, first + index, chosen)
        best = torch.minimum(value, best)
    return vectors[chosen].reshape(frames, tones, data, nt).transpose(1, 2).reshape(-1, nt)


def observations(nt, grid, rng_seed):
    y, matrix, actual, _, bits, _, _ = generate_batch(
        "rayleigh", 10, BATCH, grid, "cpu", rng_seed, num_tx=nt, num_rx=2 * nt,
        amplitude=1 / math.sqrt(nt), pilot_amplitude=1.,
    )
    if not torch.equal(matrix, matrix[:, :1].expand_as(matrix)):
        raise RuntimeError("Tone-wise ML reuse requires static pilot estimates")
    return (y.to(torch.complex128), matrix[:, 0].to(torch.complex128),
            actual[:, 0].to(torch.complex128), bits.bool())


def detectors(y, a, vectors, radius):
    """All methods receive the same [frame, symbol, tone, Rx] samples."""
    nt = a.shape[-1]
    flat_y = y.reshape(-1, 2 * nt)
    flat_a = a[:, None].expand(-1, y.shape[1], -1, -1, -1).reshape(-1, 2 * nt, nt)
    identity = torch.eye(nt, dtype=a.dtype)

    def linear():
        gram = flat_a.mH @ flat_a + NOISE * identity
        return torch.linalg.solve(gram, flat_a.mH @ flat_y[..., None]).squeeze(-1)

    methods = {
        "lmmse": linear,
        "box_pgd": lambda: pgd_until_converged(flat_y, flat_a, NOISE),
        "robust_1": lambda: solve_box_minimax(flat_y.numpy(), flat_a.numpy(), NOISE, radius),
        "ml": lambda: exhaustive_by_tone(y, a, vectors),
    }
    return methods, flat_y, flat_a


def audit(y, a, estimates, radius):
    """Cross-check sampled decisions with direct residuals and CVXPY objectives."""
    nt = a.shape[-1]
    solver = ConvexReceiver(2 * nt, nt)
    largest = 0.
    indices = np.linspace(0, len(y) - 1, 8, dtype=int)
    # Independent alphabet construction and direct Euclidean-distance scoring.
    alphabet = np.array([1+1j, 1-1j, -1+1j, -1-1j]) / math.sqrt(2)
    candidates = alphabet[np.indices((4,) * nt).reshape(nt, -1)]
    for i in indices:
        distances = np.linalg.norm(y[i].numpy()[:, None] - a[i].numpy() @ candidates, axis=0)
        if not np.allclose(estimates["ml"][i].numpy(), candidates[:, distances.argmin()]):
            raise RuntimeError("ML disagrees with direct enumeration")
        for name, eps in (("box_pgd", 0.), ("robust_1", radius)):
            ref = torch.from_numpy(solver.solve(y[i].numpy(), a[i].numpy(), eps, NOISE))
            costs = objective(torch.stack([ref, estimates[name][i]]), y[i], a[i], NOISE, eps)
            largest = max(largest, float(abs(costs[0] - costs[1]) / (1 + costs[0])))
    if largest > 2e-6:
        raise RuntimeError(f"Disagreement with CVXPY: {largest}")
    return dict(ml_checks=len(indices), convex_checks=2 * len(indices), max_relative_gap=largest)


def make_grid(nt):
    return ResourceGrid(num_ofdm_symbols=SYMBOLS, fft_size=TONES, subcarrier_spacing=30000,
                        num_tx=1, num_streams_per_tx=nt, device="cpu")


@torch.no_grad()
def measure(nt, smoke):
    torch.set_num_threads(1)
    grid = make_grid(nt)
    vectors = qpsk_vectors(nt)
    radius = radius95(NOISE, nt=nt, nr=2 * nt)
    case = f"tx{nt}_rx{2*nt}"
    rows = []
    checks = {}
    seeds = SEEDS[:1] if smoke else SEEDS
    frames = BATCH if smoke else FRAMES
    for seed in seeds:
        for start in range(0, frames, BATCH):
            rng_seed = seed * 10000 + nt * 100 + start // BATCH
            y, a, truth, bits = observations(nt, grid, rng_seed)
            methods, flat_y, flat_a = detectors(y, a, vectors, radius)
            box, mapping, _, steps = methods["box_pgd"]()
            robust, zero, retries = methods["robust_1"]()
            estimates = dict(lmmse=methods["lmmse"](), box_pgd=box,
                             robust_1=torch.from_numpy(robust), ml=methods["ml"]())
            if not rows:
                checks = audit(flat_y, flat_a, estimates, radius)
            for z, baseline, eps in ((box, project(estimates["lmmse"]), 0.),
                                     (estimates["robust_1"], box, radius)):
                loss = objective(z, flat_y, flat_a, NOISE, eps)
                bound = objective(baseline, flat_y, flat_a, NOISE, eps)
                if (not torch.equal(z, project(z)) or not torch.isfinite(loss).all()
                        or torch.any(loss > bound + 2e-6 * (1 + bound))):
                    raise RuntimeError("Infeasible estimate or worse than a feasible baseline")
            zeros = zero.reshape(BATCH, -1).sum(1)
            covered = (torch.linalg.matrix_norm(truth - a) <= radius).sum(1)
            for name, z in estimates.items():
                if not torch.isfinite(z).all():
                    raise RuntimeError("Nonfinite estimate")
                errors = frame_sum((components(z) < 0) != bits.reshape(-1, nt, 2), BATCH)
                for i, count in enumerate(errors):
                    rows.append(dict(case=case, seed=seed, frame=start+i, method=name,
                                     total_bits=bits[0].numel(), bit_errors=count,
                                     zero_vectors=int(zeros[i]) if name == "robust_1" else None,
                                     covered_tones=int(covered[i]) if name == "robust_1" else None))
            checks["retries"] = checks.get("retries", 0) + retries
            checks["max_steps"] = max(checks.get("max_steps", 0), steps)
            checks["max_mapping"] = max(checks.get("max_mapping", 0.), mapping.max().item())
    print(f"{case} BER complete, {len(rows)//len(METHODS)} frames", flush=True)
    return rows, dict(case=case, channel=f"rayleigh_{nt}", nt=nt, nr=2*nt, radius=radius, **checks)


@torch.no_grad()
def benchmark(nt, smoke):
    """One warm-up and distinct held-out batches. Rotate the method order."""
    grid, vectors = make_grid(nt), qpsk_vectors(nt)
    radius = radius95(NOISE, nt=nt, nr=2 * nt)
    rows = []
    trials = 1 if smoke else TRIALS
    for trial in range(trials + 1):
        seed = 112000000 + nt * 100 + trial
        y, a, _, _ = observations(nt, grid, seed)
        # Even the largest system has six payloads after its eight pilots.
        methods, flat_y, _ = detectors(y[:, :6].contiguous(), a, vectors, radius)
        offset = trial % len(METHODS)
        for name in METHODS[offset:] + METHODS[:offset]:
            start = time.perf_counter_ns()
            output = methods[name]()
            ms = (time.perf_counter_ns() - start) / 1e6
            if trial:
                rows.append(dict(nt=nt, trial=trial, seed=seed, method=name, vectors=len(flat_y),
                                 milliseconds=ms, retries=output[2] if name == "robust_1" else 0))
            del output
    timings = {}
    for method in METHODS:
        elapsed = [r["milliseconds"] for r in rows if r["method"] == method]
        timings[method] = round(median(elapsed), 3)
    print(f"Tx={nt} median ms:", timings, flush=True)
    return rows


def run(out, args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(measure, nt, args.smoke) for nt in reversed(SIZES)]
        batches = [job.result() for job in reversed(futures)]
    frames = [row for group, _ in batches for row in group]
    cases = [case for _, case in batches]
    if args.timing_cpu is not None:
        os.sched_setaffinity(0, {args.timing_cpu})
    times = [row for nt in SIZES for row in benchmark(nt, args.smoke)]
    write_csv(out / "benchmark_runs.csv", times)
    with (out / "frame_metrics.csv.gz").open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=frames[0].keys())
                writer.writeheader()
                writer.writerows(frames)
    summary = []
    for case in cases:
        nt = case["nt"]
        for method in METHODS:
            records = [r for r in frames if r["case"] == case["case"] and r["method"] == method]
            ms = [r["milliseconds"] for r in times if r["nt"] == nt and r["method"] == method]
            errors = sum(r["bit_errors"] for r in records)
            bits = sum(r["total_bits"] for r in records)
            summary.append(dict(nt=nt, nr=2*nt, candidates=4**nt, method=method, frames=len(records),
                                total_bits=bits, bit_errors=errors, ber=errors/bits,
                                median_ms=median(ms), min_ms=min(ms), max_ms=max(ms),
                                zero_vectors=sum(r["zero_vectors"] or 0 for r in records)
                                if method == "robust_1" else None))
    write_csv(out / "summary.csv", summary)
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    targets = [(c["case"], x, y) for c in cases for x, y in PAIRS]
    config = dict(seeds=list(SEEDS)[:1] if args.smoke else list(SEEDS),
                  frames_per_seed=BATCH if args.smoke else FRAMES, batch_frames=BATCH,
                  tones=TONES, symbols=SYMBOLS, pilot_power=1., total_data_power=1., snr_db=10,
                  simulations="Rayleigh block, one independent seed stream per size",
                  timing_trials=1 if args.smoke else TRIALS, timing_vectors=BATCH*TONES*6,
                  timing_cpu=args.timing_cpu, torch_threads=1, warmups=1)
    sources = [Path(__file__).resolve()]
    sources.extend((ROOT / "src/commopt_sionna").glob("[!.]*.py"))
    sources.extend(ROOT / "scripts" / f"{name}.py" for name in
                   ("run_canonical_receiver", "run_pilot_ofdm", "run_final_study",
                    "analyze_paper", "analyze_final_study", "run_paper_replication"))
    meta = dict(config=config, smoke=args.smoke, cases=cases, contrasts=targets, cpu=cpu,
                platform=platform.platform(), python=platform.python_version(),
                source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(sources)},
                versions={name: version(name) for name in
                          ("sionna-no-rt", "torch", "numpy", "scipy", "cvxpy", "clarabel")},
                bootstrap_seed=BOOTSTRAP_SEED, draws=REPETITIONS)
    (out / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
    if not args.smoke:
        pairs, _ = contrasts(out, targets)
        write_csv(out / "simultaneous.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, len(SIZES)+1))
    parser.add_argument("--smoke", action="store_true", help="Four frames per size, no intervals")
    parser.add_argument("--timing-cpu", type=int, help="Optional Linux CPU for single-thread timing")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/antenna_scaling")
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists():
        parser.error("Choose a new output directory")
    if args.timing_cpu is not None and (not hasattr(os, "sched_getaffinity")
                                        or args.timing_cpu not in os.sched_getaffinity(0)):
        parser.error("Choose an available Linux CPU or omit --timing-cpu")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        run(stage, args)
        stage.rename(dest)
