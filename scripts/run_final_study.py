#!/usr/bin/env python3
"""Run the final paired pilot-OFDM experiment, with resumable case/seed blocks."""

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import product
from pathlib import Path

from run_canonical_receiver import (
    CONFIG as CANONICAL_CONFIG,
    objective,
    pgd_until_converged,
    project,
    radius95,
    solve_robust_batch,
    write_csv,
)
from run_pilot_ofdm import exhaustive, generate_batch

import numpy as np
import torch
from commopt_sionna.conic_receiver import solve_box_minimax

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/project_final.json"
DEFAULT_OUTPUT = ROOT / "results/final_study"
CEILING = 1 / math.sqrt(2)


def conditions(config):
    matched = [
        dict(case=f"{channel}_{snr}db", channel=channel, snr_db=snr, family="matched")
        for channel, snr in product(config["channels"], config["snr_db"])
    ]
    stress = [
        dict(case=case, channel="rayleigh", snr_db=10, family="stress", **settings)
        for case, settings in config["stress_cases_at_rayleigh_10db"].items()
    ]
    return matched + stress


def pilot_stress(hls, true, case, rs):
    """Reconstruct explicit received pilots under the specified stress model."""
    if "pilot_noise_correlation" in case:
        rho = case["pilot_noise_correlation"]
        index = torch.arange(true.shape[-2])
        covariance = rho ** (index[:, None] - index[None, :]).abs()
        factor = torch.linalg.cholesky(covariance).to(true.dtype)
        return true + factor @ (hls - true)
    if "pilot_channel_correlation" in case:
        rho = case["pilot_channel_correlation"]
        rng = torch.Generator().manual_seed(rs + 229)
        shape = (len(true), 1, *true.shape[-2:])
        innovation = torch.randn(shape, dtype=true.dtype, generator=rng)
        return rho * true + math.sqrt(1 - rho**2) * innovation + (hls - true)
    return hls


def components(z):
    return torch.stack((z.real, z.imag), dim=-1)


def frame_sum(values, frames):
    return values.reshape(frames, -1).sum(dim=-1).tolist()


def compare_reference(y, a, z, lam, radius, state, batch):
    """CVXPY formulation independent of the direct real cone embedding."""
    if batch:
        return None
    candidates = torch.linspace(0, len(y) - 1, 6).long()
    indices = torch.unique(torch.cat((torch.arange(6), candidates,
                          torch.where(state)[0][:3], torch.where(~state)[0][:3])))
    yc, ac, zc = y[indices], a[indices], z[indices]
    ref = torch.from_numpy(solve_robust_batch(
        yc.numpy(), ac.numpy(), np.full(len(indices), lam), radius,
    ))
    fref = objective(ref, yc, ac, lam, radius)
    gap = (objective(zc, yc, ac, lam, radius) - fref).abs() / (1 + fref)
    if gap.max().item() > 2e-6:
        raise RuntimeError(f"Direct/CVXPY objective disagreement {gap.max().item()}")
    meaningful = (components(zc).abs() > 1e-3) & (components(ref).abs() > 1e-3)
    if torch.any(meaningful & ((components(zc) < 0) != (components(ref) < 0))):
        raise RuntimeError("Direct/CVXPY stable sign disagreement")
    return dict(vectors=len(indices), max_relative_objective_gap=gap.max().item(),
                max_component_difference=(components(zc) - components(ref)).abs().max().item())


@torch.no_grad()
def run_seed(case, seed, config, base, out, signature):
    from sionna.phy.ofdm import ResourceGrid

    shard = out / "blocks" / f"{case['case']}_{seed}.json"
    if shard.exists():
        previous = json.loads(shard.read_text())
        if previous["signature"] != signature:
            raise RuntimeError(f"Configuration or source changed for {shard}")
        print(f"Reuse {case['case']} seed={seed}", flush=True)
        return shard
    torch.set_num_threads(1)
    started = time.perf_counter()
    nt, nr, tones, symbols = (base[k] for k in
                             ("num_tx", "num_rx", "fft_size", "num_ofdm_symbols"))
    grid = ResourceGrid(num_ofdm_symbols=symbols, fft_size=tones,
                        subcarrier_spacing=base["subcarrier_spacing_hz"], num_tx=1,
                        num_streams_per_tx=nt, device="cpu")
    snr = case["snr_db"]
    nv = 10 ** (-snr / 10)
    lam = nv * case.get("assumed_noise_scale", 1)
    pilot_power = case.get("pilot_power", 1)
    data_power = (base["frame_energy_per_subcarrier"] - nt * pilot_power) / (symbols - nt)
    amp = math.sqrt(data_power / nt)
    eps95 = radius95(lam, pilot_power, data_power, nt, nr)
    rows, checks, retries = [], [], []
    batch_size = config["batch_frames"]
    total_frames = config["frames_per_seed"]
    for batch, first in enumerate(range(0, total_frames, batch_size)):
        frames = min(batch_size, total_frames - first)
        rs = seed * 10000 + 100 * config["channels"].index(case["channel"]) + batch
        y, _, _, x, bits, hls, h = generate_batch(
            case["channel"], snr, frames, grid, "cpu", rs, nt, nr, amp, math.sqrt(pilot_power),
        )
        hls = pilot_stress(hls, h[:, 0], case, rs)
        estimated = amp * hls[:, None].expand(-1, symbols - nt, -1, -1, -1)
        actual = (amp * h[:, nt:]).reshape(-1, nr, nt).to(torch.complex128)
        channel_error = (amp * (hls - h[:, 0])).reshape(frames, tones, -1)
        error_norm = torch.linalg.vector_norm(channel_error, dim=-1)
        y = y.reshape(-1, nr).to(torch.complex128)
        a = estimated.reshape(-1, nr, nt).to(torch.complex128)
        x = x.reshape(-1, nt).to(torch.complex128)
        bits = bits.reshape(-1, nt, 2).bool()

        linear = torch.linalg.solve(a.mH @ a + lam * torch.eye(nt), a.mH @ y[..., None])[..., 0]
        if not torch.equal(components(linear) < 0, components(project(linear)) < 0):
            raise RuntimeError("Clipping altered a QPSK sign decision")
        nominal, mapping, _, _ = pgd_until_converged(y, a, lam)
        ml = exhaustive(y, a)
        oracle = exhaustive(y, actual)
        pcheck = compare_reference(y, a, nominal, lam, 0., torch.zeros(len(y), dtype=torch.bool), batch)
        if pcheck:
            checks.append(dict(method="box_pgd", **pcheck))
        methods = [
            ("lmmse", None, linear, torch.zeros(len(y), dtype=torch.bool)),
            ("box_pgd", 0., nominal, torch.zeros(len(y), dtype=torch.bool)),
            ("ml16", None, ml, torch.zeros(len(y), dtype=torch.bool)),
            ("oracle_ml16", None, oracle, torch.zeros(len(y), dtype=torch.bool)),
        ]
        for scale in config["radius_scales"]:
            z, zero, retry_count = solve_box_minimax(y.numpy(), a.numpy(), lam, scale * eps95)
            retries.append(dict(batch=batch, scale=scale, fallback_vectors=retry_count))
            methods.append((f"robust_{scale:g}", scale, torch.from_numpy(z), torch.from_numpy(zero)))

        errors_nominal = (components(nominal) < 0) != bits
        errors_linear = (components(linear) < 0) != bits
        for method, scale, z, zero in methods:
            error = (components(z) < 0) != bits
            zero_bits = zero[:, None, None].expand_as(bits)
            baseline = errors_linear if method == "box_pgd" else errors_nominal
            error_counts = frame_sum(error, frames)
            harm = frame_sum(error & ~baseline, frames)
            rescue = frame_sum(~error & baseline, frames)
            harm_zero = frame_sum(error & ~baseline & zero_bits, frames)
            rescue_zero = frame_sum(~error & baseline & zero_bits, frames)
            zero_counts = frame_sum(zero_bits, frames)
            zero_errors = frame_sum(error & zero_bits, frames)
            mse = (z - x).abs().square().reshape(frames, -1).mean(dim=-1).tolist()
            active = frame_sum(components(z).abs() >= CEILING - 1e-5, frames)
            outside = frame_sum(components(z).abs() > CEILING + 1e-6, frames)
            coverage = [None] * frames
            values, reference, violations = ([None] * frames for _ in range(3))
            if scale is not None:
                radius = eps95 * scale
                coverage = (error_norm <= radius).sum(dim=-1).tolist()
                fz = objective(z, y, a, lam, radius)
                fn = objective(nominal, y, a, lam, radius)
                values = fz.reshape(frames, -1).mean(dim=-1).tolist()
                reference = fn.reshape(frames, -1).mean(dim=-1).tolist()
                violations = ((fz - fn) / (1 + fn)).reshape(frames, -1).amax(dim=-1).tolist()
                if max(violations) > 2e-6:
                    raise RuntimeError(f"Objective increased in {case['case']} {method}")
                if scale:
                    check = compare_reference(y, a, z, lam, radius, zero, batch)
                    if check:
                        checks.append(dict(method=method, **check))
            for f in range(frames):
                rows.append(dict(
                    case=case["case"], channel=case["channel"], family=case["family"],
                    snr_db=snr, seed=seed, frame=first + f, method=method,
                    radius_scale=scale, radius=None if scale is None else eps95 * scale,
                    pilot_power=pilot_power, data_power=data_power, assumed_n0=lam,
                    total_bits=(symbols - nt) * tones * nt * 2, bit_errors=error_counts[f],
                    zero_bits=zero_counts[f], zero_errors=zero_errors[f], harm=harm[f],
                    rescue=rescue[f], harm_zero=harm_zero[f], rescue_zero=rescue_zero[f],
                    active_coordinates=active[f], outside_coordinates=outside[f],
                    symbol_mse=mse[f], covered_tones=coverage[f], total_tones=tones,
                    objective=values[f], box_pgd_same_objective=reference[f],
                    max_relative_objective_increase=violations[f],
                    max_pgd_mapping=mapping.reshape(frames, -1)[f].max().item(),
                ))
    result = dict(signature=signature, rows=rows, checks=checks, retries=retries,
                  seconds=time.perf_counter() - started)
    temp = shard.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(result, allow_nan=False))
    temp.replace(shard)
    print(f"Done {case['case']} seed={seed} in {result['seconds']:.1f}s", flush=True)
    return shard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    config = json.loads(CONFIG.read_text())
    base = json.loads(CANONICAL_CONFIG.read_text())
    cases = conditions(config)
    if args.smoke:
        cases = [c for c in cases if c["case"] in
                 ("rayleigh_10db", "tdl_d_10db", "aged_pilot", "correlated_pilot", "pilot_double")]
        config.update(frames_per_seed=2, batch_frames=2, seeds=config["seeds"][:2])
        if args.output == DEFAULT_OUTPUT:
            parser.error("--smoke requires a separate --output")
    source_files = [Path(__file__), ROOT / "scripts/run_canonical_receiver.py",
                    ROOT / "scripts/run_pilot_ofdm.py", ROOT / "src/commopt_sionna/conic_receiver.py",
                    ROOT / "src/commopt_sionna/robust_subprocess.py",
                    ROOT / "src/commopt_sionna/robust_worker.py",
                    ROOT / "src/commopt_sionna/convex_receiver.py"]
    hash_inputs = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in source_files}
    versions = {name: version(name) for name in
                ("sionna-no-rt", "torch", "numpy", "scipy", "cvxpy", "clarabel")}
    signature = hashlib.sha256(json.dumps(
        [hash_inputs, versions, config, base, cases], sort_keys=True,
    ).encode()).hexdigest()
    out = args.output.resolve()
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    if (out / "experiment.json").exists():
        raise FileExistsError(f"Completed study already exists at {out}")
    started = time.perf_counter()
    todo = list(product(cases, config["seeds"]))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            (case, seed, pool.submit(run_seed, case, seed, config, base, out, signature))
            for case, seed in todo
        ]
        all_rows, checks, timings, retries = [], [], [], []
        for case, seed, future in futures:
            result = json.loads(future.result().read_text())
            all_rows.extend(result["rows"])
            checks.extend(dict(case=case["case"], seed=seed, **r) for r in result["checks"])
            timings.append(dict(case=case["case"], seed=seed, block_wall_seconds=result["seconds"]))
            retries.extend(dict(case=case["case"], seed=seed, **r) for r in result["retries"])
    # Use a zero gzip timestamp so data checksums are independent of export time.
    import csv
    with (out / "frame_metrics.csv.gz").open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=all_rows[0].keys())
                writer.writeheader()
                writer.writerows(all_rows)
    write_csv(out / "solver_checks.csv", checks)
    write_csv(out / "timing.csv", timings)
    write_csv(out / "solver_fallbacks.csv", retries)
    metadata = dict(config=config, base=base, cases=cases, configuration_signature=signature,
                    source_sha256=hash_inputs, versions=versions, smoke=args.smoke,
                    elapsed_seconds=time.perf_counter() - started, jobs=args.jobs,
                    frames=len(todo) * config["frames_per_seed"], records=len(all_rows))
    (out / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
