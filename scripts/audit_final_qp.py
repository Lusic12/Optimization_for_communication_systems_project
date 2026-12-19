#!/usr/bin/env python3
"""Audit QP accuracy and distinguish joint optimization from post-clipping."""

import argparse
import json
import math
from pathlib import Path

import torch
from sionna.phy.ofdm import ResourceGrid

from analyze_final_study import read
from run_canonical_receiver import objective, pgd_until_converged, project, write_csv
from run_final_study import DEFAULT_OUTPUT, components
from run_pilot_ofdm import generate_batch


@torch.no_grad()
def audit(path):
    meta = json.loads((path / "experiment.json").read_text())
    config, base = meta["config"], meta["base"]
    seed = config["seeds"][0]
    frames = config["batch_frames"]
    nt, nr = base["num_tx"], base["num_rx"]
    grid = ResourceGrid(num_ofdm_symbols=base["num_ofdm_symbols"], fft_size=base["fft_size"],
                        subcarrier_spacing=base["subcarrier_spacing_hz"], num_tx=1,
                        num_streams_per_tx=nt, device="cpu")
    bound = 1 / math.sqrt(2)
    amp = math.sqrt(base["data_total_power_per_symbol"] / nt)
    pilot_amp = math.sqrt(base["pilot_power_per_active_symbol"])
    data = {(r["case"], r["method"], int(r["frame"])): int(r["bit_errors"])
            for r in read(path / "frame_metrics.csv.gz") if int(r["seed"]) == seed}
    rows = []
    for case in meta["cases"]:
        if case["family"] != "matched":
            continue
        snr = case["snr_db"]
        channel = case["channel"]
        case_id = case["case"]
        rs = seed * 10000 + 100 * config["channels"].index(channel)
        y, a, _, _, bits, _, _ = generate_batch(channel, snr, frames, grid, "cpu", rs,
                                                nt, nr, amp, pilot_amp)
        y = y.reshape(-1, nr).to(torch.complex128)
        a = a.reshape(-1, nr, nt).to(torch.complex128)
        bits = bits.reshape(len(y), nt, 2).bool()
        lam = 10 ** (-snr / 10)
        gram = a.mH @ a
        rhs = a.mH @ y[..., None]
        free = torch.linalg.solve(gram + lam * torch.eye(nt), rhs)[..., 0]
        clipped = project(free)
        pgd, mapping, _, steps = pgd_until_converged(y, a, lam)
        nominal_value = objective(pgd, y, a, lam) / 2
        clipped_value = objective(clipped, y, a, lam) / 2
        gradient = components((gram @ pgd[..., None] - rhs)[..., 0] + lam * pgd)
        # The affine lower bound is minimized at the opposite-sign box vertex.
        gap_bound = (gradient * components(pgd) + bound * gradient.abs()).sum((-1, -2))
        scaled = gap_bound / (1 + nominal_value)
        changed = (components(pgd) < 0) != (components(clipped) < 0)
        outside = (components(free).abs() > bound).any(dim=(-2, -1))
        if (nominal_value - clipped_value).max() > 2e-7 or torch.any(gap_bound < -1e-12):
            raise RuntimeError(f"QP audit failed for {case_id}")
        if not torch.equal(components(clipped) < 0, components(free) < 0):
            raise RuntimeError(f"Clipping changed a decision for {case_id}")
        for name, estimate in (("lmmse", free), ("box_pgd", pgd)):
            errors = ((components(estimate) < 0) != bits).reshape(frames, -1).sum(-1).tolist()
            if errors != [data[case_id, name, f] for f in range(frames)]:
                raise RuntimeError(f"Frame errors diverged from final export for {case_id}, {name}")
        rows.append(dict(
            case=case_id, vectors=len(y), batch_steps=steps, max_mapping=float(mapping.max()),
            max_scaled_gap_bound=float(scaled.max()),
            mean_objective_gain_vs_clip=float((clipped_value - nominal_value).mean()),
            max_objective_gain_vs_clip=float((clipped_value - nominal_value).max()),
            unconstrained_vectors_outside_box=int(outside.sum()),
            bit_decisions_changed=int(changed.sum()),
        ))
    write_csv(path / "technical_qp_checks.csv", rows)
    focal = next(row for row in rows if row["case"] == "rayleigh_10db")
    evidence = dict(conditions=len(rows), vectors=sum(row["vectors"] for row in rows),
                    seed=seed, max_scaled_gap_bound=max(row["max_scaled_gap_bound"] for row in rows),
                    rayleigh_10db=focal)
    (path / "technical_qp_audit.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.results), indent=2))


if __name__ == "__main__":
    main()
