"""Compare plug-in and conditional receivers on fresh Rayleigh frames at 10 dB."""

import argparse
import csv
import gzip
import io
import json
import math
import tempfile
from collections import Counter
from importlib.metadata import version
from itertools import product
from pathlib import Path

import torch
from sionna.phy.ofdm import ResourceGrid

from analyze_paper import BOOTSTRAP_SEED, REPETITIONS, contrasts
from run_canonical_receiver import objective, pgd_until_converged, project, radius95, write_csv
from run_final_study import DEFAULT_OUTPUT, ROOT, components, frame_sum
from run_pilot_ofdm import exhaustive, generate_batch
from commopt_sionna.conic_receiver import solve_box_minimax

CASE = "rayleigh_10db"
SEEDS = list(range(10101, 10107))
FRAMES = 64
BATCH = 16
NOISE = 0.1
# Same unit-energy pilot and total data power as the matched study.
SHRINK = 1 / (1 + NOISE)
EFFECTIVE_NOISE = NOISE + NOISE / (1 + NOISE)
RADIUS = radius95(NOISE)
PAIRS = (
    ("box_pgd", "lmmse"),
    ("cond_linear", "lmmse"),
    ("cond_box", "cond_linear"),
    ("cond_box", "box_pgd"),
    ("robust_1", "box_pgd"),
    ("bit_map", "ml16"),
    ("cond_box", "bit_map"),
)


def bit_map(y, mean_channel):
    """Marginalize the 16 equiprobable vectors, using one tone and one payload."""
    labels = torch.tensor(list(product((0, 1), repeat=4))).reshape(16, 2, 2)
    signs = (1 - 2 * labels).double()
    q = torch.view_as_complex(signs) / math.sqrt(2)
    predicted = torch.einsum("nrt,kt->nkr", mean_channel, q)
    squared = (y[:, None] - predicted).abs().square().sum(-1)
    weights = torch.softmax(-squared / EFFECTIVE_NOISE, dim=1)
    # Ties go to bit 0, as in sign slicing.
    return (weights @ labels.flatten(1).double() > 0.5).reshape(-1, 2, 2)


def ridge_pair(y, matrix, noise):
    gram = matrix.mH @ matrix + noise * torch.eye(2, dtype=matrix.dtype)
    linear = torch.linalg.solve(gram, matrix.mH @ y[..., None]).squeeze(-1)
    box, mapping, _, _ = pgd_until_converged(y, matrix, noise)
    if not torch.isfinite(linear).all() or not torch.equal(project(box), box):
        raise RuntimeError("Invalid linear estimate or box violation")
    if torch.any(objective(box, y, matrix, noise) >
                 objective(project(linear), y, matrix, noise) + 1e-7):
        raise RuntimeError("Box objective exceeds the clipped feasible baseline")
    return linear, box, mapping.max().item()


@torch.no_grad()
def simulate(grid, seed, batch):
    y, estimate, actual, _, bits, _, _ = generate_batch(
        "rayleigh", 10, BATCH, grid, "cpu", seed * 10000 + batch,
        amplitude=1 / math.sqrt(2), pilot_amplitude=1.,
    )
    y = y.reshape(-1, 4).to(torch.complex128)
    a = estimate.reshape(-1, 4, 2).to(torch.complex128)
    mean = SHRINK * a
    linear, box, gap = ridge_pair(y, a, NOISE)
    cond_linear, cond_box, cond_gap = ridge_pair(y, mean, EFFECTIVE_NOISE)
    robust, _, retries = solve_box_minimax(y.numpy(), a.numpy(), NOISE, RADIUS)
    robust = torch.from_numpy(robust)
    estimates = dict(lmmse=linear, box_pgd=box, cond_linear=cond_linear,
                     cond_box=cond_box, robust_1=robust, ml16=exhaustive(y, a))
    decisions = {name: components(z) < 0 for name, z in estimates.items()}
    decisions["bit_map"] = bit_map(y, mean)

    # Access ground truth only for scoring. Each matrix is reused 12 times.
    truth = actual.reshape(-1, 4, 2).to(torch.complex128)
    covered = torch.linalg.matrix_norm(truth - a) <= RADIUS
    tone_mask = covered.reshape(BATCH, 12, 16)
    if not torch.all(tone_mask == tone_mask[:, :1]):
        raise RuntimeError("Expected a fixed channel error on each tone")
    scores = {}
    for name, z in (("box_pgd", box), ("robust_1", robust)):
        worst = objective(z, y, a, NOISE, RADIUS)
        realized = objective(z, y, truth, NOISE)
        if not torch.isfinite(worst).all() or torch.any(realized[covered] > worst[covered] + 1e-9):
            raise RuntimeError("In-set loss exceeds its bound")
        scores[name] = worst, realized
    if torch.any(scores["robust_1"][0] > scores["box_pgd"][0] * (1 + 2e-6) + 2e-6):
        raise RuntimeError("Robust objective exceeds the nominal feasible baseline")

    rows = []
    for method, decision in decisions.items():
        errors = frame_sum(decision != bits.reshape(-1, 2, 2).bool(), BATCH)
        for index, count in enumerate(errors):
            row = dict(case=CASE, seed=seed, frame=batch * BATCH + index, method=method,
                       total_bits=bits[0].numel(), bit_errors=count,
                       covered_tones=None, worst_loss=None, realized_loss=None)
            if method == "robust_1":
                row["covered_tones"] = int(tone_mask[index, 0].sum())
            if method in scores:
                worst, realized = scores[method]
                row["worst_loss"] = float(worst.reshape(BATCH, -1)[index].mean())
                row["realized_loss"] = float(realized.reshape(BATCH, -1)[index].mean())
            rows.append(row)
    return rows, max(gap, cond_gap), retries


def run(folder):
    torch.set_num_threads(1)
    grid = ResourceGrid(num_ofdm_symbols=14, fft_size=16, subcarrier_spacing=30000,
                        num_tx=1, num_streams_per_tx=2, device="cpu")
    for cohort in (DEFAULT_OUTPUT, ROOT / "results/paper/validation"):
        saved = json.loads((cohort / "experiment.json").read_text())
        if set(SEEDS).intersection(saved["config"]["seeds"]):
            raise ValueError("Cohort seed overlap")
    rows = []
    max_mapping = 0.
    fallback = 0
    for seed in SEEDS:
        for batch in range(FRAMES // BATCH):
            records, mapping, retries = simulate(grid, seed, batch)
            rows.extend(records)
            max_mapping = max(max_mapping, mapping)
            fallback += retries
    with (folder / "frame_metrics.csv.gz").open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
            with io.TextIOWrapper(stream, encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    targets = [(CASE, first, second) for first, second in PAIRS]
    meta = dict(config=dict(seeds=SEEDS, frames_per_seed=FRAMES, batch_frames=BATCH),
                cases=[dict(case=CASE, channel="rayleigh", snr_db=10)],
                system="2x4, 16 tones, 2 pilots + 12 data, Pp=Pd=1, single-tone LS",
                shrink=SHRINK, effective_noise=EFFECTIVE_NOISE, radius=RADIUS,
                contrasts=targets, bootstrap_seed=BOOTSTRAP_SEED, draws=REPETITIONS,
                max_pgd_mapping=max_mapping, robust_retries=fallback,
                versions={name: version(name) for name in
                          ("sionna-no-rt", "torch", "numpy", "scipy", "cvxpy", "clarabel")})
    (folder / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
    comparisons, critical = contrasts(folder, targets)
    write_csv(folder / "simultaneous.csv", comparisons)
    counts = Counter()
    for row in rows:
        counts[row["method"]] += row["bit_errors"]
    tones = [r["covered_tones"] for r in rows if r["method"] == "robust_1"]
    summary = dict(frames=len(tones), bits_per_method=len(tones) * rows[0]["total_bits"],
                   errors=counts, covered_tones=sum(tones), all_covered=tones.count(16),
                   critical=critical)
    for method in ("box_pgd", "robust_1"):
        summary[method] = {key: sum(r[key] for r in rows if r["method"] == method) / len(tones)
                           for key in ("worst_loss", "realized_loss")}
    result = json.dumps(summary, indent=2, allow_nan=False)
    (folder / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/csi_control")
    dest = parser.parse_args().output.resolve()
    if dest.exists():
        parser.error("Choose a new output directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        run(stage)
        stage.rename(dest)
