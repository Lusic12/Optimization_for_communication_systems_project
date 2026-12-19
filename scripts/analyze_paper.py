#!/usr/bin/env python3
"""Construct paper tables, simultaneous frame-bootstrap intervals, and figures."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_final_study import read, require
from run_final_study import DEFAULT_OUTPUT, write_csv
from run_paper_replication import CONTRASTS, PAPER

REPETITIONS = 20000
BOOTSTRAP_SEED = 31871
SCALES = ("robust_0.25", "robust_0.5", "robust_1", "robust_1.5")


def contrasts(path, targets):
    meta = json.loads((path / "experiment.json").read_text())
    config = meta["config"]
    cases = {row["case"]: row for row in meta["cases"]}
    seeds, n = config["seeds"], config["frames_per_seed"]
    totals = {}
    data = {}
    for row in read(path / "frame_metrics.csv.gz"):
        key = (row["case"], row["method"], int(row["seed"]), int(row["frame"]))
        require(key not in data, f"duplicate paper observation {key}")
        data[key] = int(row["bit_errors"])
        bit_count = int(row["total_bits"])
        totals.setdefault(row["case"], bit_count)
        require(totals[row["case"]] == bit_count, f"bit budget {key}")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    labels = sorted({cases[case]["channel"] for case, _, _ in targets})
    # Reuse draws across related conditions to preserve shared random streams.
    # Different channels use separate streams in the simulation.
    weights = {
        channel: rng.multinomial(n, np.full(n, 1 / n), size=(REPETITIONS, len(seeds)))
        .reshape(REPETITIONS, -1).astype(float)
        for channel in labels
    }
    draw = np.empty((REPETITIONS, len(targets)))
    point = np.empty(len(targets))
    for k, (case, candidate, baseline) in enumerate(targets):
        delta = np.array([
            data[case, candidate, seed, frame] - data[case, baseline, seed, frame]
            for seed in seeds for frame in range(n)
        ], dtype=float)
        denominator = n * len(seeds) * totals[case]
        point[k] = delta.sum() / denominator
        draw[:, k] = weights[cases[case]["channel"]] @ delta / denominator
    se = draw.std(axis=0, ddof=1)
    observed = se > 1e-15
    if not observed.any():
        raise ValueError("All bootstrap contrasts are degenerate")
    max_standardized = np.max(np.abs((draw[:, observed] - point[observed]) / se[observed]), axis=1)
    critical = float(np.quantile(max_standardized, .95))
    rows = []
    for k, (case, candidate, baseline) in enumerate(targets):
        low, high = np.quantile(draw[:, k], [.025, .975])
        halfwidth = critical * se[k]
        lower, upper = point[k] - halfwidth, point[k] + halfwidth
        result = ("lower" if upper < 0 else "higher" if lower > 0 else "unclear")
        if not observed[k]:
            result = "degenerate"
        rows.append(dict(case=case, method=candidate, reference=baseline, delta_ber=float(point[k]),
                         pointwise_low=float(low) if observed[k] else None,
                         pointwise_high=float(high) if observed[k] else None,
                         simultaneous_low=float(lower) if observed[k] else None,
                         simultaneous_high=float(upper) if observed[k] else None,
                         classification=result))
    return rows, critical


def figure(path, original, replicate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["svg.hashsalt"] = "sionna-paper"

    keys = [
        ("rayleigh_10db", "box_pgd", "lmmse", "Rayleigh 10 dB\nBox-PGD − LMMSE"),
        ("rayleigh_10db", "robust_1", "box_pgd", "Rayleigh 10 dB\nRobust95 − Box-PGD"),
        ("tdl_d_0db", "robust_0.25", "box_pgd", "TDL-D 0 dB\nRobust 0.25× − Box-PGD"),
    ]
    index = lambda rows: {(r["case"], r["method"], r["reference"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(3.5, 2.05), layout="constrained")
    for rows, offset, style, color, label in [
        (original, -.12, "o", "#16657a", "Original grid"),
        (replicate, .12, "s", "#b54b36", "Fresh cohort"),
    ]:
        values = [index(rows)[k[:3]] for k in keys]
        point = np.array([r["delta_ber"] for r in values]) * 100
        low = np.array([r["simultaneous_low"] for r in values]) * 100
        high = np.array([r["simultaneous_high"] for r in values]) * 100
        ax.errorbar(point, np.arange(len(keys)) + offset, xerr=[point - low, high - point],
                    fmt=style, color=color, capsize=2.5, markersize=4, label=label)
    ax.axvline(0, color="#303030", linewidth=.8, linestyle="--")
    ax.set(yticks=range(len(keys)), yticklabels=[k[3] for k in keys],
           xlabel="Paired BER difference (pp)")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    ax.tick_params(labelsize=7)
    fig.savefig(path / "paired_replication.svg", metadata={"Date": None})
    plt.close(fig)


def radius_figure(path, original_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["svg.hashsalt"] = "sionna-paper"

    methods = ("box_pgd", *SCALES)
    scales = [0, .25, .5, 1, 1.5]
    index = {(r["case"], r["method"]): r for r in original_summary}
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 2.95), sharex=True, layout="constrained")
    cases = (("rayleigh_0db", "Rayleigh 0 dB", "#53658a", "o", "-"),
             ("rayleigh_10db", "Rayleigh 10 dB", "#a64837", "s", "--"),
             ("tdl_d_0db", "TDL-D 0 dB", "#087f73", "^", ":"))
    for case, label, color, marker, line_style in cases:
        for ax, metric in zip(axes, ("ber", "coverage", "zero_fraction")):
            y = [100 * float(index[case, m][metric]) for m in methods]
            ax.plot(scales, y, color=color, marker=marker, markersize=3.6,
                    linewidth=1.25, linestyle=line_style, label=label)
    axes[1].axhline(95, color="#444444", linestyle=":", linewidth=.7)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(-.02, 1.31),
                   ncol=3, columnspacing=.8, handlelength=1.2)
    for ax, label in zip(axes, ("BER (%)", "Coverage (%)", "Exact zero (%)")):
        ax.set_ylabel(label, fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
    axes[-1].set(xlabel=r"$\varepsilon/\varepsilon_{95}$", xticks=scales)
    fig.savefig(path / "radius_mechanism.svg", metadata={"Date": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validation", type=Path, default=PAPER / "validation")
    parser.add_argument("--output", type=Path, default=PAPER)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    original_meta = json.loads((args.original / "experiment.json").read_text())
    followup_meta = json.loads((args.validation / "experiment.json").read_text())
    require(not (set(original_meta["config"]["seeds"]) & set(followup_meta["config"]["seeds"])),
            "replication seed overlap")
    family = [(case["case"], method, baseline) for case in original_meta["cases"]
              for method, baseline in (("box_pgd", "lmmse"), *((m, "box_pgd") for m in SCALES))]
    original, critical = contrasts(args.original, family)
    replicate, followup_critical = contrasts(args.validation, CONTRASTS)
    write_csv(args.output / "simultaneous_original.csv", original)
    write_csv(args.output / "simultaneous_replication.csv", replicate)
    figure(args.output, original, replicate)
    radius_figure(args.output, read(args.original / "summary.csv"))
    focal = [r for r in original if (r["case"], r["method"], r["reference"]) in CONTRASTS]
    counts = {m: dict(Counter(r["classification"] for r in original if r["method"] == m))
              for m in ("box_pgd", *SCALES)}
    validation_summary = read(args.validation / "summary.csv")
    summary = dict(repetitions=REPETITIONS, original_family_size=len(original),
                   original_critical=critical, replication_critical=followup_critical,
                   original_counts=counts, original_focal=focal, replication_focal=replicate,
                   replication_summary=[r for r in validation_summary if (r["case"], r["method"])
                                        in {pair for case, a, b in CONTRASTS
                                            for pair in ((case, a), (case, b))}])
    (args.output / "paper_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
