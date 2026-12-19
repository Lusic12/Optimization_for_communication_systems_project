#!/usr/bin/env python3
"""Audit the exported paired observations and build study summaries and figures."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_final_study import DEFAULT_OUTPUT, write_csv

LABELS = {
    "lmmse": "Plug-in LMMSE", "box_pgd": "Box-PGD", "ml16": "Plug-in ML16",
    "oracle_ml16": "True-CSI ML16", "robust_0.25": "Robust 0.25×",
    "robust_0.5": "Robust 0.50×", "robust_1": "Robust95", "robust_1.5": "Robust 1.50×",
}
STRESS = {
    "rayleigh_10db": "Matched", "pilot_half": "Pilot 0.5", "pilot_double": "Pilot 2",
    "noise_underestimated": "N₀ ×0.5", "noise_overestimated": "N₀ ×2",
    "correlated_pilot": "Pilot corr.", "aged_pilot": "Aged pilot",
}


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition, detail):
    if not condition:
        raise ValueError(f"Final study audit failed: {detail}")


def interval(samples):
    return tuple(float(v) for v in np.quantile(samples, [.025, .975]))


def paired_row(case, method, reference, differences, samples, total_bits):
    low, high = interval(samples)
    label = ("lower" if high < 0 else "higher" if low > 0 else
             "no_observed_difference" if not differences.any() else "inconclusive")
    return dict(case=case, method=method, reference=reference,
                delta_errors=int(differences.sum()), total_bits=total_bits,
                delta_ber=float(differences.sum() / total_bits), ci_low=low, ci_high=high,
                interpretation=label)


def analyze(path):
    meta = json.loads((path / "experiment.json").read_text())
    config = meta["config"]
    case_info = {case["case"]: case for case in meta["cases"]}
    expected_methods = ["lmmse", "box_pgd", "ml16", "oracle_ml16"] + [
        f"robust_{scale:g}" for scale in config["radius_scales"]
    ]
    expected_frames = [(seed, frame) for seed in config["seeds"]
                       for frame in range(config["frames_per_seed"])]
    bpf = (meta["base"]["num_ofdm_symbols"] - meta["base"]["num_tx"]) * (
        meta["base"]["fft_size"] * meta["base"]["num_tx"] * 2)
    bits_total = len(expected_frames) * bpf
    grouped = defaultdict(dict)
    records = read(path / "frame_metrics.csv.gz")
    for row in records:
        key = (int(row["seed"]), int(row["frame"]))
        block = grouped[row["case"], row["method"]]
        require(key not in block, f"duplicate {row['case']} {row['method']} {key}")
        require(int(row["total_bits"]) == bpf, f"bit budget {key}")
        require(0 <= int(row["zero_errors"]) <= int(row["zero_bits"]) <= bpf, f"zero counts {key}")
        require(0 <= int(row["bit_errors"]) <= bpf, f"error count {key}")
        require(abs(float(row["pilot_power"]) * meta["base"]["num_tx"]
                    + float(row["data_power"]) * (meta["base"]["num_ofdm_symbols"]
                    - meta["base"]["num_tx"]) - meta["base"]["frame_energy_per_subcarrier"]) < 1e-12,
                f"fixed energy {key}")
        block[key] = row
    require(len(records) == meta["records"], "record count")
    require(set(grouped) == {(c, m) for c in case_info for m in expected_methods},
            "case and method grid")

    counts = {}
    paired, summaries, control = [], [], []
    rng = np.random.default_rng(20481)
    # Same resampling indices across detectors and matched stress controls.
    samples = rng.integers(config["frames_per_seed"], size=(
        len(config["seeds"]), config["bootstrap_repeats"], config["frames_per_seed"]))
    samples += config["frames_per_seed"] * np.arange(len(config["seeds"]))[:, None, None]

    for case_id, case in case_info.items():
        for method in expected_methods:
            group = grouped[case_id, method]
            require(set(group) == set(expected_frames), f"incomplete {case_id} {method}")
            rows = [group[key] for key in expected_frames]
            errors = np.array([int(row["bit_errors"]) for row in rows])
            counts[case_id, method] = errors
            bootstrap = errors[samples].sum(axis=(0, 2)) / bits_total
            low, high = interval(bootstrap)
            nzero = sum(int(row["zero_bits"]) for row in rows)
            ezero = sum(int(row["zero_errors"]) for row in rows)
            getsum = lambda name: sum(int(row[name]) for row in rows)
            mean = lambda name: float(np.mean([float(row[name]) for row in rows]))
            entry = dict(case=case_id, family=case["family"], channel=case["channel"],
                         snr_db=case["snr_db"], method=method, frames=len(rows),
                         seeds=len(config["seeds"]), bit_errors=int(errors.sum()),
                         total_bits=bits_total, ber=float(errors.sum() / bits_total),
                         ci_low=low, ci_high=high, degenerate_bootstrap=bool(np.all(bootstrap == bootstrap[0])),
                         symbol_mse=mean("symbol_mse"), radius=rows[0]["radius"],
                         radius_scale=rows[0]["radius_scale"], active_fraction=getsum("active_coordinates") / bits_total,
                         outside_fraction=getsum("outside_coordinates") / bits_total,
                         zero_fraction=nzero / bits_total, zero_errors=ezero,
                         ber_on_zero=ezero / nzero if nzero else None,
                         ber_on_nonzero=(errors.sum() - ezero) / (bits_total - nzero)
                         if nzero < bits_total else None, coverage=None, objective=None,
                         pgd_same_objective=None, objective_gain_fraction=None,
                         harm=getsum("harm"), rescue=getsum("rescue"),
                         harm_zero=getsum("harm_zero"), rescue_zero=getsum("rescue_zero"))
            if rows[0]["objective"]:
                require(max(float(row["max_relative_objective_increase"]) for row in rows)
                        <= 2e-6, f"relative objective {case_id} {method}")
                require(method == "box_pgd" or entry["outside_fraction"] == 0, "robust feasibility")
                entry.update(coverage=getsum("covered_tones") / getsum("total_tones"),
                             objective=mean("objective"), pgd_same_objective=mean("box_pgd_same_objective"))
                entry["objective_gain_fraction"] = 1 - entry["objective"] / entry["pgd_same_objective"]
            summaries.append(entry)
            if method not in ("lmmse",):
                ref = "lmmse" if method == "box_pgd" else "box_pgd"
                difference = errors - counts[case_id, ref]
                per_frame = np.array([int(row["harm"]) - int(row["rescue"]) for row in rows])
                require(np.array_equal(per_frame, difference), f"BER transition {case_id} {method}")
                paired.append(paired_row(case_id, method, ref, difference,
                                         difference[samples].sum(axis=(0, 2)) / bits_total, bits_total))
    for case in case_info.values():
        if case["family"] != "stress":
            continue
        for method in expected_methods:
            difference = counts[case["case"], method] - counts["rayleigh_10db", method]
            control.append(paired_row(case["case"], method, "rayleigh_10db", difference,
                                       difference[samples].sum(axis=(0, 2)) / bits_total, bits_total))

    checks = read(path / "solver_checks.csv")
    require(len(checks) == len(case_info) * len(config["seeds"]) * (1 + len(config["radius_scales"])),
            "CVXPY audit count")
    max_gap = max(float(row["max_relative_objective_gap"]) for row in checks)
    require(max_gap <= 2e-6, "CVXPY relative objective agreement")
    max_mapping = max(float(row["max_pgd_mapping"]) for row in records)
    require(max_mapping <= 1.0000001e-5, "PGD stationarity")
    audit = dict(
        passed=True, conditions=len(case_info), frames_per_condition=len(expected_frames),
        total_frames=meta["frames"], records=len(records), bits_per_condition_method=bits_total,
        checks_against_cvxpy=sum(int(row["vectors"]) for row in checks), max_relative_cvx_gap=max_gap,
        max_pgd_mapping=max_mapping, solver_fallback_vectors=sum(
            int(row["fallback_vectors"]) for row in read(path / "solver_fallbacks.csv")),
        max_relative_objective_increase=max(float(row["max_relative_objective_increase"])
                                            for row in records if row["max_relative_objective_increase"]),
        note="Intervals are pointwise paired seed-stratified frame bootstrap, without multiple-comparison correction.",
    )
    write_csv(path / "summary.csv", summaries)
    write_csv(path / "paired_differences.csv", paired)
    if control:
        write_csv(path / "stress_vs_matched.csv", control)
    (path / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return summaries, paired, meta, audit


def figures(path, summaries, paired, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    out = path / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10, "figure.dpi": 125})
    look = {(row["case"], row["method"]): row for row in summaries}
    diff = {(row["case"], row["method"]): row for row in paired}
    snrs = meta["config"]["snr_db"]
    channels = meta["config"]["channels"]
    colors = dict(lmmse="#536680", box_pgd="#007C83", ml16="#2663AE", oracle_ml16="#976321",
                  robust_1="#C64A39", **{"robust_0.25": "#7A55A3"})
    fig, axes = plt.subplots(1, len(channels), figsize=(11, 3.45), sharey=True, layout="constrained")
    for ax, channel in zip(axes, channels):
        for method, color in colors.items():
            rows = [look[f"{channel}_{s}db", method] for s in snrs]
            pseudo_floor = 0.5 / rows[0]["total_bits"]
            displayed = [max(r["ber"], pseudo_floor) for r in rows]
            ax.semilogy(snrs, displayed, ".-", color=color, label=LABELS[method])
            zero = [i for i, r in enumerate(rows) if not r["bit_errors"]]
            ax.scatter([snrs[i] for i in zero], [displayed[i] for i in zero], facecolors="white",
                       edgecolors=color, marker="v", s=25, zorder=4)
        ax.set(title=channel.upper().replace("_", "-"), xlabel="Mean frame power / N₀ (dB)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Uncoded BER")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(out / "01_ber_grid.png", dpi=170)
    plt.close(fig)

    grid_methods = ["box_pgd", "robust_0.25", "robust_0.5", "robust_1", "robust_1.5"]
    rows = [(c, m) for c in channels for m in grid_methods]
    values = 100 * np.array([[diff[f"{channel}_{s}db", m]["delta_ber"] for s in snrs]
                             for channel, m in rows])
    fig, ax = plt.subplots(figsize=(8.4, 6.5), layout="constrained")
    im = ax.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-2, vcenter=0, vmax=12),
                   aspect="auto")
    ax.set(xticks=range(len(snrs)), xticklabels=snrs, xlabel="Mean frame power / N₀ (dB)",
           yticks=range(len(rows)), yticklabels=[f"{c.upper()} · {LABELS[m]}" for c, m in rows])
    for i, (channel, method) in enumerate(rows):
        for j, snr in enumerate(snrs):
            r = diff[f"{channel}_{snr}db", method]
            star = "*" if r["interpretation"] in ("lower", "higher") else ""
            ax.text(j, i, f"{values[i, j]:+.2f}{star}", ha="center", va="center",
                    color="white" if values[i, j] > 7 or values[i, j] < -1.4 else "#172337", fontsize=9)
    for i in (4.5, 9.5):
        ax.axhline(i, color="white", linewidth=2)
    fig.colorbar(im, ax=ax, extend="both", label="BER change (percentage points)")
    fig.savefig(out / "02_paired_grid.png", dpi=170)
    plt.close(fig)

    scales = [0] + meta["config"]["radius_scales"]
    radius_methods = ["box_pgd"] + [f"robust_{s:g}" for s in scales[1:]]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    for s, color in zip((0, 5, 10, 15, 20), ("#B44536", "#AD713C", "#007C83", "#2663AE", "#665292")):
        case = f"rayleigh_{s}db"
        points = [look[case, m] for m in radius_methods]
        for ax, key, title in zip(axes, ("ber", "coverage", "zero_fraction"),
                                  ("Uncoded BER (%)", "Tone coverage (%)", "Exact-zero vectors (%)")):
            ax.plot(scales, [100 * item[key] for item in points], ".-", color=color,
                    label=f"{s} dB")
            ax.set(xlabel="ε / ε₉₅", ylabel=title, xticks=scales)
            ax.grid(alpha=.2)
    axes[1].axhline(95, color="#444444", linestyle=":", linewidth=1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False)
    fig.savefig(out / "03_radius_tradeoff.png", dpi=170)
    plt.close(fig)

    stress_cases = list(STRESS)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    ticks = np.arange(len(stress_cases))
    for method, color in (("box_pgd", "#007C83"), ("robust_0.5", "#7A55A3"), ("robust_1", "#C64A39")):
        values = [look[c, method] for c in stress_cases]
        axes[0].plot(ticks, [100 * r["ber"] for r in values], "o-", label=LABELS[method], color=color)
        if method != "box_pgd":
            axes[1].plot(ticks, [100 * r["coverage"] for r in values], "o-", color=color)
    axes[1].axhline(95, color="#444444", linestyle=":", linewidth=1)
    axes[0].set_ylabel("Uncoded BER (%)")
    axes[1].set_ylabel("Tone coverage (%)")
    for ax in axes:
        ax.set_xticks(ticks, [STRESS[c] for c in stress_cases], rotation=27, ha="right")
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(out / "04_stress.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary, paired, meta, audit = analyze(args.results)
    if not meta["smoke"]:
        figures(args.results, summary, paired, meta)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
