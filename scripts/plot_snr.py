"""Plot the matched Rayleigh sweep, keeping zero counts on a linear scale."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "final_study")
    parser.add_argument("--output", type=Path, default=ROOT / "paper/snr.svg")
    args = parser.parse_args()
    with (args.results / "summary.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["family"] == "matched" and r["channel"] == "rayleigh"]

    fig, ax = plt.subplots(figsize=(5.6, 3.45), layout="constrained")
    for key, label, color, marker in (
        ("robust_1", "Robust95", "#b74512", "o"),
        ("lmmse", "LMMSE", "#525975", "s"),
        ("box_pgd", "Box-PGD", "#007775", "x"),
        ("ml16", "ML16", "#80408c", "+"),
    ):
        points = sorted((int(r["snr_db"]), 100 * int(r["bit_errors"]) / int(r["total_bits"]))
                        for r in rows if r["method"] == key)
        ax.plot(*zip(*points), label=label, color=color, marker=marker, lw=1.7, ms=7)
    ax.set(xlabel="SNR (dB)", ylabel="Observed BER (%)", xticks=range(0, 21, 5))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, ncol=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
