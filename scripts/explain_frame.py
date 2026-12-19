"""List sign changes between clipping and Box-PGD on the paper's example frame."""
from pathlib import Path

import numpy as np


def coordinates(symbols):
    flat = symbols.reshape(-1, 2)
    return np.column_stack((flat.real, flat.imag))


path = Path(__file__).resolve().parents[1] / "results/paper/input_frame.npz"
with np.load(path) as frame:
    truth = coordinates(frame["qpsk"]) < 0
    clipped = coordinates(frame["solution_clipped_lmmse"])
    pgd = coordinates(frame["solution_box_pgd"])
    tones = frame["rx_data"].shape[1]
    assert np.array_equal(clipped < 0, coordinates(frame["solution_lmmse"]) < 0)
    for index, coordinate in np.argwhere((clipped < 0) != (pgd < 0)):
        symbol, tone = divmod(index, tones)
        part = "Im" if coordinate >= 2 else "Re"
        print(f"({symbol}, {tone}) {part}(z{coordinate % 2 + 1}) "
              f"{clipped[index, coordinate]:+.4f} -> {pgd[index, coordinate]:+.4f}, "
              f"transmitted bit {int(truth[index, coordinate])}")
    for method in ("clipped_lmmse", "box_pgd", "robust_1"):
        predicted = coordinates(frame["solution_" + method]) < 0
        print(f"{method}: {np.count_nonzero(predicted != truth)} errors / {truth.size} bits")
