#!/usr/bin/env python3
"""Replay a fixed Sionna frame and export real inputs and solver comparisons."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from sionna.phy.ofdm import ResourceGrid

from analyze_final_study import read
from run_canonical_receiver import objective, pgd_until_converged, project, radius95, write_csv
from run_final_study import DEFAULT_OUTPUT, components
from run_paper_replication import PAPER
from run_pilot_ofdm import exhaustive, generate_batch, transmit_grid
from commopt_sionna.conic_receiver import solve_box_minimax


def plot_inputs(out, transmitted, received, estimated, actual, nt, pilot_amp, data_amp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    plt.rcParams.update({"svg.hashsalt": "sionna-frame-v1", "font.size": 8})
    tones = transmitted.shape[-1]
    symbols = transmitted.shape[-2]
    background, pilot, payload = "#e9edf2", "#ce7b35", "#20798b"
    fig, axes = plt.subplots(2, 1, figsize=(3.6, 1.95), layout="constrained")
    for i, (signal, ax) in enumerate(zip(transmitted, axes)):
        mask = np.zeros(signal.shape, dtype=int)
        mask[i] = np.isclose(np.abs(signal[i]), pilot_amp).astype(int)
        mask[nt:] = 2 * np.isclose(np.abs(signal[nt:]), data_amp).astype(int)
        ax.imshow(mask.T, cmap=ListedColormap([background, pilot, payload]),
                  vmin=0, vmax=2, interpolation="nearest", origin="lower", aspect="auto")
        ax.set_xticks([0, 1, 2, 5, 9, symbols - 1])
        ax.set_yticks([0, tones - 1])
        ax.set_ylabel(f"Tx {i + 1}\nTone")
        ax.spines[:].set_visible(False)
        if i == 0:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("OFDM symbol index")
    fig.legend(handles=[Patch(color=color, label=label) for color, label in
                         ((pilot, "Pilot"), (payload, "QPSK payload"), (background, "Silent"))],
               loc="outside upper center", ncol=3, frameon=False, borderpad=.1, fontsize=8)
    fig.savefig(out / "input_grid.svg", metadata={"Date": None})
    plt.close(fig)

    colors = ["#14677b", "#bc5a38", "#6355a3", "#5a762d"]
    markers = ["o", "^", "s", "d"]
    fig, axes = plt.subplots(1, 2, figsize=(3.6, 1.95), layout="constrained")
    tx = transmitted[:, nt:, 0]
    y = received[:, 0]
    for kind, data, ax in (("Tx", tx.T, axes[0]), ("Rx", y, axes[1])):
        for i, values in enumerate(data.T):
            ax.scatter(values.real, values.imag, s=17, marker=markers[i], color=colors[i],
                       alpha=.85, linewidth=.3, edgecolors="white", label=f"{kind}{i + 1}")
        ax.axvline(0, color="#9ca4ac", linewidth=.5)
        ax.axhline(0, color="#9ca4ac", linewidth=.5)
        ax.set_xlabel("In-phase")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(frameon=False, ncol=2, fontsize=6.4, loc="upper center",
                  bbox_to_anchor=(.52, 1.31), columnspacing=.5, handletextpad=.24)
    tx_limit = 1.25 * np.max(np.abs(np.stack((tx.real, tx.imag))))
    rx_limit = 1.15 * np.max(np.abs(np.stack((y.real, y.imag))))
    for ax, limit in zip(axes, (tx_limit, rx_limit)):
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
    axes[0].set_ylabel("Quadrature")
    fig.savefig(out / "input_iq.svg", metadata={"Date": None})
    plt.close(fig)

    tone0 = (actual[0], estimated[0], estimated[0] - actual[0])
    labels = ("True CSI", "Pilot LS", "Error")
    fig, axes = plt.subplots(1, 3, figsize=(3.6, 1.74), layout="constrained")
    limit = max(np.abs(array).max() for array in tone0)
    for i, (matrix, label, ax) in enumerate(zip(tone0, labels, axes)):
        heatmap = ax.imshow(np.abs(matrix), cmap="viridis", vmin=0, vmax=limit,
                            origin="upper", interpolation="nearest", aspect="auto")
        ax.set_title(label, fontsize=7.2)
        ax.set_xticks([0, 1], ["Tx1", "Tx2"])
        if i == 0:
            ax.set_yticks(range(4), [f"Rx{j + 1}" for j in range(4)])
        else:
            ax.set_yticks([])
    fig.colorbar(heatmap, ax=axes, shrink=.89, label="Magnitude")
    fig.savefig(out / "input_csi.svg", metadata={"Date": None})
    plt.close(fig)


@torch.no_grad()
def replay(results, out):
    metadata = json.loads((results / "experiment.json").read_text())
    base, cfg = metadata["base"], metadata["config"]
    condition, channel, snr = "rayleigh_10db", "rayleigh", 10
    seed, frame = cfg["seeds"][0], 0
    nt, nr = base["num_tx"], base["num_rx"]
    ntone, nsymbols = base["fft_size"], base["num_ofdm_symbols"]
    grid = ResourceGrid(num_ofdm_symbols=nsymbols, fft_size=ntone,
                        subcarrier_spacing=base["subcarrier_spacing_hz"],
                        num_tx=1, num_streams_per_tx=nt, device="cpu")
    pilot_power = base["pilot_power_per_active_symbol"]
    data_power = base["data_total_power_per_symbol"]
    amp, pilot_amp = math.sqrt(data_power / nt), math.sqrt(pilot_power)
    lam = 10 ** (-snr / 10)
    rs = seed * 10000 + 100 * cfg["channels"].index(channel)
    y, a, atrue, q, bits, hls, true = generate_batch(
        channel, snr, cfg["batch_frames"], grid, "cpu", rs, nt, nr, amp, pilot_amp,
    )
    tx, q_check = transmit_grid(bits[:1], pilot_amp, amp)
    if not torch.equal(q[:1], q_check):
        raise RuntimeError("Replay grid differs from transmitted QPSK")
    energy = tx.abs().square().sum((2, 3))
    if not torch.allclose(energy, torch.full_like(energy, base["frame_energy_per_subcarrier"]), atol=2e-6):
        raise RuntimeError("Replay violates the frame energy budget")
    y1, a1, atrue1, b1 = (y[frame].reshape(-1, nr).to(torch.complex128),
                        a[frame].reshape(-1, nr, nt).to(torch.complex128),
                        atrue[frame].reshape(-1, nr, nt).to(torch.complex128),
                        bits[frame].reshape(-1, nt, 2).bool())
    linear = torch.linalg.solve(a1.mH @ a1 + lam * torch.eye(nt), a1.mH @ y1[..., None])[..., 0]
    clipped = project(linear)
    nominal, mapping, _, _ = pgd_until_converged(y1, a1, lam)
    epsilon = radius95(lam, pilot_power, data_power, nt, nr)
    methods = {"lmmse": linear, "clipped_lmmse": clipped, "box_pgd": nominal,
               "ml16": exhaustive(y1, a1), "oracle_ml16": exhaustive(y1, atrue1)}
    zero_masks = {}
    for scale in cfg["radius_scales"]:
        name = f"robust_{scale:g}"
        z, zero, _ = solve_box_minimax(y1.numpy(), a1.numpy(), lam, epsilon * scale)
        methods[name], zero_masks[name] = torch.from_numpy(z), zero
    archived = {r["method"]: r for r in read(results / "frame_metrics.csv.gz")
                if r["case"] == condition and int(r["seed"]) == seed and int(r["frame"]) == frame}
    rows = []
    for name, z in methods.items():
        count = int((((components(z) < 0) != b1)).sum())
        if name in archived and count != int(archived[name]["bit_errors"]):
            raise RuntimeError(f"{name} bit errors differ from the full Sionna run")
        inside = bool((components(z).abs() <= 1 / math.sqrt(2) + 1e-6).all())
        zeros = int(np.count_nonzero(zero_masks[name])) if name in zero_masks else 0
        rows.append(dict(method=name, box_feasible=inside, bit_errors=count,
                         total_bits=b1.numel(), exact_zero_vectors=zeros,
                         nominal_cost=float(objective(z, y1, a1, lam).mean() / 2),
                         robust95_cost=float(objective(z, y1, a1, lam, epsilon).mean())))
    if len(archived) != len(methods) - 1:
        raise RuntimeError("Frame row coverage is incomplete")
    tx_grid = tx[0, 0].numpy()
    receive_data = y[frame].numpy()
    estimated = (amp * hls[frame]).numpy()
    actual = (amp * true[frame, 0]).numpy()
    pilot_rx = (pilot_amp * hls[frame]).numpy()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "input_frame.npz", tx_grid=tx_grid, rx_data=receive_data,
                        received_pilots=pilot_rx, qpsk=q[frame].numpy(), payload_bits=bits[frame].numpy(),
                        effective_true=actual, effective_ls=estimated,
                        **{f"solution_{name}": z.numpy() for name, z in methods.items()})
    write_csv(out / "input_frame_solutions.csv", rows)
    manifest = dict(case=condition, snr_db=snr, seed=seed, sim_seed=rs, frame=frame,
                    illustrated_tone=0, resource_elements=len(y1), bits=b1.numel(), epsilon95=epsilon,
                    noise_variance=lam, pgd_mapping_max=float(mapping.max()),
                    archived_methods_matched=len(archived), frame_energy_per_tone=float(energy.mean()),
                    versions=metadata["versions"], solutions=rows)
    (out / "input_frame.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plot_inputs(out, tx_grid, receive_data, estimated, actual, nt, pilot_amp, amp)
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=PAPER)
    args = parser.parse_args()
    torch.set_num_threads(1)
    replay(args.results, args.output)


if __name__ == "__main__":
    main()
