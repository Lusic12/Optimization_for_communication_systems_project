"""Verify the archived cohorts and recompute BER without simulation packages."""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_cohort(folder, fingerprint):
    meta = json.loads((folder / "experiment.json").read_text())
    for name, digest in meta["source_sha256"].items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest,
                f"Source differs from the archived run: {name}")

    log = folder / "frame_metrics.csv.gz"
    require(hashlib.sha256(log.read_bytes()).hexdigest() == fingerprint["original_sha256"],
            f"Frame log differs from the archived run: {log.name} in {folder.name}")
    config = meta["config"]
    cases = {case["case"] for case in meta["cases"]}
    methods = {"lmmse", "box_pgd", "ml16", "oracle_ml16"}
    methods.update(f"robust_{scale:g}" for scale in config["radius_scales"])
    pairs = set(product(config["seeds"], range(config["frames_per_seed"])))
    groups = set(product(cases, methods))
    seen = {key: set() for key in groups}
    errors, bits = Counter(), Counter()
    with gzip.open(log, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["case"], row["method"]
            pair = int(row["seed"]), int(row["frame"])
            require(key in groups and pair in pairs and pair not in seen[key],
                    f"Unexpected or repeated observation: {key}, {pair}")
            seen[key].add(pair)
            errors[key] += int(row["bit_errors"])
            bits[key] += int(row["total_bits"])

    with (folder / "summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = {(r["case"], r["method"]): r for r in rows}
    require(len(rows) == len(groups) and summary.keys() == groups,
            f"Incomplete or duplicated summary in {folder.name}")
    for key, row in summary.items():
        require(seen[key] == pairs and int(row["frames"]) == len(pairs),
                f"Missing frames for {key}")
        require(bits[key] == int(row["total_bits"]) == fingerprint["bits_per_condition_method"]
                and errors[key] == int(row["bit_errors"])
                and math.isclose(errors[key] / bits[key], float(row["ber"]), rel_tol=1e-12),
                f"Incorrect totals or BER for {key}")
    records = len(groups) * len(pairs)
    require(records == meta["records"] == fingerprint["records"], "Record count mismatch")
    print(f"{folder.name}: {len(cases)} conditions, {records:,} frame-method records verified")
    return summary


def check_control():
    """Rebuild the single-tone Rayleigh control in Tables 6 and 7."""
    folder = RESULTS / "csi_control"
    meta = json.loads((folder / "experiment.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    config = meta["config"]
    frames = set(product(config["seeds"], range(config["frames_per_seed"])))
    methods = {name for _, a, b in meta["contrasts"] for name in (a, b)}
    expected = set(product(methods, frames))
    errors = Counter()
    losses = Counter()
    covered = []
    with gzip.open(folder / "frame_metrics.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            key = method, (int(row["seed"]), int(row["frame"]))
            require(row["case"] == "rayleigh_10db" and key in expected, f"Unexpected row {key}")
            expected.remove(key)
            count = int(row["bit_errors"])
            require(0 <= count <= 768 == int(row["total_bits"]), f"Invalid bit count {key}")
            errors[method] += count
            if method == "robust_1":
                covered.append(int(row["covered_tones"]))
            if method in ("robust_1", "box_pgd"):
                for metric in ("realized_loss", "worst_loss"):
                    losses[method, metric] += float(row[metric])
    require(not expected and len(frames) == summary["frames"] == 384, "Missing control data")
    total = 768 * len(frames)
    require(total == summary["bits_per_method"] and errors == summary["errors"], "Control BER")
    require(sum(covered) == summary["covered_tones"] and covered.count(16) == summary["all_covered"],
            "Control coverage")
    for (method, metric), value in losses.items():
        require(math.isclose(summary[method][metric], value / len(frames), rel_tol=1e-12), metric)
    with (folder / "simultaneous.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    require([[r["case"], r["method"], r["reference"]] for r in pairs] == meta["contrasts"],
            "Unexpected control comparisons")
    for row in pairs:
        delta = (errors[row["method"]] - errors[row["reference"]]) / total
        require(math.isclose(delta, float(row["delta_ber"]), abs_tol=1e-12), "Control difference")
    print(f"CSI control: {len(frames)} frames, {len(methods)} receivers, "
          f"{len(pairs)} paired differences, {covered.count(16)} fully covered frames")


def check_antenna_scaling():
    """Verify the paired data and the independently timed batches in Table 8."""
    folder = RESULTS / "antenna_scaling"
    meta = json.loads((folder / "experiment.json").read_text())
    for name, digest in meta["source_sha256"].items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest,
                f"Scaling source differs: {name}")
    config = meta["config"]
    methods = ("lmmse", "box_pgd", "robust_1", "ml")
    sizes = {c["case"]: c["nt"] for c in meta["cases"]}
    require(sizes == {f"tx{n}_rx{2*n}": n for n in range(2, 9)} and not meta["smoke"],
            "Expected all seven antenna sizes")
    require(config["seeds"] == list(range(11101, 11107)) and config["frames_per_seed"] == 64,
            "Scaling seeds or frame count")
    expected = set(product(sizes, methods, config["seeds"], range(64)))
    errors, zeros = Counter(), Counter()
    with gzip.open(folder / "frame_metrics.csv.gz", "rt", newline="") as stream:
        for r in csv.DictReader(stream):
            key = r["case"], r["method"], int(r["seed"]), int(r["frame"])
            require(key in expected, f"Unexpected scaling record {key}")
            expected.remove(key)
            n = sizes[r["case"]]
            bits = 2 * n * 16 * (14 - n)
            count = int(r["bit_errors"])
            require(0 <= count <= bits == int(r["total_bits"]), f"Invalid bit count {key}")
            errors[n, r["method"]] += count
            if r["method"] == "robust_1":
                require(0 <= int(r["covered_tones"]) <= 16, f"Invalid tone count {key}")
                zeros[n] += int(r["zero_vectors"])
    require(not expected, "Incomplete scaling frames")
    groups = set(product(sizes.values(), methods))
    trials = set(product(sizes.values(), methods, range(1, 10)))
    elapsed = {k: [] for k in groups}
    with (folder / "benchmark_runs.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            n, method, trial = int(r["nt"]), r["method"], int(r["trial"])
            trials.remove((n, method, trial))
            ms = float(r["milliseconds"])
            require(int(r["seed"]) == 112000000 + n * 100 + trial and int(r["vectors"]) == 384
                    and math.isfinite(ms) and ms > 0, "Invalid timing batch")
            elapsed[n, method].append(ms)
    require(not trials, "Missing timing batches")
    with (folder / "summary.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            n, method = int(r["nt"]), r["method"]
            groups.remove((n, method))
            total = 384 * 2 * n * 16 * (14 - n)
            count = errors[n, method]
            require(int(r["nr"]) == 2*n and int(r["candidates"]) == 4**n and int(r["frames"]) == 384
                    and int(r["total_bits"]) == total and int(r["bit_errors"]) == count
                    and math.isclose(float(r["ber"]), count / total), "Scaling totals differ")
            ms = elapsed[n, method]
            require([float(r[k]) for k in ("min_ms", "median_ms", "max_ms")] ==
                    [min(ms), median(ms), max(ms)], "Timing summary differs")
            if method == "robust_1":
                require(zeros[n] == int(r["zero_vectors"]), "Zero count differs")
    require(not groups, "Missing detector summary")
    with (folder / "simultaneous.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    require(len(pairs) == 21 and [[r["case"], r["method"], r["reference"]] for r in pairs]
            == meta["contrasts"], "Scaling contrasts differ")
    for r in pairs:
        n = sizes[r["case"]]
        delta = (errors[n, r["method"]] - errors[n, r["reference"]]) / (384 * 2 * n * 16 * (14-n))
        require(math.isclose(delta, float(r["delta_ber"]), abs_tol=1e-12)
                and float(r["simultaneous_low"]) <= delta <= float(r["simultaneous_high"]),
                "Invalid scaling difference")
    print("Antenna scaling: 7 sizes, 2,688 frames, 21 paired differences, 252 timings")


def main():
    fingerprints = json.loads((RESULTS / "paper/environment_rerun.json").read_text())
    study = RESULTS / "final_study"
    meta = json.loads((study / "experiment.json").read_text())
    for name, field in (("final", "config"), ("canonical", "base")):
        path = ROOT / "configs" / f"project_{name}.json"
        require(json.loads(path.read_text()) == meta[field], f"Configuration changed: {path.name}")
    summary = check_cohort(study, fingerprints["study"])
    check_cohort(RESULTS / "paper/validation", fingerprints["followup"])
    check_control()
    check_antenna_scaling()
    with gzip.open(study / "frame_metrics.csv.gz", "rt", newline="") as stream:
        tones = [int(row["covered_tones"]) for row in csv.DictReader(stream)
                 if row["case"] == "rayleigh_10db" and row["method"] == "robust_1"]
    print(f"Main study, Rayleigh 10 dB: {sum(tones)}/{16*len(tones)} tones, "
          f"{tones.count(16)}/{len(tones)} entire frames covered")
    for method in ("lmmse", "box_pgd", "robust_1", "ml16"):
        row = summary["rayleigh_10db", method]
        print(f"{method:10} {row['bit_errors']}/{row['total_bits']} bits, BER {float(row['ber']):.3%}")


if __name__ == "__main__":
    main()
