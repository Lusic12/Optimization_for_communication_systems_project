"""Verify the two archived cohorts and recompute BER without simulation packages."""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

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


def main():
    fingerprints = json.loads((RESULTS / "paper/environment_rerun.json").read_text())
    study = RESULTS / "final_study"
    meta = json.loads((study / "experiment.json").read_text())
    for name, field in (("final", "config"), ("canonical", "base")):
        path = ROOT / "configs" / f"project_{name}.json"
        require(json.loads(path.read_text()) == meta[field], f"Configuration changed: {path.name}")
    summary = check_cohort(study, fingerprints["study"])
    check_cohort(RESULTS / "paper/validation", fingerprints["followup"])
    print("Main study, Rayleigh 10 dB")
    for method in ("lmmse", "box_pgd", "robust_1", "ml16"):
        row = summary["rayleigh_10db", method]
        print(f"{method:10} {row['bit_errors']}/{row['total_bits']} bits, BER {float(row['ber']):.3%}")


if __name__ == "__main__":
    main()
