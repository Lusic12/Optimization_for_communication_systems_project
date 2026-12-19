#!/usr/bin/env python3
"""Compare rerun frame outputs with the archived original and follow-up cohorts."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from analyze_final_study import read
from run_final_study import DEFAULT_OUTPUT
from run_paper_replication import PAPER

NUMERICAL = {
    "radius", "pilot_power", "data_power", "assumed_n0", "symbol_mse",
    "objective", "box_pgd_same_objective", "max_relative_objective_increase",
    "max_pgd_mapping",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(archived, rerun):
    original = json.loads((archived / "experiment.json").read_text())
    reproduced = json.loads((rerun / "experiment.json").read_text())
    for key in ("configuration_signature", "source_sha256", "config", "base", "cases", "versions", "records"):
        if original[key] != reproduced[key]:
            raise RuntimeError(f"Rerun provenance differs for {key}")
    left = archived / "frame_metrics.csv.gz"
    right = rerun / "frame_metrics.csv.gz"
    old_records, new_records = read(left), read(right)
    if len(old_records) != len(new_records) or len(old_records) != original["records"]:
        raise RuntimeError(f"Record count differs for {archived}")
    largest = 0.
    for expected, actual in zip(old_records, new_records):
        if expected.keys() != actual.keys():
            raise RuntimeError("Frame CSV columns differ")
        for key, value in expected.items():
            other = actual[key]
            if value == other:
                continue
            if key not in NUMERICAL or not value or not other:
                raise RuntimeError(f"Frame metric changed: {key} {value} -> {other}")
            a, b = float(value), float(other)
            if not math.isclose(a, b, rel_tol=2e-6, abs_tol=2e-8):
                raise RuntimeError(f"Frame metric exceeds tolerance: {key} {a} -> {b}")
            largest = max(largest, abs(a - b))
    digest_a, digest_b = sha(left), sha(right)
    checks = json.loads((rerun / "audit.json").read_text())
    if not checks["passed"]:
        raise RuntimeError(f"Rerun audit failed for {rerun}")
    return dict(conditions=len(original["cases"]), records=len(old_records),
                distinct_frames=checks["total_frames"], frames_per_condition=checks["frames_per_condition"],
                bits_per_condition_method=checks["bits_per_condition_method"],
                archives_byte_equal=digest_a == digest_b, original_sha256=digest_a,
                rerun_sha256=digest_b, max_abs_numerical_difference=largest,
                solver_checks=checks["checks_against_cvxpy"],
                baseline_and_rerun_bit_errors_equal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-rerun", type=Path, required=True)
    parser.add_argument("--followup-rerun", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PAPER)
    args = parser.parse_args()
    study = compare(DEFAULT_OUTPUT, args.study_rerun)
    followup = compare(PAPER / "validation", args.followup_rerun)
    document = dict(study=study, followup=followup)
    (args.output / "environment_rerun.json").write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
