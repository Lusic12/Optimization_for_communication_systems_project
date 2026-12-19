#!/usr/bin/env python3
"""Replay two study conditions on a fresh, fixed cohort for the paper."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from analyze_final_study import analyze
from run_final_study import DEFAULT_OUTPUT, ROOT, run_seed, write_csv

PAPER = ROOT / "results/paper"
COHORT = tuple(range(9101, 9107))
TARGETS = ("rayleigh_10db", "tdl_d_0db")
CONTRASTS = (
    ("rayleigh_10db", "box_pgd", "lmmse"),
    ("rayleigh_10db", "robust_1", "box_pgd"),
    ("tdl_d_0db", "robust_0.25", "box_pgd"),
)


def run(out, jobs):
    original = json.loads((DEFAULT_OUTPUT / "experiment.json").read_text())
    source_hashes = dict(original["source_sha256"])
    for path, digest in source_hashes.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Original implementation changed: {path}")
    source_hashes[str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest()
    config = dict(original["config"], seeds=list(COHORT), frames_per_seed=64)
    cases = [c for c in original["cases"] if c["case"] in TARGETS]
    base = original["base"]
    signature = hashlib.sha256(json.dumps(
        [source_hashes, config, base, cases, CONTRASTS], sort_keys=True,
    ).encode()).hexdigest()
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    tasks = list(product(cases, COHORT))
    rows, checks, fallbacks = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_seed, case, seed, config, base, out, signature)
                   for case, seed in tasks]
        for (case, seed), future in zip(tasks, futures):
            block = json.loads(future.result().read_text())
            rows.extend(block["rows"])
            checks.extend(dict(case=case["case"], seed=seed, **r) for r in block["checks"])
            fallbacks.extend(dict(case=case["case"], seed=seed, **r) for r in block["retries"])
    with (out / "frame_metrics.csv.gz").open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    write_csv(out / "solver_checks.csv", checks)
    write_csv(out / "solver_fallbacks.csv", fallbacks)
    meta = dict(config=config, base=base, cases=cases, source_sha256=source_hashes,
                versions=original["versions"], configuration_signature=signature,
                frames=len(tasks) * config["frames_per_seed"], records=len(rows),
                contrasts=CONTRASTS,
                selection="Three contrasts chosen after inspecting the original study; fresh seeds and fixed settings.")
    (out / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
    _, _, _, audit = analyze(out)
    print(json.dumps(audit, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PAPER / "validation")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output.resolve(), args.jobs)


if __name__ == "__main__":
    main()
