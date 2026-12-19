# Convex box and minimax detection with pilot-derived CSI

Phan Anh Minh · ELEC5130 · Optimization for Communication Systems

[Protocol](PROJECT_SETUP.md) · [Tiếng Việt](README_VI.md) · [Notebook](DEMO_CONVEX.ipynb) · [Solution plots](results/solution_study/solution_figures.pdf) · [Street scene](results/street/street.png)

Does minimizing a worst-case residual also reduce bit errors? This project compares convex receivers on the same noisy pilot and payload observations in a 2 × 4 QPSK MIMO-OFDM link.

| Reproduced method | Our contribution |
|---|---|
| Box-regularized least squares (Box-RLS) | Adapt the box to complex QPSK with pilot-derived channel estimates in Sionna. |
| Projected gradient descent (PGD) | Check the minimizer against an independent active-set solver and certify bit signs using the duality gap. |
| Robust least squares | Change only the uncertainty radius, compare both solutions under one objective and count corrected, introduced and tied decisions. |

The reproduction is at the method level. We generated the curves for this link. The paper gives the derivations, references and AI use declaration. The manuscript and slides are separate from this repository.

## Verify the results without installing Sionna

Run all commands from the repository root with Python 3.11. The first two scripts use only the standard library.

```sh
python scripts/verify_archive.py
python scripts/check_solution_study.py
```

The first check verifies the recorded source and log hashes, checks the main configurations, and recomputes every BER from the archived frames. Expect **33,600** main and **6,144** follow-up frame-method records. The second check verifies the source hashes and recomputes the summary from 1,500 additional frames generated on Linux. It should report 1,151,893 certified signs out of 1,152,000 and zero sign disagreements with the KKT solution.

### Main study at Rayleigh 10 dB

| Detector | Bit errors out of 153,600 | BER |
|---|---:|---:|
| LMMSE | 2,450 | 1.595% |
| Box-PGD | 2,017 | 1.313% |
| Robust95 | 5,630 | 3.665% |
| ML16 with estimated CSI | 1,579 | 1.028% |

In the [main summary](results/final_study/summary.csv), filter for `rayleigh_10db` and `robust_1`. The mean worst-case cost falls from 2.7986 (`pgd_same_objective`) to 2.5118 (`objective`), while the BER rises. Both costs use the same 95% radius. A certified sign concerns numerical accuracy relative to the exact optimizer. It can still disagree with the transmitted bit.

## Solve one frame

For a quick demonstration in a clean Python 3.11 environment, install the three packages below. If you plan to run the simulations, use the full installation in the next section instead.

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1 clarabel==0.11.1
python scripts/demo_qp.py --solve
```

The demo uses [stored observations](results/paper/input_frame.npz) from seed 7101, frame 0 at Rayleigh 10 dB. It runs PGD from zero, enumerates 81 active sets per vector and solves Robust95 with Clarabel. Expect 768 certified signs, 12 Box-PGD errors and 60 Robust95 errors. Omit `--solve` for a NumPy-only check using the stored robust solution. The fallback solver requires CVXPY from the full installation.

Open [DEMO_CONVEX.html](DEMO_CONVEX.html) locally for a Vietnamese walkthrough with precomputed steps. The notebook and HTML illustrate the separate seed 12101 example from the appendix.

## Install and test the simulation

The reference runs use Linux and Python 3.11. The commands below use a POSIX shell. All generated simulation and plot files in these examples go under `reproduced/`. Keep `results/` unchanged so the original measurements remain available for comparison.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-final.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q
python scripts/run_final_study.py --smoke --jobs 2 --output reproduced/smoke
python scripts/analyze_final_study.py --results reproduced/smoke
```

Expect 19 tests and a passing audit of 5 conditions, 20 frames and 160 frame-method records. This small run checks the pipeline. Use the full experiment for performance comparisons.

## Rebuild the paper analysis from the archive

```sh
python scripts/analyze_paper.py --output reproduced/paper
python scripts/plot_snr.py --output reproduced/paper/snr.svg
python scripts/plot_box_geometry.py --output reproduced/paper
python scripts/create_paper_inputs.py --output reproduced/paper
```

Compare the two `simultaneous_*.csv` tables and `paper_metrics.json` with [results/paper](results/paper). The paired analysis uses 20,000 bootstrap draws. The last command regenerates the single Sionna frame and checks all eight detector counts.

## Rerun both cohorts from the configured seeds

Use the full environment above. The main study uses seeds 7101–7105 over 21 conditions. The [replication script](scripts/run_paper_replication.py) reads the archived design and fixes three comparisons at two conditions using seeds 9101–9106. Matching case and seed blocks allow interrupted simulations to resume.

```sh
python scripts/run_final_study.py --jobs 2 --output reproduced/main
python scripts/analyze_final_study.py --results reproduced/main
python scripts/run_paper_replication.py --jobs 2 --output reproduced/validation
python scripts/analyze_paper.py --original reproduced/main --validation reproduced/validation --output reproduced/rerun
python scripts/create_paper_inputs.py --results reproduced/main --output reproduced/rerun
python scripts/plot_snr.py --results reproduced/main --output reproduced/rerun/snr.svg
python scripts/verify_paper_rerun.py --study-rerun reproduced/main --followup-rerun reproduced/validation --output reproduced/rerun
```

The final check compares source hashes, versions, configurations, discrete outcomes and floating-point tolerances with the reference runs. See the [archived comparison](results/paper/environment_rerun.json). Floating-point results can vary across platforms. If a check fails, inspect the reported field and the two `experiment.json` files before interpreting the difference.

## Additional Sionna experiments

Run the independent 15-condition audit and replay the street channels using the supplied paths.

```sh
python scripts/run_solution_study.py --output reproduced/solution
python scripts/plot_solution_study.py --results reproduced/solution
mkdir -p reproduced/street
cp results/street/paths.npz reproduced/street/
python scripts/street_solution.py --output reproduced/street
```

Compare with the [solution summary](results/solution_study/summary.csv) and [street results](results/street/sites.csv). Seeds 12101–12105 give 1,451 clipped errors and 1,196 Box-PGD errors in 76,800 bits at Rayleigh 10 dB. The plots use 10,000 frame bootstrap draws per condition.

To regenerate rays and the image on Linux, install `sionna-rt==2.2.0`, `mitsuba==3.9.1` and `drjit==1.5.0` in addition to the full environment. Run `python scripts/street_solution.py --trace --output reproduced/trace`. The three sites use a common normalized SNR to isolate channel geometry. The scene power setting does not predict coverage.

## Code map

- [Link and study settings](configs/) specify pilots, budgets, SNRs and stress cases.
- [Main runner](scripts/run_final_study.py) pairs observations across detectors. [Nominal solver](scripts/run_canonical_receiver.py) and [conic solver](src/commopt_sionna/conic_receiver.py) implement the receiver updates.
- [Tests](tests/) cover the receiver, pilot grid and solver handling.
- [Frame logs and solver checks](results/final_study/) and [fresh-seed replication](results/paper/validation/) support the reported counts.
- [Walkthrough source](scripts/walkthrough.py) contains the equations and runnable examples.
