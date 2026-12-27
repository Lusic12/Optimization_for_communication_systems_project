# Box-Constrained and Robust QPSK Detection in MIMO-OFDM

Phan Anh Minh · ELEC5130 · Optimization for Communication Systems

[Protocol](PROJECT_SETUP.md) · [Tiếng Việt](README_VI.md) · [Table 2 data](results/paper/input_frame_solutions.csv)

Does minimizing a worst-case residual also reduce bit errors? This project compares convex receivers on the same noisy pilot and payload observations in a 2 × 4 QPSK MIMO-OFDM link.

| Reproduced method | Our contribution |
|---|---|
| Box-constrained regularized least squares (Box-RLS) | Adapt the box to complex QPSK with pilot-derived channel estimates in Sionna. |
| Projected gradient descent (PGD) | Compare the box solution with a single clipping of the LMMSE estimate on the same observations. |
| Robust least squares | Vary the uncertainty radius, score both estimates at the same radius and measure the net change in bit errors on zero and nonzero outputs. |

We reproduced the Box-RLS method and generated the curves for this link. The extension uses bounded channel errors. [Alrashdi et al. (2022)](https://doi.org/10.1109/OJCOMS.2022.3206894) · [El Ghaoui and Lebret (1997)](https://doi.org/10.1137/S0895479896298130)

## Verify the results without installing Sionna

Run the following from the repository root with Python 3.11. This command uses only the standard library.

    python scripts/verify_archive.py

It checks recorded source and log hashes, verifies the main configurations and recomputes BER from 33,600 main and 6,144 follow-up records. Each record covers one detector on one frame. This is a check of the archived measurements. It also recomputes seven paired BER differences, two loss measures and per-tone versus full-frame coverage from the 384-frame CSI control. The simulation commands below generate new frames from the configured seeds.

### Main study at Rayleigh 10 dB

| Detector | Bit errors out of 153,600 | BER |
|---|---:|---:|
| LMMSE | 2,450 | 1.595% |
| Box-PGD | 2,017 | 1.313% |
| Robust95 | 5,630 | 3.665% |
| ML16 with estimated CSI | 1,579 | 1.028% |

In the [main summary](results/final_study/summary.csv), filter for `rayleigh_10db` and `robust_1`. The mean worst-case cost falls from 2.7986 (`pgd_same_objective`) to 2.5118 (`objective`), while the BER rises. Both costs use the same 95% radius. On this link, Box-PGD made 433 fewer errors than LMMSE and 438 more than plug-in ML16. At TDL-D 0 dB a smaller radius (0.25 times the reference) gave lower observed BER than Box-PGD. The results depend on the channel, SNR and radius.

### CSI control at Rayleigh 10 dB (Tables 6 and 7)

After installing the full environment below, run the following in a fresh output directory.

    python scripts/run_csi_control.py --output reproduced/csi_control

Compare [summary.json](results/csi_control/summary.json) and [simultaneous.csv](results/csi_control/simultaneous.csv) with the generated files. Six seeds (10101–10106) provide 294,912 bits per method, separate from the replication sample. The conditional receiver knows the Rayleigh prior and uses one tone's pilots and one payload vector. The box saves 481 errors relative to conditional LMMSE. The conditional bit MAP reference sums over eight hypotheses per bit value. It changes both the channel model and the decision rule relative to plug-in ML16.

The 95% radius covers 5,844 of 6,144 tone matrices and all tones in 171 of 384 frames. Both solutions pass the loss bound check on each covered observation. The mean bound decreases from 2.7857 to 2.4943 while the realized regularized loss at the simulated channel rises from 0.5723 to 0.8910. At 20 dB the main Rayleigh sample recorded zero errors. Finite observations leave the population BER uncertain.

### Antenna scaling at Rayleigh 10 dB (Table 8)

Run from the extracted code archive using the full simulation environment. Choose a new destination for each run. The smoke run checks four frames per size. The second command runs the study.

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python scripts/run_antenna_scaling.py --smoke --output reproduced/scaling-smoke
    python scripts/run_antenna_scaling.py --jobs 4 --output reproduced/antenna_scaling

On the Linux benchmark machine the full command also used `--timing-cpu 7` to pin the timing phase to logical CPU 7. On other machines omit the flag or choose an available Linux CPU. Worker processes finish BER estimation before timing starts. The median of nine trials depends on the CPU, load, implementation and batch size.

See [per-size totals and medians](results/antenna_scaling/summary.csv), [all timings](results/antenna_scaling/benchmark_runs.csv), [paired intervals](results/antenna_scaling/simultaneous.csv) and [source hashes and settings](results/antenna_scaling/experiment.json). The archive verifier checks the 10,752 frame-method rows, 252 timings and 21 paired differences. Compare integer errors and interval endpoints separately from timings.

For each size, the four receivers share 384 frames. The number of streams runs from 2 to 8, with two receive antennas per stream. At 8 × 16, Box-PGD saves 2,869 errors versus LMMSE but makes 2,419 more than exhaustive plug-in ML. Box-PGD first runs faster than exhaustive search at 6 × 12 in this implementation. One timed batch has 384 vectors, using only the first six payloads of each of four frames.

## Solve one frame

For a quick demonstration in a clean Python 3.11 environment, install the three packages below. If you plan to run the simulations, use the full installation in the next section instead.

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1 clarabel==0.11.1
python scripts/demo_qp.py --solve
```

The demo uses [stored observations](results/paper/input_frame.npz) from seed 7101, frame 0 at Rayleigh 10 dB. It runs PGD from zero and solves Robust95 with Clarabel. Both LMMSE and clipped LMMSE give 17 errors. Box-PGD gives 12, plug-in ML16 gives 2 and Robust95 gives 60 out of 768 bits. These counts illustrate one frame. Omit `--solve` for a NumPy-only check using the stored robust solution. The fallback solver requires CVXPY from the full installation.

Table 2 uses this frame. The table in the terminal uses the archived Robust95 estimate. With `--solve`, the final line reports the new solve after the script checks its cost, signs and zero mask against the archive. The slide and paper round the unrounded mean cost to four decimals (2.4289). The terminal table prints six decimals (2.428950).

Payload indices start at zero after the two pilots. At (3, 3), Box-PGD corrects a bit that clipping misses. At (0, 4), Robust95 lowers the shared cost and makes one bit error.

    python scripts/explain_frame.py

This lists the five sign changes between clipped LMMSE and Box-PGD. All five correct bit errors on this frame.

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

## Code map

- [Link and study settings](configs/) specify pilots, budgets, SNRs and stress cases.
- [Main runner](scripts/run_final_study.py) pairs observations across detectors. [Nominal solver](scripts/run_canonical_receiver.py) and [conic solver](src/commopt_sionna/conic_receiver.py) implement the receiver updates.
- [Tests](tests/) cover the receiver, pilot grid and solver handling.
- [Frame logs and solver checks](results/final_study/) and [fresh-seed replication](results/paper/validation/) support the reported counts.
- [Walkthrough source](scripts/walkthrough.py) contains the equations and runnable examples.

## Optional street example

The separate [street example](results/street/street.png) uses fixed ray-traced channels. To replay it from saved paths in the full environment, run

```sh
mkdir -p reproduced/street
cp results/street/paths.npz reproduced/street/
python scripts/street_solution.py --output reproduced/street
```

Compare with [the three sites](results/street/sites.csv). To regenerate the paths on Linux, install `sionna-rt==2.2.0`, `mitsuba==3.9.1` and `drjit==1.5.0`, then run `python scripts/street_solution.py --trace --output reproduced/trace`.
