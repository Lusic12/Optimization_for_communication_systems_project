# Experimental protocol

The final study reads both configurations. The physical link and PGD settings come from
[project_canonical.json](configs/project_canonical.json). The [final design](configs/project_final.json)
sets the main grid, seeds, batch size, number of frames, radius sweep and stress cases.
The standalone canonical runner is an earlier experiment. Its sample counts do not apply to the final paper.

| Setting | Final study |
|---|---|
| Link | 2 transmit and 4 receive antennas, uncoded QPSK, 16 tones at 30 kHz |
| Frame | 2 orthogonal pilot symbols and 12 data symbols, 768 bits per frame |
| Energy per tone | 2 Pp + 12 Pd = 14, with Pp = Pd = 1 at reference |
| Main sample | Seeds 7101–7105, 40 frames each, 153,600 bits per method per condition |
| Matched | Rayleigh, TDL-A, TDL-D at 0, 5, 10, 15 and 20 dB |
| Stress | Six Rayleigh 10 dB cases varying pilot power, noise assumptions, correlation or aging |
| Fresh sample | Seeds 9101–9106, 64 frames each at Rayleigh 10 dB and TDL-D 0 dB |
| Separate CSI control | Seeds 10101–10106, 64 frames each, batches of 16 at Rayleigh 10 dB |
| Output | results/final_study, results/paper/validation and results/csi_control |
| Uncertainty | 3,000 draws for study summaries, 20,000 for the paper's simultaneous intervals |

Box-PGD implements the nominal relaxation. The controlled extension changes the radius
to 0.25, 0.5, 1 or 1.5 times the marginal 95% radius. Paired comparisons hold the
observations, channel estimate, ridge and box fixed. The 95% target concerns a single
channel matrix under the assumed noise model. Hard decisions map zero to bit 0.
The single-frame demo uses seed 7101, frame 0 at Rayleigh 10 dB.
Table 2 reports this frame. The worked examples use
payload symbol 3, tone 3 for clipping and payload symbol 0, tone 4 for a zero
robust estimate. Both indices start at zero and exclude pilots.

The linear and Box-PGD comparison uses the same regularization weight.
The step size is `alpha = 1 / (||A||_F^2 + lambda)`. A batch stops when every
projected step satisfies `||u_next - u|| / (alpha * (1 + ||p||)) <= 1e-5`.
The update limit is 3,000. For positive radii the robust solver uses the zero
test first, then Clarabel for the remaining observations.

The CSI control uses independent, unit-variance complex Gaussian channel entries and unit pilot and data power. For a single-tone LS matrix A and N0 = 0.1, the posterior effective channel mean is B = A / (1 + N0). The conditional covariance of y given A and one QPSK pair is V I with V = N0 + N0 / (1 + N0). Conditional linear and box detection both replace (A, N0) with (B, V). Bit MAP sums likelihoods separately for each bit. The control uses a separate family of seven simultaneous intervals with the same paired frame bootstrap as the main analysis. The script scores the true channel only after making decisions.

## Antenna sweep in Table 8

At Rayleigh 10 dB, use Nt = 2 through 8 and Nr = 2 Nt. Keep 16 tones, 14 symbols, one unit-energy orthogonal pilot per stream and a total payload power of 1 per tone per symbol. Each data stream uses amplitude 1/sqrt(Nt). The channel error after scaling has variance 0.1/Nt per complex entry. Robust95 uses the chi-square quantile with 2 Nr Nt real degrees of freedom. Every condition uses its own simulated observations. Within a size all four detectors share them.

For each seed 11101–11106, generate 64 frames in batches of four. The generator seed is 10000 × seed + 100 × Nt + batch index, with zero-based batches. Each frame has 32 Nt (14 − Nt) bits. The 20,000-draw bootstrap uses a separate family of 21 contrasts, three per size. Box-PGD minus linear, Box-PGD minus exhaustive ML and Robust95 minus Box-PGD share frame weights within a size. The changes in receive diversity and pilot overhead limit cross-size BER comparisons.

Timing uses one warm-up and nine different held-out batches with method order rotated. For trial t = 0 through 9, generate four frames with seed 112000000 + 100 × Nt + t. Time the first six payloads of each frame on 16 tones, giving 384 vectors at all sizes. The alphabet is precomputed. Exhaustive ML scores every candidate in blocks of at most 2,048 and reuses the predicted receive vector across a tone's payloads. PGD uses the main stopping rule. The timer includes estimation, with data generation, LS, layout preparation and bit slicing outside the timed region. Table 8 uses a different batch design and ML implementation from Section VI.E. Compare methods within Table 8.

The sweep checks eight sample vectors per size against direct ML enumeration and both convex objectives against CVXPY. Outputs are in [results/antenna_scaling](results/antenna_scaling/).
