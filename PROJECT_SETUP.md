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
| Output | results/final_study and results/paper/validation |
| Uncertainty | 3,000 draws for study summaries, 20,000 for the paper's simultaneous intervals |

Box-PGD implements the nominal relaxation. The controlled extension changes the radius
to 0.25, 0.5, 1 or 1.5 times the marginal 95% radius. Paired comparisons hold the
observations, channel estimate, ridge and box fixed. The 95% target concerns a single
channel matrix under the assumed noise model. Hard decisions map zero to bit 0.
The single-frame demo uses seed 7101, frame 0 at Rayleigh 10 dB.
The notebook and Table 2 use this frame. The worked examples use
payload symbol 3, tone 3 for clipping and payload symbol 0, tone 4 for a zero
robust estimate. Both indices start at zero and exclude pilots.

The linear and Box-PGD comparison uses the same regularization weight.
The step size is `alpha = 1 / (||A||_F^2 + lambda)`. A batch stops when every
projected step satisfies `||u_next - u|| / (alpha * (1 + ||p||)) <= 1e-5`.
The update limit is 3,000. For positive radii the robust solver uses the zero
test first, then Clarabel for the remaining observations.
