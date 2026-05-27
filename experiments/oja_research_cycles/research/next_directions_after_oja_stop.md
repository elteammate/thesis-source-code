# Next Directions After Oja Portfolio Stop

Date: 2026-05-01  
Source: I1 introspection agent `019de166-8003-77c0-908c-37476edccc35`  
Decision context: projected/residual Oja, direct-vector Oja, damped eigen-tail Oja, event-burst projector maintenance, real-gradient Oja diagnostics, refresh scheduling, and broad streaming-tracker pivots all failed or were prior-art crowded.

## Recommended Admissions

1. **Curvature-Covariance Alignment Audit**
   - Hypothesis: Oja-style covariance failed because gradient covariance top modes are not reliably useful curvature/preconditioning modes.
   - Cheapest probe: on tiny models, compare top gradient-covariance vectors with Hessian/GGN Lanczos directions using HVPs; measure overlap, Rayleigh quotients, and loss decrease under projected steps.
   - Go: stable overlap `>=0.7` for some layers plus projected curvature-aware steps beating diagonal baselines.
   - Stop: low or unstable overlap across checkpoints.

2. **Adam-Momentum Compression Instead Of Gradient-Covariance Tracking**
   - Hypothesis: Adam first-moment buffers may be more compressible than raw gradient covariance while preserving useful update dynamics.
   - Cheapest probe: tiny CNN/MLP replay or training where Adam first moment is represented by low-rank/random/sketch state; compare update cosine, loss, and optimizer-state memory.
   - Go: update cosine `>=0.98` on important layers and final loss within `1%` of Adam at `>=30%` state reduction.
   - Stop: cosine `<0.9` or loss gap exceeds Adam seed noise.

## Other Candidate Directions

- Mean-covariance mismatch routing: use covariance-vs-mean disagreement as a routing feature for optimizer choice.
- Loss-validated low-rank steps: choose update candidates by observed microbatch loss decrease rather than low-rank proxy labels.
- Scalar nonstationarity controls for Adam: reset or reheat Adam moments from scalar innovation/noise signals instead of subspace tracking.
- Muon/polar momentum positive-control branch: reproduce and benchmark the stronger baseline family that beat direct Oja-like behavior.
- Layerwise effective-rank curriculum: use an early exact-SVD calibration window to freeze per-layer optimizer-state budgets.

## Team-Lead Choice

Admit C4 curvature-covariance alignment first because it directly tests the original covariance-preconditioning premise. Admit C5 Adam-momentum compression in parallel because it changes the object being compressed from gradient covariance to Adam's own useful memory, which existing Oja failures did not test.
