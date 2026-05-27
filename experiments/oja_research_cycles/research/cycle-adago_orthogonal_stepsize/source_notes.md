# C86 Source Notes

- Source: AdaGrad Meets Muon: Adaptive Stepsizes for Orthogonal Updates
- OpenReview URL: https://openreview.net/forum?id=280iEseqgx
- PDF URL checked: https://openreview.net/pdf?id=280iEseqgx
- Published: 2025-09-22
- Modified: 2025-12-01
- Checked mechanism: Algorithm 1 updates momentum `M_t = mu M_(t-1) + (1 - mu) G_t`, accumulates `v_t^2 = v_(t-1)^2 + min(||G_t||^2, gamma^2)`, forms `O_t = Orth(M_t)`, and uses scalar step `max(eps, eta * min(||G_t||, gamma) / v_t) * O_t`.
- Local boundary: this diagnostic is a proxy and does not train or validate official code.
