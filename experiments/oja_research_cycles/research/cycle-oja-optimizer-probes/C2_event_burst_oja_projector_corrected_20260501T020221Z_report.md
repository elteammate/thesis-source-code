# C2 Event-Burst Oja Projector Maintenance Probe

## Summary
This CPU toy probe tests event-triggered/burst Oja only as low-rank projector state maintenance for a possible projection-refresh control signal. It does not use Oja as the optimizer update rule. On synthetic gradient streams with one abrupt subspace switch and one gradual drift, the gate recommendation is **stop**: event wall time 0.96x continuous is not <=0.75x; event post-switch captured energy is not >=90% of continuous Oja; event drift captured energy is not >=90% of continuous Oja; event detector has 8.4 false triggers/seed on average

## Method
- Run ID: `C2_event_burst_oja_projector_corrected_20260501T020221Z`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_event_burst_projector_probe.py`
- Metrics artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_event_burst_oja_projector_corrected_20260501T020221Z_metrics.json`
- JSONL log: `/workspace/logs/C2_C2_event_burst_oja_projector_corrected_20260501T020221Z.jsonl`
- Device and dtype: `cpu`, `float32`
- Gradient stream: dimension `96`, rank `4`, steps `900`, seeds `0,1,2,3,4`
- Nonstationarity: abrupt switch at step `300`, gradual drift over steps `600`-`780`
- Oracle/reference: rolling-window top-`4` SVD with window `64`, recomputed every step for measurement
- Periodic SVD baseline: same window, refresh period `80`
- Continuous Oja: one Oja update every step
- Event-burst Oja detector: trigger a `24`-step Oja burst when current residual energy `1 - ||P g||^2 / ||g||^2` exceeds `max(0.38, EMA + 0.12)` after warmup `80`, with cooldown `48`
- Fixed low-frequency Oja: `24` Oja updates every `120` steps
- Adaptation lag: first step after switch/drift where captured-energy/oracle-captured-energy stays >= `0.9` for `8` consecutive steps within the local horizon
- Total wall time: `2.817` seconds
- Mean oracle SVD measurement wall time per seed: `0.3183` seconds
- Peak resident memory from `resource.getrusage`: `534.4` MB

Commands run:

```bash
uv run --with torch python -m py_compile /workspace/research/cycle-oja-optimizer-probes/oja_event_burst_projector_probe.py
uv run --with torch python /workspace/research/cycle-oja-optimizer-probes/oja_event_burst_projector_probe.py --self-test
uv run --with torch python /workspace/research/cycle-oja-optimizer-probes/oja_event_burst_projector_probe.py --run-id C2_event_burst_oja_projector_corrected_20260501T020221Z --write-report
```

## Results
| Strategy | Capture | Post-switch capture | Drift capture | Dist to oracle | Cos(Pg, oracle Pg) | Switch lag | Drift lag | Wall/seed (s) | Wall/cont | Oja updates | SVD refreshes | Triggers | False trig | Missed trig |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rolling_svd_oracle | 0.4893 | 0.4350 | 0.4850 | 0.0001 | 1.0000 | 0 | 0 | 0.0320 | 0.68x | 0 | 897 | 0.0 | 0.0 | 0.0 |
| periodic_svd | 0.3656 | 0.2566 | 0.3587 | 0.3784 | 0.8646 | n/a | n/a | 0.0355 | 0.75x | 0 | 12 | 0.0 | 0.0 | 0.0 |
| continuous_oja | 0.8730 | 0.8601 | 0.8772 | 0.5635 | 0.8166 | 0 | 0 | 0.0472 | 1.00x | 900 | 0 | 0.0 | 0.0 | 0.0 |
| event_burst_oja | 0.5603 | 0.5087 | 0.5788 | 0.5411 | 0.8179 | 15 | 0 | 0.0452 | 0.96x | 383 | 0 | 16.4 | 8.4 | 0.0 |
| fixed_burst_oja | 0.3936 | 0.2437 | 0.4273 | 0.6258 | 0.7420 | 65 | 0 | 0.0334 | 0.71x | 192 | 0 | 0.0 | 0.0 | 0.0 |
| frozen_initial | 0.1728 | 0.0240 | 0.0376 | 0.7510 | 0.3728 | n/a | n/a | 0.0298 | 0.63x | 0 | 0 | 0.0 | 0.0 | 0.0 |

Continuous Oja update denominator: `900` Oja updates/seed.

## Analysis
- Captured energy is `||P g||^2 / ||g||^2`; projector distance is normalized Frobenius distance to the rolling SVD oracle projector; update cosine is between diagnostic projected SGD directions `P g` and `P_oracle g`.
- The event detector is intentionally cheap: it uses only the current maintained projector and the current gradient, plus one scalar EMA. It does not inspect the rolling SVD oracle.
- False triggers are trigger steps outside the post-switch or drift evaluation windows. Missed triggers count the abrupt switch and gradual drift windows with no event trigger.
- The useful-control gate requires event-burst Oja to be close to continuous Oja on adaptation lag, post-switch/drift captured energy, and projector distance, while using `<=50%` of continuous Oja updates and `<=75%` of continuous wall time. The false-trigger budget is `<=2` per seed on average.
- Wall time is CPU Python/PyTorch toy timing. The update/refresh counts are included because they are a more stable proxy for algorithmic cost, but wall time remains part of the stop/promote rule.

## Negative And Null Findings
- A positive gate requires event-burst Oja to approach continuous Oja adaptation with materially fewer Oja updates and to beat both frozen and fixed low-frequency Oja. Failing this gate recommends stopping this adjacent direction rather than promoting it to neural runs.
- This probe can show state-maintenance behavior only. It cannot establish optimizer quality, convergence, memory savings, or GPU kernel efficiency.

## Limitations
- Synthetic gradient streams are Gaussian with controlled covariance changes; real neural gradients may have heavier tails, optimizer-coupled dynamics, layerwise scale changes, and warmup effects.
- Detector thresholds were hand-set once, not swept. A more favorable detector might exist, but that would need to beat fixed schedules after accounting for tuning complexity.
- The rolling SVD oracle is used as a measurement reference, not a feasible optimizer-side cost at neural scale.
- Single CPU toy timings should not be interpreted as implementation-level performance claims.

## Next Gate Recommendation
**stop**. event wall time 0.96x continuous is not <=0.75x; event post-switch captured energy is not >=90% of continuous Oja; event drift captured energy is not >=90% of continuous Oja; event detector has 8.4 false triggers/seed on average
