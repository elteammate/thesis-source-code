# C43 Cautious AdamW Transient Profiling

## Summary

C-AdamW was profiled against the matching AdamW update on representative cached small cells using isolated child processes per cell, optimizer, and repeat. Overall overhead classification: **material**. Do not use C-AdamW for memory-efficiency or throughput claims without a fused/more careful implementation; include transient profiling beside future small-cell results.

This is a profiling result only. It makes no optimizer-quality claim beyond confirming that the short runs completed without nonfinite losses.

## Method

- C-AdamW implementation: C37/C40 convention, `mask = (update * grad) > 0`, rescale by `numel / kept`, zero update if no coordinates are kept, same AdamW `m`/`v` persistent state.
- Cells: Fashion-MNIST tiny CNN from cached `/data/vision/fashion_mnist` and sklearn digits tiny MLP. If `mnist` appears in this report, it used the same C38 tiny CNN shape on cached `/data/vision/mnist`.
- Measurement: 5 repeats per optimizer/cell, 20 warmup steps, 500 measured steps, batch 128, train cache size 4096, LR 0.001, WD 0.01.
- Device request: `cuda`; environment: torch `2.11.0+cu128`, CUDA available `True`.
- Peak RSS is process-level `ru_maxrss` from isolated children. CUDA peak uses `torch.cuda.max_memory_allocated` after warmup/reset. Allocation proxy estimates extra C-AdamW temporary bytes above the shared AdamW update tensor per optimizer step.

Command:

```bash
uv run python /workspace/research/cycle-cautious-adamw-transient-profiling/cautious_adamw_transient_profile.py parent --run-id C43_cautious_adamw_transient_20260501T050120Z --tasks fashion_mnist,mnist,sklearn_digits --device cuda --repeats 5 --steps 500 --warmup-steps 20 --batch-size 128 --train-size 4096 --lr 0.001 --weight-decay 0.01 --torch-threads 1 --output-dir /workspace/research/cycle-cautious-adamw-transient-profiling/artifacts/C43_cautious_adamw_transient_20260501T050120Z --report-path /workspace/reports/C43_cautious_adamw_transient_profiling.md
```

Other commands run:

```bash
uv run python -m py_compile /workspace/research/cycle-cautious-adamw-transient-profiling/cautious_adamw_transient_profile.py
uv run python /workspace/research/cycle-cautious-adamw-transient-profiling/cautious_adamw_transient_profile.py child --run-id C43_smoke --task sklearn_digits --optimizer cautious_adamw --device cpu --repeat 0 --seed 43 --steps 2 --warmup-steps 1 --batch-size 16 --train-size 128 --lr 0.001 --weight-decay 0.01 --beta1 0.9 --beta2 0.999 --torch-threads 1
uv run python /workspace/research/cycle-cautious-adamw-transient-profiling/cautious_adamw_transient_profile.py child --run-id C43_smoke_digits_cuda --task sklearn_digits --optimizer adamw --device cuda --repeat 0 --seed 43 --steps 2 --warmup-steps 1 --batch-size 16 --train-size 4096 --lr 0.001 --weight-decay 0.01 --beta1 0.9 --beta2 0.999 --torch-threads 1
uv run python /workspace/research/cycle-cautious-adamw-transient-profiling/cautious_adamw_transient_profile.py summarize --events-path /workspace/research/cycle-cautious-adamw-transient-profiling/artifacts/C43_cautious_adamw_transient_20260501T050120Z/events.jsonl --output-dir /workspace/research/cycle-cautious-adamw-transient-profiling/artifacts/C43_cautious_adamw_transient_20260501T050120Z --report-path /workspace/reports/C43_cautious_adamw_transient_profiling.md
```

## Results

| task | arch | device | AdamW wall s | C-AdamW wall s | wall overhead | AdamW RSS MB | C-AdamW RSS MB | RSS overhead | AdamW CUDA MB | C-AdamW CUDA MB | CUDA overhead | extra proxy MB/step | gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fashion_mnist | tiny_cnn | cuda | 1.2103 | 2.1676 | 79.1% | 1591.1 | 1623.6 | 2.0% | 40.146 | 40.146 | 0.0% | 0.0492 | material |
| mnist | tiny_cnn | cuda | 1.2417 | 2.1466 | 72.9% | 1591.3 | 1624.2 | 2.1% | 40.146 | 40.146 | 0.0% | 0.0492 | material |
| sklearn_digits | tiny_mlp | cuda | 1.6837 | 1.9469 | 15.6% | 1383.1 | 1416.0 | 2.4% | 18.117 | 18.117 | 0.0% | 0.2130 | moderate |

Optimizer-step-only timing and sanity fields:

| task | optimizer | optimizer step wall s | mask keep frac | persistent state bytes | nonfinite |
| --- | --- | --- | --- | --- | --- |
| fashion_mnist | adamw | 0.6504 | n/a | 30544 | 0 |
| fashion_mnist | cautious_adamw | 1.3386 | 0.643 | 30544 | 0 |
| mnist | adamw | 0.6467 | n/a | 30544 | 0 |
| mnist | cautious_adamw | 1.3155 | 0.650 | 30544 | 0 |
| sklearn_digits | adamw | 0.8521 | n/a | 132176 | 0 |
| sklearn_digits | cautious_adamw | 1.1611 | 0.564 | 132176 | 0 |

## Gate

| task | arch | classification | wall overhead | peak metric | peak overhead | persistent state equal | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fashion_mnist | tiny_cnn | material | 79.1% | peak_cuda_allocated_mb | 0.0% | True | 0 |
| mnist | tiny_cnn | material | 72.9% | peak_cuda_allocated_mb | 0.0% | True | 0 |
| sklearn_digits | tiny_mlp | moderate | 15.6% | peak_cuda_allocated_mb | 0.0% | True | 0 |

## Negative And Null Findings

- The first full parent command used `--steps 120` and failed only when it reached sklearn digits because the requested `train_size=4096` left too few held-out rows for a stratified split. The loader was fixed to leave 10 held-out rows; partial artifacts from that failed run are not used for the final tables.
- CUDA peak allocated memory did not increase in these cells: AdamW and C-AdamW both measured 40.146 MB on the tiny CNN cells and 18.117 MB on sklearn digits.
- Persistent optimizer state matched AdamW in every cell: 30,544 bytes for tiny CNN and 132,176 bytes for digits MLP.
- No measured child run reported nonfinite loss or gradient.

## Artifacts

- Raw measurements: `/workspace/research/cycle-cautious-adamw-transient-profiling/artifacts/C43_cautious_adamw_transient_20260501T050120Z/raw_measurements.csv`
- Aggregate: `/workspace/research/cycle-cautious-adamw-transient-profiling/artifacts/C43_cautious_adamw_transient_20260501T050120Z/aggregate.csv`
- Paired overheads: `/workspace/research/cycle-cautious-adamw-transient-profiling/artifacts/C43_cautious_adamw_transient_20260501T050120Z/paired_overheads.csv`
- Gate: `/workspace/research/cycle-cautious-adamw-transient-profiling/artifacts/C43_cautious_adamw_transient_20260501T050120Z/gate.csv`
- Events JSONL: `/workspace/research/cycle-cautious-adamw-transient-profiling/artifacts/C43_cautious_adamw_transient_20260501T050120Z/events.jsonl`
- Summary JSON: `/workspace/research/cycle-cautious-adamw-transient-profiling/artifacts/C43_cautious_adamw_transient_20260501T050120Z/summary.json`

## Limitations

- These are tiny cached cells and short profiling loops; they are not throughput benchmarks for larger models.
- RSS is process peak and includes Python/import/data setup effects despite child isolation, so CUDA peak and the static allocation proxy are cleaner indicators of device transient overhead.
- The local optimizer intentionally mirrors prior C37/C40 semantics rather than using a fused production AdamW kernel; a fused implementation could change both wall time and peak temporaries.
- CUDA timing synchronizes around optimizer steps to make measured wall time meaningful, which can reduce absolute throughput relative to an unsynchronized training script.
