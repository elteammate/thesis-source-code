#!/usr/bin/env python3
"""Small robustness sweep for denominator-aware Adam momentum compression."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from adam_momentum_compression_probe import (
    JsonlLogger,
    TinyMLP,
    VariantConfig,
    load_dataset,
    run_variant,
    set_deterministic,
    utc_now,
)


def parse_int_csv(text: str) -> List[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def parse_quantile_csv(text: str) -> List[float]:
    values = []
    for part in text.split(","):
        part = part.strip().lower().removeprefix("q")
        if not part:
            continue
        value = float(part)
        values.append(value / 100.0 if value > 1.0 else value)
    return values


def quantile_label(value: Optional[float]) -> str:
    if value is None:
        return "none"
    return f"q{int(round(value * 100))}"


def finite_values(values: Iterable[Optional[float]]) -> np.ndarray:
    return np.asarray(
        [v for v in values if v is not None and math.isfinite(float(v))],
        dtype=np.float64,
    )


def stats(values: Iterable[Optional[float]]) -> Dict[str, Optional[float]]:
    arr = finite_values(values)
    if arr.size == 0:
        return {"mean": None, "min": None, "max": None}
    return {"mean": float(arr.mean()), "min": float(arr.min()), "max": float(arr.max())}


def layer_worst_cosine(result: Dict[str, object]) -> Optional[float]:
    layer_stats = result["update_cosine_by_layer"]
    values = [
        layer_summary["mean"]
        for layer_summary in layer_stats.values()
        if layer_summary["mean"] is not None and math.isfinite(layer_summary["mean"])
    ]
    if not values:
        return None
    return float(min(values))


def variant_key(result: Dict[str, object]) -> Tuple[str, int, Optional[float]]:
    mode = "adam_full"
    quantile = None
    if result["kind"] != "full":
        if result["denominator_floor_quantile"] is not None:
            mode = "denom_floor"
            quantile = float(result["denominator_floor_quantile"])
        elif result["mask_v_quantile"] is not None:
            mode = "vmask"
            quantile = float(result["mask_v_quantile"])
        else:
            mode = str(result["kind"])
    return mode, int(result["rank"]), quantile


def aggregate(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, int, Optional[float]], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        if row["kind"] == "full":
            continue
        grouped[variant_key(row)].append(row)

    summaries = []
    for (mode, rank, quantile), group in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or -1.0)
    ):
        pass_flags = [bool(row["gate_pass"]) for row in group]
        summaries.append(
            {
                "mode": mode,
                "rank": rank,
                "quantile": quantile_label(quantile),
                "runs": len(group),
                "pass_count": int(sum(pass_flags)),
                "nonfinite_count": int(sum(bool(row["nonfinite"]) for row in group)),
                "mean_update_cosine": stats(
                    row["update_cosine_all_matrix_layers"]["mean"] for row in group
                ),
                "worst_layer_update_cosine": stats(row["worst_layer_update_cosine"] for row in group),
                "relative_eval_loss_gap_vs_adam": stats(row["relative_eval_loss_gap_vs_adam"] for row in group),
                "eval_accuracy": stats(row["eval_accuracy"] for row in group),
                "state_reduction": stats(row["optimizer_state_reduction_vs_full"] for row in group),
                "wall_time_sec": stats(row["wall_time_sec"] for row in group),
                "robust_gate_pass": int(sum(pass_flags)) == len(group),
            }
        )
    return summaries


def make_variants(ranks: List[int], quantiles: List[float], include_masks: bool) -> List[VariantConfig]:
    variants = []
    for rank in ranks:
        for q in quantiles:
            variants.append(
                VariantConfig(
                    f"svd_rank{rank}_denom_floor_{quantile_label(q)}",
                    "svd",
                    rank,
                    denom_floor_quantile=q,
                )
            )
        if include_masks:
            for q in quantiles:
                variants.append(
                    VariantConfig(
                        f"svd_rank{rank}_vmask_{quantile_label(q)}",
                        "svd",
                        rank,
                        mask_v_quantile=q,
                    )
                )
    return variants


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("logs"))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--ranks", default="8,16,32")
    parser.add_argument("--quantiles", default="15,20,25")
    parser.add_argument("--no-masks", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-size", type=int, default=2048)
    parser.add_argument("--eval-size", type=int, default=1024)
    parser.add_argument(
        "--dataset",
        choices=["sklearn_digits", "mnist", "fashion_mnist", "fake", "auto"],
        default="sklearn_digits",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--log-every", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = parse_int_csv(args.seeds)
    ranks = parse_int_csv(args.ranks)
    quantiles = parse_quantile_csv(args.quantiles)
    run_id = args.run_id or "C5_adam_momentum_compression_sweep_" + datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    logger = JsonlLogger(output_dir / f"{run_id}.jsonl", run_id)
    device = torch.device("cpu")

    logger.write(
        event="run_start",
        phase="setup",
        step=0,
        status="starting",
        config={
            "seeds": seeds,
            "ranks": ranks,
            "quantiles": quantiles,
            "dataset": args.dataset,
            "epochs": args.epochs,
            "train_size": args.train_size,
            "eval_size": args.eval_size,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "eps": args.eps,
        },
        message="Robustness sweep for q20-style denominator floors and v masks.",
    )

    rows: List[Dict[str, object]] = []
    dataset_names = []
    variants = make_variants(ranks, quantiles, include_masks=not args.no_masks)
    for seed in seeds:
        seed_args = argparse.Namespace(**vars(args))
        seed_args.seed = seed
        set_deterministic(seed)
        dataset_name, train_subset, eval_subset = load_dataset(
            output_dir / "data", args.train_size, args.eval_size, seed, args.dataset
        )
        dataset_names.append(dataset_name)
        initial_model = TinyMLP().to(device)
        initial_state = {k: v.detach().clone() for k, v in initial_model.state_dict().items()}
        baseline = run_variant(
            VariantConfig("adam_full", "full", 0),
            initial_state,
            train_subset,
            eval_subset,
            seed_args,
            device,
            logger,
        )
        baseline["seed"] = seed
        baseline["relative_eval_loss_gap_vs_adam"] = 0.0
        baseline["worst_layer_update_cosine"] = None
        baseline["gate_pass"] = True
        rows.append(baseline)

        for variant in variants:
            result = run_variant(
                variant,
                initial_state,
                train_subset,
                eval_subset,
                seed_args,
                device,
                logger,
            )
            mean_cos = result["update_cosine_all_matrix_layers"]["mean"]
            loss_gap = (result["eval_loss"] - baseline["eval_loss"]) / max(
                1e-12, baseline["eval_loss"]
            )
            state_reduction = result["optimizer_state_reduction_vs_full"]
            result["seed"] = seed
            result["relative_eval_loss_gap_vs_adam"] = float(loss_gap)
            result["worst_layer_update_cosine"] = layer_worst_cosine(result)
            result["gate_pass"] = (
                not result["nonfinite"]
                and mean_cos is not None
                and mean_cos >= 0.98
                and loss_gap <= 0.01
                and state_reduction >= 0.30
            )
            rows.append(result)

    summary = aggregate(rows)
    robust_passes = [item for item in summary if item["robust_gate_pass"]]
    assessment = "continue" if robust_passes else "stop"
    result_path = output_dir / f"{run_id}_results.json"
    payload = {
        "run_id": run_id,
        "timestamp": utc_now(),
        "dataset": sorted(set(dataset_names)),
        "device": str(device),
        "config": vars(args)
        | {
            "output_dir": str(output_dir),
            "run_id": run_id,
            "seeds": seeds,
            "ranks": ranks,
            "quantiles": quantiles,
        },
        "decision_rule": (
            "continue only if every seed for a state-reducing variant reaches "
            "mean update cosine >= 0.98, eval loss gap <= 1%, and state reduction >= 30%"
        ),
        "rows": rows,
        "summary": summary,
        "gate_assessment": {
            "overall": assessment,
            "robust_passing_variants": robust_passes,
        },
        "artifacts": {
            "jsonl_log": str(logger.path),
            "results_json": str(result_path),
        },
    }
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.write(
        event="run_end",
        phase="done",
        step=0,
        status="completed",
        message=f"overall gate: {assessment}",
        artifacts={"results_json": str(result_path)},
    )
    print(json.dumps({"run_id": run_id, "summary": summary, "gate_assessment": payload["gate_assessment"]}, indent=2))


if __name__ == "__main__":
    main()
