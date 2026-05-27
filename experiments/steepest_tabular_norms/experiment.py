"""Experiment runner: enumerate datasets, run all (dataset, norm, seed) combos."""
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import preprocess_dataset
from optimizers import NORM_NAMES
from train import train_one_run

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

N_EPOCHS = 100
SEEDS = [0, 1, 2]
LR_START = 1e-2
LR_END = 1e-6

# Curated list of 55 PMLB datasets in the 500–50,000 sample range.
# Selected to cover classification and regression, varied sizes/dimensionalities.
# Dataset names verified against pmlb.all_summary_stats.tsv.
DATASET_NAMES = [
    # --- Classification (small, <2k samples) ---
    "wdbc",                     # 569 × 30
    "australian",               # 690 × 14
    "breast_w",                 # 699 × 9
    "pima",                     # 768 × 8  (Pima diabetes dataset)
    "analcatdata_authorship",   # 841 × 70
    "vehicle",                  # 846 × 18
    "tic_tac_toe",              # 958 × 9
    "vowel",                    # 990 × 13
    "german",                   # 1000 × 20
    "credit_g",                 # 1000 × 20
    "credit_a",                 # 690 × 15
    "monk1",                    # 556 × 6
    "monk2",                    # 601 × 6
    "monk3",                    # 554 × 6
    # --- Classification (medium, 1k–5k) ---
    "contraceptive",            # 1473 × 9
    "yeast",                    # 1479 × 8
    "wine_quality_red",         # 1599 × 11
    "car",                      # 1728 × 6
    "car_evaluation",           # 1728 × 21
    "mfeat_karhunen",           # 2000 × 64
    "mfeat_fourier",            # 2000 × 76
    "segmentation",             # 2310 × 19
    "hypothyroid",              # 3163 × 25
    "splice",                   # 3188 × 60
    "chess",                    # 3196 × 36
    "kr_vs_kp",                 # 3196 × 36
    "led24",                    # 3200 × 24
    "allhypo",                  # 3770 × 29
    "allhyper",                 # 3771 × 29
    "dis",                      # 3772 × 29
    "spambase",                 # 4601 × 57
    "wine_quality_white",       # 4898 × 11
    # --- Classification (large, 5k–50k) ---
    "churn",                    # 5000 × 20
    "waveform_21",              # 5000 × 21
    "waveform_40",              # 5000 × 40
    "phoneme",                  # 5404 × 5
    "page_blocks",              # 5473 × 10
    "texture",                  # 5500 × 40
    "optdigits",                # 5620 × 64
    "satimage",                 # 6435 × 36
    "ann_thyroid",              # 7200 × 21
    "twonorm",                  # 7400 × 20
    "mushroom",                 # 8124 × 22
    "coil2000",                 # 9822 × 85
    "pendigits",                # 10992 × 16
    "nursery",                  # 12958 × 8
    "magic",                    # 19020 × 10
    "adult",                    # 48842 × 14
    # --- Regression (varied) ---
    "522_pm10",                 # 500 × 7
    "547_no2",                  # 500 × 7
    "1028_SWD",                 # 1000 × 10
    "1030_ERA",                 # 1000 × 4
    "529_pollen",               # 3848 × 4
    "503_wind",                 # 6574 × 14
    "225_puma8NH",              # 8192 × 8
    "197_cpu_act",              # 8192 × 21
    "562_cpu_small",            # 8192 × 12
    "537_houses",               # 20640 × 8
    "215_2dplanes",             # 40768 × 10
    "564_fried",                # 40768 × 10
]


def run_all(
    dataset_names: list[str] | None = None,
    norms: list[str] | None = None,
    seeds: list[int] | None = None,
    collect_layer_stats: bool = True,
    resume: bool = True,
) -> pd.DataFrame:
    """Run all experiments and return results DataFrame."""
    if dataset_names is None:
        dataset_names = DATASET_NAMES
    if norms is None:
        norms = NORM_NAMES
    if seeds is None:
        seeds = SEEDS

    results_file = RESULTS_DIR / "raw_results.jsonl"
    completed = set()
    if resume and results_file.exists():
        with open(results_file) as f:
            for line in f:
                r = json.loads(line)
                completed.add((r["dataset"], r["norm"], r["seed"]))
        print(f"Resuming: {len(completed)} runs already done.")

    rows = []
    total = len(dataset_names) * len(norms) * len(seeds)
    done = 0

    for ds_name in dataset_names:
        # Load dataset once per dataset name
        try:
            data = preprocess_dataset(ds_name, seed=42)
        except Exception as e:
            print(f"  [SKIP] {ds_name}: {e}")
            continue

        for norm in norms:
            for seed in seeds:
                done += 1
                key = (ds_name, norm, seed)
                if key in completed:
                    continue

                t0 = time.time()
                try:
                    result = train_one_run(
                        data,
                        norm=norm,
                        seed=seed,
                        n_epochs=N_EPOCHS,
                        lr_start=LR_START,
                        lr_end=LR_END,
                        collect_layer_stats=collect_layer_stats,
                    )
                    row = {
                        "dataset": ds_name,
                        "norm": norm,
                        "seed": seed,
                        "metric": result["metric"],
                        "task": result["task"],
                        "n_samples": data["n_samples"],
                        "n_features": data["n_features"],
                        "elapsed": time.time() - t0,
                        "layer_stats": result["layer_stats"],
                    }
                except Exception as e:
                    print(f"  [ERROR] {ds_name}/{norm}/seed={seed}: {e}")
                    traceback.print_exc()
                    continue

                # Save immediately for resumability
                with open(results_file, "a") as f:
                    # Serialize layer_stats separately
                    row_save = {k: v for k, v in row.items() if k != "layer_stats"}
                    f.write(json.dumps(row_save) + "\n")

                if collect_layer_stats and result["layer_stats"]:
                    ls_file = RESULTS_DIR / f"layer_stats_{ds_name}_{norm}_{seed}.json"
                    with open(ls_file, "w") as f:
                        json.dump(result["layer_stats"], f)

                rows.append(row)
                elapsed = row["elapsed"]
                print(
                    f"[{done}/{total}] {ds_name:30s} {norm:12s} seed={seed}"
                    f"  metric={row['metric']:.4f}  t={elapsed:.1f}s"
                )

    # Also load previously completed rows
    if resume and results_file.exists():
        with open(results_file) as f:
            for line in f:
                r = json.loads(line)
                if (r["dataset"], r["norm"], r["seed"]) not in {
                    (x["dataset"], x["norm"], x["seed"]) for x in rows
                }:
                    rows.append(r)

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(RESULTS_DIR / "raw_results.parquet")
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--no-layer-stats", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--norms", nargs="*", default=None)
    args = parser.parse_args()

    df = run_all(
        dataset_names=args.datasets,
        norms=args.norms,
        collect_layer_stats=not args.no_layer_stats,
    )
    print(f"\nDone. {len(df)} total rows collected.")
