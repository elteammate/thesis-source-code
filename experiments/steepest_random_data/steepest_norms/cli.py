from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import optuna
import pandas as pd
import plotly.express as px

from .analysis import analyze_experiment
from .data import load_mnist_tensors, subset_mnist
from .optimizers import orthogonalization_error
from .report import write_report
from .train import TrainConfig, run_training
from .utils import ensure_dir, write_json


OPTIMIZERS = ["l2", "sign", "nuclear", "spectral_exact", "spectral", "adam", "sgd", "muon"]
CONDITIONS = ["normal", "shuffled"]


def _summary_writer(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def smoke(args) -> None:
    out = ensure_dir(args.artifact_dir)
    data = load_mnist_tensors(args.data_root)
    rows = []
    conditions = args.conditions if args.conditions else CONDITIONS
    for condition in conditions:
        for optimizer in args.optimizers:
            lr = args.lr_sign if optimizer == "sign" else args.lr
            if optimizer == "nuclear":
                lr = args.lr_nuclear
            if optimizer == "spectral":
                lr = args.lr_spectral
            if optimizer == "spectral_exact":
                lr = args.lr_spectral_exact
            if optimizer == "adam":
                lr = args.lr_adam
            if optimizer == "sgd":
                lr = args.lr_sgd
            if optimizer == "muon":
                lr = args.lr_muon
            steps = args.steps
            if condition == "shuffled":
                steps = args.shuffled_steps
                lr = getattr(args, f"lr_shuffled_{optimizer}")
            cfg = TrainConfig(
                optimizer=optimizer,
                condition=condition,
                seed=args.seed,
                lr=lr,
                steps=steps,
                batch_size=args.batch_size,
                label_seed=args.label_seed,
                ns_steps=args.ns_steps,
                device=args.device,
            )
            rows.append(run_training(data, cfg, out / "smoke", f"smoke_{condition}_{optimizer}"))
    _summary_writer(out / "smoke_results.csv", rows)
    failed = [r for r in rows if float(r["final_loss"]) >= float(r["initial_loss"])]
    shuffled_failed = [
        r
        for r in rows
        if r["condition"] == "shuffled" and float(r["final_loss"]) > args.shuffled_threshold
    ]
    mem_data = subset_mnist(data, args.mem_samples)
    mem_cfg = TrainConfig(
        optimizer="sgd",
        condition="shuffled",
        seed=args.seed + 777,
        lr=args.mem_lr,
        steps=args.mem_steps,
        batch_size=min(args.batch_size, args.mem_samples),
        label_seed=args.label_seed,
        ns_steps=args.ns_steps,
        device=args.device,
    )
    mem_result = run_training(mem_data, mem_cfg, out / "smoke", "smoke_shuffled_memorization_sgd")
    shuffled_ok = float(mem_result["final_loss"]) < args.mem_threshold
    mem_result["condition"] = "shuffled_subset"
    mem_result["optimizer"] = "sgd_memorization_check"
    _summary_writer(out / "smoke_memorization_result.csv", [mem_result])
    if failed:
        write_json(out / "smoke_failure.json", {"failed_loss_reduction": failed, "shuffled_memorization_ok": shuffled_ok})
        raise SystemExit(f"smoke failed: {len(failed)} optimizer-condition runs did not reduce loss")
    if shuffled_failed:
        write_json(out / "smoke_failure.json", {"failed_shuffled_full_mnist": shuffled_failed})
        raise SystemExit(
            f"smoke failed: {len(shuffled_failed)} shuffled full-MNIST optimizer runs "
            f"did not drop below {args.shuffled_threshold}"
        )
    if not shuffled_ok:
        write_json(out / "smoke_failure.json", {"failed_loss_reduction": [], "shuffled_memorization_result": mem_result})
        raise SystemExit(
            f"smoke failed: shuffled-label subset memorization final loss {float(mem_result['final_loss']):.4f} "
            f"did not drop below {args.mem_threshold}"
        )
    failure_path = out / "smoke_failure.json"
    if failure_path.exists():
        failure_path.unlink()
    err = orthogonalization_error(__import__("torch").randn(512, 784), steps=args.ns_steps)
    write_json(out / "orthogonalization_check.json", {"mean_abs_singular_value_error": err, "ns_steps": args.ns_steps})
    print(f"smoke passed; orthogonalization mean abs singular-value error={err:.6f}")


def tune(args) -> None:
    out = ensure_dir(args.artifact_dir)
    data = load_mnist_tensors(args.data_root)
    optuna_dir = ensure_dir(out / "optuna")
    rows = []
    trial_rows = []
    conditions = args.conditions if args.conditions else CONDITIONS
    for condition in conditions:
        for optimizer in args.optimizers:
            study_suffix = f"_{args.study_suffix}" if args.study_suffix else ""
            study_name = f"{condition}_{optimizer}{study_suffix}"
            storage = f"sqlite:///{optuna_dir / (study_name + '.db')}"
            study = optuna.create_study(
                study_name=study_name,
                storage=storage,
                load_if_exists=True,
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=args.seed),
            )

            def objective(trial: optuna.Trial) -> float:
                lr_low, lr_high = lr_bounds(args, optimizer)
                lr = trial.suggest_float("lr", lr_low, lr_high, log=True)
                cfg = TrainConfig(
                    optimizer=optimizer,
                    condition=condition,
                    seed=args.seed + trial.number,
                    lr=lr,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    label_seed=args.label_seed,
                    ns_steps=args.ns_steps,
                    device=args.device,
                )
                result = run_training(data, cfg, out / "tuning_runs", f"tune_{condition}_{optimizer}_{trial.number}", save_curve=False)
                return float(result["late_avg_loss"])

            remaining = max(0, args.trials - len(study.trials))
            if remaining:
                study.optimize(objective, n_trials=remaining)
            rows.append(
                {
                    "condition": condition,
                    "optimizer": optimizer,
                    "best_lr": study.best_params["lr"],
                    "best_value": study.best_value,
                    "n_trials": len(study.trials),
                    "steps": args.steps,
                    "study_name": study_name,
                    "storage": storage,
                }
            )
            for trial in study.trials:
                trial_rows.append(
                    {
                        "condition": condition,
                        "optimizer": optimizer,
                        "study_name": study_name,
                        "number": trial.number,
                        "value": trial.value,
                        "lr": trial.params.get("lr"),
                        "steps": args.steps,
                        "state": str(trial.state),
                    }
                )
    tuning_path = out / "tuning_results.csv"
    trial_path = out / "optuna_trials.csv"
    if args.append and tuning_path.exists():
        old = pd.read_csv(tuning_path)
        new = pd.DataFrame(rows)
        key_cols = ["condition", "optimizer"]
        merged = pd.concat([old[~old.set_index(key_cols).index.isin(new.set_index(key_cols).index)], new], ignore_index=True)
        merged.to_csv(tuning_path, index=False)
    else:
        _summary_writer(tuning_path, rows)
    if args.append and trial_path.exists():
        old_trials = pd.read_csv(trial_path)
        new_trials = pd.DataFrame(trial_rows)
        if "study_name" in old_trials.columns and not new_trials.empty:
            old_trials = old_trials[~old_trials["study_name"].isin(new_trials["study_name"].unique())]
        pd.concat([old_trials, new_trials], ignore_index=True).to_csv(trial_path, index=False)
    else:
        _summary_writer(trial_path, trial_rows)
    plot_optuna(out)


def lr_bounds(args, optimizer: str) -> tuple[float, float]:
    low = getattr(args, f"lr_low_{optimizer}")
    high = getattr(args, f"lr_high_{optimizer}")
    return (args.lr_low if low is None else low, args.lr_high if high is None else high)


def plot_optuna(out: Path) -> None:
    trials_path = out / "optuna_trials.csv"
    if not trials_path.exists():
        return
    df = pd.read_csv(trials_path)
    plots = ensure_dir(out / "plots")
    fig = px.scatter(
        df.dropna(subset=["value", "lr"]),
        x="lr",
        y="value",
        color="optimizer",
        facet_col="condition",
        log_x=True,
        hover_data=["number"],
        title="Optuna Initial Learning Rate Search",
    )
    fig.write_html(plots / "optuna_search_plots.html")


def experiment(args) -> None:
    out = ensure_dir(args.artifact_dir)
    data = load_mnist_tensors(args.data_root)
    tuning = pd.read_csv(out / "tuning_results.csv")
    lr_map = {(r["condition"], r["optimizer"]): float(r["best_lr"]) for r in tuning.to_dict("records")}
    summaries = []
    conditions = args.conditions if args.conditions else CONDITIONS
    for condition in conditions:
        for optimizer in args.optimizers:
            for seed in range(args.seed, args.seed + args.seeds):
                steps = args.steps
                if condition == "normal" and args.normal_steps is not None:
                    steps = args.normal_steps
                if condition == "shuffled" and args.shuffled_steps is not None:
                    steps = args.shuffled_steps
                cfg = TrainConfig(
                    optimizer=optimizer,
                    condition=condition,
                    seed=seed,
                    lr=lr_map[(condition, optimizer)],
                    steps=steps,
                    batch_size=args.batch_size,
                    label_seed=args.label_seed,
                    ns_steps=args.ns_steps,
                    device=args.device,
                )
                run_id = f"exp_{condition}_{optimizer}_seed{seed}_steps{steps}"
                summaries.append(run_training(data, cfg, out / "runs", run_id))
    summary_path = out / "experiment_summaries.csv"
    if args.append and summary_path.exists():
        old_summaries = pd.read_csv(summary_path)
        new_summaries = pd.DataFrame(summaries)
        key_cols = ["condition", "optimizer"]
        old_summaries = old_summaries[
            ~old_summaries.set_index(key_cols).index.isin(new_summaries.set_index(key_cols).index)
        ]
        summaries_df = pd.concat([old_summaries, new_summaries], ignore_index=True)
        summaries_df.to_csv(summary_path, index=False)
        summaries = summaries_df.to_dict("records")
    else:
        _summary_writer(summary_path, summaries)
    curve_frames = [pd.read_csv(r["curve_path"]) for r in summaries]
    curves = pd.concat(curve_frames, ignore_index=True)
    meta = pd.DataFrame(summaries)[["run_id", "condition", "optimizer", "seed"]]
    curves = curves.merge(meta, on="run_id", how="left")
    curves.to_csv(out / "loss_curves.csv", index=False)


def analyze(args) -> None:
    paths = analyze_experiment(args.artifact_dir)
    report_path = write_report(args.artifact_dir)
    print("analysis complete")
    for key, value in paths.items():
        print(f"{key}: {value}")
    print(f"report: {report_path}")


def run_all(args) -> None:
    if args.clean and Path(args.artifact_dir).exists():
        shutil.rmtree(args.artifact_dir)
    smoke(args)
    tune(args)
    experiment(args)
    analyze(args)


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact-dir", default="artifacts/steepest_norms")
    parser.add_argument("--data-root", default="/data/vision/mnist")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--label-seed", type=int, default=12345)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--ns-steps", type=int, default=20)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("smoke")
    add_common(p)
    p.add_argument("--steps", type=int, default=140)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    p.add_argument("--optimizers", nargs="+", choices=OPTIMIZERS, default=OPTIMIZERS)
    p.add_argument("--shuffled-steps", type=int, default=10000)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--lr-sign", type=float, default=0.001)
    p.add_argument("--lr-nuclear", type=float, default=0.015)
    p.add_argument("--lr-spectral", type=float, default=0.08)
    p.add_argument("--lr-spectral-exact", type=float, default=0.015)
    p.add_argument("--lr-adam", type=float, default=0.001)
    p.add_argument("--lr-sgd", type=float, default=0.1)
    p.add_argument("--lr-muon", type=float, default=0.03)
    p.add_argument("--lr-shuffled-l2", type=float, default=0.9731733757311325)
    p.add_argument("--lr-shuffled-sign", type=float, default=0.0027040241336616757)
    p.add_argument("--lr-shuffled-nuclear", type=float, default=0.10568345633324691)
    p.add_argument("--lr-shuffled-spectral", type=float, default=0.8)
    p.add_argument("--lr-shuffled-spectral-exact", type=float, default=0.10568345633324691)
    p.add_argument("--lr-shuffled-adam", type=float, default=0.001)
    p.add_argument("--lr-shuffled-sgd", type=float, default=0.1)
    p.add_argument("--lr-shuffled-muon", type=float, default=0.03)
    p.add_argument("--shuffled-threshold", type=float, default=1.0)
    p.add_argument("--mem-samples", type=int, default=256)
    p.add_argument("--mem-steps", type=int, default=1200)
    p.add_argument("--mem-lr", type=float, default=0.5)
    p.add_argument("--mem-threshold", type=float, default=0.3)
    p.set_defaults(func=smoke)

    p = sub.add_parser("tune")
    add_common(p)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--trials", type=int, default=6)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    p.add_argument("--optimizers", nargs="+", choices=OPTIMIZERS, default=OPTIMIZERS)
    p.add_argument("--study-suffix", default="")
    p.add_argument("--append", action="store_true")
    p.add_argument("--lr-low", type=float, default=1e-5)
    p.add_argument("--lr-high", type=float, default=2e-1)
    p.add_argument("--lr-low-l2", type=float)
    p.add_argument("--lr-high-l2", type=float)
    p.add_argument("--lr-low-sign", type=float)
    p.add_argument("--lr-high-sign", type=float)
    p.add_argument("--lr-low-nuclear", type=float)
    p.add_argument("--lr-high-nuclear", type=float)
    p.add_argument("--lr-low-spectral", type=float)
    p.add_argument("--lr-high-spectral", type=float)
    p.add_argument("--lr-low-spectral-exact", type=float)
    p.add_argument("--lr-high-spectral-exact", type=float)
    p.add_argument("--lr-low-adam", type=float)
    p.add_argument("--lr-high-adam", type=float)
    p.add_argument("--lr-low-sgd", type=float)
    p.add_argument("--lr-high-sgd", type=float)
    p.add_argument("--lr-low-muon", type=float)
    p.add_argument("--lr-high-muon", type=float)
    p.set_defaults(func=tune)

    p = sub.add_parser("experiment")
    add_common(p)
    p.add_argument("--steps", type=int, default=260)
    p.add_argument("--normal-steps", type=int)
    p.add_argument("--shuffled-steps", type=int)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    p.add_argument("--optimizers", nargs="+", choices=OPTIMIZERS, default=OPTIMIZERS)
    p.add_argument("--append", action="store_true")
    p.set_defaults(func=experiment)

    p = sub.add_parser("analyze")
    add_common(p)
    p.set_defaults(func=analyze)

    p = sub.add_parser("all")
    add_common(p)
    p.add_argument("--smoke-steps", type=int, default=140)
    p.add_argument("--smoke-shuffled-steps", type=int, default=10000)
    p.add_argument("--tune-steps", type=int, default=160)
    p.add_argument("--experiment-steps", type=int, default=260)
    p.add_argument("--trials", type=int, default=6)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--lr-low", type=float, default=1e-5)
    p.add_argument("--lr-high", type=float, default=2e-1)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--lr-sign", type=float, default=0.001)
    p.add_argument("--lr-nuclear", type=float, default=0.015)
    p.add_argument("--lr-spectral", type=float, default=0.08)
    p.add_argument("--lr-spectral-exact", type=float, default=0.015)
    p.add_argument("--lr-adam", type=float, default=0.001)
    p.add_argument("--lr-sgd", type=float, default=0.1)
    p.add_argument("--lr-muon", type=float, default=0.03)
    p.add_argument("--lr-shuffled-l2", type=float, default=0.9731733757311325)
    p.add_argument("--lr-shuffled-sign", type=float, default=0.0027040241336616757)
    p.add_argument("--lr-shuffled-nuclear", type=float, default=0.10568345633324691)
    p.add_argument("--lr-shuffled-spectral", type=float, default=0.8)
    p.add_argument("--lr-shuffled-spectral-exact", type=float, default=0.10568345633324691)
    p.add_argument("--lr-shuffled-adam", type=float, default=0.001)
    p.add_argument("--lr-shuffled-sgd", type=float, default=0.1)
    p.add_argument("--lr-shuffled-muon", type=float, default=0.03)
    p.add_argument("--shuffled-threshold", type=float, default=1.0)
    p.add_argument("--mem-samples", type=int, default=256)
    p.add_argument("--mem-steps", type=int, default=1200)
    p.add_argument("--mem-lr", type=float, default=0.5)
    p.add_argument("--mem-threshold", type=float, default=0.3)
    p.add_argument("--clean", action="store_true")

    def all_func(ns):
        smoke_ns = argparse.Namespace(**vars(ns))
        smoke_ns.steps = ns.smoke_steps
        smoke_ns.shuffled_steps = ns.smoke_shuffled_steps
        tune_ns = argparse.Namespace(**vars(ns))
        tune_ns.steps = ns.tune_steps
        experiment_ns = argparse.Namespace(**vars(ns))
        experiment_ns.steps = ns.experiment_steps
        smoke(smoke_ns)
        tune(tune_ns)
        experiment(experiment_ns)
        analyze(ns)

    p.set_defaults(func=all_func)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
