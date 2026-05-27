#!/usr/bin/env python3
"""Bounded multi-seed rerun for the gradient-filtering benchmark.

This script intentionally lives outside the source benchmark tree. It imports
the existing /work/optim problem and optimizer implementations, reuses the
best hyperparameters from /work/optim/results/benchmark_results.json, and
writes all rerun artifacts under /work/finale/drafts/multiseed_rerun by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
import types
from abc import ABC
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch


DRAFT_DIR = Path("/work/finale/drafts/multiseed_rerun")
OPTIM_ROOT = Path("/work/optim")
BENCHMARK_RESULTS = OPTIM_ROOT / "results" / "benchmark_results.json"

if str(OPTIM_ROOT) not in sys.path:
    sys.path.insert(0, str(OPTIM_ROOT))

# /work/optim/optimizers/base_optimizer.py imports pymc, but the optimizer
# wrappers used by this rerun do not reference it. The target venv does not
# install pymc, so provide a local import shim instead of changing /work/optim.
sys.modules.setdefault("pymc", types.ModuleType("pymc"))


class Recorder:
    """Python-3.12-compatible equivalent of /work/optim/utils.py Recorder."""

    def __init__(self, white_list=None, black_list=None, filter_=None) -> None:
        self.entry = {}
        self.history = []
        self.signature = None
        self.step_signature = []
        self.white_list = set(white_list) if white_list else set()
        self.black_list = set(black_list) if black_list else set()
        self.filter_ = filter_

    def is_measuring(self, name: str) -> bool:
        if self.white_list and name not in self.white_list:
            return False
        if self.black_list and name in self.black_list:
            return False
        return not self.filter_ or self.filter_(name)

    def record(self, name: str, value: torch.Tensor) -> None:
        if not self.is_measuring(name):
            return
        self.entry.setdefault(name, []).append(value.to(dtype=torch.float16))
        self.step_signature.append((name, value.shape))

    def step(self) -> None:
        if self.signature is None:
            self.signature = self.step_signature
        else:
            assert self.signature == self.step_signature, (
                f"Signature mismatch: prev={self.signature} vs cur={self.step_signature}"
            )
        self.step_signature = []
        self.history.append(self.entry)
        self.entry = {}

    class Measure:
        def __init__(self, recorder, name: str) -> None:
            self.recorder = recorder
            self.name = name

        def set(self, value: torch.Tensor) -> None:
            self.recorder.record(self.name, value)

    def measures(self, name: str):
        if self.is_measuring(name):
            return self.Measure(self, name)
        return None


utils_shim = types.ModuleType("utils")
utils_shim.Recorder = Recorder
sys.modules.setdefault("utils", utils_shim)


@dataclass
class ModelTarget:
    model: Any
    target_loss: float
    max_steps: int
    name: str


@dataclass
class ModelBenchmark:
    model: Any
    epoches: int
    name: str


class BaseProblem(ABC):
    def init_model(self, model):
        pass


base_problem_shim = types.ModuleType("problems.base_problem")
base_problem_shim.ModelTarget = ModelTarget
base_problem_shim.ModelBenchmark = ModelBenchmark
base_problem_shim.BaseProblem = BaseProblem
sys.modules.setdefault("problems.base_problem", base_problem_shim)

from optimizers import optimizers as OPTIMIZERS  # noqa: E402
from problems.cifar import CifarProblem  # noqa: E402
from problems.lm import LanguageModelProblem  # noqa: E402
from problems.mnist import MnistProblem  # noqa: E402
from problems.xor import XorProblem  # noqa: E402


@dataclass(frozen=True)
class TaskSpec:
    key: str
    problem_label: str
    model: str

    def make_problem(self):
        if self.problem_label == "XorProblem(dims=8)":
            return XorProblem(8)
        if self.problem_label == "MnistProblem":
            return MnistProblem()
        if self.problem_label == "LanguageModelProblem":
            return LanguageModelProblem()
        if self.problem_label == "CifarProblem":
            return CifarProblem()
        raise ValueError(f"Unsupported problem label: {self.problem_label}")


TASKS: dict[str, TaskSpec] = {
    "xor_mlp2": TaskSpec("xor_mlp2", "XorProblem(dims=8)", "MLP_2layer"),
    "xor_mlp3": TaskSpec("xor_mlp3", "XorProblem(dims=8)", "MLP_3layer"),
    "mnist_mlp2": TaskSpec("mnist_mlp2", "MnistProblem", "MLP_2layer"),
    "mnist_cnn4": TaskSpec("mnist_cnn4", "MnistProblem", "CNN_4layer"),
    "lm_rnn_small": TaskSpec("lm_rnn_small", "LanguageModelProblem", "RNN_Small"),
    "cifar_resnet_tiny": TaskSpec("cifar_resnet_tiny", "CifarProblem", "ResNet_Tiny"),
}

SUGGESTED_TASKS = [
    "xor_mlp2",
    "xor_mlp3",
    "mnist_mlp2",
    "mnist_cnn4",
    "lm_rnn_small",
    "cifar_resnet_tiny",
]
CORE_TASKS = [
    "xor_mlp2",
    "xor_mlp3",
    "mnist_mlp2",
    "mnist_cnn4",
    "lm_rnn_small",
]
DEFAULT_OPTIMIZERS = ["Adam", "RMSProp", "FourierAdam", "DCTAdam", "HadamardAdam", "Momentum"]
DEFAULT_SEEDS = [0, 1, 2, 3, 4]


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_seeds(value: str) -> list[int]:
    return [int(part) for part in parse_csv(value)]


def set_reproducibility(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = deterministic
    try:
        torch.use_deterministic_algorithms(deterministic, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(deterministic)


def load_best_hyperparameters(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    with path.open("r") as f:
        rows = json.load(f)
    hp: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["problem"], row["model"], row["optimizer"])
        hp[key] = row["best_hyperparameters"]
    return hp


def effective_hyperparameters(optimizer_name: str, raw_params: dict[str, Any]) -> dict[str, Any]:
    """Convert benchmark_results.json Optuna params to optimizer.get_optim params.

    /work/optim/benchmarker.py writes best_trial.params to benchmark_results.json.
    For Adam-family and Momentum wrappers, those params are the raw Optuna samples;
    the effective hyperparameters used during the original trials were `1 - beta`.
    """

    hp = dict(raw_params)
    if optimizer_name in {"Adam", "FourierAdam", "DCTAdam", "HadamardAdam"}:
        hp["beta1"] = 1.0 - float(hp["beta1"])
        hp["beta2"] = 1.0 - float(hp["beta2"])
    elif optimizer_name == "Momentum":
        hp["beta"] = 1.0 - float(hp["beta"])
    return hp


def choose_model_config(problem, model_name: str) -> ModelBenchmark | ModelTarget:
    for config in problem.get_models():
        if config.name == model_name:
            return config
    available = [config.name for config in problem.get_models()]
    raise KeyError(f"Model {model_name!r} not found; available={available}")


def optimizer_map():
    return {optimizer.__class__.__name__: optimizer for optimizer in OPTIMIZERS}


def benchmark_step_budget(config: ModelBenchmark | ModelTarget) -> int:
    if isinstance(config, ModelBenchmark):
        return int(config.epoches)
    return int(config.max_steps)


def run_trial(
    *,
    problem,
    config: ModelBenchmark | ModelTarget,
    optimizer,
    hyperparameters: dict[str, Any],
    device: torch.device,
    seed: int,
    deterministic: bool,
    max_steps_override: int | None,
) -> dict[str, Any]:
    set_reproducibility(seed, deterministic)
    model = config.model().to(device)
    optim = optimizer.get_optim(hyperparameters, model)
    problem.init_model(model)
    train_gen = problem.train(model, optim, Recorder(black_list={"loss"}))
    max_steps = max_steps_override or benchmark_step_budget(config)

    steps = 0
    last_train_loss = None
    for loss in train_gen:
        steps += 1
        loss_value = float(loss.detach().cpu())
        last_train_loss = loss_value
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"non-finite training loss at step {steps}: {loss_value}")
        # Match /work/optim/benchmarker.py semantics: the generator yields before
        # optimizer.step(), so the final yielded loss is evaluated pre-update.
        if steps >= max_steps:
            break

    test_loss_tensor = problem.test(model, Recorder(black_list={"loss"}))
    test_loss = float(test_loss_tensor.detach().cpu())
    finite = math.isfinite(test_loss)
    return {
        "steps": steps,
        "configured_steps": max_steps,
        "last_train_loss": last_train_loss,
        "final_test_loss": test_loss,
        "finite": finite,
    }


def read_existing_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "run_id",
        "seed",
        "problem",
        "model",
        "optimizer",
        "config_type",
        "source_hyperparameters_json",
        "hyperparameters_json",
        "configured_steps",
        "steps",
        "final_test_loss",
        "last_train_loss",
        "finite",
        "runtime_sec",
        "device",
        "status",
        "error_type",
        "error",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["problem"], row["model"], row["optimizer"])
        groups.setdefault(key, []).append(row)

    output = []
    for (problem, model, optimizer), group in sorted(groups.items()):
        finite_losses = [
            float(row["final_test_loss"])
            for row in group
            if row.get("status") == "ok" and row.get("finite") is True and row.get("final_test_loss") is not None
        ]
        runtimes = [float(row["runtime_sec"]) for row in group if row.get("runtime_sec") is not None]
        output.append(
            {
                "problem": problem,
                "model": model,
                "optimizer": optimizer,
                "runs": len(group),
                "finite_runs": len(finite_losses),
                "failed_runs": len(group) - len(finite_losses),
                "mean_test_loss": statistics.mean(finite_losses) if finite_losses else None,
                "std_test_loss": statistics.stdev(finite_losses) if len(finite_losses) > 1 else 0.0 if finite_losses else None,
                "median_test_loss": statistics.median(finite_losses) if finite_losses else None,
                "min_test_loss": min(finite_losses) if finite_losses else None,
                "max_test_loss": max(finite_losses) if finite_losses else None,
                "mean_runtime_sec": statistics.mean(runtimes) if runtimes else None,
            }
        )
    return output


def write_aggregate_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "problem",
        "model",
        "optimizer",
        "runs",
        "finite_runs",
        "failed_runs",
        "mean_test_loss",
        "std_test_loss",
        "median_test_loss",
        "min_test_loss",
        "max_test_loss",
        "mean_runtime_sec",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, args: argparse.Namespace, rows: list[dict[str, Any]], aggregate: list[dict[str, Any]]) -> None:
    ok_rows = [row for row in rows if row.get("status") == "ok" and row.get("finite") is True]
    failed_rows = [row for row in rows if row not in ok_rows]
    by_task: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in aggregate:
        by_task.setdefault((row["problem"], row["model"]), []).append(row)

    lines = [
        "# Gradient-Filtering Multi-Seed Rerun",
        "",
        "## Command",
        "",
        "```bash",
        " ".join(sys.argv),
        "```",
        "",
        "## Configuration",
        "",
        f"- Seeds: {', '.join(map(str, args.seeds))}",
        f"- Optimizers: {', '.join(args.optimizers)}",
        f"- Tasks: {', '.join(args.tasks)}",
        f"- Device: {args.device}",
        f"- Deterministic flags requested: {args.deterministic}",
        f"- Step budget: benchmark defaults unless max_steps_override={args.max_steps_override}",
        f"- Hyperparameter source: {args.hyperparams}",
        "- Hyperparameter handling: raw Optuna beta fields in benchmark_results.json are converted to the effective optimizer betas used by the original benchmark wrappers.",
        "",
        "## Completion",
        "",
        f"- Completed finite runs: {len(ok_rows)} / {len(rows)}",
        f"- Failed or non-finite runs: {len(failed_rows)}",
        "",
        "## Aggregate Results",
        "",
        "| Problem | Model | Optimizer | Runs | Finite | Mean test loss | Std | Median | Min | Max | Mean runtime sec |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        lines.append(
            "| {problem} | {model} | {optimizer} | {runs} | {finite_runs} | {mean} | {std} | {median} | {min_} | {max_} | {runtime} |".format(
                problem=row["problem"],
                model=row["model"],
                optimizer=row["optimizer"],
                runs=row["runs"],
                finite_runs=row["finite_runs"],
                mean=format_float(row["mean_test_loss"]),
                std=format_float(row["std_test_loss"]),
                median=format_float(row["median_test_loss"]),
                min_=format_float(row["min_test_loss"]),
                max_=format_float(row["max_test_loss"]),
                runtime=format_float(row["mean_runtime_sec"]),
            )
        )

    lines.extend(["", "## Best Mean By Task", ""])
    for (problem, model), task_rows in sorted(by_task.items()):
        finite = [row for row in task_rows if row["finite_runs"] > 0]
        if not finite:
            lines.append(f"- {problem} / {model}: no finite runs.")
            continue
        best = min(finite, key=lambda row: row["mean_test_loss"])
        lines.append(
            f"- {problem} / {model}: {best['optimizer']} mean test loss {format_float(best['mean_test_loss'])} "
            f"over {best['finite_runs']} finite runs."
        )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- This rerun uses the original benchmark training and evaluation code, including the benchmark runner's yield-before-step loop semantics.",
            "- MNIST and CIFAR evaluate on the full original test loaders; XOR evaluates on the benchmark's random 1024-example test batch.",
            "- These are short fixed-budget reruns with tuned hyperparameters, not convergence claims.",
            "- Single-GPU deterministic settings were requested, but CUDA kernels and DataLoader behavior may still vary across platforms.",
        ]
    )
    if failed_rows:
        lines.extend(["", "## Failures", ""])
        for row in failed_rows:
            lines.append(
                f"- {row['run_id']}: status={row.get('status')} finite={row.get('finite')} "
                f"error={row.get('error_type')}: {row.get('error')}"
            )

    path.write_text("\n".join(lines) + "\n")


def format_float(value: Any) -> str:
    if value is None:
        return ""
    return f"{float(value):.6g}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=parse_csv, default=SUGGESTED_TASKS)
    parser.add_argument("--core-tasks", action="store_true", help="Use XOR, MNIST, and LM only.")
    parser.add_argument("--optimizers", type=parse_csv, default=DEFAULT_OPTIMIZERS)
    parser.add_argument("--seeds", type=parse_seeds, default=DEFAULT_SEEDS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hyperparams", type=Path, default=BENCHMARK_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DRAFT_DIR)
    parser.add_argument("--output-prefix", default="multiseed")
    parser.add_argument("--data-cwd", type=Path, default=OPTIM_ROOT)
    parser.add_argument("--max-steps-override", type=int, default=None)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stop-after", type=int, default=None)
    args = parser.parse_args()

    if args.core_tasks:
        args.tasks = CORE_TASKS

    unknown_tasks = sorted(set(args.tasks) - set(TASKS))
    if unknown_tasks:
        raise SystemExit(f"Unknown tasks: {unknown_tasks}; available={sorted(TASKS)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = args.output_dir / f"{args.output_prefix}_raw_results.jsonl"
    raw_csv = args.output_dir / f"{args.output_prefix}_raw_results.csv"
    agg_csv = args.output_dir / f"{args.output_prefix}_aggregate_results.csv"
    report_md = args.output_dir / f"{args.output_prefix}_report.md"

    hparams = load_best_hyperparameters(args.hyperparams)
    opt_map = optimizer_map()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false.")

    rows = read_existing_jsonl(raw_jsonl) if args.resume else []
    completed = {
        (row["seed"], row["problem"], row["model"], row["optimizer"])
        for row in rows
        if row.get("status") == "ok" and row.get("finite") is True
    }
    planned = 0

    original_cwd = Path.cwd()
    os.chdir(args.data_cwd)
    try:
        for task_key in args.tasks:
            task = TASKS[task_key]
            problem = task.make_problem()
            problem.load()
            try:
                config = choose_model_config(problem, task.model)
                config_type = config.__class__.__name__
                for optimizer_name in args.optimizers:
                    if optimizer_name not in opt_map:
                        raise KeyError(f"Unknown optimizer {optimizer_name}; available={sorted(opt_map)}")
                    hp_key = (task.problem_label, task.model, optimizer_name)
                    if hp_key not in hparams:
                        raise KeyError(f"Missing hyperparameters for {hp_key}")
                    optimizer = opt_map[optimizer_name]
                    source_hyperparameters = hparams[hp_key]
                    hyperparameters = effective_hyperparameters(optimizer_name, source_hyperparameters)
                    for seed in args.seeds:
                        run_key = (seed, task.problem_label, task.model, optimizer_name)
                        if args.resume and run_key in completed:
                            continue
                        if args.stop_after is not None and planned >= args.stop_after:
                            raise StopIteration
                        planned += 1
                        run_id = f"{task_key}__{optimizer_name}__seed{seed}"
                        print(f"[run] {run_id}", flush=True)
                        start = time.perf_counter()
                        row = {
                            "run_id": run_id,
                            "seed": seed,
                            "problem": task.problem_label,
                            "model": task.model,
                            "optimizer": optimizer_name,
                            "config_type": config_type,
                            "source_hyperparameters": source_hyperparameters,
                            "source_hyperparameters_json": json.dumps(source_hyperparameters, sort_keys=True),
                            "hyperparameters": hyperparameters,
                            "hyperparameters_json": json.dumps(hyperparameters, sort_keys=True),
                            "device": str(device),
                            "status": "ok",
                            "error_type": "",
                            "error": "",
                        }
                        try:
                            result = run_trial(
                                problem=problem,
                                config=config,
                                optimizer=optimizer,
                                hyperparameters=hyperparameters,
                                device=device,
                                seed=seed,
                                deterministic=args.deterministic,
                                max_steps_override=args.max_steps_override,
                            )
                            row.update(result)
                            if not row["finite"]:
                                row["status"] = "nonfinite"
                        except Exception as exc:  # Keep the sweep running and record the failure.
                            row.update(
                                {
                                    "status": "error",
                                    "finite": False,
                                    "configured_steps": args.max_steps_override or benchmark_step_budget(config),
                                    "steps": None,
                                    "final_test_loss": None,
                                    "last_train_loss": None,
                                    "error_type": exc.__class__.__name__,
                                    "error": str(exc),
                                    "traceback": traceback.format_exc(limit=8),
                                }
                            )
                            print(f"[error] {run_id}: {exc.__class__.__name__}: {exc}", flush=True)
                        row["runtime_sec"] = time.perf_counter() - start
                        rows.append(row)
                        write_jsonl(raw_jsonl, rows)
                        write_csv(raw_csv, rows)
                        aggregate = aggregate_rows(rows)
                        write_aggregate_csv(agg_csv, aggregate)
                        write_report(report_md, args, rows, aggregate)
            finally:
                problem.unload()
    except StopIteration:
        print("[stop] stop-after reached", flush=True)
    finally:
        os.chdir(original_cwd)

    aggregate = aggregate_rows(rows)
    write_jsonl(raw_jsonl, rows)
    write_csv(raw_csv, rows)
    write_aggregate_csv(agg_csv, aggregate)
    write_report(report_md, args, rows, aggregate)
    print(f"[done] wrote {raw_jsonl}, {raw_csv}, {agg_csv}, {report_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
