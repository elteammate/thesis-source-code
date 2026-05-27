#!/usr/bin/env python3
"""Checkpoint ablations and transfer probes for the Oja MetaOpt experiment.

The script is intentionally standalone so it can be run against the saved
checkpoint without changing the original optimizer implementation. It measures:

* online optimizer ablations, including momentum-only and delta component masks;
* transformer feature sensitivity by zeroing or permuting input blocks;
* transfer to MNIST using the same 3x32 SimpleCNN input contract as CIFAR-10.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader, Subset


ROOT = Path(__file__).resolve().parents[4]
OJA_DIR = ROOT / "oja-meta"
if str(OJA_DIR) not in sys.path:
    sys.path.insert(0, str(OJA_DIR))

from src.features import compute_features_batched, get_transformer_input_batched, initialize_all_persistent_state
from src.groups import build_gradient_groups, extract_gradient_vectors, write_updates_to_params
from src.meta_opt import WARMUP_STEPS
from src.model import SimpleCNN
from src.transformer import GRUTransformer


SCHEMA = "metaopt-ablation-v1"


@dataclass(frozen=True)
class Variant:
    name: str
    delta_mode: str
    input_mode: str = "full"


VARIANTS = {
    "full": Variant("full", "full"),
    "momentum_only": Variant("momentum_only", "zero"),
    "mean_delta_only": Variant("mean_delta_only", "mean_only"),
    "oja_delta_only": Variant("oja_delta_only", "oja_only"),
    "no_grad_history": Variant("no_grad_history", "full", "no_grad_history"),
    "no_step_history": Variant("no_step_history", "full", "no_step_history"),
    "current_only": Variant("current_only", "full", "current_only"),
    "random_transformer": Variant("random_transformer", "full"),
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_transformers(device: torch.device, checkpoint: Path | None, random_weights: bool = False) -> dict[str, GRUTransformer]:
    transformers = {k: GRUTransformer(10, 5, 64, 4).to(device) for k in ("linear", "conv", "norm")}
    if not random_weights:
        if checkpoint is None or not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        ckpt = torch.load(checkpoint, map_location=device)
        for kind, transformer in transformers.items():
            transformer.load_state_dict(ckpt[kind])
    for transformer in transformers.values():
        transformer.eval()
    return transformers


def dataset_transforms(dataset: str, train: bool) -> T.Compose:
    if dataset == "mnist":
        base = [
            T.Resize(32),
            T.Grayscale(num_output_channels=3),
        ]
        if train:
            base.append(T.RandomAffine(degrees=0, translate=(0.05, 0.05)))
        base.extend([
            T.ToTensor(),
            T.Normalize((0.1307, 0.1307, 0.1307), (0.3081, 0.3081, 0.3081)),
        ])
        return T.Compose(base)

    if dataset == "cifar10":
        if train:
            return T.Compose([
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
            ])
        return T.Compose([
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
        ])

    raise ValueError(f"unsupported dataset: {dataset}")


def make_loaders(
    dataset: str,
    batch_size: int,
    num_workers: int,
    data_root: Path,
    train_subset: int | None,
    test_subset: int | None,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    tf_train = dataset_transforms(dataset, train=True)
    tf_test = dataset_transforms(dataset, train=False)
    if dataset == "mnist":
        train_ds = torchvision.datasets.MNIST(data_root, train=True, download=True, transform=tf_train)
        test_ds = torchvision.datasets.MNIST(data_root, train=False, download=True, transform=tf_test)
    elif dataset == "cifar10":
        train_ds = torchvision.datasets.CIFAR10(data_root, train=True, download=True, transform=tf_train)
        test_ds = torchvision.datasets.CIFAR10(data_root, train=False, download=True, transform=tf_test)
    else:
        raise ValueError(dataset)

    if train_subset is not None and train_subset < len(train_ds):
        gen = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(train_ds), generator=gen)[:train_subset].tolist()
        train_ds = Subset(train_ds, idx)
    if test_subset is not None and test_subset < len(test_ds):
        gen = torch.Generator().manual_seed(seed + 1)
        idx = torch.randperm(len(test_ds), generator=gen)[:test_subset].tolist()
        test_ds = Subset(test_ds, idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def cycle_batches(loader: DataLoader) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    while True:
        for batch in loader:
            yield batch


def apply_input_ablation(x: torch.Tensor, mode: str, generator: torch.Generator | None = None) -> torch.Tensor:
    if mode == "full":
        return x
    x = x.clone()
    if mode == "no_grad_history":
        x[:, :, :5] = 0
    elif mode == "no_step_history":
        x[:, :, 5:] = 0
    elif mode == "current_only":
        x[:, :-1, :] = 0
    elif mode == "no_oja_features":
        x[:, :, 1:5] = 0
        x[:, :, 6:10] = 0
    elif mode == "no_mean_features":
        x[:, :, 0] = 0
        x[:, :, 5] = 0
    elif mode == "permute_time":
        if generator is None:
            perm = torch.randperm(x.shape[1], device=x.device)
        else:
            perm = torch.randperm(x.shape[1], generator=generator).to(x.device)
        x = x[:, perm, :]
    else:
        raise ValueError(f"unknown input ablation: {mode}")
    return x


def mask_delta(delta: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "full":
        return delta
    if mode == "zero":
        return torch.zeros_like(delta)
    out = torch.zeros_like(delta)
    if mode == "mean_only":
        out[:, 0] = delta[:, 0]
    elif mode == "oja_only":
        out[:, 1:5] = delta[:, 1:5]
    else:
        raise ValueError(f"unknown delta mode: {mode}")
    return out


def update_stats(
    stats: dict[str, float],
    *,
    delta: torch.Tensor,
    baseline: torch.Tensor,
    chosen_delta: torch.Tensor,
    unclipped_update: torch.Tensor,
    full_update: torch.Tensor,
) -> None:
    with torch.no_grad():
        delta_abs = delta.abs()
        baseline_norm = baseline.norm(dim=1)
        delta_norm = delta.norm(dim=1)
        chosen_delta_norm = chosen_delta.norm(dim=1)
        full_update_norm = full_update.norm(dim=1)
        raw_update_norm = unclipped_update.norm(dim=1)
        stats["samples"] += delta.shape[0]
        stats["delta_l1_sum"] += delta_abs.sum().item()
        stats["delta_l1_mean_component_sum"] += delta_abs[:, 0].sum().item()
        stats["delta_l1_oja_component_sum"] += delta_abs[:, 1:5].sum().item()
        stats["baseline_norm_sum"] += baseline_norm.sum().item()
        stats["delta_norm_sum"] += delta_norm.sum().item()
        stats["chosen_delta_norm_sum"] += chosen_delta_norm.sum().item()
        stats["raw_update_norm_sum"] += raw_update_norm.sum().item()
        stats["full_update_norm_sum"] += full_update_norm.sum().item()
        stats["clipped_vectors"] += (raw_update_norm > 0.1000001).sum().item()
        denom = baseline_norm * delta_norm
        valid = denom > 1e-12
        if valid.any():
            stats["delta_baseline_cos_sum"] += ((baseline[valid] * delta[valid]).sum(dim=1) / denom[valid]).sum().item()
            stats["delta_baseline_cos_n"] += valid.sum().item()


def init_stats() -> dict[str, float]:
    return {
        "samples": 0.0,
        "delta_l1_sum": 0.0,
        "delta_l1_mean_component_sum": 0.0,
        "delta_l1_oja_component_sum": 0.0,
        "baseline_norm_sum": 0.0,
        "delta_norm_sum": 0.0,
        "chosen_delta_norm_sum": 0.0,
        "raw_update_norm_sum": 0.0,
        "full_update_norm_sum": 0.0,
        "clipped_vectors": 0.0,
        "delta_baseline_cos_sum": 0.0,
        "delta_baseline_cos_n": 0.0,
    }


def custom_meta_step(
    model: nn.Module,
    loss_fn: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    groups,
    transformers: dict[str, GRUTransformer],
    params_dict: dict[str, torch.Tensor],
    step_t: int,
    variant: Variant,
    stats_by_kind: dict[str, dict[str, float]],
) -> float:
    device = next(iter(params_dict.values())).device
    inputs, targets = batch
    inputs = inputs.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)

    model.train()
    loss = loss_fn(model(inputs), targets)
    loss.backward()
    loss_value = loss.item()
    grads_dict = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}

    for group in groups:
        grad_vectors = extract_gradient_vectors(group, grads_dict)
        compute_features_batched(group, grad_vectors, step_t)
        n = group.num_vectors
        if step_t <= WARMUP_STEPS:
            updates = 0.01 * group.Mom
            update_norms = updates.norm(dim=1, keepdim=True)
            updates = updates * torch.clamp(1.0 / (update_norms + 1e-8), max=1.0)
            group.H_step.append(torch.zeros(n, 5, device=device))
            write_updates_to_params(group, updates.detach(), params_dict, meta_training=False)
            continue

        x = get_transformer_input_batched(group)
        x = apply_input_ablation(x, variant.input_mode)
        with torch.no_grad():
            delta = transformers[group.kind](x).clamp(-3.0, 3.0)
            chosen_delta = mask_delta(delta, variant.delta_mode)

            m_hat = group.M / (group.M.norm(dim=1, keepdim=True) + 1e-8)
            baseline = torch.zeros(n, 5, device=device)
            baseline[:, 0] = (m_hat * group.Mom).sum(dim=1)
            baseline[:, 1:5] = group.Mom @ group.V
            s = baseline + chosen_delta

            m_hat_d = m_hat.detach()
            v_d = group.V.detach()
            raw_updates = s[:, 0:1] * m_hat_d + s[:, 1:5] @ v_d.T
            update_norms = raw_updates.norm(dim=1, keepdim=True)
            scale = torch.clamp(0.1 / (update_norms + 1e-8), max=1.0)
            updates = raw_updates * scale
            group.H_step.append(s.detach())
            update_stats(
                stats_by_kind[group.kind],
                delta=delta,
                baseline=baseline,
                chosen_delta=chosen_delta,
                unclipped_update=raw_updates,
                full_update=updates,
            )
            write_updates_to_params(group, updates, params_dict, meta_training=False)

    model.zero_grad(set_to_none=True)
    return loss_value


def train_meta_variant(
    *,
    dataset: str,
    variant: Variant,
    checkpoint: Path,
    total_steps: int,
    eval_every: int,
    seed: int,
    batch_size: int,
    num_workers: int,
    data_root: Path,
    train_subset: int | None,
    test_subset: int | None,
    device: torch.device,
) -> tuple[list[dict], list[dict]]:
    seed_everything(seed)
    train_loader, test_loader = make_loaders(
        dataset, batch_size, num_workers, data_root, train_subset, test_subset, seed
    )
    transformers = build_transformers(
        device,
        checkpoint,
        random_weights=(variant.name == "random_transformer"),
    )
    model = SimpleCNN(num_classes=10).to(device)
    groups = build_gradient_groups(model)
    initialize_all_persistent_state(groups, device)
    params_dict = {name: p for name, p in model.named_parameters()}
    loss_fn = nn.CrossEntropyLoss()
    batches = cycle_batches(train_loader)
    t0 = time.time()
    loss_ema = None
    rows = []
    stats_by_kind = {kind: init_stats() for kind in ("conv", "linear", "norm")}

    for step in range(1, total_steps + 1):
        loss_value = custom_meta_step(
            model,
            loss_fn,
            next(batches),
            groups,
            transformers,
            params_dict,
            step,
            variant,
            stats_by_kind,
        )
        if math.isfinite(loss_value):
            loss_ema = loss_value if loss_ema is None else 0.95 * loss_ema + 0.05 * loss_value
        if step % eval_every == 0 or step == total_steps:
            acc = evaluate_accuracy(model, test_loader, device)
            rows.append({
                "schema": SCHEMA,
                "dataset": dataset,
                "seed": seed,
                "method": f"meta_{variant.name}",
                "step": step,
                "test_acc": acc,
                "train_loss_ema": loss_ema,
                "wall_clock_s": time.time() - t0,
            })
            print(
                f"[{dataset} seed={seed} meta_{variant.name}] "
                f"step={step} acc={acc * 100:.2f}% loss={loss_ema:.4f} t={time.time() - t0:.1f}s",
                flush=True,
            )

    stat_rows = summarize_stats(dataset, seed, f"meta_{variant.name}", stats_by_kind)
    return rows, stat_rows


def summarize_stats(dataset: str, seed: int, method: str, stats_by_kind: dict[str, dict[str, float]]) -> list[dict]:
    rows = []
    for kind, stats in stats_by_kind.items():
        n = max(stats["samples"], 1.0)
        cos_n = max(stats["delta_baseline_cos_n"], 1.0)
        rows.append({
            "schema": SCHEMA,
            "dataset": dataset,
            "seed": seed,
            "method": method,
            "kind": kind,
            "samples": int(stats["samples"]),
            "mean_abs_delta": stats["delta_l1_sum"] / (n * 5.0),
            "mean_abs_delta_mean_component": stats["delta_l1_mean_component_sum"] / n,
            "mean_abs_delta_oja_components_total": stats["delta_l1_oja_component_sum"] / n,
            "mean_delta_norm": stats["delta_norm_sum"] / n,
            "mean_chosen_delta_norm": stats["chosen_delta_norm_sum"] / n,
            "mean_baseline_norm": stats["baseline_norm_sum"] / n,
            "delta_to_baseline_norm_ratio": stats["delta_norm_sum"] / max(stats["baseline_norm_sum"], 1e-12),
            "mean_delta_baseline_cosine": stats["delta_baseline_cos_sum"] / cos_n,
            "clip_fraction": stats["clipped_vectors"] / n,
            "mean_raw_update_norm": stats["raw_update_norm_sum"] / n,
            "mean_clipped_update_norm": stats["full_update_norm_sum"] / n,
        })
    return rows


def train_baseline(
    *,
    dataset: str,
    method: str,
    total_steps: int,
    eval_every: int,
    seed: int,
    batch_size: int,
    num_workers: int,
    data_root: Path,
    train_subset: int | None,
    test_subset: int | None,
    device: torch.device,
) -> list[dict]:
    seed_everything(seed)
    train_loader, test_loader = make_loaders(
        dataset, batch_size, num_workers, data_root, train_subset, test_subset, seed
    )
    model = SimpleCNN(num_classes=10).to(device)
    if method == "adam":
        optimizer = Adam(model.parameters(), lr=1e-3)
    elif method == "momentum":
        optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)
    else:
        raise ValueError(method)
    loss_fn = nn.CrossEntropyLoss()
    batches = cycle_batches(train_loader)
    t0 = time.time()
    loss_ema = None
    rows = []

    for step in range(1, total_steps + 1):
        x, y = next(batches)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        loss_value = loss.item()
        if math.isfinite(loss_value):
            loss_ema = loss_value if loss_ema is None else 0.95 * loss_ema + 0.05 * loss_value
        if step % eval_every == 0 or step == total_steps:
            acc = evaluate_accuracy(model, test_loader, device)
            rows.append({
                "schema": SCHEMA,
                "dataset": dataset,
                "seed": seed,
                "method": method,
                "step": step,
                "test_acc": acc,
                "train_loss_ema": loss_ema,
                "wall_clock_s": time.time() - t0,
            })
            print(
                f"[{dataset} seed={seed} {method}] "
                f"step={step} acc={acc * 100:.2f}% loss={loss_ema:.4f} t={time.time() - t0:.1f}s",
                flush=True,
            )
    return rows


FEATURE_ABLATIONS = [
    "no_grad_history",
    "no_step_history",
    "current_only",
    "no_oja_features",
    "no_mean_features",
    "permute_time",
]


def feature_sensitivity(
    *,
    dataset: str,
    checkpoint: Path,
    total_steps: int,
    seed: int,
    batch_size: int,
    num_workers: int,
    data_root: Path,
    train_subset: int | None,
    device: torch.device,
    max_vectors_per_group: int,
) -> list[dict]:
    seed_everything(seed)
    train_loader, _ = make_loaders(
        dataset,
        batch_size,
        num_workers,
        data_root,
        train_subset,
        test_subset=512,
        seed=seed,
    )
    transformers = build_transformers(device, checkpoint, random_weights=False)
    model = SimpleCNN(num_classes=10).to(device)
    groups = build_gradient_groups(model)
    initialize_all_persistent_state(groups, device)
    params_dict = {name: p for name, p in model.named_parameters()}
    loss_fn = nn.CrossEntropyLoss()
    batches = cycle_batches(train_loader)
    generator = torch.Generator(device="cpu").manual_seed(seed + 1000)
    accum: dict[tuple[str, str], dict[str, float]] = {}

    def get_acc(kind: str, mode: str) -> dict[str, float]:
        return accum.setdefault((kind, mode), {"mse": 0.0, "rel_mse": 0.0, "cos_drop": 0.0, "n": 0.0})

    for step in range(1, total_steps + 1):
        batch = next(batches)
        custom_meta_step(
            model,
            loss_fn,
            batch,
            groups,
            transformers,
            params_dict,
            step,
            VARIANTS["full"],
            {kind: init_stats() for kind in ("conv", "linear", "norm")},
        )
        if step <= WARMUP_STEPS:
            continue

        for group in groups:
            x_full = get_transformer_input_batched(group)
            if x_full.shape[0] > max_vectors_per_group:
                idx = torch.randperm(x_full.shape[0], generator=generator)[:max_vectors_per_group].to(x_full.device)
                x_full = x_full[idx]
            with torch.no_grad():
                y_full = transformers[group.kind](x_full).clamp(-3.0, 3.0)
                denom = y_full.pow(2).mean().item() + 1e-12
                y_norm = y_full.norm(dim=1)
                for mode in FEATURE_ABLATIONS:
                    x_alt = apply_input_ablation(x_full, mode, generator=generator)
                    y_alt = transformers[group.kind](x_alt).clamp(-3.0, 3.0)
                    diff = y_alt - y_full
                    mse = diff.pow(2).mean().item()
                    denom_cos = y_norm * y_alt.norm(dim=1)
                    valid = denom_cos > 1e-12
                    if valid.any():
                        cos = ((y_full[valid] * y_alt[valid]).sum(dim=1) / denom_cos[valid]).mean().item()
                    else:
                        cos = float("nan")
                    acc = get_acc(group.kind, mode)
                    acc["mse"] += mse
                    acc["rel_mse"] += mse / denom
                    if math.isfinite(cos):
                        acc["cos_drop"] += 1.0 - cos
                    acc["n"] += 1.0

    rows = []
    for (kind, mode), values in sorted(accum.items()):
        n = max(values["n"], 1.0)
        rows.append({
            "schema": SCHEMA,
            "dataset": dataset,
            "seed": seed,
            "kind": kind,
            "feature_ablation": mode,
            "mean_output_mse": values["mse"] / n,
            "relative_output_mse": values["rel_mse"] / n,
            "mean_cosine_drop": values["cos_drop"] / n,
            "measurements": int(values["n"]),
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mnist", "cifar10"], default="mnist")
    parser.add_argument("--checkpoint", type=Path, default=OJA_DIR / "checkpoints/meta_optimizer_final.pt")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--total-steps", type=int, default=600)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--test-subset", type=int, default=None)
    parser.add_argument("--variants", nargs="+", default=["full", "momentum_only", "mean_delta_only", "oja_delta_only"])
    parser.add_argument("--baselines", nargs="*", default=["adam", "momentum"])
    parser.add_argument("--skip-feature-sensitivity", action="store_true")
    parser.add_argument("--feature-steps", type=int, default=220)
    parser.add_argument("--max-vectors-per-group", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    data_root = args.data_root
    all_metrics: list[dict] = []
    all_update_stats: list[dict] = []
    all_feature_stats: list[dict] = []

    for seed in args.seed:
        for baseline in args.baselines:
            all_metrics.extend(train_baseline(
                dataset=args.dataset,
                method=baseline,
                total_steps=args.total_steps,
                eval_every=args.eval_every,
                seed=seed,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                data_root=data_root,
                train_subset=args.train_subset,
                test_subset=args.test_subset,
                device=device,
            ))
        for variant_name in args.variants:
            variant = VARIANTS[variant_name]
            rows, stats = train_meta_variant(
                dataset=args.dataset,
                variant=variant,
                checkpoint=args.checkpoint,
                total_steps=args.total_steps,
                eval_every=args.eval_every,
                seed=seed,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                data_root=data_root,
                train_subset=args.train_subset,
                test_subset=args.test_subset,
                device=device,
            )
            all_metrics.extend(rows)
            all_update_stats.extend(stats)
        if not args.skip_feature_sensitivity:
            all_feature_stats.extend(feature_sensitivity(
                dataset=args.dataset,
                checkpoint=args.checkpoint,
                total_steps=args.feature_steps,
                seed=seed,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                data_root=data_root,
                train_subset=args.train_subset,
                device=device,
                max_vectors_per_group=args.max_vectors_per_group,
            ))

    suffix = f"{args.dataset}_s{min(args.seed)}_{max(args.seed)}_{args.total_steps}steps"
    metrics_csv = args.output_dir / f"{suffix}_metrics.csv"
    update_csv = args.output_dir / f"{suffix}_update_stats.csv"
    feature_csv = args.output_dir / f"{args.dataset}_feature_sensitivity.csv"
    write_csv(metrics_csv, all_metrics)
    write_jsonl(args.output_dir / f"{suffix}_metrics.jsonl", all_metrics)
    write_csv(update_csv, all_update_stats)
    if all_feature_stats:
        write_csv(feature_csv, all_feature_stats)

    print(f"wrote {metrics_csv}")
    print(f"wrote {update_csv}")
    if all_feature_stats:
        print(f"wrote {feature_csv}")


if __name__ == "__main__":
    main()
