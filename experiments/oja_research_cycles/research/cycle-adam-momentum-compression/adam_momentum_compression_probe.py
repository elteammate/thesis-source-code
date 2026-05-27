#!/usr/bin/env python3
"""Fast-lane probe for compressing Adam first-moment state.

This is not an Oja optimizer. It tests whether Adam's first-moment buffers can
be compressed while retaining the usual second-moment accumulator.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms


SCHEMA = "ml-pytorch-experiment-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class JsonlLogger:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, phase: str, step: int, status: str, **payload: object) -> None:
        record = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "timestamp": utc_now(),
            "event": event,
            "phase": phase,
            "step": int(step),
            "epoch": payload.pop("epoch", None),
            "status": status,
        }
        record.update(payload)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.shape[0], -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)


def load_sklearn_digits(train_size: int, eval_size: int, seed: int) -> Tuple[str, Subset, Subset]:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1).div_(16.0)
    x = F.interpolate(x, size=(28, 28), mode="bilinear", align_corners=False)
    y = torch.tensor(digits.target, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(x.shape[0], generator=generator)
    eval_n = min(eval_size, max(1, x.shape[0] // 5))
    train_n = min(train_size, x.shape[0] - eval_n)
    train_idx = order[:train_n]
    eval_idx = order[train_n : train_n + eval_n]
    base = TensorDataset(x, y)
    return "SklearnDigits8x8Upsampled", Subset(base, train_idx.tolist()), Subset(base, eval_idx.tolist())


def load_dataset(
    data_root: Path, train_size: int, eval_size: int, seed: int, dataset_choice: str
) -> Tuple[str, Subset, Subset]:
    transform = transforms.Compose([transforms.ToTensor()])
    errors: List[str] = []
    if dataset_choice == "sklearn_digits":
        return load_sklearn_digits(train_size, eval_size, seed)

    dataset_options = []
    if dataset_choice in ("auto", "mnist"):
        dataset_options.append(("MNIST", datasets.MNIST))
    if dataset_choice in ("auto", "fashion_mnist"):
        dataset_options.append(("FashionMNIST", datasets.FashionMNIST))

    for name, dataset_cls in dataset_options:
        try:
            train = dataset_cls(str(data_root), train=True, download=True, transform=transform)
            test = dataset_cls(str(data_root), train=False, download=True, transform=transform)
            generator = torch.Generator().manual_seed(seed)
            train_idx = torch.randperm(len(train), generator=generator)[:train_size].tolist()
            eval_idx = torch.randperm(len(test), generator=generator)[:eval_size].tolist()
            return name, Subset(train, train_idx), Subset(test, eval_idx)
        except Exception as exc:  # pragma: no cover - fallback is environment dependent.
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    if dataset_choice == "auto":
        return load_sklearn_digits(train_size, eval_size, seed)
    from torchvision.datasets import FakeData

    fake_transform = transforms.Compose([transforms.ToTensor()])
    train = FakeData(size=train_size, image_size=(1, 28, 28), num_classes=10, transform=fake_transform)
    test = FakeData(size=eval_size, image_size=(1, 28, 28), num_classes=10, transform=fake_transform)
    print("WARNING: using FakeData fallback after dataset failures:", " | ".join(errors))
    return "FakeData", Subset(train, range(train_size)), Subset(test, range(eval_size))


def make_loader(dataset: Subset, batch_size: int, seed: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )


@dataclass(frozen=True)
class VariantConfig:
    name: str
    kind: str
    rank: int = 0
    denom_floor_quantile: Optional[float] = None
    mask_v_quantile: Optional[float] = None


class AdamLikeOptimizer:
    def __init__(
        self,
        model: nn.Module,
        variant: VariantConfig,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        seed: int,
    ) -> None:
        self.model = model
        self.variant = variant
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.step_idx = 0
        self.state: Dict[str, Dict[str, torch.Tensor]] = {}
        self.matrix_names = [name for name, p in model.named_parameters() if p.requires_grad and p.ndim == 2]
        self._init_state(seed)

    def _init_state(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            entry: Dict[str, torch.Tensor] = {
                "v": torch.zeros_like(p, memory_format=torch.preserve_format),
            }
            if self.variant.kind == "full" or p.ndim != 2:
                entry["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            else:
                if self.variant.kind != "precond_exact_svd":
                    entry["m_ref"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                rows, cols = p.shape
                rank = max(1, min(self.variant.rank, rows, cols))
                if self.variant.kind == "precond_exact_svd":
                    entry["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    entry["u"] = torch.zeros((rows, rank), dtype=p.dtype, device=p.device)
                    entry["s"] = torch.zeros((rank,), dtype=p.dtype, device=p.device)
                    entry["vh"] = torch.zeros((rank, cols), dtype=p.dtype, device=p.device)
                elif self.variant.kind in ("svd", "precond_svd", "sign_precond_svd"):
                    entry["u"] = torch.zeros((rows, rank), dtype=p.dtype, device=p.device)
                    entry["s"] = torch.zeros((rank,), dtype=p.dtype, device=p.device)
                    entry["vh"] = torch.zeros((rank, cols), dtype=p.dtype, device=p.device)
                elif self.variant.kind == "sketch":
                    raw = torch.randn((cols, rank), generator=gen, dtype=p.dtype)
                    q, _ = torch.linalg.qr(raw, mode="reduced")
                    entry["proj"] = q.to(device=p.device)
                    entry["y"] = torch.zeros((rows, rank), dtype=p.dtype, device=p.device)
                elif self.variant.kind == "factorized":
                    entry["row"] = torch.zeros((rows,), dtype=p.dtype, device=p.device)
                    entry["col"] = torch.zeros((cols,), dtype=p.dtype, device=p.device)
                    entry["global"] = torch.zeros((), dtype=p.dtype, device=p.device)
                else:
                    raise ValueError(f"unknown variant kind: {self.variant.kind}")
            self.state[name] = entry

    def zero_grad(self) -> None:
        for p in self.model.parameters():
            p.grad = None

    @torch.no_grad()
    def step(self) -> Dict[str, Dict[str, float]]:
        self.step_idx += 1
        b1_correction = 1.0 - self.beta1**self.step_idx
        b2_correction = 1.0 - self.beta2**self.step_idx
        cosines: Dict[str, Dict[str, float]] = {"update": {}, "compressed_tensor": {}}

        for name, p in self.model.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            grad = p.grad.detach()
            if not torch.isfinite(grad).all():
                raise FloatingPointError(f"nonfinite gradient in {name}")

            entry = self.state[name]
            entry["v"].mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
            denom = entry["v"].sqrt().div(math.sqrt(b2_correction)).add_(self.eps)

            if self.variant.kind == "full" or p.ndim != 2:
                entry["m"].mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                update_m = entry["m"]
                ref_update = None
            else:
                if self.variant.kind == "precond_exact_svd":
                    entry["m"].mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                    reference_m = entry["m"]
                else:
                    entry["m_ref"].mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                    reference_m = entry["m_ref"]
                ref_update = -(self.lr / b1_correction) * reference_m / denom
                update_m = self._compressed_momentum(name, grad, entry, denom)

            if (
                self.variant.kind in ("precond_svd", "precond_exact_svd", "sign_precond_svd")
                and p.ndim == 2
            ):
                update = -(self.lr / b1_correction) * update_m
            else:
                update_denom = self._adjusted_denom(denom, entry)
                if (
                    self.variant.mask_v_quantile is not None
                    and self.variant.kind != "full"
                    and p.ndim == 2
                ):
                    update_m = update_m * self._v_mask(entry)
                update = -(self.lr / b1_correction) * update_m / update_denom
            p.add_(update)

            if ref_update is not None:
                cosines["update"][name] = cosine(update, ref_update)
                if (
                    self.variant.kind
                    in ("precond_svd", "precond_exact_svd", "sign_precond_svd")
                    and p.ndim == 2
                ):
                    reference_tensor = reference_m / denom
                else:
                    reference_tensor = reference_m
                cosines["compressed_tensor"][name] = cosine(update_m, reference_tensor)
            if not torch.isfinite(p).all():
                raise FloatingPointError(f"nonfinite parameter in {name}")

        return cosines

    def _compressed_momentum(
        self, name: str, grad: torch.Tensor, entry: Dict[str, torch.Tensor], denom: torch.Tensor
    ) -> torch.Tensor:
        if self.variant.kind == "svd":
            old_m = (entry["u"] * entry["s"].unsqueeze(0)) @ entry["vh"]
            new_m = old_m.mul(self.beta1).add(grad, alpha=1.0 - self.beta1)
            u, s, vh = torch.linalg.svd(new_m, full_matrices=False)
            rank = entry["s"].shape[0]
            entry["u"].copy_(u[:, :rank])
            entry["s"].copy_(s[:rank])
            entry["vh"].copy_(vh[:rank, :])
            return (entry["u"] * entry["s"].unsqueeze(0)) @ entry["vh"]

        if self.variant.kind == "precond_exact_svd":
            exact_update_like = entry["m"] / self._adjusted_denom(denom, entry)
            if self.variant.mask_v_quantile is not None:
                exact_update_like = exact_update_like * self._v_mask(entry)
            u, s, vh = torch.linalg.svd(exact_update_like, full_matrices=False)
            rank = entry["s"].shape[0]
            entry["u"].copy_(u[:, :rank])
            entry["s"].copy_(s[:rank])
            entry["vh"].copy_(vh[:rank, :])
            return (entry["u"] * entry["s"].unsqueeze(0)) @ entry["vh"]

        if self.variant.kind in ("precond_svd", "sign_precond_svd"):
            old_update_like = (entry["u"] * entry["s"].unsqueeze(0)) @ entry["vh"]
            new_update_like = old_update_like.mul(self.beta1).add(
                grad / self._adjusted_denom(denom, entry), alpha=1.0 - self.beta1
            )
            if self.variant.mask_v_quantile is not None:
                new_update_like = new_update_like * self._v_mask(entry)
            u, s, vh = torch.linalg.svd(new_update_like, full_matrices=False)
            rank = entry["s"].shape[0]
            entry["u"].copy_(u[:, :rank])
            entry["s"].copy_(s[:rank])
            entry["vh"].copy_(vh[:rank, :])
            compressed = (entry["u"] * entry["s"].unsqueeze(0)) @ entry["vh"]
            if self.variant.kind == "sign_precond_svd":
                return compressed.sign()
            return compressed

        if self.variant.kind == "sketch":
            proj = entry["proj"]
            entry["y"].mul_(self.beta1).add_(grad @ proj, alpha=1.0 - self.beta1)
            return entry["y"] @ proj.T

        if self.variant.kind == "factorized":
            entry["row"].mul_(self.beta1).add_(grad.mean(dim=1), alpha=1.0 - self.beta1)
            entry["col"].mul_(self.beta1).add_(grad.mean(dim=0), alpha=1.0 - self.beta1)
            entry["global"].mul_(self.beta1).add_(grad.mean(), alpha=1.0 - self.beta1)
            return entry["row"].unsqueeze(1) + entry["col"].unsqueeze(0) - entry["global"]

        raise ValueError(f"{name}: compressed momentum called for {self.variant.kind}")

    def _adjusted_denom(self, denom: torch.Tensor, entry: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.variant.denom_floor_quantile is None:
            return denom
        floor = torch.quantile(denom.detach().reshape(-1), self.variant.denom_floor_quantile)
        return denom.clamp_min(floor)

    def _v_mask(self, entry: Dict[str, torch.Tensor]) -> torch.Tensor:
        assert self.variant.mask_v_quantile is not None
        v = entry["v"].detach()
        threshold = torch.quantile(v.reshape(-1), self.variant.mask_v_quantile)
        return (v >= threshold).to(dtype=v.dtype)

    def state_elements(self) -> int:
        total = 0
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            total += p.numel()  # retained Adam second moment
            if self.variant.kind == "full" or p.ndim != 2:
                total += p.numel()
                continue
            rows, cols = p.shape
            rank = max(1, min(self.variant.rank, rows, cols))
            if self.variant.kind == "precond_exact_svd":
                total += p.numel()
                total += rank * (rows + cols + 1)
            elif self.variant.kind in ("svd", "precond_svd", "sign_precond_svd"):
                total += rank * (rows + cols + 1)
            elif self.variant.kind == "sketch":
                total += rank * (rows + cols)
            elif self.variant.kind == "factorized":
                total += rows + cols + 1
        return total


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return float("nan")
    return float((af @ bf / denom).clamp(-1.0, 1.0).item())


def summarize(values: Iterable[float]) -> Dict[str, Optional[float]]:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "p10": None, "min": None}
    return {
        "mean": float(arr.mean()),
        "p10": float(np.percentile(arr, 10)),
        "min": float(arr.min()),
    }


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    probs: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")
            total_loss += float(loss.item())
            total += int(y.numel())
            correct += int((logits.argmax(dim=1) == y).sum().item())
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(y.cpu().numpy())
    y_prob = np.concatenate(probs, axis=0)
    y_true = np.concatenate(labels, axis=0)
    try:
        auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return {
        "loss": total_loss / max(1, total),
        "accuracy": correct / max(1, total),
        "auc_ovr_macro": auc,
    }


def run_variant(
    variant: VariantConfig,
    initial_state: Dict[str, torch.Tensor],
    train_subset: Subset,
    eval_subset: Subset,
    args: argparse.Namespace,
    device: torch.device,
    logger: JsonlLogger,
) -> Dict[str, object]:
    set_deterministic(args.seed)
    model = TinyMLP().to(device)
    model.load_state_dict(initial_state)
    train_loader = make_loader(train_subset, args.batch_size, args.seed + 100, shuffle=True)
    eval_loader = make_loader(eval_subset, args.batch_size, args.seed + 200, shuffle=False)
    opt = AdamLikeOptimizer(
        model=model,
        variant=variant,
        lr=args.lr,
        beta1=args.beta1,
        beta2=args.beta2,
        eps=args.eps,
        seed=args.seed + 300,
    )
    full_state_elems = AdamLikeOptimizer(
        model=TinyMLP().to(device),
        variant=VariantConfig("adam_full", "full"),
        lr=args.lr,
        beta1=args.beta1,
        beta2=args.beta2,
        eps=args.eps,
        seed=args.seed,
    ).state_elements()
    update_cosine_by_layer: Dict[str, List[float]] = {name: [] for name in opt.matrix_names}
    compressed_tensor_cosine_by_layer: Dict[str, List[float]] = {
        name: [] for name in opt.matrix_names
    }
    nonfinite = False
    start = time.perf_counter()
    step = 0
    running_loss = 0.0
    running_seen = 0

    try:
        model.train()
        for epoch in range(args.epochs):
            for x, y in train_loader:
                step += 1
                x = x.to(device)
                y = y.to(device)
                opt.zero_grad()
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite loss at step {step}")
                loss.backward()
                cosines = opt.step()
                for name, value in cosines["update"].items():
                    update_cosine_by_layer[name].append(value)
                for name, value in cosines["compressed_tensor"].items():
                    compressed_tensor_cosine_by_layer[name].append(value)
                running_loss += float(loss.item()) * int(y.numel())
                running_seen += int(y.numel())
                if step == 1 or step % args.log_every == 0:
                    logger.write(
                        event="train_step",
                        phase="train",
                        step=step,
                        epoch=epoch + 1,
                        status="running",
                        metrics={
                            f"{variant.name}_train_loss": running_loss / max(1, running_seen),
                            f"{variant.name}_fc1_update_cosine_mean": summarize(
                                update_cosine_by_layer.get("fc1.weight", [])
                            )["mean"],
                        },
                    )
    except FloatingPointError as exc:
        nonfinite = True
        logger.write(
            event="error",
            phase="train",
            step=step,
            status="error",
            exception={"type": type(exc).__name__, "message": str(exc)},
        )

    elapsed = time.perf_counter() - start
    eval_metrics = evaluate(model, eval_loader, device) if not nonfinite else {
        "loss": float("nan"),
        "accuracy": float("nan"),
        "auc_ovr_macro": float("nan"),
    }
    train_loss = running_loss / max(1, running_seen)
    layer_cosines = {name: summarize(values) for name, values in update_cosine_by_layer.items()}
    all_cosines = [v for values in update_cosine_by_layer.values() for v in values]
    layer_compressed_tensor_cosines = {
        name: summarize(values) for name, values in compressed_tensor_cosine_by_layer.items()
    }
    all_compressed_tensor_cosines = [
        v for values in compressed_tensor_cosine_by_layer.values() for v in values
    ]
    compressed_elems = opt.state_elements()
    result = {
        "variant": variant.name,
        "kind": variant.kind,
        "rank": variant.rank,
        "train_loss": train_loss,
        "eval_loss": eval_metrics["loss"],
        "eval_accuracy": eval_metrics["accuracy"],
        "eval_auc_ovr_macro": eval_metrics["auc_ovr_macro"],
        "wall_time_sec": elapsed,
        "nonfinite": nonfinite,
        "optimizer_state_elements": compressed_elems,
        "optimizer_state_bytes_fp32": compressed_elems * 4,
        "optimizer_state_reduction_vs_full": 1.0 - (compressed_elems / full_state_elems),
        "update_cosine_all_matrix_layers": summarize(all_cosines),
        "update_cosine_by_layer": layer_cosines,
        "compressed_tensor_cosine_all_matrix_layers": summarize(all_compressed_tensor_cosines),
        "compressed_tensor_cosine_by_layer": layer_compressed_tensor_cosines,
        "compressed_tensor_reference": (
            "m_hat_over_denom"
            if variant.kind in ("precond_svd", "precond_exact_svd", "sign_precond_svd")
            else "first_moment"
        ),
        "denominator_floor_quantile": variant.denom_floor_quantile,
        "mask_v_quantile": variant.mask_v_quantile,
        "memory_accounting_note": (
            "persistent state counts dense v plus compressed factors; quantile floors and v masks "
            "are recomputed from dense v each step and are not persistent state"
            if (variant.denom_floor_quantile is not None or variant.mask_v_quantile is not None)
            else "persistent state counts dense v plus optimizer memory for the variant"
        ),
    }
    logger.write(
        event="eval",
        phase="eval",
        step=step,
        status="ok" if not nonfinite else "error",
        metrics={
            f"{variant.name}_eval_loss": eval_metrics["loss"],
            f"{variant.name}_eval_accuracy": eval_metrics["accuracy"],
            f"{variant.name}_state_reduction": result["optimizer_state_reduction_vs_full"],
            f"{variant.name}_wall_time_sec": elapsed,
        },
    )
    return result


def gate_assessment(results: List[Dict[str, object]]) -> Dict[str, object]:
    baseline = next(r for r in results if r["kind"] == "full")
    candidates = [r for r in results if r["kind"] != "full" and not r["nonfinite"]]
    assessments = []
    for r in candidates:
        mean_cos = r["update_cosine_all_matrix_layers"]["mean"]
        loss_gap = (r["eval_loss"] - baseline["eval_loss"]) / max(1e-12, baseline["eval_loss"])
        accuracy_gap = baseline["eval_accuracy"] - r["eval_accuracy"]
        state_reduction = r["optimizer_state_reduction_vs_full"]
        if mean_cos is None:
            decision = "revise"
        elif mean_cos >= 0.98 and loss_gap <= 0.01 and state_reduction >= 0.30:
            decision = "go"
        elif mean_cos < 0.90 or loss_gap > 0.01:
            decision = "stop"
        else:
            decision = "revise"
        assessments.append(
            {
                "variant": r["variant"],
                "decision": decision,
                "mean_matrix_update_cosine": mean_cos,
                "relative_eval_loss_gap_vs_adam": float(loss_gap),
                "eval_accuracy_gap_vs_adam": float(accuracy_gap),
                "state_reduction": float(state_reduction),
            }
        )
    if any(a["decision"] == "go" for a in assessments):
        overall = "go"
    elif any(a["decision"] == "revise" for a in assessments):
        overall = "revise"
    else:
        overall = "stop"
    return {"overall": overall, "per_variant": assessments}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("logs"))
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-size", type=int, default=2048)
    parser.add_argument("--eval-size", type=int, default=1024)
    parser.add_argument(
        "--dataset",
        choices=["sklearn_digits", "mnist", "fashion_mnist", "fake", "auto"],
        default="sklearn_digits",
        help="Default avoids slow external downloads for the fast-lane probe.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--svd-rank", type=int, default=16)
    parser.add_argument("--sketch-rank", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_id = args.run_id or "C5_adam_momentum_compression_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    logger = JsonlLogger(output_dir / f"{run_id}.jsonl", run_id)
    device = torch.device("cpu")
    set_deterministic(args.seed)

    logger.write(
        event="run_start",
        phase="setup",
        step=0,
        status="starting",
        config={
            "seed": args.seed,
            "device": str(device),
            "epochs": args.epochs,
            "train_size": args.train_size,
            "eval_size": args.eval_size,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "variants": [
                "adam_full",
                "svd_rank",
                "svd_rank_denom_floor_q10",
                "svd_rank_denom_floor_q15",
                "svd_rank_denom_floor_q20",
                "svd_rank_denom_floor_q50",
                "svd_rank_vmask_q10",
                "svd_rank_vmask_q15",
                "svd_rank_vmask_q20",
                "precond_svd_rank",
                "precond_svd_rank_denom_floor_q20",
                "precond_exact_svd_rank_count_dense_m",
            ],
        },
        message="Denominator-aware Adam momentum compression probe; second moment retained.",
    )

    dataset_name, train_subset, eval_subset = load_dataset(
        output_dir / "data", args.train_size, args.eval_size, args.seed, args.dataset
    )
    initial_model = TinyMLP().to(device)
    initial_state = {k: v.detach().clone() for k, v in initial_model.state_dict().items()}

    variants = [
        VariantConfig("adam_full", "full", 0),
        VariantConfig(f"svd_rank{args.svd_rank}", "svd", args.svd_rank),
        VariantConfig(
            f"svd_rank{args.svd_rank}_denom_floor_q10",
            "svd",
            args.svd_rank,
            denom_floor_quantile=0.10,
        ),
        VariantConfig(
            f"svd_rank{args.svd_rank}_denom_floor_q15",
            "svd",
            args.svd_rank,
            denom_floor_quantile=0.15,
        ),
        VariantConfig(
            f"svd_rank{args.svd_rank}_denom_floor_q20",
            "svd",
            args.svd_rank,
            denom_floor_quantile=0.20,
        ),
        VariantConfig(
            f"svd_rank{args.svd_rank}_denom_floor_q50",
            "svd",
            args.svd_rank,
            denom_floor_quantile=0.50,
        ),
        VariantConfig(
            f"svd_rank{args.svd_rank}_vmask_q10",
            "svd",
            args.svd_rank,
            mask_v_quantile=0.10,
        ),
        VariantConfig(
            f"svd_rank{args.svd_rank}_vmask_q15",
            "svd",
            args.svd_rank,
            mask_v_quantile=0.15,
        ),
        VariantConfig(
            f"svd_rank{args.svd_rank}_vmask_q20",
            "svd",
            args.svd_rank,
            mask_v_quantile=0.20,
        ),
        VariantConfig(f"precond_svd_rank{args.svd_rank}", "precond_svd", args.svd_rank),
        VariantConfig(
            f"precond_svd_rank{args.svd_rank}_denom_floor_q20",
            "precond_svd",
            args.svd_rank,
            denom_floor_quantile=0.20,
        ),
        VariantConfig(
            f"precond_exact_svd_rank{args.svd_rank}_count_dense_m",
            "precond_exact_svd",
            args.svd_rank,
        ),
    ]
    results = []
    for variant in variants:
        logger.write(
            event="note",
            phase="train",
            step=0,
            status="running",
            message=f"starting variant {variant.name}",
        )
        results.append(run_variant(variant, initial_state, train_subset, eval_subset, args, device, logger))

    assessment = gate_assessment(results)
    result_path = output_dir / f"{run_id}_results.json"
    payload = {
        "run_id": run_id,
        "timestamp": utc_now(),
        "dataset": dataset_name,
        "device": str(device),
        "config": vars(args) | {"output_dir": str(output_dir), "run_id": run_id},
        "results": results,
        "gate_assessment": assessment,
        "artifacts": {
            "jsonl_log": str(logger.path),
            "results_json": str(result_path),
        },
    }
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.write(
        event="run_end",
        phase="done",
        step=args.epochs * math.ceil(args.train_size / args.batch_size),
        status="completed",
        message=f"overall gate: {assessment['overall']}",
        artifacts={"results_json": str(result_path)},
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
