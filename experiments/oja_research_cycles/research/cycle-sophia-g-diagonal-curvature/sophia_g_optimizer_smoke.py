#!/usr/bin/env python3
"""C62 tiny Sophia-G proxy optimizer smoke.

This is a tiny follow-up admitted by the C62 denominator diagnostic. Sophia-G/H
semantics here are local proxies. The smoke keeps equal-backward accounting
explicit through backward-unit and wall-time fields rather than claiming equal
optimizer cost.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

import sophia_g_diagonal_curvature_diagnostic as diag


EPS = 1e-12
FAMILIES = (
    "adamw",
    "cautious_adamw",
    "sophia_g_proxy",
    "sophia_g_proxy_stale4",
    "ratio_clip_only_no_curvature",
)


@dataclass(frozen=True)
class Spec:
    family: str
    lr: float
    weight_decay: float
    rho: float = 0.04
    hessian_cadence: int = 1

    @property
    def is_proxy(self) -> bool:
        return self.family in {"sophia_g_proxy", "sophia_g_proxy_stale4", "ratio_clip_only_no_curvature"}

    @property
    def proxy_target(self) -> str:
        if self.family == "sophia_g_proxy":
            return "Sophia-G/Sophia-H local diagonal-Hessian proxy"
        if self.family == "sophia_g_proxy_stale4":
            return "Sophia-G/Sophia-H local proxy with stale curvature cadence 4"
        if self.family == "ratio_clip_only_no_curvature":
            return "Sophia-style ratio clipping with AdamW RMS denominator and no curvature"
        return ""

    @property
    def config_id(self) -> str:
        extra = f"_rho{self.rho:g}"
        if self.family.startswith("sophia_g_proxy"):
            extra += f"_hcad{self.hessian_cadence}"
        return f"{self.family}_lr{self.lr:g}_wd{self.weight_decay:g}{extra}"


@dataclass(frozen=True)
class Config:
    run_id: str
    output_dir: Path
    report_path: Path
    seed: int
    device: str
    torch_threads: int
    example_budget: int
    eval_every_examples: int
    batch_size: int
    lrs: tuple[float, ...]
    weight_decays: tuple[float, ...]
    rho: float
    beta1: float
    beta2: float


class JsonlLogger(diag.JsonlLogger):
    pass


def json_safe(value: object) -> object:
    return diag.json_safe(value)


def parse_csv_floats(text: str) -> tuple[float, ...]:
    vals = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one float")
    return vals


def flatten_grads(params: list[torch.nn.Parameter]) -> torch.Tensor:
    return torch.cat([p.grad.detach().reshape(-1) for p in params])


def apply_flat_update(params: list[torch.nn.Parameter], update: torch.Tensor, lr: float, weight_decay: float) -> None:
    pos = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            if weight_decay:
                p.mul_(1.0 - lr * weight_decay)
            p.add_(update[pos : pos + n].reshape_as(p), alpha=-lr)
            pos += n


def evaluate(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, x.shape[0], 1024):
            xb = x[start : start + 1024]
            yb = y[start : start + 1024]
            logits = model(xb)
            total_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(yb.numel())
    return total_loss / max(total, 1), correct / max(total, 1)


def auc(points: list[tuple[int, float]], budget: int) -> float:
    pts = sorted((max(0, min(int(x), budget)), float(y)) for x, y in points if math.isfinite(float(y)))
    if not pts:
        return float("nan")
    if pts[0][0] > 0:
        pts.insert(0, (0, pts[0][1]))
    if pts[-1][0] < budget:
        pts.append((budget, pts[-1][1]))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        area += 0.5 * (y0 + y1) * max(0, x1 - x0)
    return area / max(budget, 1)


def make_specs(cfg: Config) -> list[Spec]:
    specs: list[Spec] = []
    for wd in cfg.weight_decays:
        for lr in cfg.lrs:
            specs.append(Spec("adamw", lr, wd, rho=cfg.rho))
            specs.append(Spec("cautious_adamw", lr, wd, rho=cfg.rho))
            specs.append(Spec("sophia_g_proxy", lr, wd, rho=cfg.rho, hessian_cadence=1))
            specs.append(Spec("sophia_g_proxy_stale4", lr, wd, rho=cfg.rho, hessian_cadence=4))
            specs.append(Spec("ratio_clip_only_no_curvature", lr, wd, rho=cfg.rho))
    return specs


def run_one(task: diag.TaskData, base_state: dict[str, torch.Tensor], batches: list[torch.Tensor], spec: Spec, cfg: Config, logger: JsonlLogger) -> dict[str, object]:
    diag.set_deterministic(cfg.seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = diag.make_model(task, device)
    model.load_state_dict({k: v.detach().clone().to(device) for k, v in base_state.items()})
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = diag.param_count(model)
    x = task.x_train.to(device)
    y = task.y_train.to(device)
    m = torch.zeros(n_params, device=device)
    v = torch.zeros(n_params, device=device)
    h = torch.zeros(n_params, device=device)
    examples_seen = 0
    step = 0
    next_eval = 0
    eval_points: list[tuple[int, float]] = []
    nonfinite = 0
    ratio_clip_fracs: list[float] = []
    hessian_updates = 0
    backward_units = 0
    grad_wall = 0.0
    hvp_wall = 0.0
    started = time.perf_counter()
    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            loss_eval, _ = evaluate(model, x, y)
            eval_points.append((examples_seen, loss_eval))
            next_eval += cfg.eval_every_examples
            if not math.isfinite(loss_eval):
                nonfinite += 1
                break
        idx = batches[step].to(device)
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        loss = F.cross_entropy(model(x[idx]), y[idx])
        if spec.family.startswith("sophia_g_proxy") and (step == 0 or step % spec.hessian_cadence == 0):
            grad_flat, hdiag, _ = diag.curvature_diag_hutchinson(loss, params, samples=1)
            h.mul_(cfg.beta2).add_(hdiag.abs().clamp_min(EPS), alpha=1.0 - cfg.beta2)
            hessian_updates += 1
            backward_units += 2
            hvp_wall += time.perf_counter() - t0
        else:
            loss.backward()
            grad_flat = flatten_grads(params)
            backward_units += 1
            grad_wall += time.perf_counter() - t0
        if not torch.isfinite(grad_flat).all():
            nonfinite += 1
            break
        step_num = step + 1
        m.mul_(cfg.beta1).add_(grad_flat, alpha=1.0 - cfg.beta1)
        v.mul_(cfg.beta2).addcmul_(grad_flat, grad_flat, value=1.0 - cfg.beta2)
        m_hat = m / max(1.0 - cfg.beta1**step_num, EPS)
        v_hat = v / max(1.0 - cfg.beta2**step_num, EPS)
        if spec.family in {"adamw", "cautious_adamw"}:
            update = m_hat / v_hat.sqrt().add(1e-8)
            if spec.family == "cautious_adamw":
                mask = update.mul(grad_flat).gt(0)
                keep = int(mask.sum().item())
                update = update.mul(mask).mul(float(mask.numel()) / max(float(keep), 1.0)) if keep else torch.zeros_like(update)
        elif spec.family == "ratio_clip_only_no_curvature":
            denom = v_hat.sqrt().add(1e-8)
            ratio = m_hat / (spec.rho * denom).clamp_min(EPS)
            ratio_clip_fracs.append(float(ratio.abs().gt(1.0).float().mean().item()))
            update = ratio.clamp(-1.0, 1.0)
        else:
            h_hat = h / max(1.0 - cfg.beta2 ** max(hessian_updates, 1), EPS)
            ratio = m_hat / (spec.rho * h_hat.add(1e-8)).clamp_min(EPS)
            ratio_clip_fracs.append(float(ratio.abs().gt(1.0).float().mean().item()))
            update = ratio.clamp(-1.0, 1.0)
        apply_flat_update(params, update, spec.lr, spec.weight_decay)
        examples_seen += min(cfg.batch_size, cfg.example_budget - examples_seen)
        step += 1
    final_loss, final_acc = evaluate(model, x, y)
    eval_points.append((examples_seen, final_loss))
    wall = time.perf_counter() - started
    state_bytes = n_params * 2 * 4
    if spec.family == "ratio_clip_only_no_curvature":
        state_bytes = n_params * 2 * 4
    transient_hvp = n_params * 4 if spec.family.startswith("sophia_g_proxy") else 0
    row = {
        "source": "C62",
        "run_id": cfg.run_id,
        "task": task.name,
        "architecture": task.architecture,
        "seed": cfg.seed,
        "optimizer": spec.family,
        "method_family": spec.family,
        "method_identity": spec.family,
        "is_proxy": spec.is_proxy,
        "proxy_target": spec.proxy_target,
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "rho": spec.rho,
        "hessian_cadence": spec.hessian_cadence if spec.family.startswith("sophia_g_proxy") else "",
        "examples_seen": examples_seen,
        "steps": step,
        "early_loss_auc": auc(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "ratio_clip_frac_mean": diag.finite_mean(ratio_clip_fracs),
        "hessian_updates": hessian_updates,
        "backward_units": backward_units,
        "wall_time_sec": wall,
        "grad_wall_sec": grad_wall,
        "hvp_wall_sec": hvp_wall,
        "state_bytes_persistent": state_bytes,
        "state_bytes_transient_upper": state_bytes + n_params * 4 + transient_hvp,
        "transient_hvp_bytes": transient_hvp,
        "peak_gpu_mem_mb": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0,
        "nonfinite_count": nonfinite,
    }
    logger.write("eval", "eval", step, "ok" if nonfinite == 0 else "warning", metrics=row, config={"task": task.name, "optimizer": spec.family, "config_id": spec.config_id})
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["method_family"]), []).append(row)
    by_family: list[dict[str, object]] = []
    best: dict[str, dict[str, object]] = {}
    for family, rs in sorted(grouped.items()):
        for row in rs:
            by_family.append(row)
        best[family] = min(rs, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc"]), float(r["final_loss"])))
    return by_family, best


def normalized_rows(best: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    ref = best["adamw"]
    rows: list[dict[str, object]] = []
    for family, cand in sorted(best.items()):
        loss_gap = (float(cand["final_loss"]) - float(ref["final_loss"])) / max(abs(float(ref["final_loss"])), EPS)
        acc_gap = float(cand["final_acc"]) - float(ref["final_acc"])
        early_gap = (float(cand["early_loss_auc"]) - float(ref["early_loss_auc"])) / max(abs(float(ref["early_loss_auc"])), EPS)
        rows.append({
            "source": "C62_optimizer_smoke",
            "task": cand["task"],
            "architecture": cand["architecture"],
            "seed": "",
            "optimizer": cand["optimizer"],
            "method_identity": cand["method_identity"],
            "is_proxy": str(cand["is_proxy"]).lower(),
            "proxy_target": cand["proxy_target"],
            "lr": cand["lr"],
            "weight_decay": cand["weight_decay"],
            "schedule": "constant",
            "final_loss": cand["final_loss"],
            "final_acc": cand["final_acc"],
            "early_loss_auc": cand["early_loss_auc"],
            "ref_optimizer": "adamw",
            "ref_final_loss": ref["final_loss"],
            "ref_final_acc": ref["final_acc"],
            "ref_early_loss_auc": ref["early_loss_auc"],
            "state_bytes_persistent": cand["state_bytes_persistent"],
            "state_bytes_transient_upper": cand["state_bytes_transient_upper"],
            "state_saving_vs_ref": 1.0 - float(cand["state_bytes_persistent"]) / max(float(ref["state_bytes_persistent"]), EPS),
            "loss_gap_vs_ref": loss_gap,
            "acc_gap_vs_ref_pp": acc_gap,
            "early_auc_gap_vs_ref_frac": early_gap,
            "loss_ok": str(loss_gap <= 0.01),
            "acc_ok": str(acc_gap >= -0.005),
            "early_ok": str(early_gap <= 0.01),
            "state_ok": str(int(cand["state_bytes_persistent"]) <= int(ref["state_bytes_persistent"])),
            "not_dominated": "",
            "dominated_by": "",
            "gate_pass": "",
        })
    return rows


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write("run_start", "setup", 0, "starting", config={"seed": cfg.seed, "device": cfg.device, "example_budget": cfg.example_budget}, message="C62 Sophia-G optimizer smoke starting")
    diag.set_deterministic(cfg.seed, cfg.torch_threads)
    dcfg = diag.Config(("sklearn_digits",), cfg.seed, 2, cfg.batch_size, 1200, 1024, cfg.beta1, cfg.beta2, cfg.rho, (2, 4), 1, cfg.device, cfg.torch_threads, cfg.output_dir, cfg.report_path, cfg.run_id, False)
    task = diag.load_digits_task(cfg.seed, dcfg)
    device = torch.device(cfg.device)
    base = diag.make_model(task, device)
    base_state = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    batches = [diag.make_indices(task.x_train.shape[0], cfg.batch_size, cfg.seed, i) for i in range(math.ceil(cfg.example_budget / cfg.batch_size) + 1)]
    started = time.perf_counter()
    rows = [run_one(task, base_state, batches, spec, cfg, logger) for spec in make_specs(cfg)]
    aggregate_rows, best = aggregate(rows)
    norm = normalized_rows(best)
    ref = best["adamw"]
    gate_rows = []
    for family in ("cautious_adamw", "sophia_g_proxy", "sophia_g_proxy_stale4", "ratio_clip_only_no_curvature"):
        cand = best[family]
        gate_rows.append({
            "source": "C62_optimizer_smoke",
            "task": cand["task"],
            "method_family": family,
            "candidate_config_id": cand["config_id"],
            "early_auc_gap_vs_adamw_frac": (float(cand["early_loss_auc"]) - float(ref["early_loss_auc"])) / max(abs(float(ref["early_loss_auc"])), EPS),
            "final_loss_gap_vs_adamw_frac": (float(cand["final_loss"]) - float(ref["final_loss"])) / max(abs(float(ref["final_loss"])), EPS),
            "acc_gap_vs_adamw_pp": (float(cand["final_acc"]) - float(ref["final_acc"])) * 100.0,
            "backward_units": cand["backward_units"],
            "adamw_backward_units": ref["backward_units"],
            "wall_time_sec": cand["wall_time_sec"],
            "adamw_wall_time_sec": ref["wall_time_sec"],
            "ratio_clip_frac_mean": cand["ratio_clip_frac_mean"],
            "hessian_updates": cand["hessian_updates"],
            "state_bytes_persistent": cand["state_bytes_persistent"],
            "state_bytes_transient_upper": cand["state_bytes_transient_upper"],
            "nonfinite_count": cand["nonfinite_count"],
        })
    sophia = best["sophia_g_proxy"]
    ratio = best["ratio_clip_only_no_curvature"]
    decision = "stop_sophia_proxy_smoke"
    if (
        float(sophia["early_loss_auc"]) <= float(ref["early_loss_auc"]) * 0.99
        and float(sophia["final_loss"]) <= float(ref["final_loss"]) * 1.01
        and float(sophia["early_loss_auc"]) < float(ratio["early_loss_auc"]) * 0.99
    ):
        decision = "continue_sophia_proxy_with_controls"
    total_wall = time.perf_counter() - started
    artifacts = {
        "seed_results": str(cfg.output_dir / "seed_results.csv"),
        "aggregate": str(cfg.output_dir / "aggregate.csv"),
        "gate": str(cfg.output_dir / "gate.csv"),
        "normalized_methodology": str(cfg.output_dir / "normalized_methodology.csv"),
        "summary": str(cfg.output_dir / "summary.json"),
        "events": str(cfg.output_dir / "events.jsonl"),
    }
    write_csv(Path(artifacts["seed_results"]), rows)
    write_csv(Path(artifacts["aggregate"]), aggregate_rows)
    write_csv(Path(artifacts["gate"]), gate_rows)
    write_csv(Path(artifacts["normalized_methodology"]), norm)
    summary = {"run_id": cfg.run_id, "decision": decision, "command": command, "artifacts": artifacts, "best": best, "gate_rows": gate_rows, "total_wall_sec": total_wall}
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall, "decision": decision}, artifacts=artifacts)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return summary


def default_run_id() -> str:
    return f"C62_sophia_g_diagonal_curvature_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_optimizer_smoke"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--example-budget", type=int, default=512)
    parser.add_argument("--eval-every-examples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lrs", default="0.001,0.003")
    parser.add_argument("--weight-decays", default="0")
    parser.add_argument("--rho", type=float, default=0.04)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C62_sophia_g_diagonal_curvature.md"))
    parser.add_argument("--run-id", default="")
    args = parser.parse_args(argv)
    run_id = args.run_id or default_run_id()
    output_dir = args.output_dir or Path("/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts") / run_id
    cfg = Config(run_id, output_dir, args.report_path, args.seed, args.device, args.torch_threads, args.example_budget, args.eval_every_examples, args.batch_size, parse_csv_floats(args.lrs), parse_csv_floats(args.weight_decays), args.rho, args.beta1, args.beta2)
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    run(cfg, command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
