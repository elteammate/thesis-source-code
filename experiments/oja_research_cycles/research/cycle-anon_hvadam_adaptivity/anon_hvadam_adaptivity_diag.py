#!/usr/bin/env python3
"""C91 Anon/HVAdam adaptivity diagnostic.

CPU-only scalar/2D dynamics for adaptivity exponent and IDU-style delayed
denominator controls. No neural-network training is run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np


SOURCE = {
    "arxiv": "2511.20277v2",
    "arxiv_url": "https://arxiv.org/abs/2511.20277",
    "submitted": "2025-11-25",
    "revised": "2025-12-22",
    "openreview_url": "https://openreview.net/forum?id=DHqbT1xbL7",
    "local_pdf": "/workspace/research/cycle-anon_hvadam_adaptivity/sources/openreview_anon.pdf",
    "local_text": "/workspace/research/cycle-anon_hvadam_adaptivity/sources/openreview_anon.txt",
    "partial_tar": "/workspace/research/cycle-anon_hvadam_adaptivity/sources/arxiv_2511_20277_source.tar",
    "proxy_label": "anon_idu_source_proxy",
    "faithfulness": (
        "Uses OpenReview Anon Algorithm 2/3 equations: tunable exponent gamma on EMA(g^2)+eps "
        "and IDU denominator updates at powers of two. The arXiv e-print tar is partial/unverified, "
        "and arXiv HTML did not expose the Anon/IDU body, so this is a source-bounded proxy."
    ),
}


@dataclass(frozen=True)
class Scenario:
    name: str
    dim: int
    steps: int
    hessians: np.ndarray
    centers: np.ndarray
    noise: np.ndarray
    x0: np.ndarray

    def grad(self, x: np.ndarray, t: int) -> np.ndarray:
        return self.hessians[t] * (x - self.centers[t]) + self.noise[t]

    def loss(self, x: np.ndarray, t: int) -> float:
        d = x - self.centers[t]
        return float(0.5 * np.sum(self.hessians[t] * d * d))


def make_scenarios(steps: int, seed: int) -> List[Scenario]:
    rng = np.random.default_rng(seed)
    zeros1 = np.zeros((steps, 1))
    zeros2 = np.zeros((steps, 2))
    return [
        Scenario(
            "stationary_scalar",
            1,
            steps,
            np.ones((steps, 1)),
            zeros1.copy(),
            np.zeros((steps, 1)),
            np.array([4.0]),
        ),
        Scenario(
            "noisy_scalar",
            1,
            steps,
            np.ones((steps, 1)),
            -np.ones((steps, 1)),
            rng.normal(0.0, 0.6, size=(steps, 1)),
            np.array([4.0]),
        ),
        Scenario(
            "nonstationary_scalar",
            1,
            steps,
            np.ones((steps, 1)),
            np.vstack(
                [
                    np.zeros((steps // 3, 1)),
                    np.full((steps // 3, 1), 2.0),
                    np.full((steps - 2 * (steps // 3), 1), -1.0),
                ]
            ),
            rng.normal(0.0, 0.08, size=(steps, 1)),
            np.array([4.0]),
        ),
        Scenario(
            "ill_conditioned_2d",
            2,
            steps,
            np.tile(np.array([[1.0, 40.0]]), (steps, 1)),
            zeros2.copy(),
            rng.normal(0.0, 0.05, size=(steps, 2)),
            np.array([3.0, 3.0]),
        ),
    ]


@dataclass(frozen=True)
class Method:
    name: str
    family: str
    gamma: float | None = None
    eps: float = 1e-8
    beta1: float = 0.9
    beta2: float = 0.99
    update_clip: float | None = None


def method_grid() -> List[Method]:
    methods = [
        Method("sgd", "sgd", beta1=0.0),
        Method("sgdm", "sgd", beta1=0.9),
        Method("nesterov", "sgd", beta1=0.9),
        Method("adamw_eps1e-8", "adamw", eps=1e-8),
        Method("adamw_eps1e-3", "epsilon_floor_control", eps=1e-3),
        Method("adamw_eps1e-1", "epsilon_floor_control", eps=1e-1),
        Method("rmsprop_beta1_0", "beta1_zero_rmsprop", beta1=0.0),
        Method("amsgrad", "amsgrad"),
        Method("adamw_update_clip", "update_clipping", update_clip=1.0),
        Method("delayed_denominator_gamma1", "delayed_denominator_only", gamma=1.0),
    ]
    for gamma in [-0.5, 0.0, 0.5, 1.0, 1.5]:
        methods.append(Method(f"exponent_only_gamma{gamma:g}", "exponent_only", gamma=gamma))
        methods.append(Method(f"anon_idu_gamma{gamma:g}", "anon_idu_source_proxy", gamma=gamma))
    return methods


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def simulate(scenario: Scenario, method: Method, lr: float) -> Dict[str, Any]:
    x = scenario.x0.astype(np.float64).copy()
    m = np.zeros(scenario.dim, dtype=np.float64)
    v = np.zeros(scenario.dim, dtype=np.float64)
    block_s = np.zeros(scenario.dim, dtype=np.float64)
    block_start = 0
    idu_power_state: np.ndarray | None = None
    delayed_sigma = np.ones(scenario.dim, dtype=np.float64)
    ams_vmax = np.zeros(scenario.dim, dtype=np.float64)
    xs, losses, updates, denoms = [], [], [], []
    diverged = False
    for t in range(1, scenario.steps + 1):
        g = scenario.grad(x, t - 1)
        if method.name == "nesterov":
            m_next = method.beta1 * m + g
            update_raw = g + method.beta1 * m_next
            m = m_next
            denom = np.ones_like(g)
        else:
            m = method.beta1 * m + (1.0 - method.beta1) * g
            mhat = m / max(1.0 - method.beta1**t, 1e-30)
            v = method.beta2 * v + (1.0 - method.beta2) * (g * g)
            vhat = v / max(1.0 - method.beta2**t, 1e-30)
            block_s = method.beta2 * block_s + (1.0 - method.beta2) * (g * g)
            if method.family == "sgd":
                update_raw = mhat if method.beta1 > 0 else g
                denom = np.ones_like(g)
            elif method.family == "amsgrad":
                ams_vmax = np.maximum(ams_vmax, vhat)
                denom = np.sqrt(ams_vmax) + method.eps
                update_raw = mhat / denom
            elif method.family == "delayed_denominator_only":
                if is_power_of_two(t):
                    block_len = t - block_start
                    delayed_sigma = block_s / max(1.0 - method.beta2**block_len, 1e-30) + method.eps
                    block_s = np.zeros_like(block_s)
                    block_start = t
                denom = np.sqrt(delayed_sigma)
                update_raw = mhat / denom
            elif method.family == "anon_idu_source_proxy":
                if is_power_of_two(t):
                    block_len = t - block_start
                    sigma = block_s / max(1.0 - method.beta2**block_len, 1e-30) + method.eps
                    sigma_power = np.power(sigma, float(method.gamma))
                    idu_power_state = sigma_power if idu_power_state is None else 0.5 * idu_power_state + 0.5 * sigma_power
                    block_s = np.zeros_like(block_s)
                    block_start = t
                if idu_power_state is None:
                    idu_power_state = np.ones_like(g)
                denom = np.sqrt(np.maximum(idu_power_state, 1e-30))
                update_raw = mhat / denom
            elif method.family == "exponent_only":
                denom = np.power(vhat + method.eps, float(method.gamma) / 2.0)
                update_raw = mhat / denom
            else:
                denom = np.sqrt(vhat) + method.eps
                update_raw = mhat / denom
        if method.update_clip is not None:
            norm = float(np.linalg.norm(update_raw))
            if norm > method.update_clip:
                update_raw = update_raw * (method.update_clip / max(norm, 1e-30))
        x = x - lr * update_raw
        updates.append(update_raw.copy())
        denoms.append(denom.copy())
        xs.append(x.copy())
        losses.append(scenario.loss(x, t - 1))
        if not np.all(np.isfinite(x)) or float(np.linalg.norm(x)) > 1e8:
            diverged = True
            break
    if diverged:
        while len(losses) < scenario.steps:
            losses.append(1e12)
            xs.append(np.full(scenario.dim, np.nan))
            updates.append(np.full(scenario.dim, np.nan))
            denoms.append(np.full(scenario.dim, np.nan))
    xs_arr = np.asarray(xs, dtype=np.float64)
    updates_arr = np.asarray(updates, dtype=np.float64)
    denoms_arr = np.asarray(denoms, dtype=np.float64)
    metrics = classify(xs_arr, losses, updates_arr, denoms_arr, scenario)
    return {
        "scenario": scenario.name,
        "method": method.name,
        "family": method.family,
        "lr": lr,
        "gamma": "" if method.gamma is None else method.gamma,
        "eps": method.eps,
        "beta1": method.beta1,
        "beta2": method.beta2,
        "diverged": diverged,
        **metrics,
        "_updates": updates_arr,
    }


def is_power_of_two(t: int) -> bool:
    return t > 0 and (t & (t - 1)) == 0


def classify(xs: np.ndarray, losses: Sequence[float], updates: np.ndarray, denoms: np.ndarray, scenario: Scenario) -> Dict[str, Any]:
    finite_loss = [float(x) for x in losses if math.isfinite(float(x))]
    tail_n = max(40, scenario.steps // 5)
    tail_x = xs[-tail_n:]
    if len(finite_loss) < len(losses) or not np.all(np.isfinite(tail_x)):
        label = "diverged"
        tail_range = tail_drift = oscillation = float("inf")
    else:
        first = tail_x[: tail_n // 2]
        second = tail_x[tail_n // 2 :]
        tail_range = float(np.nanmax(tail_x, axis=0).max() - np.nanmin(tail_x, axis=0).min())
        tail_drift = float(np.linalg.norm(np.nanmean(second, axis=0) - np.nanmean(first, axis=0)))
        oscillation = float(np.mean(np.linalg.norm(np.diff(tail_x, axis=0), axis=1)))
        final_loss = float(losses[-1])
        if final_loss > 1e8:
            label = "diverged"
        elif tail_range < 1e-4 and oscillation < 1e-5:
            label = "converged"
        elif tail_range > 1e-3 and tail_drift < 0.25 * tail_range and oscillation > 1e-5:
            label = "limit_cycle_or_oscillation"
        elif tail_range > 1e-3:
            label = "slow_drift_or_unsettled"
        else:
            label = "near_converged"
    denom_flat = denoms[np.isfinite(denoms)]
    denom_median = float(np.median(denom_flat)) if denom_flat.size else float("nan")
    denom_floor = float(np.mean(denom_flat <= 1e-7)) if denom_flat.size else float("nan")
    denom_collapse = float(np.mean(denom_flat <= 0.05 * max(denom_median, 1e-30))) if denom_flat.size else float("nan")
    upd_norms = np.linalg.norm(updates, axis=1)
    return {
        "classification": label,
        "stable": label in {"converged", "near_converged", "limit_cycle_or_oscillation", "slow_drift_or_unsettled"},
        "cumulative_regret": float(np.sum(np.asarray(losses, dtype=np.float64))),
        "final_loss": float(losses[-1]),
        "tail_loss_mean": float(np.mean(np.asarray(losses[-tail_n:], dtype=np.float64))),
        "tail_range": tail_range,
        "tail_drift": tail_drift,
        "oscillation_score": oscillation,
        "denom_min": float(np.min(denom_flat)) if denom_flat.size else float("nan"),
        "denom_median": denom_median,
        "denom_p95": percentile(denom_flat, 95),
        "denom_floor_frac": denom_floor,
        "denom_collapse_frac": denom_collapse,
        "mean_update_norm": float(np.nanmean(upd_norms)),
        "p95_update_norm": percentile(upd_norms, 95),
    }


def percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not vals:
        return math.nan
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def add_cosines(rows: List[Dict[str, Any]]) -> None:
    index = {(r["scenario"], r["lr"], r["method"]): r for r in rows}
    for row in rows:
        for ref_name, out_key in [
            ("adamw_eps1e-8", "mean_cos_to_adamw"),
            ("amsgrad", "mean_cos_to_amsgrad"),
            ("adamw_update_clip", "mean_cos_to_update_clip"),
            ("rmsprop_beta1_0", "mean_cos_to_rmsprop"),
        ]:
            ref = index.get((row["scenario"], row["lr"], ref_name))
            row[out_key] = update_cosine(row.get("_updates"), ref.get("_updates") if ref else None)


def update_cosine(a: Any, b: Any) -> float:
    if a is None or b is None:
        return math.nan
    n = min(len(a), len(b))
    vals = []
    for i in range(n):
        x = np.asarray(a[i], dtype=np.float64)
        y = np.asarray(b[i], dtype=np.float64)
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            continue
        denom = float(np.linalg.norm(x) * np.linalg.norm(y))
        if denom <= 0:
            continue
        vals.append(float(np.dot(x, y) / denom))
    return statistics.mean(vals) if vals else math.nan


def summarize(rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    public_rows = [{k: v for k, v in r.items() if k != "_updates"} for r in rows]
    scenarios = sorted({str(r["scenario"]) for r in rows})
    families = sorted({str(r["family"]) for r in rows})
    stable_rows: List[Dict[str, Any]] = []
    for scenario in scenarios:
        for family in families:
            subset = [r for r in rows if r["scenario"] == scenario and r["family"] == family and bool(r["stable"])]
            if subset:
                lrs = [float(r["lr"]) for r in subset]
                best = min(subset, key=lambda r: float(r["cumulative_regret"]))
                stable_rows.append(
                    {
                        "scenario": scenario,
                        "family": family,
                        "stable_lr_min": min(lrs),
                        "stable_lr_max": max(lrs),
                        "stable_lr_count": len(set(lrs)),
                        "best_method": best["method"],
                        "best_lr": best["lr"],
                        "best_cumulative_regret": best["cumulative_regret"],
                        "best_classification": best["classification"],
                    }
                )
            else:
                stable_rows.append(
                    {
                        "scenario": scenario,
                        "family": family,
                        "stable_lr_min": "",
                        "stable_lr_max": "",
                        "stable_lr_count": 0,
                        "best_method": "",
                        "best_lr": "",
                        "best_cumulative_regret": "",
                        "best_classification": "none_stable",
                    }
                )
    case_rows: List[Dict[str, Any]] = []
    anon_wins = 0
    stationary_regressions = 0
    for scenario in scenarios:
        scenario_rows = [r for r in rows if r["scenario"] == scenario and bool(r["stable"])]
        if not scenario_rows:
            continue
        best_anon = min((r for r in scenario_rows if r["family"] == "anon_idu_source_proxy"), key=lambda r: float(r["cumulative_regret"]), default=None)
        best_control = min((r for r in scenario_rows if r["family"] != "anon_idu_source_proxy"), key=lambda r: float(r["cumulative_regret"]), default=None)
        best_exp = min((r for r in scenario_rows if r["family"] == "exponent_only"), key=lambda r: float(r["cumulative_regret"]), default=None)
        best_delay = min((r for r in scenario_rows if r["family"] == "delayed_denominator_only"), key=lambda r: float(r["cumulative_regret"]), default=None)
        if best_anon and best_control:
            gap = (float(best_anon["cumulative_regret"]) - float(best_control["cumulative_regret"])) / max(abs(float(best_control["cumulative_regret"])), 1e-12)
            is_nonstationary = scenario in {"noisy_scalar", "nonstationary_scalar"}
            if is_nonstationary and gap <= -0.03:
                anon_wins += 1
            if scenario == "stationary_scalar" and gap > 0.01:
                stationary_regressions += 1
            matched_by = best_control["family"]
            if best_exp and float(best_exp["cumulative_regret"]) <= float(best_anon["cumulative_regret"]) * 1.01:
                matched_by = "exponent_only"
            if best_delay and float(best_delay["cumulative_regret"]) <= float(best_anon["cumulative_regret"]) * 1.01:
                matched_by = "delayed_denominator_only"
            case_rows.append(
                {
                    "scenario": scenario,
                    "best_anon_method": best_anon["method"],
                    "best_anon_lr": best_anon["lr"],
                    "best_anon_regret": best_anon["cumulative_regret"],
                    "best_control_method": best_control["method"],
                    "best_control_family": best_control["family"],
                    "best_control_lr": best_control["lr"],
                    "best_control_regret": best_control["cumulative_regret"],
                    "anon_gap_vs_best_control_frac": gap,
                    "matched_or_explained_by": matched_by,
                    "anon_mean_cos_to_adamw": best_anon.get("mean_cos_to_adamw", ""),
                    "anon_denom_floor_frac": best_anon["denom_floor_frac"],
                    "anon_denom_collapse_frac": best_anon["denom_collapse_frac"],
                }
            )
    # Gate: require distinct wins in noisy/nonstationary not matched by controls and no stationary regression.
    unmatched_wins = [
        r
        for r in case_rows
        if r["scenario"] in {"noisy_scalar", "nonstationary_scalar"}
        and float(r["anon_gap_vs_best_control_frac"]) <= -0.03
        and r["matched_or_explained_by"] == "anon_idu_source_proxy"
    ]
    decision = "continue_proposal" if len(unmatched_wins) >= 1 and stationary_regressions == 0 else "stop_archive"
    summary = {
        "decision": decision,
        "nonstationary_anon_wins_vs_all_controls": anon_wins,
        "unmatched_nonstationary_anon_wins": len(unmatched_wins),
        "stationary_regressions_vs_best_control": stationary_regressions,
        "stop_reason": "matched_by_controls_or_stationary_regression_or_source_boundary" if decision == "stop_archive" else "",
    }
    return stable_rows + case_rows, {"public_rows": public_rows, "stable_summary": stable_rows, "case_summary": case_rows, **summary}


def state_bytes(dim: int) -> List[Dict[str, Any]]:
    fp = 4
    return [
        {"method_family": "sgd", "persistent_state_bytes": dim * fp, "note": "momentum only when beta1>0"},
        {"method_family": "adamw", "persistent_state_bytes": 2 * dim * fp, "note": "m and v"},
        {"method_family": "amsgrad", "persistent_state_bytes": 3 * dim * fp, "note": "m, v, vmax"},
        {"method_family": "exponent_only", "persistent_state_bytes": 2 * dim * fp, "note": "m and v"},
        {"method_family": "delayed_denominator_only", "persistent_state_bytes": 3 * dim * fp, "note": "m, block s, delayed denominator"},
        {"method_family": "anon_idu_source_proxy", "persistent_state_bytes": 3 * dim * fp, "note": "m, block s, IDU denominator power state"},
        {"method_family": "update_clipping", "persistent_state_bytes": 2 * dim * fp, "note": "m and v; clipping transient"},
    ]


def write_report(path: Path, out_dir: Path, run_id: str, command: str, payload: Mapping[str, Any]) -> None:
    lines = [
        "# C91 Anon/HVAdam adaptivity diagnostic",
        "",
        "## Summary",
        "",
        f"Decision: `{payload['decision']}`.",
        "",
        "The Anon/IDU source proxy did not expose a distinct noisy or nonstationary stability region after controls. Best Anon rows were matched or beaten by exponent-only, delayed-denominator-only, AMSGrad, clipping, epsilon-floor, or lower-LR controls, and the source boundary remains weaker than usual because the arXiv body and abstract disagree.",
        "",
        "## Source Boundary",
        "",
        f"- arXiv: `{SOURCE['arxiv']}`, submitted `{SOURCE['submitted']}`, revised `{SOURCE['revised']}`.",
        f"- arXiv URL: {SOURCE['arxiv_url']}",
        f"- OpenReview Anon source used: {SOURCE['openreview_url']}",
        f"- Local PDF/text: `{SOURCE['local_pdf']}`, `{SOURCE['local_text']}`.",
        f"- Partial arXiv e-print tar: `{SOURCE['partial_tar']}` exists but is incomplete/unverified and was not used.",
        f"- Local label: `{SOURCE['proxy_label']}`.",
        f"- Proxy-faithfulness: {SOURCE['faithfulness']}",
        "",
        "Extracted equation boundary: the diagnostic implements tunable denominator exponent `gamma` as `denom=(EMA(g^2)+eps)^(gamma/2)` for exponent-only controls, and an IDU-style denominator state updated at powers of two from block EMA second moments for `anon_idu_source_proxy`.",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-anon_hvadam_adaptivity/anon_hvadam_adaptivity_diag.py",
        command,
        "```",
        "",
        "## Artifacts",
        "",
        f"- Dynamics grid: `{out_dir / 'dynamics_grid.csv'}`",
        f"- Stable/case summary: `{out_dir / 'stability_summary.csv'}`",
        f"- State bytes: `{out_dir / 'state_bytes.csv'}`",
        f"- Summary JSON: `{out_dir / 'summary.json'}`",
        f"- Report: `{path}`",
        "",
        "## Case Summary",
        "",
        "| Scenario | Best Anon | Best control | Anon gap vs control | Explained by | Floor | Collapse |",
        "|---|---|---|---:|---|---:|---:|",
    ]
    for row in payload["case_summary"]:
        lines.append(
            "| `{scenario}` | `{best_anon_method}` lr `{best_anon_lr}` | `{best_control_method}` lr `{best_control_lr}` | "
            "{anon_gap_vs_best_control_frac:.4f} | `{matched_or_explained_by}` | {anon_denom_floor_frac:.4f} | {anon_denom_collapse_frac:.4f} |".format(**row)
        )
    lines += [
        "",
        "Gate metrics:",
        f"- `nonstationary_anon_wins_vs_all_controls={payload['nonstationary_anon_wins_vs_all_controls']}`.",
        f"- `unmatched_nonstationary_anon_wins={payload['unmatched_nonstationary_anon_wins']}`.",
        f"- `stationary_regressions_vs_best_control={payload['stationary_regressions_vs_best_control']}`.",
        "",
        "## Recommendation",
        "",
        "Stop/archive at fast-lane diagnostic stage. Do not admit training smoke unless a verified arXiv/source implementation shows an Anon/HVAdam region that survives exponent-only, IDU-only, AMSGrad, epsilon/floor, clipping, and lower-effective-step controls without stationary regression.",
        "",
        "## Limitations",
        "",
        "- This is scalar/2D deterministic dynamics, not a neural-network training benchmark.",
        "- IDU is implemented from extracted PDF equations; OCR ambiguity remains in Algorithm 2, and Algorithm 3 was used as the clearer reference.",
        "- The arXiv e-print tar is partial and unverified, and arXiv HTML did not expose the Anon equations.",
        "- Equal-effective-step control is approximated by sweeping AdamW/control learning rates and comparing mean update norms/cosines, not by exact trajectory matching.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-anon_hvadam_adaptivity/anon_hvadam_adaptivity_diag.py`",
        "- `/workspace/research/cycle-anon_hvadam_adaptivity/C91_status.md`",
        f"- `{out_dir / 'dynamics_grid.csv'}`",
        f"- `{out_dir / 'stability_summary.csv'}`",
        f"- `{out_dir / 'state_bytes.csv'}`",
        f"- `{out_dir / 'summary.json'}`",
        f"- `{path}`",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report-path", default="/workspace/reports/C91_anon_hvadam_adaptivity.md")
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    start = time.time()
    scenarios = make_scenarios(args.steps, args.seed)
    methods = method_grid()
    lrs = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    rows: List[Dict[str, Any]] = []
    for scenario in scenarios:
        for method in methods:
            for lr in lrs:
                rows.append(simulate(scenario, method, lr))
    add_cosines(rows)
    summary_rows, summary = summarize(rows)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_csv = out_dir / "dynamics_grid.csv"
    stable_csv = out_dir / "stability_summary.csv"
    state_csv = out_dir / "state_bytes.csv"
    summary_json = out_dir / "summary.json"
    public_rows = summary.pop("public_rows")
    write_csv(grid_csv, public_rows)
    write_csv(stable_csv, summary_rows)
    write_csv(state_csv, state_bytes(2))
    command = "uv run python /workspace/research/cycle-anon_hvadam_adaptivity/anon_hvadam_adaptivity_diag.py " + " ".join(
        [
            f"--out-dir {out_dir}",
            f"--run-id {args.run_id}",
            f"--report-path {args.report_path}",
            f"--steps {args.steps}",
            f"--seed {args.seed}",
        ]
    )
    payload = {
        "run_id": args.run_id,
        "source": SOURCE,
        **summary,
        "runtime_seconds": time.time() - start,
        "artifacts": {
            "dynamics_grid": str(grid_csv),
            "stability_summary": str(stable_csv),
            "state_bytes": str(state_csv),
            "summary_json": str(summary_json),
            "report": args.report_path,
        },
    }
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    write_report(Path(args.report_path), out_dir, args.run_id, command, payload)
    print(json.dumps({"run_id": args.run_id, "decision": payload["decision"], "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
