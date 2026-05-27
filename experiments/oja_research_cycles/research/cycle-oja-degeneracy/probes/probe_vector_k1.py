#!/usr/bin/env python3
"""CPU toy probe for k=1 Oja memory versus normalized momentum."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable

import torch


Tensor = torch.Tensor


def normalize(x: Tensor, eps: float = 1e-12) -> Tensor:
    return x / x.norm().clamp_min(eps)


def sign_nonzero(x: Tensor) -> Tensor:
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def collinear_positive(step: int, dim: int) -> Tensor:
    q = torch.zeros(dim, dtype=torch.float64)
    q[0] = 1.0
    scale = 1.0 + 0.25 * math.sin(0.13 * step)
    return scale * q


def collinear_random_sign(step: int, dim: int) -> Tensor:
    q = torch.zeros(dim, dtype=torch.float64)
    q[0] = 1.0
    # Deterministic pseudo-random sign with changing magnitudes. Oja sees the
    # same covariance subspace, while momentum tracks the signed EMA.
    gen = torch.Generator().manual_seed(1729 + step)
    sign = 1.0 if torch.rand((), generator=gen).item() > 0.45 else -1.0
    scale = 1.0 + 0.5 * torch.rand((), generator=gen).item()
    return sign * scale * q


def covariance_top_differs_from_mean(step: int, dim: int) -> Tensor:
    g = torch.zeros(dim, dtype=torch.float64)
    # Large zero-mean component makes E[gg^T]'s top direction e0. The persistent
    # small mean in e1 makes normalized momentum converge toward e1.
    sign = 1.0 if step % 2 == 0 else -1.0
    g[0] = 2.0 * sign
    g[1] = 0.25
    return g


CASES: dict[str, Callable[[int, int], Tensor]] = {
    "collinear_positive": collinear_positive,
    "collinear_random_sign": collinear_random_sign,
    "covariance_top_differs_from_mean": covariance_top_differs_from_mean,
}


def run_case(name: str, make_grad: Callable[[int, int], Tensor], steps: int, burn_in: int) -> dict:
    dim = 4
    rho = 0.08
    beta = 0.9

    v = normalize(torch.tensor([0.37, -0.21, 0.13, 0.05], dtype=torch.float64))
    m = torch.zeros(dim, dtype=torch.float64)

    raw_cosines: list[float] = []
    oriented_cosines: list[float] = []
    grad_cosines: list[float] = []
    relative_norm_errors: list[float] = []
    sign_failures: list[float] = []
    oja_norms: list[float] = []
    momentum_norms: list[float] = []

    for step in range(steps):
        g = make_grad(step, dim)
        y = torch.dot(g, v)
        v = normalize(v + rho * y * (g - y * v))
        m = beta * m + (1.0 - beta) * g

        m_hat = normalize(m)
        oriented_v = sign_nonzero(torch.dot(g, v)) * v

        raw_cos = torch.dot(v, m_hat).item()
        oriented_cos = torch.dot(oriented_v, m_hat).item()
        grad_cos = torch.dot(v, normalize(g)).item()

        raw_cosines.append(raw_cos)
        oriented_cosines.append(oriented_cos)
        grad_cosines.append(grad_cos)
        relative_norm_errors.append(abs(oriented_v.norm().item() - m_hat.norm().item()) / max(m_hat.norm().item(), 1e-12))
        sign_failures.append(float(raw_cos < 0.0))
        oja_norms.append(oriented_v.norm().item())
        momentum_norms.append(m_hat.norm().item())

    def mean_tail(values: list[float]) -> float:
        tail = values[burn_in:]
        return float(sum(tail) / len(tail))

    def min_tail(values: list[float]) -> float:
        return float(min(values[burn_in:]))

    return {
        "case": name,
        "steps": steps,
        "burn_in": burn_in,
        "rho": rho,
        "beta": beta,
        "final_oriented_cosine_oja_vs_momentum": oriented_cosines[-1],
        "all_steps_min_oriented_cosine_oja_vs_momentum": float(min(oriented_cosines)),
        "post_burn_in_mean_oriented_cosine_oja_vs_momentum": mean_tail(oriented_cosines),
        "post_burn_in_min_oriented_cosine_oja_vs_momentum": min_tail(oriented_cosines),
        "final_raw_cosine_oja_vs_momentum": raw_cosines[-1],
        "post_burn_in_raw_sign_failure_rate": mean_tail(sign_failures),
        "final_cosine_oja_vs_current_gradient": grad_cosines[-1],
        "post_burn_in_mean_abs_cosine_oja_vs_current_gradient": mean_tail([abs(x) for x in grad_cosines]),
        "final_relative_norm_error_oriented_vs_normalized_momentum": abs(oja_norms[-1] - momentum_norms[-1])
        / max(momentum_norms[-1], 1e-12),
        "all_steps_max_relative_norm_error_oriented_vs_normalized_momentum": float(max(relative_norm_errors)),
        "passes_minimum_falsification_equivalence_test_all_steps": bool(
            min(oriented_cosines) > 0.999 and max(relative_norm_errors) < 1e-6
        ),
    }


def write_markdown(results: list[dict], output_path: Path) -> None:
    lines = [
        "# Vector k=1 Oja vs Normalized Momentum Probe",
        "",
        "| Case | Final cos | Mean cos post burn-in | Min cos all steps | Min cos post burn-in | Raw sign failure rate | Mean abs cos(v,g) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        lines.append(
            "| {case} | {final:.6f} | {mean:.6f} | {allmin:.6f} | {minv:.6f} | {fail:.3f} | {grad:.6f} |".format(
                case=row["case"],
                final=row["final_oriented_cosine_oja_vs_momentum"],
                mean=row["post_burn_in_mean_oriented_cosine_oja_vs_momentum"],
                allmin=row["all_steps_min_oriented_cosine_oja_vs_momentum"],
                minv=row["post_burn_in_min_oriented_cosine_oja_vs_momentum"],
                fail=row["post_burn_in_raw_sign_failure_rate"],
                grad=row["post_burn_in_mean_abs_cosine_oja_vs_current_gradient"],
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--burn-in", type=int, default=300)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/research/cycle-oja-degeneracy"),
    )
    args = parser.parse_args()

    if args.steps > 5000:
        raise ValueError("--steps must be <= 5000 for this delegated probe")
    if not 0 <= args.burn_in < args.steps:
        raise ValueError("--burn-in must be in [0, steps)")

    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = [run_case(name, make_grad, args.steps, args.burn_in) for name, make_grad in CASES.items()]
    payload = {
        "probe": "vector_k1_oja_vs_normalized_momentum",
        "device": "cpu",
        "dtype": "float64",
        "falsification_threshold": {
            "cosine_gt": 0.999,
            "relative_norm_error_lt": 1e-6,
            "all_tested_steps": True,
        },
        "results": results,
    }

    json_path = args.output_dir / "probe_vector_k1_results.json"
    md_path = args.output_dir / "probe_vector_k1_summary.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(results, md_path)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
