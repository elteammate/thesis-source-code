#!/usr/bin/env python3
"""Direct-leading-vector Oja degeneracy probes.

This is a CPU-only synthetic geometry probe. It tests whether direct use of
Oja's leading vector/subspace behaves like normalized momentum/SNGM in simple
vector and matrix streams. It is not training evidence.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch


Tensor = torch.Tensor

VECTOR_CASES = [
    "positive_collinear",
    "random_sign_collinear",
    "covariance_top_not_mean",
    "isotropic_equal_eigs",
    "k2_ambiguous_top_subspace",
]
MATRIX_CASES = [
    "rank1_aligned_positive",
    "rank1_random_sign",
    "rank2_stable_singular_subspace",
    "covariance_top_not_mean_polar",
    "equal_singular_values_basis_ambiguity",
]


def normalize(x: Tensor, eps: float = 1e-12) -> Tensor:
    norm = x.norm()
    if norm.item() < eps:
        return torch.zeros_like(x)
    return x / norm


def sign_nonzero(x: Tensor) -> Tensor:
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def canonical_qr(x: Tensor) -> Tensor:
    q, r = torch.linalg.qr(x, mode="reduced")
    diag = torch.diag(r)
    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return q * signs.unsqueeze(0)


def cosine(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    denom = a.norm() * b.norm()
    if denom.item() < eps:
        return float("nan")
    return (torch.sum(a * b) / denom.clamp_min(eps)).item()


def norm_ratio(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    denom = b.norm()
    if denom.item() < eps:
        return float("nan")
    return (a.norm() / denom.clamp_min(eps)).item()


def mean_finite(values: Iterable[float]) -> float:
    xs = [float(x) for x in values if math.isfinite(float(x))]
    return float(sum(xs) / len(xs)) if xs else float("nan")


def sum_finite(values: Iterable[float]) -> float:
    xs = [float(x) for x in values if math.isfinite(float(x))]
    return float(sum(xs)) if xs else float("nan")


def unit_vector(dim: int, index: int) -> Tensor:
    x = torch.zeros(dim, dtype=torch.float64)
    x[index] = 1.0
    return x


def outer(u: Tensor, v: Tensor) -> Tensor:
    return torch.outer(u, v)


def polar_factor(x: Tensor) -> Tensor:
    u, _, vh = torch.linalg.svd(x, full_matrices=False)
    return u @ vh


def oja_qr_vector_update(q: Tensor, g: Tensor, rho: float) -> Tensor:
    y = q.T @ g
    return canonical_qr(q + rho * torch.outer(g, y))


def oja_qr_matrix_update(u: Tensor, v: Tensor, g: Tensor, rho: float) -> tuple[Tensor, Tensor]:
    # Left and right Oja factors track E[G G^T] and E[G^T G].
    u_next = canonical_qr(u + rho * (g @ (g.T @ u)))
    v_next = canonical_qr(v + rho * (g.T @ (g @ v)))
    return u_next, v_next


def vector_stream(case: str, step: int, dim: int, gen: torch.Generator) -> tuple[Tensor, Tensor | None]:
    e0 = unit_vector(dim, 0)
    e1 = unit_vector(dim, 1)
    e2 = unit_vector(dim, 2)

    if case == "positive_collinear":
        scale = 1.0 + 0.25 * math.sin(0.11 * step)
        return scale * e0, e0
    if case == "random_sign_collinear":
        sign = 1.0 if torch.rand((), generator=gen).item() > 0.5 else -1.0
        scale = 1.0 + 0.4 * torch.rand((), generator=gen).item()
        return sign * scale * e0, None
    if case == "covariance_top_not_mean":
        sign = 1.0 if step % 2 == 0 else -1.0
        jitter = 0.05 * torch.randn((), generator=gen, dtype=torch.float64).item()
        g = 2.2 * sign * e0 + (0.30 + jitter) * e1
        return g, e1
    if case == "isotropic_equal_eigs":
        g = torch.randn(dim, generator=gen, dtype=torch.float64)
        return g, None
    if case == "k2_ambiguous_top_subspace":
        theta = 2.0 * math.pi * torch.rand((), generator=gen).item()
        scale = 1.0 + 0.1 * torch.randn((), generator=gen, dtype=torch.float64).item()
        in_plane = math.cos(theta) * e0 + math.sin(theta) * e1
        g = scale * in_plane + 0.03 * torch.randn(dim, generator=gen, dtype=torch.float64)
        # Keep a tiny out-of-plane component so residual diagnostics are finite.
        g = g + 0.02 * math.sin(0.07 * step) * e2
        return g, None
    raise ValueError(f"unknown vector case {case}")


def matrix_stream(case: str, step: int, rows: int, cols: int, gen: torch.Generator) -> tuple[Tensor, Tensor | None]:
    eu = [unit_vector(rows, i) for i in range(rows)]
    ev = [unit_vector(cols, i) for i in range(cols)]

    if case == "rank1_aligned_positive":
        scale = 1.4 + 0.2 * math.sin(0.09 * step)
        mean = outer(eu[0], ev[0])
        return scale * mean, mean
    if case == "rank1_random_sign":
        sign = 1.0 if torch.rand((), generator=gen).item() > 0.5 else -1.0
        scale = 1.3 + 0.3 * torch.rand((), generator=gen).item()
        return sign * scale * outer(eu[0], ev[0]), None
    if case == "rank2_stable_singular_subspace":
        c0 = 1.8 + 0.2 * math.sin(0.13 * step)
        c1 = 1.2 + 0.2 * math.cos(0.17 * step)
        g = c0 * outer(eu[0], ev[0]) + c1 * outer(eu[1], ev[1])
        g = g + 0.03 * torch.randn(rows, cols, generator=gen, dtype=torch.float64)
        mean = normalize(1.8 * outer(eu[0], ev[0]) + 1.2 * outer(eu[1], ev[1]))
        return g, mean
    if case == "covariance_top_not_mean_polar":
        sign = 1.0 if step % 2 == 0 else -1.0
        high_variance = 2.4 * sign * outer(eu[0], ev[0])
        persistent_mean = 0.35 * outer(eu[1], ev[1])
        g = high_variance + persistent_mean
        return g, outer(eu[1], ev[1])
    if case == "equal_singular_values_basis_ambiguity":
        theta = 2.0 * math.pi * torch.rand((), generator=gen).item()
        a0 = math.cos(theta) * eu[0] + math.sin(theta) * eu[1]
        a1 = -math.sin(theta) * eu[0] + math.cos(theta) * eu[1]
        phi = 2.0 * math.pi * torch.rand((), generator=gen).item()
        b0 = math.cos(phi) * ev[0] + math.sin(phi) * ev[1]
        b1 = -math.sin(phi) * ev[0] + math.cos(phi) * ev[1]
        g = outer(a0, b0) + outer(a1, b1)
        g = g + 0.02 * torch.randn(rows, cols, generator=gen, dtype=torch.float64)
        return g, None
    raise ValueError(f"unknown matrix case {case}")


@dataclass
class MetricTracker:
    burn_in: int
    update_names: list[str]
    baseline_names: list[str]
    step_count: int = 0
    values: dict[str, dict[str, list[float]]] = None  # type: ignore[assignment]
    cumulative_alignment: dict[str, float] = None  # type: ignore[assignment]
    cumulative_unit_alignment: dict[str, float] = None  # type: ignore[assignment]
    baseline_alignment: dict[str, float] = None  # type: ignore[assignment]
    mean_alignment: dict[str, float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.values = {
            name: defaultdict(list) for name in self.update_names
        }
        self.cumulative_alignment = {name: 0.0 for name in self.update_names}
        self.cumulative_unit_alignment = {name: 0.0 for name in self.update_names}
        self.baseline_alignment = {name: 0.0 for name in self.baseline_names}
        self.mean_alignment = {name: 0.0 for name in self.update_names}

    def add(
        self,
        updates: dict[str, Tensor],
        baselines: dict[str, Tensor],
        g: Tensor,
        mean_direction: Tensor | None,
    ) -> None:
        use_post = self.step_count >= self.burn_in
        g_unit = normalize(g)
        for baseline_name, baseline in baselines.items():
            if use_post:
                self.baseline_alignment[baseline_name] += torch.sum(baseline * g).item()
        for update_name, update in updates.items():
            dot_g = torch.sum(update * g).item()
            if use_post:
                self.cumulative_alignment[update_name] += dot_g
                self.cumulative_unit_alignment[update_name] += torch.sum(update * g_unit).item()
                if mean_direction is not None:
                    self.mean_alignment[update_name] += torch.sum(update * mean_direction).item()
                self.values[update_name]["uphill_rate"].append(float(dot_g <= 0.0))
                self.values[update_name]["update_norm"].append(update.norm().item())
                for baseline_name, baseline in baselines.items():
                    self.values[update_name][f"cos_vs_{baseline_name}"].append(cosine(update, baseline))
                    self.values[update_name][f"norm_ratio_vs_{baseline_name}"].append(norm_ratio(update, baseline))
        self.step_count += 1

    def summarize(self) -> dict:
        summary = {}
        for update_name in self.update_names:
            row = {
                metric_name: mean_finite(metric_values)
                for metric_name, metric_values in self.values[update_name].items()
            }
            row["cumulative_alignment"] = self.cumulative_alignment[update_name]
            row["cumulative_unit_alignment"] = self.cumulative_unit_alignment[update_name]
            row["cumulative_mean_direction_alignment"] = self.mean_alignment[update_name]
            for baseline_name, baseline_value in self.baseline_alignment.items():
                row[f"cumulative_regret_vs_{baseline_name}"] = baseline_value - self.cumulative_alignment[update_name]
            summary[update_name] = row
        return summary


def run_vector_case(case: str, seed: int, steps: int, burn_in: int, rho: float, beta: float) -> dict:
    dim = 8
    rank = 2 if case == "k2_ambiguous_top_subspace" else 1
    gen = torch.Generator().manual_seed(10_000 + seed)
    q = canonical_qr(torch.randn(dim, rank, generator=gen, dtype=torch.float64))
    m = torch.zeros(dim, dtype=torch.float64)

    update_names = ["raw_unsigned_q1", "signed_q1", "direct_coeff_sign", "direct_projected"]
    baseline_names = ["sngm", "normalized_momentum", "projected_normalized_momentum"]
    tracker = MetricTracker(burn_in=burn_in, update_names=update_names, baseline_names=baseline_names)

    final_state: dict[str, float] = {}
    for step in range(steps):
        g, mean_direction = vector_stream(case, step, dim, gen)
        q = oja_qr_vector_update(q, g, rho)
        m = beta * m + (1.0 - beta) * g

        q1 = q[:, 0]
        coeff = q.T @ g
        raw_unsigned = q1
        signed_q1 = sign_nonzero(torch.dot(g, q1)) * q1
        direct_coeff_sign = normalize(q @ sign_nonzero(coeff))
        direct_projected = normalize(q @ coeff)

        sngm = normalize(g)
        normalized_momentum = normalize(m)
        projected_normalized_momentum = normalize(q @ (q.T @ m))

        tracker.add(
            {
                "raw_unsigned_q1": raw_unsigned,
                "signed_q1": signed_q1,
                "direct_coeff_sign": direct_coeff_sign,
                "direct_projected": direct_projected,
            },
            {
                "sngm": sngm,
                "normalized_momentum": normalized_momentum,
                "projected_normalized_momentum": projected_normalized_momentum,
            },
            g,
            mean_direction,
        )
        final_state = {
            "final_q_orthogonality_error": (q.T @ q - torch.eye(rank, dtype=torch.float64)).norm().item(),
            "final_residual_fraction": ((g - q @ (q.T @ g)).norm() / g.norm().clamp_min(1e-12)).item(),
        }

    return {
        "case": case,
        "seed": seed,
        "rank": rank,
        "steps": steps,
        "burn_in": burn_in,
        "rho": rho,
        "beta": beta,
        "metrics": tracker.summarize(),
        "final_state": final_state,
    }


def run_matrix_case(case: str, seed: int, steps: int, burn_in: int, rho: float, beta: float) -> dict:
    rows = 4
    cols = 3
    rank = 2 if case in {"rank2_stable_singular_subspace", "equal_singular_values_basis_ambiguity"} else 1
    gen = torch.Generator().manual_seed(20_000 + seed)
    u = canonical_qr(torch.randn(rows, rank, generator=gen, dtype=torch.float64))
    v = canonical_qr(torch.randn(cols, rank, generator=gen, dtype=torch.float64))
    momentum = torch.zeros(rows, cols, dtype=torch.float64)

    update_names = ["raw_unsigned_uv", "signed_uv", "direct_uv_sum", "direct_coeff_sign", "direct_projected"]
    baseline_names = ["sngm", "normalized_momentum", "polar_momentum", "polar_momentum_frob_normalized"]
    tracker = MetricTracker(burn_in=burn_in, update_names=update_names, baseline_names=baseline_names)

    final_state: dict[str, float] = {}
    for step in range(steps):
        g, mean_direction = matrix_stream(case, step, rows, cols, gen)
        u, v = oja_qr_matrix_update(u, v, g, rho)
        momentum = beta * momentum + (1.0 - beta) * g

        coeff = u.T @ g @ v
        c11 = coeff[0, 0]
        uv = outer(u[:, 0], v[:, 0])
        raw_unsigned_uv = normalize(uv)
        signed_uv = sign_nonzero(c11) * raw_unsigned_uv
        direct_uv_sum = normalize(u @ v.T)
        direct_coeff_sign = normalize(u @ sign_nonzero(coeff) @ v.T)
        direct_projected = normalize(u @ coeff @ v.T)

        sngm = normalize(g)
        normalized_momentum = normalize(momentum)
        polar_momentum = polar_factor(momentum)
        polar_momentum_frob_normalized = normalize(polar_momentum)

        tracker.add(
            {
                "raw_unsigned_uv": raw_unsigned_uv,
                "signed_uv": signed_uv,
                "direct_uv_sum": direct_uv_sum,
                "direct_coeff_sign": direct_coeff_sign,
                "direct_projected": direct_projected,
            },
            {
                "sngm": sngm,
                "normalized_momentum": normalized_momentum,
                "polar_momentum": polar_momentum,
                "polar_momentum_frob_normalized": polar_momentum_frob_normalized,
            },
            g,
            normalize(mean_direction) if mean_direction is not None else None,
        )
        projected = u @ (u.T @ g @ v) @ v.T
        final_state = {
            "final_u_orthogonality_error": (u.T @ u - torch.eye(rank, dtype=torch.float64)).norm().item(),
            "final_v_orthogonality_error": (v.T @ v - torch.eye(rank, dtype=torch.float64)).norm().item(),
            "final_residual_fraction": ((g - projected).norm() / g.norm().clamp_min(1e-12)).item(),
        }

    return {
        "case": case,
        "seed": seed,
        "rank": rank,
        "steps": steps,
        "burn_in": burn_in,
        "rho": rho,
        "beta": beta,
        "metrics": tracker.summarize(),
        "final_state": final_state,
    }


def aggregate_case(rows: list[dict]) -> dict:
    if not rows:
        return {}
    update_names = sorted(rows[0]["metrics"].keys())
    aggregated: dict[str, dict[str, float]] = {}
    for update_name in update_names:
        metric_names = sorted(rows[0]["metrics"][update_name].keys())
        aggregated[update_name] = {
            metric_name: mean_finite(row["metrics"][update_name][metric_name] for row in rows)
            for metric_name in metric_names
        }
    final_state_names = sorted(rows[0]["final_state"].keys())
    final_state = {
        metric_name: mean_finite(row["final_state"][metric_name] for row in rows)
        for metric_name in final_state_names
    }
    return {
        "case": rows[0]["case"],
        "rank": rows[0]["rank"],
        "num_seeds": len(rows),
        "metrics_mean_over_seeds": aggregated,
        "final_state_mean_over_seeds": final_state,
    }


def aggregate_results(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["case"]].append(row)
    return [aggregate_case(grouped[name]) for name in sorted(grouped)]


def fmt(x: float) -> str:
    if not math.isfinite(float(x)):
        return "nan"
    return f"{x:.4f}"


def write_markdown(payload: dict, output_path: Path) -> None:
    lines = [
        "# Direct-Leading-Vector Oja Degeneracy Probe",
        "",
        "CPU-only synthetic geometry probe. Oja state is updated with the current gradient before measuring the update.",
        "",
        "## Definitions",
        "",
        "- Vector Oja state: `Q in R^{d x k}`, updated by `Q <- qr(Q + rho g (Q^T g)^T)`.",
        "- `k=1` signed direct update: `u = sign(g^T q1) q1`; `raw_unsigned_q1 = q1` is only a sign-failure diagnostic.",
        "- `k>1` coefficient-sign update: `u = normalize(Q sign(Q^T g))`; projected update: `u = normalize(Q Q^T g)`.",
        "- Vector baselines: `g/||g||`, normalized EMA momentum, and `normalize(Q Q^T m)`.",
        "- Matrix Oja factors: `U,V` track `E[G G^T]` and `E[G^T G]` by Oja/QR.",
        "- Matrix direct updates: signed `u1 v1^T`, `normalize(U V^T)`, `normalize(U sign(U^T G V) V^T)`, and `normalize(U (U^T G V) V^T)`.",
        "- Matrix baselines: Frobenius-normalized gradient, Frobenius-normalized EMA momentum, and Muon-like `polar(M)` via SVD.",
        "",
        "## Vector Cases",
        "",
        "| Case | k | Update | cos vs SNGM | cos vs norm mom | cos vs proj mom | uphill | cum align | regret vs SNGM | mean-dir align |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in payload["vector_aggregate"]:
        rank = case["rank"]
        metrics = case["metrics_mean_over_seeds"]
        for update in ["raw_unsigned_q1", "signed_q1", "direct_coeff_sign", "direct_projected"]:
            row = metrics[update]
            lines.append(
                "| {case} | {rank} | {update} | {sngm} | {mom} | {pmom} | {uphill} | {align} | {regret} | {mean_align} |".format(
                    case=case["case"],
                    rank=rank,
                    update=update,
                    sngm=fmt(row.get("cos_vs_sngm", float("nan"))),
                    mom=fmt(row.get("cos_vs_normalized_momentum", float("nan"))),
                    pmom=fmt(row.get("cos_vs_projected_normalized_momentum", float("nan"))),
                    uphill=fmt(row.get("uphill_rate", float("nan"))),
                    align=fmt(row.get("cumulative_alignment", float("nan"))),
                    regret=fmt(row.get("cumulative_regret_vs_sngm", float("nan"))),
                    mean_align=fmt(row.get("cumulative_mean_direction_alignment", float("nan"))),
                )
            )
    lines.extend(
        [
            "",
            "## Matrix Cases",
            "",
            "| Case | k | Update | cos vs SNGM | cos vs norm mom | cos vs polar | norm ratio vs polar | uphill | cum align | regret vs polar unit | mean-dir align |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for case in payload["matrix_aggregate"]:
        rank = case["rank"]
        metrics = case["metrics_mean_over_seeds"]
        for update in ["raw_unsigned_uv", "signed_uv", "direct_uv_sum", "direct_coeff_sign", "direct_projected"]:
            row = metrics[update]
            lines.append(
                "| {case} | {rank} | {update} | {sngm} | {mom} | {polar} | {polar_norm} | {uphill} | {align} | {regret} | {mean_align} |".format(
                    case=case["case"],
                    rank=rank,
                    update=update,
                    sngm=fmt(row.get("cos_vs_sngm", float("nan"))),
                    mom=fmt(row.get("cos_vs_normalized_momentum", float("nan"))),
                    polar=fmt(row.get("cos_vs_polar_momentum", float("nan"))),
                    polar_norm=fmt(row.get("norm_ratio_vs_polar_momentum", float("nan"))),
                    uphill=fmt(row.get("uphill_rate", float("nan"))),
                    align=fmt(row.get("cumulative_alignment", float("nan"))),
                    regret=fmt(row.get("cumulative_regret_vs_polar_momentum_frob_normalized", float("nan"))),
                    mean_align=fmt(row.get("cumulative_mean_direction_alignment", float("nan"))),
                )
            )
    lines.extend(
        [
            "",
            "## Pass/Fail Readout",
            "",
            "- Positive collinear rank-1 cases are the intended degeneracy: signed direct updates approach SNGM/momentum-like directions after convergence.",
            "- Raw unsigned leading vectors are not descent-safe; their uphill rate exposes sign convention failure.",
            "- In covariance-top-not-mean cases, direct Oja follows high-variance covariance modes rather than the persistent mean/polar-momentum direction.",
            "- In equal-eigenvalue or ambiguous-subspace cases, coefficient-sign and `U V^T` forms are basis-dependent and can trail projected updates badly.",
            "- Treat any direct-leading-vector improvement in current-gradient alignment as geometry-only unless it also improves mean/objective alignment without sign failures.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--burn-in", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--vector-cases", nargs="+", default=VECTOR_CASES, choices=VECTOR_CASES)
    parser.add_argument("--matrix-cases", nargs="+", default=MATRIX_CASES, choices=MATRIX_CASES)
    parser.add_argument("--vector-rho", type=float, default=0.06)
    parser.add_argument("--matrix-rho", type=float, default=0.035)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/research/cycle-oja-degeneracy"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps > 3000:
        raise ValueError("--steps must be <= 3000 for this CPU-only delegated probe")
    if not 0 <= args.burn_in < args.steps:
        raise ValueError("--burn-in must be in [0, steps)")

    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    vector_results = [
        run_vector_case(case, seed, args.steps, args.burn_in, args.vector_rho, args.beta)
        for case in args.vector_cases
        for seed in args.seeds
    ]
    matrix_results = [
        run_matrix_case(case, seed, args.steps, args.burn_in, args.matrix_rho, args.beta)
        for case in args.matrix_cases
        for seed in args.seeds
    ]
    payload = {
        "probe": "direct_leading_vector_degeneracy",
        "device": "cpu",
        "dtype": "float64",
        "steps": args.steps,
        "burn_in": args.burn_in,
        "seeds": args.seeds,
        "definitions": {
            "vector_oja_state": "Q in R^{d x k}; update Q <- qr(Q + rho g (Q^T g)^T)",
            "k1_signed_direct": "u = sign(g^T q1) q1, unit norm",
            "k_gt_1_coeff_sign": "u = normalize(Q sign(Q^T g))",
            "k_gt_1_projected": "u = normalize(Q Q^T g)",
            "raw_unsigned": "diagnostic only; no descent sign correction",
            "matrix_oja_factors": "U,V track row/column gradient covariance by Oja/QR",
            "matrix_direct_coeff_sign": "normalize(U sign(U^T G V) V^T)",
            "matrix_polar_momentum": "polar(EMA matrix momentum) via SVD U V^T",
        },
        "decision_rule": (
            "A positive direct-leading-vector case would need better cumulative alignment/loss than "
            "SNGM and normalized/polar momentum in a non-degenerate case, without high uphill/sign failures."
        ),
        "vector_results": vector_results,
        "matrix_results": matrix_results,
        "vector_aggregate": aggregate_results(vector_results),
        "matrix_aggregate": aggregate_results(matrix_results),
    }

    json_path = args.output_dir / "probe_direct_leading_vector_results.json"
    md_path = args.output_dir / "probe_direct_leading_vector_summary.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(payload, md_path)
    print(json.dumps(payload["vector_aggregate"] + payload["matrix_aggregate"], indent=2))


if __name__ == "__main__":
    main()
