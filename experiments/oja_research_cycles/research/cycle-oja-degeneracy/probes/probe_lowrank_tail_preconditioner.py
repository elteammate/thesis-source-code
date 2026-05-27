#!/usr/bin/env python3
"""Low-rank Oja preconditioner degeneracy probes.

The probe uses closed-form synthetic covariances so full-oracle updates are
known exactly. It intentionally stays CPU-only and deterministic.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch


Tensor = torch.Tensor


DEFAULT_OUTPUT_DIR = Path("/workspace/research/cycle-oja-degeneracy")
ALPHA_LABELS = {
    0.25: "Shampoo-style per side",
    0.5: "SOAP-like/factor RMS",
    1.0: "Oja-SON/sketched-Newton-like inverse/factored inverse",
}


def safe_float(x: float | Tensor | None) -> float | None:
    if x is None:
        return None
    if isinstance(x, Tensor):
        if x.numel() != 1:
            raise ValueError("safe_float expects scalar tensors")
        x = float(x.detach().cpu().item())
    if not math.isfinite(float(x)):
        return None
    return float(x)


def safe_list(x: Tensor) -> list[float | None]:
    return [safe_float(v) for v in x.detach().cpu().reshape(-1)]


def tensor_norm(x: Tensor) -> Tensor:
    finite_x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    return finite_x.norm()


def cosine(a: Tensor, b: Tensor) -> float | None:
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return None
    denom = a.norm() * b.norm()
    if denom <= 1e-30:
        return None
    return safe_float(torch.dot(a.reshape(-1), b.reshape(-1)) / denom)


def rel_error(a: Tensor, b: Tensor) -> float | None:
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return None
    denom = b.norm().clamp_min(1e-30)
    return safe_float((a - b).norm() / denom)


def norm_ratio(a: Tensor, b: Tensor) -> float | None:
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return None
    denom = b.norm().clamp_min(1e-30)
    return safe_float(a.norm() / denom)


def finite_stats(x: Tensor, grad_norm: float | None = None) -> dict[str, Any]:
    flat = x.detach().reshape(-1)
    finite = torch.isfinite(flat)
    finite_vals = flat[finite]
    if finite_vals.numel() > 0:
        max_abs = safe_float(finite_vals.abs().max())
    else:
        max_abs = None
    norm = safe_float(tensor_norm(flat))
    explosion_ratio = None
    is_exploded = False
    if norm is not None and grad_norm is not None and grad_norm > 0:
        explosion_ratio = norm / grad_norm
        is_exploded = explosion_ratio > 1.0e8
    return {
        "finite_count": int(finite.sum().item()),
        "nonfinite_count": int((~finite).sum().item()),
        "max_abs_finite": max_abs,
        "finite_norm": norm,
        "norm_to_grad_ratio": explosion_ratio,
        "exploded_gt_1e8_grad_norm": is_exploded,
    }


def power_scale(values: Tensor, alpha: float, eps: float) -> Tensor:
    return torch.pow(values + eps, -alpha)


def vector_full_oracle(g: Tensor, eigvecs: Tensor, eigvals: Tensor, alpha: float, eps: float) -> Tensor:
    coeff = eigvecs.T @ g
    return eigvecs @ (power_scale(eigvals, alpha, eps) * coeff)


def vector_lowrank_scalar_tail(
    g: Tensor, q: Tensor, lambdas: Tensor, tau: float, alpha: float, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    q_coeff = q.T @ g
    low = q @ (power_scale(lambdas, alpha, eps) * q_coeff)
    resid = g - q @ q_coeff
    tail_scale = torch.pow(torch.tensor(tau, dtype=g.dtype) + eps, -alpha)
    tail = tail_scale * resid
    scales = torch.cat([power_scale(lambdas, alpha, eps), tail_scale.reshape(1)])
    return low + tail, tail, scales


def vector_lowrank_diagonal_tail(
    g: Tensor, q: Tensor, lambdas: Tensor, v_tail: Tensor, alpha: float, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    q_coeff = q.T @ g
    low = q @ (power_scale(lambdas, alpha, eps) * q_coeff)
    resid = g - q @ q_coeff
    tail_scales = power_scale(v_tail, alpha, eps)
    tail = tail_scales * resid
    return low + tail, tail, torch.cat([power_scale(lambdas, alpha, eps), tail_scales])


def vector_diagonal_oracle(g: Tensor, diag_cov: Tensor, alpha: float, eps: float) -> Tensor:
    return power_scale(diag_cov, alpha, eps) * g


def vector_metrics(
    update: Tensor,
    oracle: Tensor,
    g: Tensor,
    full_cov: Tensor,
    eigvecs: Tensor,
    tail: Tensor | None,
    coeff_reference: Tensor | None = None,
) -> dict[str, Any]:
    coeff_update = eigvecs.T @ update
    coeff_oracle = eigvecs.T @ oracle
    coeff_rel = rel_error(coeff_update, coeff_oracle)
    if coeff_reference is not None:
        coeff_rel = rel_error(coeff_reference, coeff_oracle)

    tail_fraction = None
    if tail is not None and torch.isfinite(update).all() and update.norm() > 0:
        tail_fraction = safe_float(tail.norm() / update.norm().clamp_min(1e-30))

    h = full_cov
    eta = 0.1 / torch.linalg.eigvalsh(h).max().clamp_min(1e-30)
    progress = eta * torch.dot(g, update) - 0.5 * eta * eta * torch.dot(update, h @ update)
    oracle_progress = eta * torch.dot(g, oracle) - 0.5 * eta * eta * torch.dot(oracle, h @ oracle)
    progress_ratio = None
    if torch.isfinite(progress) and torch.isfinite(oracle_progress) and abs(float(oracle_progress)) > 1e-30:
        progress_ratio = safe_float(progress / oracle_progress)

    return {
        "cosine_vs_full_oracle": cosine(update, oracle),
        "norm_ratio_vs_full_oracle": norm_ratio(update, oracle),
        "relative_update_error_vs_full_oracle": rel_error(update, oracle),
        "coefficient_relative_error_vs_full_oracle": coeff_rel,
        "tail_update_fraction": tail_fraction,
        "cheap_quadratic_progress_ratio_vs_full_oracle": progress_ratio,
        "update_finite_stats": finite_stats(update, safe_float(g.norm())),
    }


def make_basis(d: int, dtype: torch.dtype) -> Tensor:
    return torch.eye(d, dtype=dtype)


def evaluate_vector_case(
    case_name: str,
    eigvals: Tensor,
    g: Tensor,
    k: int,
    alphas: list[float],
    eps_values: list[float],
    diagonal_tail: bool = False,
) -> dict[str, Any]:
    dtype = g.dtype
    d = g.numel()
    eigvecs = make_basis(d, dtype)
    q = eigvecs[:, :k]
    lambdas = eigvals[:k]
    omitted = eigvals[k:]
    tau = safe_float(omitted.mean()) if omitted.numel() > 0 else 0.0
    full_cov = eigvecs @ torch.diag(eigvals) @ eigvecs.T
    diag_cov = torch.diag(full_cov)
    rows: list[dict[str, Any]] = []

    for alpha in alphas:
        for eps in eps_values:
            oracle = vector_full_oracle(g, eigvecs, eigvals, alpha, eps)
            scalar_update, scalar_tail, scalar_scales = vector_lowrank_scalar_tail(g, q, lambdas, tau, alpha, eps)
            diag_update, diag_tail, diag_scales = vector_lowrank_diagonal_tail(
                g, q, lambdas, diag_cov, alpha, eps
            )
            lowrank_only, _, lowrank_scales = vector_lowrank_scalar_tail(g, q, lambdas, 0.0, alpha, eps)
            lowrank_only = q @ (power_scale(lambdas, alpha, eps) * (q.T @ g))
            diagonal = vector_diagonal_oracle(g, diag_cov, alpha, eps)
            normalized = g / g.norm().clamp_min(1e-30)

            row: dict[str, Any] = {
                "alpha": alpha,
                "eps": eps,
                "full_oracle_finite_stats": finite_stats(oracle, safe_float(g.norm())),
                "scalar_tail": vector_metrics(scalar_update, oracle, g, full_cov, eigvecs, scalar_tail),
                "diagonal_tail": vector_metrics(diag_update, oracle, g, full_cov, eigvecs, diag_tail),
                "diagonal_oracle": vector_metrics(diagonal, oracle, g, full_cov, eigvecs, None),
                "lowrank_only_oracle": vector_metrics(lowrank_only, oracle, g, full_cov, eigvecs, None),
                "normalized_gradient": vector_metrics(normalized, oracle, g, full_cov, eigvecs, None),
                "scalar_tail_scale_stats": finite_stats(scalar_scales),
                "diagonal_tail_scale_stats": finite_stats(diag_scales),
                "lowrank_scale_stats": finite_stats(lowrank_scales),
            }
            if diagonal_tail:
                row["diagonal_tail_note"] = (
                    "Coordinate residual variances are exact here because the covariance eigenbasis is the coordinate basis."
                )
            rows.append(row)

    return {
        "case": case_name,
        "d": d,
        "rank": k,
        "eigenvalues": safe_list(eigvals),
        "gradient": safe_list(g),
        "tau_scalar_tail": tau,
        "diagonal_tail_variances": safe_list(diag_cov),
        "rows": rows,
    }


def evaluate_near_zero_case(alphas: list[float], eps_values: list[float]) -> dict[str, Any]:
    dtype = torch.float64
    eigvals = torch.tensor([1.0e-12, 0.0, 0.0, 1.0e-14, 1.0e-6], dtype=dtype)
    g = torch.tensor([1.0, -0.7, 0.4, 0.3, -0.2], dtype=dtype)
    base = evaluate_vector_case("near_zero_damping", eigvals, g, k=2, alphas=alphas, eps_values=eps_values)

    for row in base["rows"]:
        all_stats = {
            "full_oracle": row["full_oracle_finite_stats"],
            "scalar_tail": row["scalar_tail"]["update_finite_stats"],
            "diagonal_tail": row["diagonal_tail"]["update_finite_stats"],
            "diagonal_oracle": row["diagonal_oracle"]["update_finite_stats"],
            "lowrank_only": row["lowrank_only_oracle"]["update_finite_stats"],
        }
        row["near_zero_summary"] = {
            "any_nonfinite_update": any(stats["nonfinite_count"] > 0 for stats in all_stats.values()),
            "any_norm_explosion": any(stats["exploded_gt_1e8_grad_norm"] for stats in all_stats.values()),
            "max_abs_coefficient_any_rule": max(
                value
                for value in [
                    row["scalar_tail_scale_stats"]["max_abs_finite"],
                    row["diagonal_tail_scale_stats"]["max_abs_finite"],
                    row["lowrank_scale_stats"]["max_abs_finite"],
                ]
                if value is not None
            ),
        }
    return base


def matrix_full_kron_oracle(
    g: Tensor,
    u_basis: Tensor,
    lambda_all: Tensor,
    v_basis: Tensor,
    sigma_all: Tensor,
    alpha: float,
    eps: float,
) -> Tensor:
    coeff = u_basis.T @ g @ v_basis
    left_scales = power_scale(lambda_all, alpha, eps)
    right_scales = power_scale(sigma_all, alpha, eps)
    return u_basis @ (left_scales[:, None] * coeff * right_scales[None, :]) @ v_basis.T


def matrix_lowrank_tail_update(
    g: Tensor,
    u: Tensor,
    lambdas: Tensor,
    tau_l: float,
    v: Tensor,
    sigmas: Tensor,
    tau_r: float,
    alpha: float,
    eps: float,
) -> tuple[Tensor, Tensor]:
    m, n = g.shape
    dtype = g.dtype
    u_tail = torch.eye(m, dtype=dtype) - u @ u.T
    v_tail = torch.eye(n, dtype=dtype) - v @ v.T
    left = u @ torch.diag(power_scale(lambdas, alpha, eps)) @ u.T
    left = left + torch.pow(torch.tensor(tau_l, dtype=dtype) + eps, -alpha) * u_tail
    right = v @ torch.diag(power_scale(sigmas, alpha, eps)) @ v.T
    right = right + torch.pow(torch.tensor(tau_r, dtype=dtype) + eps, -alpha) * v_tail
    update = left @ g @ right
    top_coeff = u.T @ g @ v
    component_scaling = top_coeff * power_scale(lambdas, alpha, eps)[:, None] * power_scale(sigmas, alpha, eps)[None, :]
    return update, component_scaling


def matrix_metrics(update: Tensor, oracle: Tensor, g: Tensor, component_scaling: Tensor | None = None) -> dict[str, Any]:
    return {
        "cosine_vs_full_oracle": cosine(update, oracle),
        "norm_ratio_vs_full_oracle": norm_ratio(update, oracle),
        "relative_update_error_vs_full_oracle": rel_error(update, oracle),
        "component_scaling": safe_list(component_scaling) if component_scaling is not None else None,
        "update_finite_stats": finite_stats(update, safe_float(g.norm())),
    }


def evaluate_matrix_separable_case(
    case_name: str,
    lambda_all: Tensor,
    sigma_all: Tensor,
    g: Tensor,
    k: int,
    alphas: list[float],
    eps_values: list[float],
) -> dict[str, Any]:
    dtype = g.dtype
    m, n = g.shape
    u_basis = torch.eye(m, dtype=dtype)
    v_basis = torch.eye(n, dtype=dtype)
    u = u_basis[:, :k]
    v = v_basis[:, :k]
    lambdas = lambda_all[:k]
    sigmas = sigma_all[:k]
    tau_l = safe_float(lambda_all[k:].mean()) if k < m else 0.0
    tau_r = safe_float(sigma_all[k:].mean()) if k < n else 0.0
    rows: list[dict[str, Any]] = []
    for alpha in alphas:
        for eps in eps_values:
            oracle = matrix_full_kron_oracle(g, u_basis, lambda_all, v_basis, sigma_all, alpha, eps)
            update, component_scaling = matrix_lowrank_tail_update(
                g, u, lambdas, tau_l, v, sigmas, tau_r, alpha, eps
            )
            rows.append(
                {
                    "alpha": alpha,
                    "alpha_label": ALPHA_LABELS[alpha],
                    "eps": eps,
                    "metrics": matrix_metrics(update, oracle, g, component_scaling),
                    "top_component_coefficients_c_ij": safe_list((u.T @ g @ v).reshape(-1)),
                }
            )
    return {
        "case": case_name,
        "shape": list(g.shape),
        "rank": k,
        "lambda_all": safe_list(lambda_all),
        "sigma_all": safe_list(sigma_all),
        "tau_left": tau_l,
        "tau_right": tau_r,
        "gradient": [safe_list(row) for row in g],
        "rows": rows,
    }


def evaluate_matrix_nonseparable(alphas: list[float], eps_values: list[float]) -> dict[str, Any]:
    dtype = torch.float64
    energy = torch.tensor([[5.0, 6.0], [5.0, 0.5]], dtype=dtype)
    left_marginal = energy.sum(dim=1)
    right_marginal = energy.sum(dim=0)
    u_basis = torch.eye(2, dtype=dtype)
    v_basis = torch.eye(2, dtype=dtype)
    top_left = int(torch.argmax(left_marginal).item())
    top_right = int(torch.argmax(right_marginal).item())
    u = u_basis[:, [top_left]]
    v = v_basis[:, [top_right]]
    lambdas = left_marginal[[top_left]]
    sigmas = right_marginal[[top_right]]
    tau_l = safe_float(left_marginal[1 - top_left])
    tau_r = safe_float(right_marginal[1 - top_right])
    g = torch.tensor([[0.2, 1.0], [0.15, 0.05]], dtype=dtype)

    rows: list[dict[str, Any]] = []
    full_pair_flat = int(torch.argmax(energy).item())
    for alpha in alphas:
        for eps in eps_values:
            full_scales = power_scale(energy, alpha, eps)
            full_oracle = full_scales * g
            update, component_scaling = matrix_lowrank_tail_update(
                g, u, lambdas, tau_l, v, sigmas, tau_r, alpha, eps
            )
            rows.append(
                {
                    "alpha": alpha,
                    "alpha_label": ALPHA_LABELS[alpha],
                    "eps": eps,
                    "metrics": matrix_metrics(update, full_oracle, g, component_scaling),
                    "full_top_mode_scale": safe_float(full_scales.reshape(-1)[full_pair_flat]),
                    "selected_marginal_pair_scale": safe_float(component_scaling.reshape(-1)[0] / g[top_left, top_right]),
                }
            )

    return {
        "case": "matrix_nonseparable_marginal_mismatch",
        "energy_table_rows_left_cols_right": [safe_list(row) for row in energy],
        "left_marginal": safe_list(left_marginal),
        "right_marginal": safe_list(right_marginal),
        "full_vectorized_top_pair": [full_pair_flat // energy.shape[1], full_pair_flat % energy.shape[1]],
        "marginal_selected_pair": [top_left, top_right],
        "gradient": [safe_list(row) for row in g],
        "rows": rows,
    }


def random_orthogonal(d: int, seed: int, dtype: torch.dtype) -> Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    x = torch.randn(d, d, generator=gen, dtype=dtype)
    q, r = torch.linalg.qr(x)
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return q * signs


def online_oja_vs_oracle(
    alphas: list[float],
    eps_values: list[float],
    seeds: list[int],
    steps: int,
    burn_in: int,
    rank: int,
    lr: float,
    ewma: float,
) -> dict[str, Any]:
    dtype = torch.float64
    d = 8
    eigvals = torch.tensor([9.0, 4.0, 1.5, 0.8, 0.4, 0.2, 0.08, 0.03], dtype=dtype)
    eigvecs = random_orthogonal(d, 1234, dtype)
    full_cov = eigvecs @ torch.diag(eigvals) @ eigvecs.T
    seed_rows = []

    for seed in seeds:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        q = random_orthogonal(d, seed + 2000, dtype)[:, :rank].clone()
        lambdas = torch.full((rank,), float(eigvals.mean()), dtype=dtype)
        tau = torch.tensor(float(eigvals.mean()), dtype=dtype)
        metric_store: dict[tuple[float, float], list[dict[str, float | None]]] = {
            (alpha, eps): [] for alpha in alphas for eps in eps_values
        }
        final_state: dict[str, Any] = {}

        for step in range(steps):
            z = torch.randn(d, generator=gen, dtype=dtype)
            g = eigvecs @ (torch.sqrt(eigvals) * z)
            y = q.T @ g
            q_update = q + lr * torch.outer(g, y)
            q, _ = torch.linalg.qr(q_update, mode="reduced")
            y_new = q.T @ g
            resid = g - q @ y_new
            lambdas = (1.0 - ewma) * lambdas + ewma * (y_new * y_new)
            tau_sample = resid.pow(2).sum() / max(d - rank, 1)
            tau = (1.0 - ewma) * tau + ewma * tau_sample

            if step >= burn_in:
                for alpha in alphas:
                    for eps in eps_values:
                        oracle = vector_full_oracle(g, eigvecs, eigvals, alpha, eps)
                        update, tail, _ = vector_lowrank_scalar_tail(
                            g, q, lambdas, float(tau.item()), alpha, eps
                        )
                        metrics = vector_metrics(update, oracle, g, full_cov, eigvecs, tail)
                        metric_store[(alpha, eps)].append(
                            {
                                "cos": metrics["cosine_vs_full_oracle"],
                                "norm_ratio": metrics["norm_ratio_vs_full_oracle"],
                                "rel_error": metrics["relative_update_error_vs_full_oracle"],
                                "tail_fraction": metrics["tail_update_fraction"],
                                "progress_ratio": metrics["cheap_quadratic_progress_ratio_vs_full_oracle"],
                            }
                        )

            if step == steps - 1:
                final_state = {
                    "estimated_lambdas": safe_list(lambdas),
                    "estimated_tau": safe_float(tau),
                    "subspace_projector_distance_to_true_topk": safe_float(
                        (q @ q.T - eigvecs[:, :rank] @ eigvecs[:, :rank].T).norm()
                    ),
                }

        aggregates = []
        for (alpha, eps), items in metric_store.items():
            aggregates.append(
                {
                    "alpha": alpha,
                    "eps": eps,
                    "mean_cosine_vs_true_oracle": mean_optional([item["cos"] for item in items]),
                    "mean_norm_ratio_vs_true_oracle": mean_optional([item["norm_ratio"] for item in items]),
                    "mean_relative_update_error": mean_optional([item["rel_error"] for item in items]),
                    "mean_tail_update_fraction": mean_optional([item["tail_fraction"] for item in items]),
                    "mean_quadratic_progress_ratio": mean_optional([item["progress_ratio"] for item in items]),
                }
            )

        seed_rows.append({"seed": seed, "final_state": final_state, "rows": aggregates})

    cross_seed = []
    for alpha in alphas:
        for eps in eps_values:
            matching = [
                row
                for seed_row in seed_rows
                for row in seed_row["rows"]
                if row["alpha"] == alpha and row["eps"] == eps
            ]
            cross_seed.append(
                {
                    "alpha": alpha,
                    "eps": eps,
                    "seed_count": len(matching),
                    "mean_cosine_vs_true_oracle": mean_optional(
                        [row["mean_cosine_vs_true_oracle"] for row in matching]
                    ),
                    "mean_norm_ratio_vs_true_oracle": mean_optional(
                        [row["mean_norm_ratio_vs_true_oracle"] for row in matching]
                    ),
                    "mean_relative_update_error": mean_optional(
                        [row["mean_relative_update_error"] for row in matching]
                    ),
                    "mean_tail_update_fraction": mean_optional(
                        [row["mean_tail_update_fraction"] for row in matching]
                    ),
                    "mean_quadratic_progress_ratio": mean_optional(
                        [row["mean_quadratic_progress_ratio"] for row in matching]
                    ),
                }
            )

    return {
        "case": "online_oja_vs_oracle",
        "d": d,
        "rank": rank,
        "steps": steps,
        "burn_in": burn_in,
        "oja_lr": lr,
        "ewma": ewma,
        "true_eigenvalues": safe_list(eigvals),
        "seeds": seed_rows,
        "cross_seed_summary": cross_seed,
    }


def mean_optional(values: list[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return None
    return sum(finite) / len(finite)


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    dtype = torch.float64
    start = time.perf_counter()
    alphas = [float(x) for x in args.alphas]
    eps_values = [float(x) for x in args.eps]

    vector_isotropic = evaluate_vector_case(
        "vector_lowrank_isotropic_tail",
        torch.tensor([9.0, 4.0, 0.25, 0.25, 0.25], dtype=dtype),
        torch.tensor([1.0, -0.6, 0.5, -0.35, 0.2], dtype=dtype),
        k=2,
        alphas=alphas,
        eps_values=eps_values,
    )
    vector_anisotropic = evaluate_vector_case(
        "vector_diagonal_anisotropic_tail",
        torch.tensor([9.0, 4.0, 1.0, 0.25, 0.04], dtype=dtype),
        torch.tensor([0.8, -0.5, 0.7, -0.35, 0.25], dtype=dtype),
        k=2,
        alphas=alphas,
        eps_values=eps_values,
        diagonal_tail=True,
    )
    near_zero = evaluate_near_zero_case(alphas, eps_values)
    matrix_rank1 = evaluate_matrix_separable_case(
        "matrix_separable_rank1",
        torch.tensor([9.0, 0.5, 0.5], dtype=dtype),
        torch.tensor([4.0, 0.25, 0.25], dtype=dtype),
        torch.tensor([[1.2, -0.4, 0.25], [0.3, -0.2, 0.1], [-0.15, 0.05, 0.2]], dtype=dtype),
        k=1,
        alphas=alphas,
        eps_values=eps_values,
    )
    matrix_rank2 = evaluate_matrix_separable_case(
        "matrix_separable_rank2",
        torch.tensor([9.0, 4.0, 0.25], dtype=dtype),
        torch.tensor([16.0, 1.0, 0.5], dtype=dtype),
        torch.tensor([[1.0, -0.6, 0.2], [0.4, 0.75, -0.3], [-0.2, 0.1, 0.35]], dtype=dtype),
        k=2,
        alphas=alphas,
        eps_values=eps_values,
    )
    nonseparable = evaluate_matrix_nonseparable(alphas, eps_values)
    online = online_oja_vs_oracle(
        alphas=alphas,
        eps_values=eps_values,
        seeds=[int(x) for x in args.seeds],
        steps=args.online_steps,
        burn_in=args.online_burn_in,
        rank=args.rank,
        lr=args.oja_lr,
        ewma=args.ewma,
    )

    payload = {
        "probe": "lowrank_tail_preconditioner",
        "device": "cpu",
        "dtype": "float64",
        "alphas": alphas,
        "alpha_labels": {str(k): v for k, v in ALPHA_LABELS.items()},
        "eps_values": eps_values,
        "seeds": [int(x) for x in args.seeds],
        "runtime_sec": time.perf_counter() - start,
        "cases": [
            vector_isotropic,
            vector_anisotropic,
            near_zero,
            matrix_rank1,
            matrix_rank2,
            nonseparable,
            online,
        ],
        "known_baseline_mapping": {
            "projected_only": "OSD/Ori/GaLore projection ablation",
            "scalar_tail_alpha_0.5": "Sketchy/S-AdaGrad-like low-rank + escaped-mass preconditioner if state semantics match",
            "diagonal_tail_alpha_0.5": "diagonal RMS/AdaGrad tail baseline",
            "matrix_alpha_0.25": "low-rank Shampoo/S-Shampoo",
            "eigenbasis_adam_rms_with_m_v": "SOAP-family, not Oja-only",
            "alpha_1.0": "Oja-SON/sketched Newton-like inverse",
            "k1_alpha_0.5_aligned_with_g": "normalized gradient",
        },
        "decision_rule_for_c2": (
            "Worth testing only if a finite-damping Oja-only variant is not equivalent to the listed baselines "
            "and beats projected-only plus diagonal/RMS tails on toy quadratic progress."
        ),
    }
    return payload


def first_row(case: dict[str, Any], alpha: float, eps: float) -> dict[str, Any]:
    for row in case["rows"]:
        if row["alpha"] == alpha and row["eps"] == eps:
            return row
    raise KeyError((case["case"], alpha, eps))


def write_markdown(payload: dict[str, Any], output_path: Path) -> None:
    case_by_name = {case["case"]: case for case in payload["cases"]}
    alpha = 0.5
    eps = 1.0e-8
    iso = first_row(case_by_name["vector_lowrank_isotropic_tail"], alpha, eps)
    aniso = first_row(case_by_name["vector_diagonal_anisotropic_tail"], alpha, eps)
    nz_rows = case_by_name["near_zero_damping"]["rows"]
    mr1 = first_row(case_by_name["matrix_separable_rank1"], alpha, eps)
    mr2 = first_row(case_by_name["matrix_separable_rank2"], alpha, eps)
    mismatch = first_row(case_by_name["matrix_nonseparable_marginal_mismatch"], alpha, eps)
    online = case_by_name["online_oja_vs_oracle"]["cross_seed_summary"]

    lines = [
        "# Low-Rank Tail Preconditioner Probe",
        "",
        "CPU-only deterministic toy probe for damped low-rank Oja eigen-preconditioning with scalar/diagonal tails and matrix Kronecker factors.",
        "",
        "## Key Results At alpha=0.5, eps=1e-8",
        "",
        "| Case | Rule | Cosine vs full oracle | Norm ratio | Rel update error | Tail fraction | Progress ratio |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = [
        ("vector_lowrank_isotropic_tail", "scalar tail", iso["scalar_tail"]),
        ("vector_diagonal_anisotropic_tail", "scalar tail", aniso["scalar_tail"]),
        ("vector_diagonal_anisotropic_tail", "diagonal tail", aniso["diagonal_tail"]),
        ("matrix_separable_rank1", "Kronecker scalar tails", mr1["metrics"]),
        ("matrix_separable_rank2", "Kronecker scalar tails", mr2["metrics"]),
        ("matrix_nonseparable_marginal_mismatch", "marginal Kronecker", mismatch["metrics"]),
    ]
    for case, rule, metrics in rows:
        lines.append(
            "| {case} | {rule} | {cos} | {nr} | {err} | {tail} | {prog} |".format(
                case=case,
                rule=rule,
                cos=fmt(metrics.get("cosine_vs_full_oracle")),
                nr=fmt(metrics.get("norm_ratio_vs_full_oracle")),
                err=fmt(metrics.get("relative_update_error_vs_full_oracle")),
                tail=fmt(metrics.get("tail_update_fraction")),
                prog=fmt(metrics.get("cheap_quadratic_progress_ratio_vs_full_oracle")),
            )
        )

    lines.extend(
        [
            "",
            "## Near-Zero Damping",
            "",
            "| alpha | eps | any nonfinite | any norm explosion | max abs finite coefficient |",
            "| ---: | ---: | --- | --- | ---: |",
        ]
    )
    for row in nz_rows:
        summary = row["near_zero_summary"]
        lines.append(
            f"| {row['alpha']:.2f} | {row['eps']:.0e} | {summary['any_nonfinite_update']} | "
            f"{summary['any_norm_explosion']} | {fmt(summary['max_abs_coefficient_any_rule'])} |"
        )

    lines.extend(
        [
            "",
            "## Matrix Alpha Labels",
            "",
            "- `alpha=0.25`: Shampoo-style per side / low-rank Shampoo or S-Shampoo.",
            "- `alpha=0.5`: SOAP-like or factor-RMS scaling.",
            "- `alpha=1.0`: Oja-SON/sketched-Newton-like inverse or factored inverse.",
            "",
            "At `alpha=0.5`, rank-1 top component scaling was "
            f"`{', '.join(fmt(x) for x in mr1['metrics']['component_scaling'])}` for `matrix_separable_rank1`; "
            "rank-2 component scaling was "
            f"`{', '.join(fmt(x) for x in mr2['metrics']['component_scaling'])}` for `matrix_separable_rank2`.",
            "",
            "## Online Oja vs True Oracle",
            "",
            "| alpha | eps | mean cosine | mean norm ratio | mean rel error | mean tail fraction | progress ratio |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in online:
        lines.append(
            "| {alpha:.2f} | {eps:.0e} | {cos} | {nr} | {err} | {tail} | {prog} |".format(
                alpha=row["alpha"],
                eps=row["eps"],
                cos=fmt(row["mean_cosine_vs_true_oracle"]),
                nr=fmt(row["mean_norm_ratio_vs_true_oracle"]),
                err=fmt(row["mean_relative_update_error"]),
                tail=fmt(row["mean_tail_update_fraction"]),
                prog=fmt(row["mean_quadratic_progress_ratio"]),
            )
        )

    lines.extend(
        [
            "",
            "## Known-Baseline Mapping For C2",
            "",
            "- `projected_only`: OSD/Ori/GaLore projection ablation.",
            "- `scalar_tail alpha=1/2`: Sketchy/S-AdaGrad-like low-rank + escaped-mass preconditioner if state semantics match.",
            "- `diagonal_tail alpha=1/2`: diagonal RMS/AdaGrad tail baseline.",
            "- `matrix alpha=1/4`: low-rank Shampoo/S-Shampoo.",
            "- Eigenbasis Adam/RMS with `M,V`: SOAP-family, not Oja-only.",
            "- `alpha=1`: Oja-SON/sketched Newton-like inverse.",
            "- `k=1 alpha=1/2` aligned with `g`: normalized gradient.",
            "",
            "## Decision",
            "",
            payload["decision_rule_for_c2"],
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    if not math.isfinite(value):
        return "n/a"
    if value == 0:
        return "0.000000"
    if abs(value) >= 1.0e4 or abs(value) < 1.0e-4:
        return f"{value:.3e}"
    return f"{value:.6f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    parser.add_argument("--eps", type=float, nargs="+", default=[0.0, 1.0e-8, 1.0e-4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--online-steps", type=int, default=1000)
    parser.add_argument("--online-burn-in", type=int, default=200)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--oja-lr", type=float, default=0.015)
    parser.add_argument("--ewma", type=float, default=0.02)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = build_payload(args)
    json_path = args.output_dir / "probe_lowrank_tail_preconditioner_results.json"
    md_path = args.output_dir / "probe_lowrank_tail_preconditioner_summary.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(payload, md_path)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
