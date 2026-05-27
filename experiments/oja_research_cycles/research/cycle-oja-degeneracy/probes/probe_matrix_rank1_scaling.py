#!/usr/bin/env python3
"""Rank-1 matrix scaling probe for Oja-factor update rules."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


Tensor = torch.Tensor


def normalize(x: Tensor) -> Tensor:
    return x / x.norm().clamp_min(1e-12)


def outer(u: Tensor, v: Tensor) -> Tensor:
    return torch.outer(u, v)


def rel_norm_error(actual: Tensor, expected: Tensor) -> float:
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


def scalar_coeff(x: Tensor, u: Tensor, v: Tensor) -> float:
    return torch.sum(x * outer(u, v)).item()


def evaluate_case(name: str, g: Tensor, u: Tensor, v: Tensor, lambda_l: float, lambda_r: float) -> dict:
    basis = outer(u, v)
    coeff = scalar_coeff(g, u, v)
    norm_g = g.norm().item()
    sign = 1.0 if coeff >= 0.0 else -1.0

    projected = coeff * basis
    eigen_precond = coeff / math.sqrt(lambda_l * lambda_r) * basis
    pure_oja = norm_g * sign * basis
    shampoo_original = coeff * (lambda_l ** -0.25) * (lambda_r ** -0.25) * basis
    soap_like = coeff * (lambda_l ** -0.5) * (lambda_r ** -0.5) * basis

    closed_forms = {
        "projected": coeff * basis,
        "eigen_preconditioned_sqrt_lr": coeff / math.sqrt(lambda_l * lambda_r) * basis,
        "pure_oja_direction_norm_scaled": norm_g * sign * basis,
        "original_shampoo_exp_minus_quarter": coeff * (lambda_l * lambda_r) ** -0.25 * basis,
        "soap_like_exp_minus_half": coeff * (lambda_l * lambda_r) ** -0.5 * basis,
    }
    updates = {
        "projected": projected,
        "eigen_preconditioned_sqrt_lr": eigen_precond,
        "pure_oja_direction_norm_scaled": pure_oja,
        "original_shampoo_exp_minus_quarter": shampoo_original,
        "soap_like_exp_minus_half": soap_like,
    }

    rules = {}
    for rule_name, update in updates.items():
        rules[rule_name] = {
            "coefficient": scalar_coeff(update, u, v),
            "closed_form_coefficient": scalar_coeff(closed_forms[rule_name], u, v),
            "relative_norm_error_against_closed_form": rel_norm_error(update, closed_forms[rule_name]),
            "relative_norm_error_against_current_gradient": rel_norm_error(update, g),
        }

    return {
        "case": name,
        "shape": list(g.shape),
        "tracked_coefficient_uTGv": coeff,
        "frobenius_norm_G": norm_g,
        "lambda_left": lambda_l,
        "lambda_right": lambda_r,
        "rules": rules,
        "soap_minus_half_vs_original_shampoo": {
            "coefficient_difference": rules["soap_like_exp_minus_half"]["coefficient"]
            - rules["original_shampoo_exp_minus_quarter"]["coefficient"],
            "relative_norm_error": rel_norm_error(soap_like, shampoo_original),
        },
        "projected_equals_gradient_relative_error": rel_norm_error(projected, g),
    }


def run_probe() -> dict:
    dtype = torch.float64
    e0 = torch.tensor([1.0, 0.0, 0.0], dtype=dtype)
    e1 = torch.tensor([0.0, 1.0, 0.0], dtype=dtype)
    f0 = torch.tensor([1.0, 0.0], dtype=dtype)
    f1 = torch.tensor([0.0, 1.0], dtype=dtype)

    cases = []

    s = 3.0
    g_aligned = s * outer(e0, f0)
    cases.append(evaluate_case("aligned_rank1_s3", g_aligned, e0, f0, lambda_l=s * s, lambda_r=s * s))

    s_neg = -2.0
    g_aligned_negative = s_neg * outer(e0, f0)
    cases.append(
        evaluate_case(
            "aligned_rank1_negative_s2",
            g_aligned_negative,
            e0,
            f0,
            lambda_l=abs(s_neg) ** 2,
            lambda_r=abs(s_neg) ** 2,
        )
    )

    a = normalize(math.cos(0.55) * e0 + math.sin(0.55) * e1)
    b = normalize(math.cos(0.35) * f0 + math.sin(0.35) * f1)
    s_misaligned = 2.5
    g_misaligned = s_misaligned * outer(a, b)
    cases.append(
        evaluate_case(
            "misaligned_rank1_rotated_factors",
            g_misaligned,
            e0,
            f0,
            lambda_l=s_misaligned**2,
            lambda_r=s_misaligned**2,
        )
    )

    g_mixed = 3.0 * outer(e0, f0) + 1.5 * outer(e1, f1)
    cases.append(evaluate_case("mixed_two_mode_not_rank1", g_mixed, e0, f0, lambda_l=9.0, lambda_r=9.0))

    return {
        "probe": "matrix_rank1_scaling",
        "device": "cpu",
        "dtype": "float64",
        "basis_contract": "u and v are unit vectors; coefficients are along uv^T",
        "cases": cases,
    }


def write_markdown(payload: dict, output_path: Path) -> None:
    lines = [
        "# Matrix Rank-1 Scaling Probe",
        "",
        "| Case | c=uTGv | lambda_L | lambda_R | projected coeff | Shampoo -1/4 coeff | SOAP-like -1/2 coeff | SOAP-vs-Shampoo rel err | proj-vs-G rel err |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in payload["cases"]:
        rules = case["rules"]
        lines.append(
            "| {case} | {c:.6f} | {ll:.6f} | {lr:.6f} | {proj:.6f} | {shampoo:.6f} | {soap:.6f} | {soap_err:.6f} | {proj_err:.6f} |".format(
                case=case["case"],
                c=case["tracked_coefficient_uTGv"],
                ll=case["lambda_left"],
                lr=case["lambda_right"],
                proj=rules["projected"]["coefficient"],
                shampoo=rules["original_shampoo_exp_minus_quarter"]["coefficient"],
                soap=rules["soap_like_exp_minus_half"]["coefficient"],
                soap_err=case["soap_minus_half_vs_original_shampoo"]["relative_norm_error"],
                proj_err=case["projected_equals_gradient_relative_error"],
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/research/cycle-oja-degeneracy"),
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    payload = run_probe()
    json_path = args.output_dir / "probe_matrix_rank1_scaling_results.json"
    md_path = args.output_dir / "probe_matrix_rank1_scaling_summary.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(payload, md_path)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
