#!/usr/bin/env python3
"""Show that Kronecker marginal argmax can miss vectorized covariance argmax."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/research/cycle-oja-degeneracy"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    energy = torch.tensor([[5.0, 6.0], [5.0, 0.0]], dtype=torch.float64)
    left_marginal = energy.sum(dim=1)
    right_marginal = energy.sum(dim=0)
    full_flat_index = int(torch.argmax(energy).item())
    full_pair = [full_flat_index // energy.shape[1], full_flat_index % energy.shape[1]]
    marginal_pair = [int(torch.argmax(left_marginal).item()), int(torch.argmax(right_marginal).item())]

    payload = {
        "probe": "kronecker_marginal_mismatch",
        "device": "cpu",
        "dtype": "float64",
        "energy_table_rows_left_cols_right": energy.tolist(),
        "left_marginal": left_marginal.tolist(),
        "right_marginal": right_marginal.tolist(),
        "full_vectorized_covariance_argmax_pair": full_pair,
        "full_vectorized_covariance_argmax_energy": energy[full_pair[0], full_pair[1]].item(),
        "left_right_marginal_argmax_pair": marginal_pair,
        "left_right_marginal_argmax_pair_energy": energy[marginal_pair[0], marginal_pair[1]].item(),
        "mismatch": full_pair != marginal_pair,
        "interpretation": (
            "Independent left/right marginal top modes select (0,0), but the largest "
            "joint vectorized mode is (0,1). A Kronecker-factor top pair is therefore "
            "not generally the top rank-1 vectorized covariance mode."
        ),
    }

    json_path = args.output_dir / "probe_kronecker_marginal_mismatch_results.json"
    md_path = args.output_dir / "probe_kronecker_marginal_mismatch_summary.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(
        "\n".join(
            [
                "# Kronecker Marginal Mismatch Probe",
                "",
                "Energy table over `(u_i, v_j)` modes:",
                "",
                "| | v0 | v1 |",
                "| --- | ---: | ---: |",
                f"| u0 | {energy[0, 0].item():.1f} | {energy[0, 1].item():.1f} |",
                f"| u1 | {energy[1, 0].item():.1f} | {energy[1, 1].item():.1f} |",
                "",
                f"Left marginal: `{left_marginal.tolist()}`.",
                f"Right marginal: `{right_marginal.tolist()}`.",
                f"Full vectorized argmax pair: `{full_pair}`.",
                f"Marginal argmax pair: `{marginal_pair}`.",
                f"Mismatch: `{full_pair != marginal_pair}`.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
