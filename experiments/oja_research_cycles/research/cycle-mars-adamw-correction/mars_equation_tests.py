"""C56 deterministic equation checks for the local MARS-AdamW proxy."""

from __future__ import annotations

import torch


def mars_correction(grad, last_grad, beta1=0.95, gamma=0.025, clip=True):
    c_t = grad + (grad - last_grad) * (gamma * beta1 / (1.0 - beta1))
    if clip:
        norm = torch.linalg.vector_norm(c_t)
        if float(norm) > 1.0:
            c_t = c_t / norm
    return c_t


def test_gamma_zero_reduces_to_clipped_gradient():
    g = torch.tensor([0.3, -0.4])
    last = torch.tensor([-5.0, 7.0])
    assert torch.allclose(mars_correction(g, last, gamma=0.0), g)


def test_scaled_gradient_correction_matches_source_form():
    g = torch.tensor([0.1, 0.2])
    last = torch.tensor([0.05, -0.1])
    beta1 = 0.9
    gamma = 0.2
    expected = g + (g - last) * (gamma * beta1 / (1.0 - beta1))
    assert torch.allclose(mars_correction(g, last, beta1=beta1, gamma=gamma, clip=False), expected)


def test_clip_bounds_correction_norm():
    g = torch.tensor([10.0, 0.0])
    last = torch.zeros_like(g)
    c_t = mars_correction(g, last, beta1=0.9, gamma=0.2, clip=True)
    assert float(torch.linalg.vector_norm(c_t)) <= 1.0 + 1e-6


def test_previous_gradient_buffer_ablation_differs():
    g = torch.tensor([0.2, -0.3])
    last = torch.tensor([-0.1, 0.4])
    real = mars_correction(g, last, beta1=0.9, gamma=0.05, clip=False)
    no_prev = mars_correction(g, torch.zeros_like(g), beta1=0.9, gamma=0.05, clip=False)
    assert not torch.allclose(real, no_prev)


def main():
    torch.manual_seed(0)
    test_gamma_zero_reduces_to_clipped_gradient()
    test_scaled_gradient_correction_matches_source_form()
    test_clip_bounds_correction_norm()
    test_previous_gradient_buffer_ablation_differs()
    print("C56 MARS equation checks passed")


if __name__ == "__main__":
    main()
