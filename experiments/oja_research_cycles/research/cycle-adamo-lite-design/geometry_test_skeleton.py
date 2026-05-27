"""Deterministic CPU geometry checks for a future AdamO-lite proxy.

This is a standalone design skeleton, not shared optimizer code. It exercises
the projection and radial-control semantics specified in
reports/C48_adamo_lite_design.md without running training.
"""

from __future__ import annotations

import math

import torch


def flatten_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.dot(a.reshape(-1), b.reshape(-1))


def tangent_project(x: torch.Tensor, p: torch.Tensor, radial_eps: float = 1e-12):
    r = torch.linalg.vector_norm(p)
    if float(r) <= radial_eps:
        return torch.zeros_like(x), r, torch.zeros_like(p), True
    u = p / r
    return x - flatten_dot(x, u) * u, r, u, False


def adamo_lite_reference_step(
    p: torch.Tensor,
    g: torch.Tensor,
    m_tan: torch.Tensor,
    v_tan: torch.Tensor,
    m_rad: torch.Tensor,
    step: int,
    *,
    lr: float = 0.01,
    radial_lr: float | None = None,
    beta1: float = 0.9,
    beta2: float = 0.999,
    beta_rad: float = 0.9,
    weight_decay: float = 0.0,
    eps: float = 1e-8,
    radial_eps: float = 1e-12,
):
    """One tensor-block AdamO-lite no-curvature reference update.

    State convention:
    - m_tan, v_tan are full tensor tangential Adam states.
    - m_rad is a scalar tensor for the one-dimensional radial controller.
    """

    if radial_lr is None:
        radial_lr = lr

    g_tan, r, u, fallback = tangent_project(g, p, radial_eps=radial_eps)
    if fallback:
        # Fallback is intentionally Adam-like and should be labelled in metrics.
        m = beta1 * m_tan + (1.0 - beta1) * g
        v = beta2 * v_tan + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        update = m_hat / (torch.sqrt(v_hat) + eps)
        p_next = p - lr * update
        return p_next, m, v, m_rad, update, fallback

    # Reproject previous tangential momentum into the current tangent space.
    m_tan_reproj, _, _, _ = tangent_project(m_tan, p, radial_eps=radial_eps)
    m_tan_next = beta1 * m_tan_reproj + (1.0 - beta1) * g_tan
    v_tan_next = beta2 * v_tan + (1.0 - beta2) * (g_tan * g_tan)

    m_hat = m_tan_next / (1.0 - beta1**step)
    v_hat = v_tan_next / (1.0 - beta2**step)
    precond = m_hat / (torch.sqrt(v_hat) + eps)
    tan_update, _, _, _ = tangent_project(precond, p, radial_eps=radial_eps)

    radial_grad = flatten_dot(g, u) + weight_decay * r
    m_rad_next = beta_rad * m_rad + (1.0 - beta_rad) * radial_grad
    m_rad_hat = m_rad_next / (1.0 - beta_rad**step)
    radial_update = m_rad_hat * u

    update = lr * tan_update + radial_lr * radial_update
    p_next = p - update
    return p_next, m_tan_next, v_tan_next, m_rad_next, update, fallback


def radial_norm_ablation_reference_step(
    p: torch.Tensor,
    g: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    m_rad: torch.Tensor,
    step: int,
    *,
    lr: float = 0.01,
    radial_lr: float | None = None,
    beta1: float = 0.9,
    beta2: float = 0.999,
    beta_rad: float = 0.9,
    target_norm: float | None = None,
    weight_decay: float = 0.0,
    eps: float = 1e-8,
    radial_eps: float = 1e-12,
):
    """Smaller radial-branch ablation: full Adam update plus scalar norm control.

    This intentionally does not confine Adam's preconditioned update to the
    tangent space, so it is a radial-control guard rather than AdamO-lite.
    """

    if radial_lr is None:
        radial_lr = lr

    r = torch.linalg.vector_norm(p)
    fallback = bool(float(r) <= radial_eps)

    m_next = beta1 * m + (1.0 - beta1) * g
    v_next = beta2 * v + (1.0 - beta2) * (g * g)
    m_hat = m_next / (1.0 - beta1**step)
    v_hat = v_next / (1.0 - beta2**step)
    adam_update = m_hat / (torch.sqrt(v_hat) + eps)

    if fallback:
        return p - lr * adam_update, m_next, v_next, m_rad, adam_update, fallback

    u = p / r
    if target_norm is None:
        # Zero target reproduces ordinary decoupled weight decay direction.
        radial_signal = weight_decay * r
    else:
        radial_signal = (r - torch.as_tensor(target_norm, dtype=p.dtype)) + weight_decay * r
    m_rad_next = beta_rad * m_rad + (1.0 - beta_rad) * radial_signal
    m_rad_hat = m_rad_next / (1.0 - beta_rad**step)
    update = lr * adam_update + radial_lr * m_rad_hat * u
    return p - update, m_next, v_next, m_rad_next, update, fallback


def test_tangential_projection_dot_is_zero():
    p = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    x = torch.tensor([[2.0, 1.0], [5.0, -7.0]])
    x_tan, _, u, fallback = tangent_project(x, p)
    assert not fallback
    assert abs(float(flatten_dot(x_tan, u))) < 1e-6


def test_radial_branch_changes_norm_direction():
    p = torch.tensor([3.0, 4.0])
    g = torch.zeros_like(p)
    p_next, *_ = adamo_lite_reference_step(
        p,
        g,
        torch.zeros_like(p),
        torch.zeros_like(p),
        torch.tensor(0.0),
        1,
        lr=0.0,
        radial_lr=0.1,
        weight_decay=0.2,
    )
    assert float(torch.linalg.vector_norm(p_next)) < float(torch.linalg.vector_norm(p))

    inward_loss_gradient = -p / torch.linalg.vector_norm(p)
    p_next, *_ = adamo_lite_reference_step(
        p,
        inward_loss_gradient,
        torch.zeros_like(p),
        torch.zeros_like(p),
        torch.tensor(0.0),
        1,
        lr=0.0,
        radial_lr=0.1,
        weight_decay=0.0,
    )
    assert float(torch.linalg.vector_norm(p_next)) > float(torch.linalg.vector_norm(p))


def test_low_norm_fallback_is_finite_and_labelled():
    p = torch.zeros(4)
    g = torch.tensor([1.0, -2.0, 3.0, -4.0])
    p_next, *_rest, fallback = adamo_lite_reference_step(
        p,
        g,
        torch.zeros_like(p),
        torch.zeros_like(p),
        torch.tensor(0.0),
        1,
        lr=0.01,
    )
    assert fallback
    assert torch.isfinite(p_next).all()


def test_state_and_preconditioned_update_are_reprojected():
    p = torch.tensor([1.0, 0.0])
    g = torch.tensor([0.0, 2.0])
    stale_m = torch.tensor([5.0, 1.0])
    p_next, m_next, v_next, m_rad_next, update, fallback = adamo_lite_reference_step(
        p,
        g,
        stale_m,
        torch.zeros_like(p),
        torch.tensor(0.0),
        1,
        lr=0.01,
        radial_lr=0.0,
    )
    assert not fallback
    u = p / torch.linalg.vector_norm(p)
    assert abs(float(flatten_dot(m_next, u))) < 1e-6
    assert abs(float(flatten_dot(update, u))) < 1e-6
    assert torch.isfinite(p_next).all()
    assert torch.isfinite(v_next).all()
    assert torch.isfinite(m_rad_next)


def test_adamp_equivalence_boundary():
    p = torch.tensor([3.0, 4.0])
    g = torch.tensor([1.0, 2.0])
    m0 = torch.zeros_like(p)
    v0 = torch.zeros_like(p)
    p_tan, _, u, _ = tangent_project(p, p)
    assert math.isclose(float(torch.linalg.vector_norm(p_tan)), 0.0, abs_tol=1e-6)

    p_next, _m, _v, _mr, update, fallback = adamo_lite_reference_step(
        p,
        g,
        m0,
        v0,
        torch.tensor(0.0),
        1,
        lr=0.01,
        radial_lr=0.0,
        weight_decay=0.0,
    )
    assert not fallback
    assert abs(float(flatten_dot(update, u))) < 1e-6

    p_next_radial, *_ = adamo_lite_reference_step(
        p,
        g,
        m0,
        v0,
        torch.tensor(0.0),
        1,
        lr=0.01,
        radial_lr=0.01,
        weight_decay=0.1,
    )
    assert not torch.allclose(p_next_radial, p_next)


def main():
    torch.manual_seed(0)
    test_tangential_projection_dot_is_zero()
    test_radial_branch_changes_norm_direction()
    test_low_norm_fallback_is_finite_and_labelled()
    test_state_and_preconditioned_update_are_reprojected()
    test_adamp_equivalence_boundary()
    print("C48 geometry skeleton checks passed")


if __name__ == "__main__":
    main()
