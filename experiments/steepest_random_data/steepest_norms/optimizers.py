from __future__ import annotations

from typing import Iterable

import torch
from torch.optim import Optimizer


def _params_with_grad(param_groups) -> list[torch.nn.Parameter]:
    params: list[torch.nn.Parameter] = []
    for group in param_groups:
        for p in group["params"]:
            if p.grad is not None:
                params.append(p)
    return params


@torch.no_grad()
def global_grad_norm(params: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    norms = [p.grad.detach().float().pow(2).sum() for p in params if p.grad is not None]
    if not norms:
        return torch.tensor(0.0)
    return torch.sqrt(torch.stack(norms).sum())


@torch.no_grad()
def global_tensor_norm(tensors: Iterable[torch.Tensor]) -> torch.Tensor:
    vals = [t.detach().float().pow(2).sum() for t in tensors]
    if not vals:
        return torch.tensor(0.0)
    return torch.sqrt(torch.stack(vals).sum())


@torch.no_grad()
def _momentum_items(param_groups, state, momentum: float) -> list[tuple[torch.nn.Parameter, torch.Tensor]]:
    items: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    for group in param_groups:
        for p in group["params"]:
            if p.grad is None:
                continue
            if momentum == 0.0:
                items.append((p, p.grad.detach()))
                continue
            p_state = state[p]
            if "momentum_buffer" not in p_state:
                p_state["momentum_buffer"] = p.grad.detach().clone()
            else:
                p_state["momentum_buffer"].mul_(momentum).add_(p.grad.detach())
            items.append((p, p_state["momentum_buffer"]))
    return items


class L2SteepestStep(Optimizer):
    """Global L2 steepest descent from a momentum gradient."""

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.9, eps: float = 1e-12):
        super().__init__(params, {"lr": lr, "momentum": momentum, "eps": eps})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        items = _momentum_items(self.param_groups, self.state, self.param_groups[0]["momentum"])
        norm = global_tensor_norm(buf for _, buf in items)
        group = self.param_groups[0]
        scale = group["lr"] / (norm.to(device=items[0][0].device) + group["eps"]) if items else 0.0
        for p, buf in items:
            p.add_(buf, alpha=-float(scale))
        return loss


class SignSteepestStep(Optimizer):
    """L-infinity steepest descent from a momentum gradient."""

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.9):
        super().__init__(params, {"lr": lr, "momentum": momentum})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        items = _momentum_items(self.param_groups, self.state, self.param_groups[0]["momentum"])
        lr = self.param_groups[0]["lr"]
        for p, buf in items:
            p.add_(buf.sign(), alpha=-lr)
        return loss


def _polar_newton_schulz(g: torch.Tensor, steps: int = 20, eps: float = 1e-7) -> torch.Tensor:
    """Return a polar-factor-like orthogonalized gradient for a 2D tensor.

    The iteration is X <- 0.5 X (3I - X^T X), after spectral-norm-safe Frobenius
    scaling. For wide matrices, the transpose is orthogonalized and transposed
    back so the smaller Gram matrix is used.
    """
    if g.ndim != 2:
        raise ValueError("polar Newton-Schulz expects a matrix")
    transposed = g.shape[0] < g.shape[1]
    x = g.T if transposed else g
    x = x.float()
    norm = x.norm()
    if not torch.isfinite(norm) or norm <= eps:
        out = torch.zeros_like(x)
    else:
        x = x / (norm + eps)
        eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
        for _ in range(steps):
            xtx = x.T @ x
            x = 0.5 * x @ (3.0 * eye - xtx)
        out = x
    out = out.T if transposed else out
    return out.to(dtype=g.dtype)


class NuclearProductSteepestStep(Optimizer):
    """Muon-like matrix update with fixed raw-gradient momentum.

    Matrix gradients are mapped to their polar factor, matching the spectral-dual
    steepest direction induced by a nuclear-norm geometry. Non-matrix tensors
    are updated with the same global L2 steepest-step rule used by
    L2SteepestStep, making bias handling explicit.
    """

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.9, ns_steps: int = 20, eps: float = 1e-12):
        super().__init__(params, {"lr": lr, "momentum": momentum, "ns_steps": ns_steps, "eps": eps})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        items = _momentum_items(self.param_groups, self.state, self.param_groups[0]["momentum"])
        vector_items = [(p, buf) for p, buf in items if p.ndim != 2]
        vector_norm = global_tensor_norm(buf for _, buf in vector_items)
        group = self.param_groups[0]
        lr = group["lr"]
        vector_scale = lr / (float(vector_norm.cpu()) + group["eps"]) if vector_items else 0.0
        for p, buf in items:
            if p.ndim == 2:
                update = _polar_newton_schulz(buf, steps=group["ns_steps"])
                if torch.isfinite(update).all():
                    p.add_(update, alpha=-lr)
            else:
                p.add_(buf, alpha=-vector_scale)
        return loss


def _polar_exact(g: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Return the exact polar steepest direction U V^T for a matrix."""
    if g.ndim != 2:
        raise ValueError("exact polar update expects a matrix")
    x = g.float()
    if not torch.isfinite(x).all() or x.norm() <= eps:
        return torch.zeros_like(g)
    u, _, vh = torch.linalg.svd(x, full_matrices=False)
    return (u @ vh).to(dtype=g.dtype)


class ExactSpectralNormSteepestStep(Optimizer):
    """Exact spectral-norm steepest descent for matrix parameters.

    For a matrix gradient G, the minimizer of <G, Delta> over ||Delta||_2 <= 1
    is the negative polar factor -U V^T. Unlike Muon-style implementations,
    this class computes the polar factor by an exact SVD rather than a
    Newton-Schulz approximation. Non-matrix tensors use the same global L2
    fallback as the other custom matrix optimizers.
    """

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.9, eps: float = 1e-12):
        super().__init__(params, {"lr": lr, "momentum": momentum, "eps": eps})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        items = _momentum_items(self.param_groups, self.state, self.param_groups[0]["momentum"])
        vector_items = [(p, buf) for p, buf in items if p.ndim != 2]
        vector_norm = global_tensor_norm(buf for _, buf in vector_items)
        group = self.param_groups[0]
        lr = group["lr"]
        vector_scale = lr / (float(vector_norm.cpu()) + group["eps"]) if vector_items else 0.0
        for p, buf in items:
            if p.ndim == 2:
                update = _polar_exact(buf, eps=group["eps"])
                if torch.isfinite(update).all():
                    p.add_(update, alpha=-lr)
            else:
                p.add_(buf, alpha=-vector_scale)
        return loss


def _top_singular_rank1(g: torch.Tensor, power_steps: int = 8, eps: float = 1e-12) -> torch.Tensor:
    """Return u v^T for the leading singular vectors of a matrix gradient."""
    if g.ndim != 2:
        raise ValueError("top singular rank-1 update expects a matrix")
    x = g.float()
    if not torch.isfinite(x).all() or x.norm() <= eps:
        return torch.zeros_like(g)
    v = x.mean(dim=0)
    if v.norm() <= eps:
        v = torch.ones(x.shape[1], device=x.device, dtype=x.dtype)
    v = v / (v.norm() + eps)
    for _ in range(power_steps):
        u = x @ v
        u = u / (u.norm() + eps)
        v = x.T @ u
        v = v / (v.norm() + eps)
    u = x @ v
    u = u / (u.norm() + eps)
    return torch.outer(u, v).to(dtype=g.dtype)


class SpectralSteepestStep(Optimizer):
    """Matrix spectral-norm steepest descent.

    Under a spectral-norm constraint on a matrix update, the dual norm is the
    nuclear norm and an extreme steepest direction is rank-1: -u v^T from the
    top singular vectors of the matrix gradient. Non-matrix tensors use the
    same global L2 fallback as the nuclear optimizer.
    """

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.9, power_steps: int = 8, eps: float = 1e-12):
        super().__init__(params, {"lr": lr, "momentum": momentum, "power_steps": power_steps, "eps": eps})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        items = _momentum_items(self.param_groups, self.state, self.param_groups[0]["momentum"])
        vector_items = [(p, buf) for p, buf in items if p.ndim != 2]
        vector_norm = global_tensor_norm(buf for _, buf in vector_items)
        group = self.param_groups[0]
        lr = group["lr"]
        vector_scale = lr / (float(vector_norm.cpu()) + group["eps"]) if vector_items else 0.0
        for p, buf in items:
            if p.ndim == 2:
                update = _top_singular_rank1(buf, power_steps=group["power_steps"], eps=group["eps"])
                if torch.isfinite(update).all():
                    p.add_(update, alpha=-lr)
            else:
                p.add_(buf, alpha=-vector_scale)
        return loss


class ChainedOptimizer(Optimizer):
    """Delegate optimization to multiple PyTorch optimizers.

    This keeps one scheduler-compatible optimizer facade while allowing PyTorch
    Muon to own only the 2D tensors it supports.
    """

    def __init__(self, optimizers: list[Optimizer]):
        if not optimizers:
            raise ValueError("ChainedOptimizer requires at least one optimizer")
        self.optimizers = optimizers
        params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
        super().__init__(params, {"lr": optimizers[0].param_groups[0]["lr"]})
        self.param_groups = [group for opt in optimizers for group in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self.optimizers:
            opt.step()
        return loss


def make_optimizer(name: str, params, lr: float, ns_steps: int = 20, momentum: float = 0.9) -> Optimizer:
    params = list(params)
    if name == "l2":
        return L2SteepestStep(params, lr=lr, momentum=momentum)
    if name == "sign":
        return SignSteepestStep(params, lr=lr, momentum=momentum)
    if name == "nuclear":
        return NuclearProductSteepestStep(params, lr=lr, momentum=momentum, ns_steps=ns_steps)
    if name == "spectral_exact":
        return ExactSpectralNormSteepestStep(params, lr=lr, momentum=momentum)
    if name == "muon":
        matrix_params = [p for p in params if p.ndim == 2]
        vector_params = [p for p in params if p.ndim != 2]
        optimizers: list[Optimizer] = []
        if matrix_params:
            optimizers.append(torch.optim.Muon(matrix_params, lr=lr, momentum=0.9, weight_decay=0.0))
        if vector_params:
            optimizers.append(torch.optim.AdamW(vector_params, lr=lr, weight_decay=0.0))
        return ChainedOptimizer(optimizers)
    if name == "spectral":
        return SpectralSteepestStep(params, lr=lr, momentum=momentum)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.0)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    raise ValueError(f"unknown optimizer: {name}")


def orthogonalization_error(g: torch.Tensor, steps: int = 20) -> float:
    q = _polar_newton_schulz(g, steps=steps).float()
    s = torch.linalg.svdvals(q)
    return float((s - 1.0).abs().mean().cpu())
