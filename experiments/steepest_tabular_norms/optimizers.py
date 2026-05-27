"""Norm-geometry steepest descent optimizers with Nesterov momentum.

All 7 conditions share the same Nesterov momentum scheme:
    G̃_t = 0.9 * G̃_{t-1} + g_t
where g_t is evaluated at the lookahead point W - 0.9 * G̃_{t-1}.

The 7 update directions d* correspond to steepest descent under different
norms on the step size.
"""
import torch
from typing import Literal

NORM_NAMES = [
    "sign",        # ℓ∞ element-wise  → sign(G̃)
    "row_norm",    # ℓ_{2,∞}          → rows / row ℓ2 norms
    "frobenius",   # Frobenius/Schatten-2 → G̃ / ‖G̃‖_F
    "schatten43",  # Schatten-4/3     → U diag(σ³)/‖σ³‖_F Vᵀ
    "muon",        # Spectral/Schatten-∞ → UVᵀ
    "nuclear",     # Nuclear/Schatten-1  → u₁v₁ᵀ  (rank-1)
    "coord",       # ℓ1 element-wise  → eᵢeⱼᵀ at argmax|G̃|
]


def _compute_direction(
    G: torch.Tensor,
    norm: str,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return the steepest-descent direction d* for the given norm constraint."""
    if G.ndim == 1:
        G = G.unsqueeze(-1)
        squeeze = True
    else:
        squeeze = False

    if norm == "sign":
        d = torch.sign(G)

    elif norm == "row_norm":
        row_norms = G.norm(dim=1, keepdim=True)  # (M, 1)
        safe = row_norms > eps
        d = torch.where(safe, G / row_norms.clamp(min=eps), G)

    elif norm == "frobenius":
        f = G.norm()
        d = G / f.clamp(min=eps)

    elif norm in ("schatten43", "muon", "nuclear"):
        try:
            # SVD on CPU avoids GPU cusolver convergence failures for small matrices
            G_cpu = G.cpu().float()
            U_cpu, S_cpu, Vh_cpu = torch.linalg.svd(G_cpu, full_matrices=False)
            U = U_cpu.to(G.device, G.dtype)
            S = S_cpu.to(G.device, G.dtype)
            Vh = Vh_cpu.to(G.device, G.dtype)
        except RuntimeError:
            # fallback for degenerate matrices
            d = torch.zeros_like(G)
            if squeeze:
                d = d.squeeze(-1)
            return d

        if norm == "muon":
            d = U @ Vh

        elif norm == "nuclear":
            # rank-1: u₁v₁ᵀ
            d = U[:, :1] @ Vh[:1, :]

        elif norm == "schatten43":
            s3 = S ** 3
            norm_s3 = s3.norm().clamp(min=eps)
            d = U @ torch.diag(s3 / norm_s3) @ Vh

    elif norm == "coord":
        # Zero all but the entry with largest |value|, apply its sign
        flat = G.reshape(-1)
        idx = flat.abs().argmax()
        d = torch.zeros_like(G)
        d.reshape(-1)[idx] = torch.sign(flat[idx])

    else:
        raise ValueError(f"Unknown norm: {norm}")

    if squeeze:
        d = d.squeeze(-1)
    return d


class NormOptimizer:
    """Steepest descent optimizer under a given matrix norm, with Nesterov momentum.

    Parameters
    ----------
    params : list[torch.nn.Parameter]
        The parameters to optimize.
    norm : str
        One of NORM_NAMES.
    lr : float
        Initial learning rate.
    momentum : float
        Nesterov momentum coefficient (default 0.9).
    """

    def __init__(
        self,
        params: list,
        norm: str,
        lr: float = 1e-2,
        momentum: float = 0.9,
    ):
        self.params = list(params)
        self.norm = norm
        self.lr = lr
        self.momentum = momentum
        # Momentum buffers G̃
        self.G_tilde = [torch.zeros_like(p) for p in self.params]
        self._lookahead_applied = False

    def apply_lookahead(self):
        """Temporarily shift W ← W - momentum * G̃ before the forward pass."""
        assert not self._lookahead_applied
        for p, g in zip(self.params, self.G_tilde):
            p.data.sub_(self.momentum * g)
        self._lookahead_applied = True

    def undo_lookahead(self):
        """Reverse the lookahead shift."""
        assert self._lookahead_applied
        for p, g in zip(self.params, self.G_tilde):
            p.data.add_(self.momentum * g)
        self._lookahead_applied = False

    def step(self, update_stats: bool = False):
        """Update parameters using the current .grad tensors.

        The gradients must have been computed at the lookahead point;
        call apply_lookahead() before the forward+backward, then step().

        Returns
        -------
        dict | None
            Per-layer update norm statistics if update_stats=True.
        """
        assert self._lookahead_applied, "Must call apply_lookahead() before step()"
        stats = {} if update_stats else None

        for i, (p, g_prev) in enumerate(zip(self.params, self.G_tilde)):
            if p.grad is None:
                continue
            g_t = p.grad.detach()
            # Clip per-parameter gradient to Frobenius norm ≤ 1 to prevent explosion.
            # Applied uniformly to all norm conditions so the comparison remains fair.
            g_norm = g_t.norm()
            if g_norm > 1.0:
                g_t = g_t / g_norm
            # Nesterov momentum accumulation
            g_new = self.momentum * g_prev + g_t
            self.G_tilde[i] = g_new

            d = _compute_direction(g_new, self.norm)
            p.data.add_(-self.lr * d)

            if update_stats:
                stats[i] = {
                    "update_norm": d.norm().item(),
                    "grad_norm": g_new.norm().item(),
                }

        self._lookahead_applied = False
        return stats

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def set_lr(self, lr: float):
        self.lr = lr
