import torch
from torch.optim import Optimizer


def newton_schulz5(G: torch.Tensor, num_iters: int = 5) -> torch.Tensor:
    """
    Approximate matrix orthogonalization via Newton-Schulz iteration.

    Iterates X_{t+1} = 1.5 * X_t - 0.5 * X_t @ X_t.T @ X_t
    to converge toward the unitary factor in the polar decomposition of G.

    G: (m, n) matrix
    Returns orthogonalized matrix of same shape.
    """
    # Normalize to avoid numerical issues
    X = G / (G.norm() + 1e-8)
    for _ in range(num_iters):
        A = X @ X.T
        X = 1.5 * X - 0.5 * A @ X
    return X


class Muon(Optimizer):
    """
    Muon: MomentUm Orthogonalized by Newton-schulz.

    For 2D+ parameters, applies Newton-Schulz iteration to orthogonalize
    the momentum buffer before applying the update.
    For 1D parameters (bias, BN), falls back to SGD with momentum.

    Args:
        params: iterable of parameters
        lr: learning rate (default: 0.02)
        momentum: momentum factor (default: 0.95)
        ns_iters: number of Newton-Schulz iterations (default: 5)
    """

    def __init__(self, params, lr=0.02, momentum=0.95, ns_iters=5):
        defaults = dict(lr=lr, momentum=momentum, ns_iters=ns_iters)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            ns_iters = group['ns_iters']

            for p in group['params']:
                if p.grad is None:
                    continue

                g = p.grad
                state = self.state[p]

                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)

                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(g)

                if g.ndim >= 2:
                    orig_shape = buf.shape
                    if buf.ndim > 2:
                        g2d = buf.flatten(start_dim=1)
                    else:
                        g2d = buf

                    # Apply Newton-Schulz orthogonalization
                    g_orth = newton_schulz5(g2d, num_iters=ns_iters)
                    g_orth = g_orth.reshape(orig_shape)

                    p.data.sub_(g_orth, alpha=lr)
                else:
                    # 1D parameter: plain SGD with momentum
                    p.data.sub_(buf, alpha=lr)

        return loss
