import torch
from .subspace import oja_update_batched, gram_schmidt
from .buffers import CircularBuffer

K_BASIS = 4
HISTORY_LEN = 64
FEAT_DIM = 5   # 1 mean-direction + 4 Oja components


def initialize_all_persistent_state(groups, device):
    """Initialize all persistent state tensors for each group."""
    for group in groups:
        n = group.num_vectors
        d = group.vec_dim
        group.M = torch.zeros(n, d, device=device)
        group.Mom = torch.zeros(n, d, device=device)
        # Initialize V with random orthonormal columns
        raw = torch.randn(d, K_BASIS, device=device)
        group.V, _ = torch.linalg.qr(raw)
        group.H_proj = CircularBuffer(n, HISTORY_LEN, FEAT_DIM, device)
        group.H_step = CircularBuffer(n, HISTORY_LEN, FEAT_DIM, device)


def compute_features_batched(group, G: torch.Tensor, step_t: int):
    """
    Update group's running statistics and append projection features to H_proj.

    G: (n, d) gradient vectors (detached)
    step_t: current step index (used to decide when to re-orthogonalize V)
    """
    G = G.detach()

    # Update running mean and momentum
    group.M = (0.99 * group.M + 0.01 * G).detach()
    group.Mom = (0.9 * group.Mom + G).detach()

    # Update Oja subspace
    group.V = oja_update_batched(group.V.detach(), G, eta=0.01).detach()
    if step_t % 50 == 0:
        group.V = gram_schmidt(group.V).detach()

    # Compute normalized mean direction
    M_hat = group.M / (group.M.norm(dim=1, keepdim=True) + 1e-8)

    # Center gradient
    G_centered = G - group.M

    # Build feature vector: (n, FEAT_DIM)
    proj = torch.zeros(G.shape[0], FEAT_DIM, device=G.device)
    proj[:, 0] = (M_hat * G).sum(dim=1)          # projection onto mean direction
    proj[:, 1:5] = G_centered @ group.V           # (n, 4) projections onto subspace

    # Append to history buffer (detach happens inside CircularBuffer.append)
    group.H_proj.append(proj)


def get_transformer_input_batched(group) -> torch.Tensor:
    """
    Build transformer input by concatenating projection and step histories.

    Returns (n, HISTORY_LEN, 2*FEAT_DIM) = (n, 64, 10) tensor (detached).
    """
    X_proj = group.H_proj.read_chronological()   # (n, 64, 5)
    X_step = group.H_step.read_chronological()   # (n, 64, 5)
    X_step = X_step.clone()
    X_step[:, -1, :] = 0   # mask out last step (not yet computed)
    return torch.cat([X_proj, X_step], dim=2)    # (n, 64, 10)
