import torch


def oja_update_batched(V: torch.Tensor, G: torch.Tensor, eta: float = 0.01) -> torch.Tensor:
    """
    Batched Oja's rule update for online PCA.

    V: (d, k)  -- current basis matrix
    G: (n, d)  -- batch of gradient vectors
    Returns updated V: (d, k)
    """
    n = G.shape[0]
    P = G @ V          # (n, k)
    outer = G.T @ P / n     # (d, k)
    PtP = P.T @ P / n       # (k, k)
    correction = V @ PtP    # (d, k)
    V = V + eta * (outer - correction)
    return V


def gram_schmidt(V: torch.Tensor) -> torch.Tensor:
    """
    Orthonormalize columns of V via QR decomposition.

    V: (d, k)
    Returns Q: (d, k) with orthonormal columns
    """
    Q, _ = torch.linalg.qr(V)
    return Q
