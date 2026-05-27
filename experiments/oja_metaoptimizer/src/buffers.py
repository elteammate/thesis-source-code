import torch


class CircularBuffer:
    """Maintains a fixed-length history of (n, d) tensors as (n, T, d)."""

    def __init__(self, num_vectors, T, d, device):
        self.T = T
        self.buffer = torch.zeros(num_vectors, T, d, device=device)
        self.pos = 0
        self.count = 0

    def append(self, x):
        """x: (n, d)"""
        self.buffer[:, self.pos, :] = x.detach()
        self.pos = (self.pos + 1) % self.T
        self.count = min(self.count + 1, self.T)

    def read_chronological(self):
        """Returns (n, T, d), left-padded with zeros if count < T."""
        if self.count == self.T:
            # Roll so oldest is first
            idx = list(range(self.pos, self.T)) + list(range(0, self.pos))
            return self.buffer[:, idx, :].clone()
        else:
            return self.buffer.clone()  # zeros at start naturally
