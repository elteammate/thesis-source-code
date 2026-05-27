import torch
import torch.nn as nn
import math


class GRUGate(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W_z = nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(self, x, sublayer_out):
        z = torch.sigmoid(self.W_z(torch.cat([x, sublayer_out], dim=-1)))
        return (1 - z) * x + z * sublayer_out


class GRUTransformerLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.gate_attn = GRUGate(hidden_dim)
        self.gate_ff = GRUGate(hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # Causal self-attention
        T = x.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        attn_out, _ = self.attn(x, x, x, attn_mask=mask, is_causal=True)
        x = self.gate_attn(x, self.norm1(attn_out))
        ff_out = self.ff(x)
        x = self.gate_ff(x, self.norm2(ff_out))
        return x


class GRUTransformer(nn.Module):
    """
    GRU-gated decoder-only (causal) transformer.

    input_dim: feature dimension (10)
    output_dim: output dimension (5)
    hidden_dim: transformer hidden dim (64)
    num_heads: attention heads (4)
    num_layers: number of transformer layers (2)
    """

    def __init__(self, input_dim=10, output_dim=5, hidden_dim=64, num_heads=4, num_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [GRUTransformerLayer(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        # Zero-init so transformer starts as pure momentum baseline (delta≈0)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x):
        """x: (batch, T, input_dim) -> (batch, output_dim)"""
        h = self.input_proj(x)
        for layer in self.layers:
            h = layer(h)
        return self.output_proj(h[:, -1, :])  # last position only
