"""MLP model with biases treated as (N×1) weight matrices."""
import torch
import torch.nn as nn


class BiasAsMatrix(nn.Module):
    """A bias term stored as an (out_features × 1) parameter matrix."""

    def __init__(self, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_features, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.weight.squeeze(-1)


class LinearNoBias(nn.Module):
    """Linear layer without built-in bias; bias is a separate BiasAsMatrix."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.t()


class MLP(nn.Module):
    """3-hidden-layer MLP, width 256.

    All weight matrices and bias matrices are stored as separate parameters
    so that the norm-based optimizer can treat them uniformly.
    """

    def __init__(self, in_features: int, out_features: int, task: str = "classification"):
        super().__init__()
        self.task = task
        widths = [in_features, 256, 256, 256, out_features]
        self.linears = nn.ModuleList()
        self.biases = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(len(widths) - 1):
            self.linears.append(LinearNoBias(widths[i], widths[i + 1]))
            self.biases.append(BiasAsMatrix(widths[i + 1]))
            if i < len(widths) - 2:
                self.norms.append(nn.LayerNorm(widths[i + 1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (lin, bias) in enumerate(zip(self.linears, self.biases)):
            x = lin(x)
            x = bias(x)
            if i < len(self.linears) - 1:
                x = self.norms[i](x)
                x = torch.relu(x)
        return x

    def all_weight_params(self):
        """Yield (layer_idx, param_name, param) for all weight/bias matrices."""
        for i, lin in enumerate(self.linears):
            yield i, f"W{i}", lin.weight
        for i, bias in enumerate(self.biases):
            yield i, f"b{i}", bias.weight
