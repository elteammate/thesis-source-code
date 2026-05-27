from prelude import *
from problems.base_problem import BaseProblem, ModelTarget, ModelBenchmark
from utils import Recorder


class SimpleLinearRegression(BaseProblem):
    def __init__(self, dims: int) -> None:
        super().__init__()
        self.dims = dims
        self.coefs = (torch.rand(dims) * 2 - 1) / math.sqrt(dims)
        self.coefs += torch.sign(self.coefs)
        self.bias = torch.randn(1) / math.sqrt(dims)

    def __str__(self):
        return f"SimpleLinearRegression(dims={self.dims})"

    def load(self):
        pass

    def unload(self):
        pass

    def get_models(self) -> list[ModelTarget | ModelBenchmark]:
        class LinearModel(nn.Module):
            def __init__(self, dims: int) -> None:
                super().__init__()
                self.linear = nn.Linear(dims, 1)

            def forward(self, x):
                return self.linear(x)

        class Overfit(nn.Module):
            def __init__(self, dims: int, hidden: int = 4) -> None:
                super().__init__()
                self.linear1 = nn.Linear(dims, hidden)
                self.linear2 = nn.Linear(hidden, 1)

            def forward(self, x):
                x = F.tanh(self.linear1(x))
                return self.linear2(x)

        class WithDropout(nn.Module):
            def __init__(self, dims: int, hidden: int = 16) -> None:
                super().__init__()
                self.linear1 = nn.Linear(dims, hidden)
                self.dropout = nn.Dropout(0.5)
                self.linear2 = nn.Linear(hidden, 1)

            def forward(self, x):
                x = self.linear1(x)
                x = self.dropout(x)
                x = F.tanh(x)
                return self.linear2(x)

        class WithBatchNorm(nn.Module):
            def __init__(self, dims: int, hidden: int = 16) -> None:
                super().__init__()
                self.linear1 = nn.Linear(dims, hidden)
                self.bn = nn.BatchNorm1d(hidden)
                self.linear2 = nn.Linear(hidden, 1)

            def forward(self, x):
                x = self.linear1(x)
                x = self.bn(x)
                x = F.tanh(x)
                return self.linear2(x)

        return [
            ModelTarget(lambda: LinearModel(self.dims), 1e-2, 10 ** 4, LinearModel.__name__),
            ModelTarget(lambda: Overfit(self.dims), 1e-1, 10 ** 4, Overfit.__name__),
            ModelTarget(lambda: WithDropout(self.dims), 1e-1, 10 ** 4, WithDropout.__name__),
            ModelTarget(lambda: WithBatchNorm(self.dims), 1e-1, 10 ** 4, WithBatchNorm.__name__),
            ModelBenchmark(lambda: LinearModel(self.dims), 128, LinearModel.__name__),
            ModelBenchmark(lambda: Overfit(self.dims), 128, Overfit.__name__),
            ModelBenchmark(lambda: WithDropout(self.dims), 128, WithDropout.__name__),
            ModelBenchmark(lambda: WithBatchNorm(self.dims), 128, WithBatchNorm.__name__),
        ]

    def train(self, model, optim: torch.optim.Optimizer, recorder: Recorder):
        device = next(model.parameters()).device
        self.coefs = self.coefs.to(device)
        self.bias = self.bias.to(device)
        while True:
            samples = torch.randn(32, self.dims, device=device)
            y = samples * self.coefs.view(1, -1) + self.bias
            y_pred = model(samples)
            loss = F.mse_loss(y_pred, y)
            recorder.record("loss", loss)
            loss.backward()
            yield loss
            optim.step()
            optim.zero_grad()

    @torch.no_grad()
    def test(self, model, recorder: Recorder) -> torch.Tensor:
        device = next(model.parameters()).device
        self.coefs = self.coefs.to(device)
        self.bias = self.bias.to(device)
        samples = torch.randn(1024, self.dims, device=device)
        y = samples * self.coefs.view(1, -1) + self.bias
        y_pred = model(samples)
        loss = F.mse_loss(y_pred, y)
        return loss
