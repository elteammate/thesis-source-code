from prelude import *
from problems.base_problem import BaseProblem, ModelBenchmark
from utils import Recorder

class XorProblem(BaseProblem):
    def __init__(self, dims: int) -> None:
        super().__init__()
        self.dims = dims

    def __str__(self):
        return f"XorProblem(dims={self.dims})"

    def load(self):
        pass

    def unload(self):
        pass

    def get_models(self) -> list[ModelBenchmark]:
        class MLP(nn.Module):
            def __init__(self, dims: int, hidden: int, layers: int) -> None:
                super().__init__()
                mods = []
                in_d = dims
                for _ in range(layers):
                    mods.append(nn.Linear(in_d, hidden))
                    mods.append(nn.ReLU())
                    in_d = hidden
                mods.append(nn.Linear(in_d, 1))
                self.net = nn.Sequential(*mods)

            def forward(self, x):
                return self.net(x)

        return [
            ModelBenchmark(lambda: MLP(self.dims, 8, 1), 1000, "MLP_1layer"),
            ModelBenchmark(lambda: MLP(self.dims, 16, 2), 1000, "MLP_2layer"),
            ModelBenchmark(lambda: MLP(self.dims, 32, 3), 1000, "MLP_3layer"),
        ]

    def train(self, model, optim: torch.optim.Optimizer, recorder: Recorder):
        batch_size = 64
        device = next(model.parameters()).device
        while True:
            x = torch.randint(0, 2, (batch_size, self.dims), device=device).float()
            y = x.sum(dim=1, keepdim=True) % 2

            y_pred = model(x)
            loss = F.binary_cross_entropy_with_logits(y_pred, y)

            recorder.record("loss", loss)
            loss.backward()
            yield loss
            optim.step()
            optim.zero_grad()

    @torch.no_grad()
    def test(self, model, recorder: Recorder) -> torch.Tensor:
        device = next(model.parameters()).device
        x = torch.randint(0, 2, (1024, self.dims), device=device).float()
        y = x.sum(dim=1, keepdim=True) % 2
        y_pred = model(x)
        loss = F.binary_cross_entropy_with_logits(y_pred, y)
        return loss
