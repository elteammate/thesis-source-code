from prelude import *
from problems.base_problem import BaseProblem, ModelBenchmark
from utils import Recorder

class MnistProblem(BaseProblem):
    def __init__(self) -> None:
        super().__init__()
        self.train_loader = None
        self.test_loader = None

    def __str__(self):
        return "MnistProblem"

    def load(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST('./data', train=False, transform=transform)
        self.train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    def unload(self):
        self.train_loader = None
        self.test_loader = None

    def get_models(self) -> list[ModelBenchmark]:
        class MLP(nn.Module):
            def __init__(self, layers: int, hidden: int = 128) -> None:
                super().__init__()
                self.flatten = nn.Flatten()
                mods = []
                in_d = 28 * 28
                for _ in range(layers):
                    mods.append(nn.Linear(in_d, hidden))
                    mods.append(nn.ReLU())
                    in_d = hidden
                mods.append(nn.Linear(in_d, 10))
                self.net = nn.Sequential(*mods)

            def forward(self, x):
                x = self.flatten(x)
                return self.net(x)

        class CNN(nn.Module):
            def __init__(self, layers: int) -> None:
                super().__init__()
                mods = []
                in_c = 1
                for i in range(layers):
                    out_c = 16 * (2 ** i)
                    mods.append(nn.Conv2d(in_c, out_c, 3, 1, 1))
                    mods.append(nn.ReLU())
                    mods.append(nn.MaxPool2d(2))
                    in_c = out_c
                self.features = nn.Sequential(*mods)

                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.classifier = nn.Linear(in_c, 10)

            def forward(self, x):
                x = self.features(x)
                x = self.avgpool(x)
                x = torch.flatten(x, 1)
                return self.classifier(x)

        return [
            ModelBenchmark(lambda: MLP(2), 100, "MLP_2layer"),
            ModelBenchmark(lambda: MLP(5), 100, "MLP_5layer"),
            ModelBenchmark(lambda: CNN(2), 100, "CNN_2layer"),
            ModelBenchmark(lambda: CNN(4), 100, "CNN_4layer"),
        ]

    def train(self, model, optim: torch.optim.Optimizer, recorder: Recorder):
        device = next(model.parameters()).device
        while True:
            for data, target in self.train_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = F.cross_entropy(output, target)
                
                recorder.record("loss", loss)
                loss.backward()
                yield loss
                optim.step()
                optim.zero_grad()

    @torch.no_grad()
    def test(self, model, recorder: Recorder) -> torch.Tensor:
        device = next(model.parameters()).device
        model.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                test_loss += F.cross_entropy(output, target, reduction='sum').item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(self.test_loader.dataset)
        model.train()
        return torch.tensor(test_loss)
