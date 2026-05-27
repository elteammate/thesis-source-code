from prelude import *
from problems.base_problem import BaseProblem, ModelBenchmark
from utils import Recorder

class CifarProblem(BaseProblem):
    def __init__(self) -> None:
        super().__init__()
        self.train_loader = None
        self.test_loader = None

    def __str__(self):
        return "CifarProblem"

    def load(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10('./data', train=False, transform=transform)
        self.train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    def unload(self):
        self.train_loader = None
        self.test_loader = None

    def get_models(self) -> list[ModelBenchmark]:
        class SimpleResNet(nn.Module):
            def __init__(self, num_blocks: list[int]) -> None:
                super().__init__()
                self.in_planes = 64
                self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(64)
                self.layer1 = self._make_layer(64, num_blocks[0], stride=1)
                self.layer2 = self._make_layer(128, num_blocks[1], stride=2)
                self.layer3 = self._make_layer(256, num_blocks[2], stride=2)
                self.linear = nn.Linear(256, 10)

            def _make_layer(self, planes, num_blocks, stride):
                strides = [stride] + [1]*(num_blocks-1)
                layers = []
                for stride in strides:
                    layers.append(self.BasicBlock(self.in_planes, planes, stride))
                    self.in_planes = planes
                return nn.Sequential(*layers)

            class BasicBlock(nn.Module):
                def __init__(self, in_planes, planes, stride=1):
                    super().__init__()
                    self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
                    self.bn1 = nn.BatchNorm2d(planes)
                    self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
                    self.bn2 = nn.BatchNorm2d(planes)

                    self.shortcut = nn.Sequential()
                    if stride != 1 or in_planes != planes:
                        self.shortcut = nn.Sequential(
                            nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                            nn.BatchNorm2d(planes)
                        )

                def forward(self, x):
                    out = F.relu(self.bn1(self.conv1(x)))
                    out = self.bn2(self.conv2(out))
                    out += self.shortcut(x)
                    out = F.relu(out)
                    return out

            def forward(self, x):
                out = F.relu(self.bn1(self.conv1(x)))
                out = self.layer1(out)
                out = self.layer2(out)
                out = self.layer3(out)
                out = F.avg_pool2d(out, 8)
                out = out.view(out.size(0), -1)
                out = self.linear(out)
                return out

        return [
            ModelBenchmark(lambda: SimpleResNet([2, 2, 2]), 5, "ResNet_Small"),
            ModelBenchmark(lambda: SimpleResNet([1, 1, 1]), 5, "ResNet_Tiny"),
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
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                test_loss += F.cross_entropy(output, target, reduction='sum').item()

        test_loss /= len(self.test_loader.dataset)
        model.train()
        return torch.tensor(test_loss)
