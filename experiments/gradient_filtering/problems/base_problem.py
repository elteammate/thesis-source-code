import abc
import typing
from prelude import *
from dataclasses import dataclass

from utils import Recorder


D = typing.TypeVar("D")


@dataclass
class ModelTarget:
    model: typing.Callable[[], nn.Module]
    target_loss: float
    max_steps: int
    name: str

@dataclass
class ModelBenchmark:
    model: typing.Callable[[], nn.Module]
    epoches: int
    name: str

class BaseProblem(abc.ABC):
    @abc.abstractmethod
    def load(self):
        ...

    @abc.abstractmethod
    def unload(self):
        ...

    @abc.abstractmethod
    def get_models(self) -> list[ModelTarget | ModelBenchmark]:
        ...

    def init_model(self, model):
        pass

    @abc.abstractmethod
    def train(self, model, optim: torch.optim.Optimizer, recorder: Recorder) -> typing.Generator[torch.Tensor]:
        ...

    @abc.abstractmethod
    def test(self, model, recorder: Recorder) -> torch.Tensor:
        ...
