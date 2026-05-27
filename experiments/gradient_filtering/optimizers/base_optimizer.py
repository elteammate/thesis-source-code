import abc
import typing
import optuna
from prelude import *


class BaseOptimizer(abc.ABC):
    @abc.abstractmethod
    def get_optim(self, hp: dict[str, typing.Any], model: nn.Module) -> torch.optim.Optimizer:
        ...

    @abc.abstractmethod
    def hyperparameters(self, trial: optuna.Trial) -> dict[str, typing.Any]:
        ...
