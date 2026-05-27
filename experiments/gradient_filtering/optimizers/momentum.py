import typing

import optuna
import torch
from torch import nn

from optimizers.base_optimizer import BaseOptimizer


class Momentum(BaseOptimizer):
    def get_optim(self, hp: dict[str, typing.Any], model: nn.Module) -> torch.optim.Optimizer:
        return torch.optim.SGD(
            model.parameters(),
            lr=hp["lr"],
            momentum=hp["beta"],
        )

    def hyperparameters(self, trial: optuna.Trial) -> dict[str, typing.Any]:
        return {
            "lr": trial.suggest_loguniform("lr", 1e-6, 1e-1),
            "beta": 1 - trial.suggest_loguniform("beta", 1e-6, 0.5),
        }
