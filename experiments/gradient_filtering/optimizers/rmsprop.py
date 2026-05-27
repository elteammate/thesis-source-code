import typing

import optuna
import torch
from torch import nn

from optimizers.base_optimizer import BaseOptimizer


class RMSProp(BaseOptimizer):
    def get_optim(self, hp: dict[str, typing.Any], model: nn.Module) -> torch.optim.Optimizer:
        return torch.optim.RMSprop(
            model.parameters(),
            lr=hp["lr"],
            alpha=hp["alpha"],
            momentum=hp["momentum"],
        )

    def hyperparameters(self, trial: optuna.Trial) -> dict[str, typing.Any]:
        return {
            "lr": trial.suggest_loguniform("lr", 1e-6, 1e-1),
            "alpha": trial.suggest_uniform("alpha", 0.8, 0.99),
            "momentum": trial.suggest_uniform("momentum", 0.0, 0.9),
        }
