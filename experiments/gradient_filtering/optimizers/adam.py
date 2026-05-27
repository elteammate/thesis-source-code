import typing

import optuna
import torch
from torch import nn

from optimizers.base_optimizer import BaseOptimizer


class Adam(BaseOptimizer):
    def get_optim(self, hp: dict[str, typing.Any], model: nn.Module) -> torch.optim.Optimizer:
        return torch.optim.Adam(
            model.parameters(),
            lr=hp["lr"],
            betas=(hp["beta1"], hp["beta2"]),
        )

    def hyperparameters(self, trial: optuna.Trial) -> dict[str, typing.Any]:
        return {
            "lr": trial.suggest_loguniform("lr", 1e-6, 1e-1),
            "beta1": 1 - trial.suggest_loguniform("beta1", 1e-6, 0.5),
            "beta2": 1 - trial.suggest_loguniform("beta2", 1e-6, 0.5),
        }
