import typing
import torch
import torch.nn as nn
from torch.optim import Optimizer
import math
import optuna
from optimizers.base_optimizer import BaseOptimizer

class FilteredAdamOptimizer(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0, amsgrad=False,
                 filter_type='fourier', filter_window=32):
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay, amsgrad=amsgrad,
                        filter_type=filter_type, filter_window=filter_window)
        super().__init__(params, defaults)
        
        self.matrices = {}

    def _get_dct_matrix(self, n, device):
        key = ('dct', n, device)
        if key not in self.matrices:
            k = torch.arange(n, device=device).unsqueeze(1).float()
            i = torch.arange(n, device=device).unsqueeze(0).float()
            mat = torch.cos(math.pi * k * (2 * i + 1) / (2 * n))
            norm = torch.ones(n, 1, device=device) * math.sqrt(2/n)
            norm[0, 0] = math.sqrt(1/n)
            mat = mat * norm
            self.matrices[key] = mat
        return self.matrices[key]

    def _get_hadamard_matrix(self, n, device):
        key = ('hadamard', n, device)
        if key not in self.matrices:
            h_mat = torch.tensor([[1.]], device=device)
            curr_n = 1
            while curr_n < n:
                h_mat = torch.cat([torch.cat([h_mat, h_mat], dim=1), torch.cat([h_mat, -h_mat], dim=1)], dim=0)
                curr_n *= 2
            h_mat = h_mat / math.sqrt(n)
            seq = []
            for r in range(n):
                row_u = h_mat[r]
                s = torch.sum(torch.abs(row_u[:-1] - row_u[1:]) > 1e-6).item()
                seq.append((s, r))
            seq.sort()
            perm = [x[1] for x in seq]
            h_mat = h_mat[perm]
            self.matrices[key] = h_mat
        return self.matrices[key]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            filter_type = group['filter_type']
            w_window = group['filter_window']
            beta1, beta2 = group['betas']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['history'] = torch.zeros((w_window, *p.shape), dtype=p.dtype, device=p.device)
                    if group['amsgrad']:
                        state['max_exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                if group['amsgrad']:
                    max_exp_avg_sq = state['max_exp_avg_sq']

                state['step'] += 1

                history = state['history']
                history[:-1] = history[1:].clone()
                history[-1] = grad

                if state['step'] == 1:
                     history[:] = grad.unsqueeze(0)

                flat_history = history.reshape(w_window, -1)

                if filter_type == 'fourier':
                    coeffs = torch.fft.rfft(flat_history, dim=0)
                    keep = (w_window // 2 + 1) // 2 + 1 
                    coeffs[keep:] = 0
                    filtered_flat = torch.fft.irfft(coeffs, n=w_window, dim=0)

                elif filter_type == 'dct':
                    m_mat = self._get_dct_matrix(w_window, p.device)
                    coeffs = torch.matmul(m_mat, flat_history)
                    keep = w_window // 2
                    coeffs[keep:] = 0
                    filtered_flat = torch.matmul(m_mat.t(), coeffs)

                elif filter_type == 'hadamard':
                    m_mat = self._get_hadamard_matrix(w_window, p.device)
                    coeffs = torch.matmul(m_mat, flat_history)
                    keep = w_window // 2
                    coeffs[keep:] = 0
                    filtered_flat = torch.matmul(m_mat.t(), coeffs)

                else:
                    filtered_flat = flat_history

                filtered_g = filtered_flat[-1].reshape(p.shape)

                if group['weight_decay'] != 0:
                    filtered_g = filtered_g.add(p, alpha=group['weight_decay'])

                exp_avg.mul_(beta1).add_(filtered_g, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(filtered_g, filtered_g, value=1 - beta2)

                if group['amsgrad']:
                    torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                    denom = max_exp_avg_sq.sqrt().add_(group['eps'])
                else:
                    denom = exp_avg_sq.sqrt().add_(group['eps'])

                step_size = group['lr'] * math.sqrt(1 - beta2 ** state['step']) / (1 - beta1 ** state['step'])

                p.data.addcdiv_(exp_avg, denom, value=-step_size)

        return loss

class FourierAdam(BaseOptimizer):
    def get_optim(self, hp: dict[str, typing.Any], model: nn.Module) -> torch.optim.Optimizer:
        return FilteredAdamOptimizer(
            model.parameters(),
            lr=hp["lr"],
            betas=(hp["beta1"], hp["beta2"]),
            filter_type='fourier',
            filter_window=32
        )

    def hyperparameters(self, trial: optuna.Trial) -> dict[str, typing.Any]:
        return {
            "lr": trial.suggest_loguniform("lr", 1e-6, 1e-1),
            "beta1": 1 - trial.suggest_loguniform("beta1", 1e-6, 0.5),
            "beta2": 1 - trial.suggest_loguniform("beta2", 1e-6, 0.5),
        }

class DCTAdam(BaseOptimizer):
    def get_optim(self, hp: dict[str, typing.Any], model: nn.Module) -> torch.optim.Optimizer:
        return FilteredAdamOptimizer(
            model.parameters(),
            lr=hp["lr"],
            betas=(hp["beta1"], hp["beta2"]),
            filter_type='dct',
            filter_window=32
        )

    def hyperparameters(self, trial: optuna.Trial) -> dict[str, typing.Any]:
        return {
            "lr": trial.suggest_loguniform("lr", 1e-6, 1e-1),
            "beta1": 1 - trial.suggest_loguniform("beta1", 1e-6, 0.5),
            "beta2": 1 - trial.suggest_loguniform("beta2", 1e-6, 0.5),
        }

class HadamardAdam(BaseOptimizer):
    def get_optim(self, hp: dict[str, typing.Any], model: nn.Module) -> torch.optim.Optimizer:
        return FilteredAdamOptimizer(
            model.parameters(),
            lr=hp["lr"],
            betas=(hp["beta1"], hp["beta2"]),
            filter_type='hadamard',
            filter_window=32
        )

    def hyperparameters(self, trial: optuna.Trial) -> dict[str, typing.Any]:
        return {
            "lr": trial.suggest_loguniform("lr", 1e-6, 1e-1),
            "beta1": 1 - trial.suggest_loguniform("beta1", 1e-6, 0.5),
            "beta2": 1 - trial.suggest_loguniform("beta2", 1e-6, 0.5),
        }
