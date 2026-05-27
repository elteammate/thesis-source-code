import torch
import torch.nn as nn
from .base import Filter
import math

class SGDFilter(Filter):
    def __init__(self, lr: float = 0.01):
        self.lr = lr

    def step(self, module: nn.Module, **kwargs):
        with torch.no_grad():
            for p in module.parameters():
                if p.grad is not None:
                    p.data.add_(p.grad, alpha=-self.lr)


class AdamFilter(Filter):
    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.state = {}

    def step(self, module: nn.Module, **kwargs):
        with torch.no_grad():
            for p in module.parameters():
                if p.grad is None:
                    continue
                
                if id(p) not in self.state:
                    self.state[id(p)] = {
                        'step': 0,
                        'exp_avg': torch.zeros_like(p.data),
                        'exp_avg_sq': torch.zeros_like(p.data)
                    }
                
                state = self.state[id(p)]
                state['step'] += 1
                
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = self.beta1, self.beta2
                
                exp_avg.mul_(beta1).add_(p.grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
                
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(self.eps)
                step_size = self.lr / bias_correction1
                
                p.data.addcdiv_(exp_avg, denom, value=-step_size)

    def reset(self):
        self.state = {}
