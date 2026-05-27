import torch
import torch.nn as nn
from typing import Dict, Any

class MetaOptimizer:
    def __init__(self, module: nn.Module, module_to_filter: Dict[nn.Module, Any]):
        """
        MetaOptimizer for applying different filters (optimizers) to different modules.
        
        Args:
            module: The entire module to be optimized.
            module_to_filter: A mapping from sub-modules to Filter instances.
        """
        self.module = module
        self.module_to_filter = module_to_filter

    def zero_grad(self):
        """Zeroes out the gradients of all parameters in the module."""
        for param in self.module.parameters():
            if param.grad is not None:
                param.grad.detach_()
                param.grad.zero_()
        
    def step(self, **kwargs):
        """
        Performs a single optimization step by applying the corresponding filter
        to each sub-module.
        """
        for mod, filt in self.module_to_filter.items():
            filt.step(mod, **kwargs)

    def detach_state(self):
        """
        Detaches internal states of the filters from the current computation graph
        to truncate backpropagation through time (BPTT).
        """
        for mod, filt in self.module_to_filter.items():
            if hasattr(filt, 'detach_state'):
                filt.detach_state(mod)
            
    def state_dict(self):
        return {id(mod): filt.state_dict() for mod, filt in self.module_to_filter.items() if hasattr(filt, "state_dict")}
        
    def load_state_dict(self, state_dict):
        for mod, filt in self.module_to_filter.items():
            if id(mod) in state_dict and hasattr(filt, "load_state_dict"):
                filt.load_state_dict(state_dict[id(mod)])
