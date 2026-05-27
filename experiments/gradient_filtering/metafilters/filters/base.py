import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class Filter(ABC):
    """
    Abstract base class for all optimization filters.
    A filter processes how to do gradient descent on a single parameter tensor or parameter group.
    """
    
    @abstractmethod
    def step(self, module: nn.Module, **kwargs):
        """
        Updates the parameters of the given module based on their gradients.
        
        Args:
            module: The neural network module whose parameters should be updated.
            **kwargs: Extra arguments for the optimizer.
        """
        pass
        
    def reset(self):
        """
        Resets any internal state of the filter.
        """
        pass
