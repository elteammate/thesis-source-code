import torch
import torch.nn as nn
from .base import Filter

def assign_parameter(module: nn.Module, name: str, tensor: torch.Tensor):
    """
    Assigns a tensor to a module as a replacement for an nn.Parameter.
    If it's already an nn.Parameter, we must delete it first so that we
    can set the attribute to a regular tensor (to preserve the graph).
    """
    parts = name.split('.')
    m = module
    for part in parts[:-1]:
        m = getattr(m, part)
    param_name = parts[-1]
    
    # If the attribute exists and is an nn.Parameter, delete it
    if hasattr(m, param_name):
        if isinstance(getattr(m, param_name), nn.Parameter):
            delattr(m, param_name)
    setattr(m, param_name, tensor)

class TrainableFilter(Filter, nn.Module):
    def __init__(self, history_size: int = 64, subspace_size: int = 10, hidden_size: int = 32, crop_ratio: float = 0.8):
        nn.Module.__init__(self)
        self.history_size = history_size
        self.subspace_size = subspace_size
        self.hidden_size = hidden_size
        self.crop_ratio = crop_ratio
        
        # We take H sequences of length K. We crop the SVD to only keep the top (crop_ratio * K) singular vectors
        # So the flattened shape fed to GRU will be: history_size * int(crop_ratio * subspace_size)
        self.gru_input_dim = int(history_size * int(crop_ratio * subspace_size))
        
        # Using GRUCell since we process it in one step, not as a length-H sequence
        self.gru = nn.GRUCell(input_size=self.gru_input_dim, hidden_size=hidden_size)
        self.out_vec = nn.Linear(hidden_size, subspace_size)
        
        # We process the GRU output and emit a scalar (for scaling the current gradient)
        self.out_sca = nn.Linear(hidden_size, 1)
        
        # Initialize with some noise instead of pure zeros for regularization
        nn.init.normal_(self.out_vec.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.out_vec.bias, mean=0.0, std=0.01)
        nn.init.normal_(self.out_sca.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.out_sca.bias, 1e-3)
        
        self.module_states = {}
        
        self.register_buffer('running_mean', torch.zeros(1))
        self.register_buffer('running_var', torch.ones(1))
        self.momentum = 0.9

    def reset(self):
        self.module_states = {}

    def detach_state(self, module):
        mod_id = id(module)
        if mod_id in self.module_states:
            state = self.module_states[mod_id]
            if state['history'] is not None:
                state['history'] = state['history'].detach()
                state['history'].requires_grad_(True)
            if state['gru_state'] is not None:
                state['gru_state'] = state['gru_state'].detach()
                state['gru_state'].requires_grad_(True)

    def step(self, module: nn.Module, meta_train: bool = False):
        """
        Args:
            module: The module to update
            meta_train: If True, we replace parameters with Tensors out-of-place 
                        so gradients can flow back into the filter.
        """
        mod_id = id(module)
        
        # On first step, we lazily discover the parameters and their structures
        if mod_id not in self.module_states:
            # Only consider parameters that require gradient initially
            param_names = [n for n, p in module.named_parameters(remove_duplicate=False) if p.requires_grad]
            self.module_states[mod_id] = {
                'param_names': param_names,
                'R': None,  # Will initialize lazily
                'history': None, # Will initialize lazily
                'gru_state': None, # GRU hidden state
                'shapes': [],
                'sizes': []
            }
            
        state = self.module_states[mod_id]
        
        # Retrieve the current parameter tensors iteratively
        params = []
        for name in state['param_names']:
            parts = name.split('.')
            m = module
            for part in parts[:-1]:
                m = getattr(m, part)
            params.append(getattr(m, parts[-1]))

        if not params:
            return

        # Gather gradients
        grads_list = []
        for p in params:
            if p.grad is None:
                # If grad is None, use zero gradient
                grads_list.append(torch.zeros_like(p).view(-1))
            else:
                grads_list.append(p.grad.view(-1))
                
        # If this is the first pass, save shapes and sizes
        if not state['shapes']:
            for p in params:
                state['shapes'].append(p.shape)
                state['sizes'].append(p.numel())
                
        g = torch.cat(grads_list)  # (D,)
        D = g.shape[0]
        K = self.subspace_size
        H = self.history_size
        device = g.device
        
        if state['R'] is None:
            # Lazily initialize Random Projection
            state['R'] = torch.randn(K, D, device=device) / (D ** 0.5)
            # Init history with small noise to prevent SVD degenerate singular value numerical instability during backward
            state['history'] = 1e-5 * torch.randn(K, H, device=device)
            
        # Update running stats
        if self.training:  # If the filter itself is training
            with torch.no_grad():
                batch_mean = g.mean()
                batch_var = g.var()
                self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * batch_mean
                self.running_var = self.momentum * self.running_var + (1 - self.momentum) * batch_var
                
        # Normalize the gradient block
        g_norm = (g - self.running_mean) / (torch.sqrt(self.running_var) + 1e-8)
        
        R = state['R']
        history = state['history']
        
        # Project into K-dim space
        p_proj = R @ g_norm
        
        # Roll history and insert
        new_history = torch.empty_like(history)
        new_history[:, :-1] = history[:, 1:].clone()
        new_history[:, -1] = p_proj
        
        # If meta_train is false, we can update in place
        if not meta_train:
            state['history'].copy_(new_history)
        else:
            state['history'] = new_history
            
        # SVD of K x H history: U is K x H
        # S is H, V is H x H (for reduced SVD)
        U, S, Vh = torch.linalg.svd(new_history, full_matrices=False)
        
        # Projections onto singular vectors: U^T History -> (H, H)
        # We crop the singular dimension
        crop_k = int(self.crop_ratio * K)
        
        # Instead of feeding H steps of size H sequence,
        # we flatten the whole projected structure and crop it:
        # Crop U to the top crop_k singular vectors: (crop_k, H)
        # U.T is (H, K) -> take top crop_k columns -> (crop_k, K)
        U_cropped = U[:, :crop_k]
        
        # Project history onto cropped singular basis: (crop_k, K) @ (K, H) -> (crop_k, H)
        proj = U_cropped.T @ new_history
        
        # Flattened shape: (1, crop_k * H)
        gru_in = proj.flatten().unsqueeze(0)
        
        # Determine current hidden state
        hx = state['gru_state']
        if hx is None:
            hx = torch.zeros(1, self.hidden_size, device=device)
            
        # Single GRUCell step
        gru_out = self.gru(gru_in, hx)
        
        if meta_train:
            # Detach to truncate BPTT
            state['gru_state'] = gru_out.detach()
        else:
            state['gru_state'] = gru_out.detach()
            
        v_sub = self.out_vec(gru_out).squeeze(0)  # (K,)
        alpha = self.out_sca(gru_out).squeeze(0)  # (1,)
        
        # Expand vector from subspace back to parameter space: R^T v_sub -> (D,)
        # Note: the instruction: "The resulting step should be equal to the expanded vector 
        # from the subspace back into parameter space plus the scalar times the gradient on the current step"
        step_vec = (R.T @ v_sub) + alpha * g
        
        # Bound the update step to prevent catastrophic divergence
        step_vec = torch.clamp(step_vec, -0.1, 0.1)
        
        # Update parameters
        idx = 0
        for i, name in enumerate(state['param_names']):
            numel = state['sizes'][i]
            shape = state['shapes'][i]
            p_update = step_vec[idx:idx+numel].view(shape)
            p_obj = params[i]
            
            if meta_train:
                # Out-of-place update to preserve computational graph
                new_p = p_obj - p_update
                # Retain grad so that `.grad` is populated in backward() calls dynamically during inner loops
                if new_p.requires_grad:
                    new_p.retain_grad()
                assign_parameter(module, name, new_p)
            else:
                # In-place update for normal use cases
                with torch.no_grad():
                    p_obj.data.sub_(p_update)
            idx += numel
