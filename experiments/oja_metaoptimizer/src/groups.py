from dataclasses import dataclass, field
from typing import List, Optional
import torch
import torch.nn as nn


@dataclass
class GradientGroup:
    kind: str          # "linear", "conv", "norm"
    param_keys: List[str]
    num_vectors: int
    vec_dim: int
    has_bias: bool
    # Persistent state, initialized by initialize_all_persistent_state
    M: Optional[torch.Tensor] = field(default=None, repr=False)
    Mom: Optional[torch.Tensor] = field(default=None, repr=False)
    V: Optional[torch.Tensor] = field(default=None, repr=False)
    H_proj: object = field(default=None, repr=False)
    H_step: object = field(default=None, repr=False)


def build_gradient_groups(model) -> List[GradientGroup]:
    """Build gradient groups from model's named modules."""
    groups = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            has_bias = module.bias is not None
            keys = [f"{name}.weight"]
            if has_bias:
                keys.append(f"{name}.bias")
            groups.append(GradientGroup(
                kind="linear",
                param_keys=keys,
                num_vectors=module.out_features,
                vec_dim=module.in_features + (1 if has_bias else 0),
                has_bias=has_bias,
            ))
        elif isinstance(module, nn.Conv2d):
            has_bias = module.bias is not None
            fan_in = module.weight.shape[1:].numel()  # C_in * kH * kW
            keys = [f"{name}.weight"]
            if has_bias:
                keys.append(f"{name}.bias")
            groups.append(GradientGroup(
                kind="conv",
                param_keys=keys,
                num_vectors=module.out_channels,
                vec_dim=fan_in + (1 if has_bias else 0),
                has_bias=has_bias,
            ))
        elif isinstance(module, nn.BatchNorm2d) and module.affine:
            # Two separate groups: one for weight, one for bias
            groups.append(GradientGroup(
                kind="norm",
                param_keys=[f"{name}.weight"],
                num_vectors=1,
                vec_dim=module.num_features,
                has_bias=False,
            ))
            groups.append(GradientGroup(
                kind="norm",
                param_keys=[f"{name}.bias"],
                num_vectors=1,
                vec_dim=module.num_features,
                has_bias=False,
            ))
    return groups


def extract_gradient_vectors(group: GradientGroup, grads_dict: dict) -> torch.Tensor:
    """
    Extract gradient vectors from grads_dict for this group.
    Returns tensor of shape (num_vectors, vec_dim).
    """
    device = group.M.device

    if group.kind == "linear":
        key_w = group.param_keys[0]
        W_grad = grads_dict.get(key_w)
        if W_grad is None:
            W_grad = torch.zeros(group.num_vectors, group.vec_dim - (1 if group.has_bias else 0), device=device)
        vecs = W_grad  # (out_features, in_features)
        if group.has_bias:
            key_b = group.param_keys[1]
            b_grad = grads_dict.get(key_b)
            if b_grad is None:
                b_grad = torch.zeros(group.num_vectors, device=device)
            vecs = torch.cat([vecs, b_grad.unsqueeze(1)], dim=1)  # (out, in+1)
        return vecs  # (num_vectors, vec_dim)

    elif group.kind == "conv":
        key_w = group.param_keys[0]
        W_grad = grads_dict.get(key_w)
        if W_grad is None:
            fan_in = group.vec_dim - (1 if group.has_bias else 0)
            W_grad = torch.zeros(group.num_vectors, fan_in, device=device)
            if group.has_bias:
                b_grad = torch.zeros(group.num_vectors, device=device)
                return torch.cat([W_grad, b_grad.unsqueeze(1)], dim=1)
            return W_grad
        vecs = W_grad.flatten(start_dim=1)  # (out_channels, fan_in)
        if group.has_bias:
            key_b = group.param_keys[1]
            b_grad = grads_dict.get(key_b)
            if b_grad is None:
                b_grad = torch.zeros(group.num_vectors, device=device)
            vecs = torch.cat([vecs, b_grad.unsqueeze(1)], dim=1)  # (out, fan_in+1)
        return vecs  # (num_vectors, vec_dim)

    elif group.kind == "norm":
        key = group.param_keys[0]
        g = grads_dict.get(key)
        if g is None:
            return torch.zeros(1, group.vec_dim, device=device)
        return g.unsqueeze(0)  # (1, num_features)

    else:
        raise ValueError(f"Unknown group kind: {group.kind}")


def write_updates_to_params(group: GradientGroup, updates: torch.Tensor,
                            params_dict: dict, meta_training: bool = False):
    """
    Apply updates (num_vectors, vec_dim) to params_dict.
    meta_training=True: differentiable update (params_dict[key] = params_dict[key] - update)
    meta_training=False: in-place update (params_dict[key].data -= update)
    """
    if group.kind == "linear":
        key_w = group.param_keys[0]
        if group.has_bias:
            W_update = updates[:, :-1]   # (num_vectors, in_features)
            b_update = updates[:, -1]    # (num_vectors,)
        else:
            W_update = updates

        if meta_training:
            params_dict[key_w] = params_dict[key_w] - W_update
        else:
            params_dict[key_w].data -= W_update.detach()

        if group.has_bias:
            key_b = group.param_keys[1]
            if meta_training:
                params_dict[key_b] = params_dict[key_b] - b_update
            else:
                params_dict[key_b].data -= b_update.detach()

    elif group.kind == "conv":
        key_w = group.param_keys[0]
        weight = params_dict[key_w]
        fan_in = weight.shape[1:].numel()

        if group.has_bias:
            W_update_flat = updates[:, :fan_in]
            b_update = updates[:, -1]
        else:
            W_update_flat = updates

        W_update = W_update_flat.reshape(weight.shape)

        if meta_training:
            params_dict[key_w] = params_dict[key_w] - W_update
        else:
            params_dict[key_w].data -= W_update.detach()

        if group.has_bias:
            key_b = group.param_keys[1]
            if meta_training:
                params_dict[key_b] = params_dict[key_b] - b_update
            else:
                params_dict[key_b].data -= b_update.detach()

    elif group.kind == "norm":
        key = group.param_keys[0]
        param_update = updates.squeeze(0)  # (num_features,)

        if meta_training:
            params_dict[key] = params_dict[key] - param_update
        else:
            params_dict[key].data -= param_update.detach()

    else:
        raise ValueError(f"Unknown group kind: {group.kind}")
