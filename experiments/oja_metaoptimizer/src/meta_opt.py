import torch
import torch.nn as nn
from .features import compute_features_batched, get_transformer_input_batched
from .groups import extract_gradient_vectors, write_updates_to_params

WARMUP_STEPS = 100


def all_transformer_parameters(transformers):
    """Return a flat list of all parameters across all transformers."""
    params = []
    for t in transformers.values():
        params.extend(t.parameters())
    return params


def compute_and_apply_updates(group, transformer, params_dict, step_t,
                               noise_scale=0.0, meta_training=False):
    """
    Compute parameter updates via transformer and apply them.

    During warmup: use simple momentum-based update (no transformer).
    After warmup: use transformer to predict updates in low-dim subspace.

    group: GradientGroup with persistent state
    transformer: GRUTransformer
    params_dict: dict mapping param_name -> tensor
    step_t: current step (1-indexed)
    noise_scale: scale for exploration noise (during meta-training)
    meta_training: if True, apply updates differentiably
    """
    n = group.num_vectors
    device = group.Mom.device

    if step_t <= WARMUP_STEPS:
        updates = 0.01 * group.Mom
        u_norms = updates.norm(dim=1, keepdim=True)
        updates = updates * torch.clamp(1.0 / (u_norms + 1e-8), max=1.0)
        group.H_step.append(torch.zeros(n, 5, device=device))
        write_updates_to_params(group, updates.detach(), params_dict, meta_training=False)
        return

    # Build transformer input: (n, 64, 10), fully detached
    X = get_transformer_input_batched(group)

    # Forward through transformer: (n, 5), differentiable through transformer params
    delta = transformer(X).clamp(-3.0, 3.0)

    # Build basis coefficients from momentum buffer (detached state)
    M_hat = group.M / (group.M.norm(dim=1, keepdim=True) + 1e-8)
    b = torch.zeros(n, 5, device=device)
    b[:, 0] = (M_hat * group.Mom).sum(dim=1)    # mean-direction component
    b[:, 1:5] = group.Mom @ group.V              # (n, 4) subspace components

    # s = state-derived baseline (detached) + transformer delta (differentiable)
    s = b.detach() + delta

    # Optional exploration noise during meta-training
    if noise_scale > 0:
        noise = torch.randn_like(s) * noise_scale * s.detach().abs().mean(dim=1, keepdim=True)
        s = s + noise

    # Reconstruct update in parameter space: (n, d)
    # Updates = s0 * mean_direction + [s1..s4] @ V.T
    M_hat_d = M_hat.detach()
    V_d = group.V.detach()
    updates = s[:, 0:1] * M_hat_d + s[:, 1:5] @ V_d.T  # (n, d)

    # Clip per-vector update norms to prevent explosion
    update_norms = updates.detach().norm(dim=1, keepdim=True)
    max_update_norm = 0.1
    scale = torch.clamp(max_update_norm / (update_norms + 1e-8), max=1.0)
    updates = updates * scale

    # Record step features for next timestep's history
    group.H_step.append(s.detach())

    write_updates_to_params(group, updates, params_dict, meta_training=meta_training)


def meta_optimizer_step(model, loss_fn, batch, groups, transformers, params_dict, step_t,
                         meta_training=False, noise_scale=0.0):
    """
    Perform one step of the meta-optimizer.

    During meta_training=True:
        - Uses functional_call for differentiable forward pass
        - params_dict is updated differentiably (params_dict[key] = params_dict[key] - update)
        - Returns the inner loss (before update) as a tensor

    During meta_training=False (evaluation):
        - Uses model forward pass directly
        - params_dict values are model parameters, updated in-place via .data
        - Returns loss.item()
    """
    inputs, targets = batch
    # Determine device from params
    device = next(iter(params_dict.values())).device
    inputs = inputs.to(device)
    targets = targets.to(device)

    if meta_training:
        from torch.func import functional_call

        # Forward pass using current params (need requires_grad for inner grad computation)
        params_req_grad = {k: v.detach().requires_grad_(True) for k, v in params_dict.items()}
        predictions = functional_call(model, params_req_grad, inputs)
        inner_loss = loss_fn(predictions, targets)

        # Compute inner gradients (no meta-graph needed here)
        inner_grads_list = torch.autograd.grad(
            inner_loss, list(params_req_grad.values()),
            create_graph=False, allow_unused=True
        )
        grads_dict = {}
        for (name, _), g in zip(params_req_grad.items(), inner_grads_list):
            grads_dict[name] = g if g is not None else torch.zeros_like(params_req_grad[name])

        # Update features state (always detached)
        for group in groups:
            G = extract_gradient_vectors(group, grads_dict)
            compute_features_batched(group, G, step_t)

        # Compute and apply updates via transformer (differentiable)
        for group in groups:
            transformer = transformers[group.kind]
            compute_and_apply_updates(group, transformer, params_dict, step_t,
                                      noise_scale, meta_training=True)

        return inner_loss

    else:
        # Standard (non-differentiable) evaluation mode
        predictions = model(inputs)
        loss = loss_fn(predictions, targets)
        loss.backward()

        grads_dict = {
            name: p.grad
            for name, p in model.named_parameters()
            if p.grad is not None
        }

        for group in groups:
            G = extract_gradient_vectors(group, grads_dict)
            compute_features_batched(group, G, step_t)
            transformer = transformers[group.kind]
            compute_and_apply_updates(group, transformer, params_dict, step_t,
                                      noise_scale, meta_training=False)

        model.zero_grad()
        return loss.item()
