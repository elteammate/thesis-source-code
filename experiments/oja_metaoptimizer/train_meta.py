#!/usr/bin/env python3
"""
Meta-training script: 500 episodes on CIFAR-10.

Each episode:
  - Creates a fresh SimpleCNN
  - Runs N inner steps using the meta-optimizer (transformer-based)
  - Accumulates weighted loss L_meta = sum_t (t/N) * loss_t
  - Backpropagates through transformer params and updates them

The inner loop uses truncated BPTT: params are detached after each step,
so each loss_t only backpropagates through the transformer output at step t-1.
"""

import os
import json
import time
import argparse

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.func import functional_call

from src.model import SimpleCNN
from src.groups import build_gradient_groups, extract_gradient_vectors
from src.transformer import GRUTransformer
from src.features import initialize_all_persistent_state, compute_features_batched
from src.meta_opt import all_transformer_parameters, WARMUP_STEPS, compute_and_apply_updates
from src.data import get_cifar10_loader

os.makedirs('checkpoints', exist_ok=True)
os.makedirs('logs', exist_ok=True)


def meta_train(num_episodes: int = 500, N: int = 500, eps_start: float = 0.1,
               device: str = 'cuda'):
    """
    Main meta-training loop.

    num_episodes: number of meta-training episodes
    N: number of inner steps per episode
    eps_start: initial exploration noise scale (decays to 0)
    device: torch device string
    """
    # Shared transformers (one per group kind)
    transformers = {
        "linear": GRUTransformer(input_dim=10, output_dim=5, hidden_dim=64, num_heads=4).to(device),
        "conv":   GRUTransformer(input_dim=10, output_dim=5, hidden_dim=64, num_heads=4).to(device),
        "norm":   GRUTransformer(input_dim=10, output_dim=5, hidden_dim=64, num_heads=4).to(device),
    }

    meta_opt = Adam(all_transformer_parameters(transformers), lr=3e-4)
    meta_sched = CosineAnnealingLR(meta_opt, T_max=num_episodes)
    loss_fn = nn.CrossEntropyLoss()

    log_file = open('logs/meta_training.jsonl', 'w')

    for episode in range(num_episodes):
        ep_start = time.time()

        # Fresh inner model (used for structure only in meta_training mode)
        model = SimpleCNN(num_classes=10).to(device)
        model.train()
        groups = build_gradient_groups(model)
        initialize_all_persistent_state(groups, device)

        # Initial params: fully detached, no grad
        params_dict = {n: p.detach().clone() for n, p in model.named_parameters()}

        # Exploration noise schedule
        noise_scale = eps_start * (1.0 - episode / num_episodes)

        # Build data iterator (will cycle if needed)
        loader = get_cifar10_loader(batch_size=128, shuffle=True, num_workers=4)
        batch_iter = iter(loader)

        # Chunked BPTT: call backward every BPTT_CHUNK steps to bound peak memory.
        # Gradients accumulate in transformer .grad across chunks; zero_grad only at episode start.
        BPTT_CHUNK = 20
        L_chunk = None   # tracked sum for current chunk
        L_meta_sum = 0.0  # scalar for logging

        meta_opt.zero_grad()

        for t in range(1, N + 1):
            # Fetch next batch (cycle loader if exhausted)
            batch = next(batch_iter, None)
            if batch is None:
                batch_iter = iter(loader)
                batch = next(batch_iter)

            x, y = batch[0].to(device), batch[1].to(device)

            # --- Step 1: Compute inner gradients (no meta-graph) ---
            params_for_grad = {k: v.detach().requires_grad_(True) for k, v in params_dict.items()}
            preds = functional_call(model, params_for_grad, x)
            inner_loss = loss_fn(preds, y)
            inner_grads_list = torch.autograd.grad(
                inner_loss, list(params_for_grad.values()),
                create_graph=False, allow_unused=True
            )
            grads_dict = {}
            for (k, _), g in zip(params_for_grad.items(), inner_grads_list):
                grads_dict[k] = g if g is not None else torch.zeros_like(params_for_grad[k])

            # --- Step 2: Update feature states (always detached) ---
            for group in groups:
                G = extract_gradient_vectors(group, grads_dict)
                compute_features_batched(group, G, t)

            # --- Step 3: Apply transformer updates (differentiable into params_dict) ---
            for group in groups:
                transformer = transformers[group.kind]
                compute_and_apply_updates(
                    group, transformer, params_dict, t,
                    noise_scale=noise_scale, meta_training=True
                )

            # --- Step 4: Evaluate loss with updated params (differentiable) ---
            preds_new = functional_call(model, params_dict, x)
            loss_new = loss_fn(preds_new, y)

            weight = t / N
            if loss_new.isfinite():
                L_chunk = loss_new * weight if L_chunk is None else L_chunk + loss_new * weight
                with torch.no_grad():
                    L_meta_sum += weight * loss_new.item()

            # --- Step 5: Detach params for next step (truncated BPTT) ---
            params_dict = {k: v.detach() for k, v in params_dict.items()}

            # --- Step 6: Flush chunk graph to free memory ---
            if t % BPTT_CHUNK == 0 or t == N:
                if L_chunk is not None and L_chunk.grad_fn is not None:
                    L_chunk.backward()  # accumulates into .grad (no zero_grad between chunks)
                L_chunk = None

        # --- Meta-gradient update (grads already accumulated across chunks) ---
        grad_norm = torch.nn.utils.clip_grad_norm_(
            all_transformer_parameters(transformers), max_norm=1.0
        )
        meta_opt.step()
        meta_sched.step()

        ep_time = time.time() - ep_start

        log_entry = {
            'episode': episode,
            'meta_loss': L_meta_sum,
            'grad_norm': grad_norm.item(),
            'time_s': ep_time,
        }
        log_file.write(json.dumps(log_entry) + '\n')
        log_file.flush()

        if episode % 10 == 0:
            print(
                f"Episode {episode:4d}: meta_loss={L_meta_sum:.4f}, "
                f"grad_norm={grad_norm.item():.4f}, time={ep_time:.1f}s"
            )

        # Periodic checkpoint
        if episode % 100 == 0:
            ckpt = {k: v.state_dict() for k, v in transformers.items()}
            torch.save(ckpt, f'checkpoints/meta_optimizer_ep{episode}.pt')

    # Save final checkpoint
    ckpt = {k: v.state_dict() for k, v in transformers.items()}
    torch.save(ckpt, 'checkpoints/meta_optimizer_final.pt')
    log_file.close()
    print("Meta-training complete. Saved to checkpoints/meta_optimizer_final.pt")


def main():
    parser = argparse.ArgumentParser(description='Meta-train the learned optimizer on CIFAR-10')
    parser.add_argument('--num-episodes', type=int, default=500,
                        help='Number of meta-training episodes (default: 500)')
    parser.add_argument('--N', type=int, default=500,
                        help='Inner steps per episode (default: 500)')
    parser.add_argument('--eps-start', type=float, default=0.1,
                        help='Initial exploration noise scale (default: 0.1)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use (default: cuda if available)')
    args = parser.parse_args()

    print(f"Starting meta-training: {args.num_episodes} episodes, {args.N} steps each")
    print(f"Device: {args.device}")

    torch.backends.cudnn.benchmark = True

    meta_train(
        num_episodes=args.num_episodes,
        N=args.N,
        eps_start=args.eps_start,
        device=args.device,
    )


if __name__ == '__main__':
    main()
