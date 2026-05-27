#!/usr/bin/env python3
"""
Evaluate meta-optimizer vs baselines (Adam, AdamW, Muon) on CIFAR-100.

Workflow:
  1. Optuna-tune each baseline (or use defaults with --skip-tuning)
  2. Train each tuned baseline for --num-epochs on full CIFAR-100 train set
  3. Evaluate meta-optimizer (loaded from checkpoint) on same task
  4. Plot test accuracy vs. wall-clock time
  5. Print summary table
"""

import os
import time
import json
import argparse

import torch
import torch.nn as nn
import optuna
import plotly.graph_objects as go
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.model import SimpleCNN
from src.muon import Muon
from src.data import get_cifar100_loaders
from src.groups import build_gradient_groups
from src.transformer import GRUTransformer
from src.features import initialize_all_persistent_state
from src.meta_opt import meta_optimizer_step, all_transformer_parameters, WARMUP_STEPS

os.makedirs('results', exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_model(model, test_loader, device):
    """Compute top-1 accuracy on test_loader."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += len(y)
    return correct / total


# ---------------------------------------------------------------------------
# Baseline training
# ---------------------------------------------------------------------------

def train_baseline(optimizer_name, optimizer, model, scheduler, train_loader, test_loader,
                   num_epochs, device, loss_fn):
    """
    Train a model with a standard optimizer.

    Returns a results dict with:
        name, train_loss (list), test_acc (list), wall_clock (list),
        best_test_acc, final_test_acc
    """
    results = {
        'name': optimizer_name,
        'train_loss': [],
        'test_acc': [],
        'wall_clock': [],
    }
    t0 = time.time()

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        nbatches = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            nbatches += 1

        if scheduler is not None:
            scheduler.step()

        test_acc = evaluate_model(model, test_loader, device)
        avg_loss = total_loss / nbatches

        results['train_loss'].append(avg_loss)
        results['test_acc'].append(test_acc)
        results['wall_clock'].append(time.time() - t0)

        if epoch % 10 == 0:
            print(
                f"  [{optimizer_name}] Epoch {epoch+1:3d}/{num_epochs}: "
                f"loss={avg_loss:.4f}, test_acc={test_acc*100:.2f}%, "
                f"time={results['wall_clock'][-1]:.1f}s"
            )

    results['best_test_acc'] = max(results['test_acc'])
    results['final_test_acc'] = results['test_acc'][-1]
    return results


# ---------------------------------------------------------------------------
# Optuna hyperparameter tuning
# ---------------------------------------------------------------------------

def tune_baseline(optimizer_name, num_trials=10, num_epochs=50, device=DEVICE):
    """
    Use Optuna to find best hyperparameters for the given optimizer.
    Tunes on the CIFAR-100 train/val split.
    Returns best_params dict.
    """
    train_loader, val_loader, _ = get_cifar100_loaders(batch_size=128, val_split=0.1)
    loss_fn = nn.CrossEntropyLoss()

    def objective(trial):
        model = SimpleCNN(num_classes=100).to(device)

        if optimizer_name == 'Adam':
            lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
            b1 = trial.suggest_categorical('beta1', [0.9, 0.95])
            b2 = trial.suggest_categorical('beta2', [0.99, 0.999])
            opt = Adam(model.parameters(), lr=lr, betas=(b1, b2))

        elif optimizer_name == 'AdamW':
            lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
            wd = trial.suggest_float('weight_decay', 1e-4, 0.1, log=True)
            b1 = trial.suggest_categorical('beta1', [0.9, 0.95])
            b2 = trial.suggest_categorical('beta2', [0.99, 0.999])
            opt = AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(b1, b2))

        elif optimizer_name == 'Muon':
            lr = trial.suggest_float('lr', 1e-3, 0.1, log=True)
            momentum = trial.suggest_categorical('momentum', [0.9, 0.95])
            ns_iters = trial.suggest_categorical('ns_iters', [5, 10])
            opt = Muon(model.parameters(), lr=lr, momentum=momentum, ns_iters=ns_iters)

        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

        sched = CosineAnnealingLR(opt, T_max=num_epochs)

        best_val_acc = 0.0
        for epoch in range(num_epochs):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss_fn(model(x), y).backward()
                opt.step()
            sched.step()

            val_acc = evaluate_model(model, val_loader, device)
            best_val_acc = max(best_val_acc, val_acc)

            trial.report(val_acc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return best_val_acc

    # Suppress Optuna's verbose logging
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction='maximize',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=10),
    )
    study.optimize(objective, n_trials=num_trials, show_progress_bar=True)

    print(f"\n{optimizer_name} best params: {study.best_params} "
          f"(val_acc={study.best_value*100:.2f}%)")
    return study.best_params


# ---------------------------------------------------------------------------
# Meta-optimizer evaluation
# ---------------------------------------------------------------------------

def train_meta_optimizer_eval(checkpoint_path, train_loader, test_loader, num_epochs, device):
    """
    Evaluate the meta-optimizer on CIFAR-100.

    Loads transformer weights from checkpoint_path (if it exists).
    Falls back to untrained (random) transformers if checkpoint not found.

    Returns a results dict compatible with the baseline results format.
    """
    transformers = {
        "linear": GRUTransformer(input_dim=10, output_dim=5, hidden_dim=64, num_heads=4).to(device),
        "conv":   GRUTransformer(input_dim=10, output_dim=5, hidden_dim=64, num_heads=4).to(device),
        "norm":   GRUTransformer(input_dim=10, output_dim=5, hidden_dim=64, num_heads=4).to(device),
    }

    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        for k, v in transformers.items():
            v.load_state_dict(ckpt[k])
        print(f"Loaded meta-optimizer from {checkpoint_path}")
    else:
        print(f"No checkpoint found at {checkpoint_path!r}, "
              "using untrained meta-optimizer (random baseline)")

    for t in transformers.values():
        t.eval()

    # Set up inner model and optimizer state
    model = SimpleCNN(num_classes=100).to(device)
    groups = build_gradient_groups(model)
    initialize_all_persistent_state(groups, device)

    # params_dict holds direct references to model parameters (for in-place updates)
    params_dict = {n: p for n, p in model.named_parameters()}

    loss_fn = nn.CrossEntropyLoss()

    results = {
        'name': 'MetaOpt',
        'train_loss': [],
        'test_acc': [],
        'wall_clock': [],
    }
    t0 = time.time()
    step_t = 0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        nbatches = 0

        for batch in train_loader:
            step_t += 1
            loss_val = meta_optimizer_step(
                model=model,
                loss_fn=loss_fn,
                batch=batch,
                groups=groups,
                transformers=transformers,
                params_dict=params_dict,
                step_t=step_t,
                meta_training=False,
                noise_scale=0.0,
            )
            total_loss += loss_val
            nbatches += 1

        test_acc = evaluate_model(model, test_loader, device)
        avg_loss = total_loss / nbatches

        results['train_loss'].append(avg_loss)
        results['test_acc'].append(test_acc)
        results['wall_clock'].append(time.time() - t0)

        if epoch % 10 == 0:
            print(
                f"  [MetaOpt] Epoch {epoch+1:3d}/{num_epochs}: "
                f"loss={avg_loss:.4f}, test_acc={test_acc*100:.2f}%, "
                f"time={results['wall_clock'][-1]:.1f}s"
            )

    results['best_test_acc'] = max(results['test_acc'])
    results['final_test_acc'] = results['test_acc'][-1]
    return results


# ---------------------------------------------------------------------------
# Plotting and reporting
# ---------------------------------------------------------------------------

def plot_results(all_results, output_path='results/accuracy_vs_time.html'):
    """Plot test accuracy vs. wall-clock time for all methods using Plotly."""
    colors = {
        'Adam': '#1f77b4',
        'AdamW': '#2ca02c',
        'Muon': '#ff7f0e',
        'MetaOpt': '#d62728',
    }

    fig = go.Figure()
    for res in all_results:
        name = res['name']
        fig.add_trace(go.Scatter(
            x=res['wall_clock'],
            y=[a * 100 for a in res['test_acc']],
            mode='lines',
            name=f"{name} (best: {res['best_test_acc']*100:.1f}%)",
            line=dict(color=colors.get(name, '#7f7f7f'), width=2),
        ))

    fig.update_layout(
        title='CIFAR-100 Test Accuracy vs. Wall-clock Time',
        xaxis_title='Wall-clock time (s)',
        yaxis_title='Test Accuracy (%)',
        legend=dict(x=0.01, y=0.99),
        template='plotly_white',
        width=900,
        height=550,
    )
    fig.write_html(output_path)
    print(f"Plot saved to {output_path}")


def print_summary_table(all_results):
    """Print a formatted summary table of results."""
    print("\n" + "=" * 60)
    print(f"{'Method':<12} {'Final Acc':>12} {'Best Acc':>12}")
    print("=" * 60)
    for res in all_results:
        print(
            f"{res['name']:<12} "
            f"{res['final_test_acc']*100:>11.2f}% "
            f"{res['best_test_acc']*100:>11.2f}%"
        )
    print("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Evaluate meta-optimizer vs baselines on CIFAR-100')
    parser.add_argument('--skip-meta', action='store_true',
                        help='Skip meta-optimizer evaluation')
    parser.add_argument('--skip-tuning', action='store_true',
                        help='Use default hyperparameters (skip Optuna tuning)')
    parser.add_argument('--num-epochs', type=int, default=100,
                        help='Number of training epochs for final evaluation (default: 100)')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/meta_optimizer_final.pt',
                        help='Path to meta-optimizer checkpoint')
    parser.add_argument('--num-trials', type=int, default=10,
                        help='Number of Optuna trials per optimizer (default: 10)')
    parser.add_argument('--device', type=str, default=DEVICE,
                        help=f'Device to use (default: {DEVICE})')
    args = parser.parse_args()

    device = args.device
    print(f"Using device: {device}")

    loss_fn = nn.CrossEntropyLoss()

    # Full training set for final evaluation (no val split)
    train_loader_full, _, test_loader = get_cifar100_loaders(
        batch_size=128, val_split=0.0, num_workers=4
    )

    all_results = []

    # ------------------------------------------------------------------
    # Adam
    # ------------------------------------------------------------------
    print("\n--- Tuning Adam ---")
    if args.skip_tuning:
        adam_params = {'lr': 1e-3, 'beta1': 0.9, 'beta2': 0.999}
    else:
        adam_params = tune_baseline('Adam', num_trials=args.num_trials, device=device)

    print("\n--- Training Adam (final evaluation) ---")
    model = SimpleCNN(num_classes=100).to(device)
    opt = Adam(
        model.parameters(),
        lr=adam_params['lr'],
        betas=(adam_params.get('beta1', 0.9), adam_params.get('beta2', 0.999)),
    )
    sched = CosineAnnealingLR(opt, T_max=args.num_epochs)
    res = train_baseline('Adam', opt, model, sched, train_loader_full, test_loader,
                         args.num_epochs, device, loss_fn)
    all_results.append(res)

    # ------------------------------------------------------------------
    # AdamW
    # ------------------------------------------------------------------
    print("\n--- Tuning AdamW ---")
    if args.skip_tuning:
        adamw_params = {'lr': 1e-3, 'beta1': 0.9, 'beta2': 0.999, 'weight_decay': 0.01}
    else:
        adamw_params = tune_baseline('AdamW', num_trials=args.num_trials, device=device)

    print("\n--- Training AdamW (final evaluation) ---")
    model = SimpleCNN(num_classes=100).to(device)
    opt = AdamW(
        model.parameters(),
        lr=adamw_params['lr'],
        betas=(adamw_params.get('beta1', 0.9), adamw_params.get('beta2', 0.999)),
        weight_decay=adamw_params.get('weight_decay', 0.01),
    )
    sched = CosineAnnealingLR(opt, T_max=args.num_epochs)
    res = train_baseline('AdamW', opt, model, sched, train_loader_full, test_loader,
                         args.num_epochs, device, loss_fn)
    all_results.append(res)

    # ------------------------------------------------------------------
    # Muon
    # ------------------------------------------------------------------
    print("\n--- Tuning Muon ---")
    if args.skip_tuning:
        muon_params = {'lr': 0.02, 'momentum': 0.95, 'ns_iters': 5}
    else:
        muon_params = tune_baseline('Muon', num_trials=args.num_trials, device=device)

    print("\n--- Training Muon (final evaluation) ---")
    model = SimpleCNN(num_classes=100).to(device)
    opt = Muon(
        model.parameters(),
        lr=muon_params['lr'],
        momentum=muon_params.get('momentum', 0.95),
        ns_iters=muon_params.get('ns_iters', 5),
    )
    sched = CosineAnnealingLR(opt, T_max=args.num_epochs)
    res = train_baseline('Muon', opt, model, sched, train_loader_full, test_loader,
                         args.num_epochs, device, loss_fn)
    all_results.append(res)

    # ------------------------------------------------------------------
    # Meta-optimizer
    # ------------------------------------------------------------------
    if not args.skip_meta:
        print("\n--- Meta-Optimizer Evaluation ---")
        res = train_meta_optimizer_eval(
            checkpoint_path=args.checkpoint,
            train_loader=train_loader_full,
            test_loader=test_loader,
            num_epochs=args.num_epochs,
            device=device,
        )
        all_results.append(res)

    # ------------------------------------------------------------------
    # Save, plot, report
    # ------------------------------------------------------------------
    results_path = 'results/all_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    plot_results(all_results)
    print_summary_table(all_results)


if __name__ == '__main__':
    main()
