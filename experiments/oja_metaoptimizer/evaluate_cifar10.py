#!/usr/bin/env python3
"""
CIFAR-10 evaluation: in-distribution comparison.

Runs all methods for a fixed number of steps on CIFAR-10 (same task
and num_classes=10 as meta-training). Reports test accuracy every epoch.

Primary window: steps 0-500  (exact training distribution)
Secondary:      steps 500-4000 (beyond training horizon, same task)
"""

import os, time, json, argparse
import torch
import torch.nn as nn
import optuna
import plotly.graph_objects as go
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.model import SimpleCNN
from src.muon import Muon
from src.data import get_cifar10_loader
from src.groups import build_gradient_groups
from src.transformer import GRUTransformer
from src.features import initialize_all_persistent_state
from src.meta_opt import meta_optimizer_step

os.makedirs("results", exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 128
# CIFAR-10 train = 50k samples → ~390 batches/epoch
STEPS_PER_EPOCH = 390


def get_loaders(num_workers=4):
    """Return (train_loader, test_loader) for CIFAR-10."""
    import torchvision, torchvision.transforms as T
    from torch.utils.data import DataLoader
    tf_train = T.Compose([
        T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
        T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
    ])
    tf_test = T.Compose([
        T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
    ])
    train_ds = torchvision.datasets.CIFAR10("./data", train=True,  download=True, transform=tf_train)
    test_ds  = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=tf_test)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    return correct / total


# ---------------------------------------------------------------------------
# Optuna tuning on CIFAR-10 (short: 5 trials × 20 epochs)
# ---------------------------------------------------------------------------

def tune_cifar10(optimizer_name, n_trials=5, n_epochs=20, device=DEVICE):
    """Quick Optuna search on CIFAR-10 val split."""
    import torchvision, torchvision.transforms as T
    from torch.utils.data import DataLoader, random_split
    tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                    T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))])
    tf_v = T.Compose([T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))])
    full = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=tf)
    val_ds = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=tf_v)
    train_loader = DataLoader(full,   batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    loss_fn = nn.CrossEntropyLoss()

    def objective(trial):
        model = SimpleCNN(num_classes=10).to(device)
        if optimizer_name == "Adam":
            lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
            b1 = trial.suggest_categorical("beta1", [0.9, 0.95])
            b2 = trial.suggest_categorical("beta2", [0.99, 0.999])
            opt = Adam(model.parameters(), lr=lr, betas=(b1, b2))
        elif optimizer_name == "AdamW":
            lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
            wd = trial.suggest_float("weight_decay", 1e-4, 0.1, log=True)
            b1 = trial.suggest_categorical("beta1", [0.9, 0.95])
            b2 = trial.suggest_categorical("beta2", [0.99, 0.999])
            opt = AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(b1, b2))
        elif optimizer_name == "Muon":
            lr = trial.suggest_float("lr", 1e-3, 0.1, log=True)
            momentum = trial.suggest_categorical("momentum", [0.9, 0.95])
            ns_iters = trial.suggest_categorical("ns_iters", [5, 10])
            opt = Muon(model.parameters(), lr=lr, momentum=momentum, ns_iters=ns_iters)
        sched = CosineAnnealingLR(opt, T_max=n_epochs)
        best = 0.0
        for epoch in range(n_epochs):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(); loss_fn(model(x), y).backward(); opt.step()
            sched.step()
            acc = evaluate(model, val_loader, device)
            best = max(best, acc)
            trial.report(acc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return best

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=5))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"\n{optimizer_name} best: {study.best_params}  (val={study.best_value*100:.2f}%)")
    return study.best_params


# ---------------------------------------------------------------------------
# Step-level training loop for baselines
# ---------------------------------------------------------------------------

def train_baseline_steps(name, optimizer, scheduler_cls, scheduler_kwargs,
                         total_steps, eval_every, device, loss_fn):
    """
    Train SimpleCNN(10) with a standard optimizer for `total_steps` mini-batch steps.
    Evaluate on test set every `eval_every` steps.
    Returns dict with step[], test_acc[], train_loss_ema[], wall_clock[].
    """
    model = SimpleCNN(num_classes=10).to(device)
    # Rebuild optimizer bound to model parameters
    opt = optimizer(model.parameters())
    sched = scheduler_cls(opt, **scheduler_kwargs) if scheduler_cls else None

    train_loader, test_loader = get_loaders()
    batch_iter = iter(train_loader)

    results = dict(name=name, step=[], test_acc=[], train_loss=[], wall_clock=[])
    t0 = time.time()
    loss_ema = None

    for s in range(1, total_steps + 1):
        model.train()
        batch = next(batch_iter, None)
        if batch is None:
            batch_iter = iter(train_loader)
            batch = next(batch_iter)
        x, y = batch[0].to(device), batch[1].to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()

        lv = loss.item()
        loss_ema = lv if loss_ema is None else 0.95 * loss_ema + 0.05 * lv

        # Step the LR scheduler once per epoch boundary
        if sched is not None and s % STEPS_PER_EPOCH == 0:
            sched.step()

        if s % eval_every == 0 or s == total_steps:
            acc = evaluate(model, test_loader, device)
            results["step"].append(s)
            results["test_acc"].append(acc)
            results["train_loss"].append(loss_ema)
            results["wall_clock"].append(time.time() - t0)
            print(f"  [{name}] step {s:5d}: acc={acc*100:.2f}%  loss={loss_ema:.4f}  t={results['wall_clock'][-1]:.1f}s")

    results["best_test_acc"] = max(results["test_acc"])
    results["final_test_acc"] = results["test_acc"][-1]
    return results


# ---------------------------------------------------------------------------
# Meta-optimizer step-level evaluation
# ---------------------------------------------------------------------------

def train_metaopt_steps(checkpoint_path, total_steps, eval_every, device, loss_fn):
    transformers = {k: GRUTransformer(10, 5, 64, 4).to(device) for k in ["linear", "conv", "norm"]}
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        for k, v in transformers.items():
            v.load_state_dict(ckpt[k])
        print(f"Loaded meta-optimizer from {checkpoint_path}")
    else:
        print("No checkpoint — using untrained meta-optimizer")
    for t in transformers.values():
        t.eval()

    model = SimpleCNN(num_classes=10).to(device)
    groups = build_gradient_groups(model)
    initialize_all_persistent_state(groups, device)
    params_dict = {n: p for n, p in model.named_parameters()}

    train_loader, test_loader = get_loaders()
    batch_iter = iter(train_loader)

    results = dict(name="MetaOpt", step=[], test_acc=[], train_loss=[], wall_clock=[])
    t0 = time.time()
    loss_ema = None

    for s in range(1, total_steps + 1):
        batch = next(batch_iter, None)
        if batch is None:
            batch_iter = iter(train_loader)
            batch = next(batch_iter)

        lv = meta_optimizer_step(
            model=model, loss_fn=loss_fn, batch=batch,
            groups=groups, transformers=transformers,
            params_dict=params_dict, step_t=s,
            meta_training=False, noise_scale=0.0,
        )
        if isinstance(lv, float) and not (lv != lv):  # skip NaN
            loss_ema = lv if loss_ema is None else 0.95 * loss_ema + 0.05 * lv

        if s % eval_every == 0 or s == total_steps:
            acc = evaluate(model, test_loader, device)
            results["step"].append(s)
            results["test_acc"].append(acc)
            results["train_loss"].append(loss_ema if loss_ema else float("nan"))
            results["wall_clock"].append(time.time() - t0)
            loss_str = f"{loss_ema:.4f}" if loss_ema is not None else "nan"
            print(f"  [MetaOpt] step {s:5d}: acc={acc*100:.2f}%  loss={loss_str}  t={results['wall_clock'][-1]:.1f}s")

    results["best_test_acc"] = max(results["test_acc"])
    results["final_test_acc"] = results["test_acc"][-1]
    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(all_results, output_path="results/cifar10_accuracy_vs_steps.html"):
    colors = {"Adam": "#1f77b4", "AdamW": "#2ca02c", "Muon": "#ff7f0e", "MetaOpt": "#d62728"}
    fig = go.Figure()
    for res in all_results:
        name = res["name"]
        fig.add_trace(go.Scatter(
            x=res["step"], y=[a * 100 for a in res["test_acc"]],
            mode="lines+markers", name=f"{name} (best: {res['best_test_acc']*100:.1f}%)",
            line=dict(color=colors.get(name, "#7f7f7f"), width=2),
            marker=dict(size=5),
        ))
    # Mark training horizon
    fig.add_vline(x=500, line_dash="dash", line_color="gray",
                  annotation_text="training horizon (500 steps)", annotation_position="top right")
    fig.update_layout(
        title="CIFAR-10 Test Accuracy vs. Steps (MetaOpt training distribution)",
        xaxis_title="Optimizer steps",
        yaxis_title="Test Accuracy (%)",
        legend=dict(x=0.01, y=0.99),
        template="plotly_white", width=950, height=560,
    )
    fig.write_html(output_path)
    print(f"Plot saved to {output_path}")


def plot_results_time(all_results, output_path="results/cifar10_accuracy_vs_time.html"):
    colors = {"Adam": "#1f77b4", "AdamW": "#2ca02c", "Muon": "#ff7f0e", "MetaOpt": "#d62728"}
    fig = go.Figure()
    for res in all_results:
        name = res["name"]
        fig.add_trace(go.Scatter(
            x=res["wall_clock"], y=[a * 100 for a in res["test_acc"]],
            mode="lines+markers", name=f"{name} (best: {res['best_test_acc']*100:.1f}%)",
            line=dict(color=colors.get(name, "#7f7f7f"), width=2),
            marker=dict(size=5),
        ))
    fig.update_layout(
        title="CIFAR-10 Test Accuracy vs. Wall-clock Time",
        xaxis_title="Wall-clock time (s)",
        yaxis_title="Test Accuracy (%)",
        legend=dict(x=0.01, y=0.99),
        template="plotly_white", width=950, height=560,
    )
    fig.write_html(output_path)
    print(f"Plot saved to {output_path}")


def print_table(all_results, total_steps):
    in_dist = 500
    print(f"\n{'='*65}")
    print(f"{'Method':<10} {'@500 steps':>12} {'Best':>10} {'Final':>10}")
    print(f"{'='*65}")
    for res in all_results:
        # find acc at or just before step 500
        acc_500 = next((a for s, a in zip(res["step"], res["test_acc"]) if s >= in_dist), None)
        print(f"{res['name']:<10} "
              f"{acc_500*100:>11.2f}%"
              f"{res['best_test_acc']*100:>10.2f}%"
              f"{res['final_test_acc']*100:>10.2f}%")
    print(f"{'='*65}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=4000,
                        help="Total optimizer steps per method (default 4000 ≈ 10 epochs)")
    parser.add_argument("--eval-every", type=int, default=STEPS_PER_EPOCH,
                        help="Evaluate test acc every N steps (default 1 epoch = 390 steps)")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/meta_optimizer_final.pt")
    parser.add_argument("--skip-tuning", action="store_true")
    parser.add_argument("--skip-meta", action="store_true")
    parser.add_argument("--only-meta", action="store_true",
                        help="Run only MetaOpt (load baselines from existing JSON)")
    parser.add_argument("--n-trials", type=int, default=5)
    args = parser.parse_args()

    device = DEVICE
    print(f"Device: {device}  |  total_steps={args.total_steps}  eval_every={args.eval_every}")
    loss_fn = nn.CrossEntropyLoss()
    all_results = []

    # ---- Load pre-existing baseline results if --only-meta ----
    if args.only_meta:
        results_path = "results/cifar10_results.json"
        if os.path.exists(results_path):
            with open(results_path) as f:
                all_results = json.load(f)
            print(f"Loaded {len(all_results)} baseline result(s) from {results_path}")
        else:
            print("No existing results found; baselines will be run.")
            args.only_meta = False

    if not args.only_meta:
        n_epochs_equiv = args.total_steps // STEPS_PER_EPOCH + 1

        # ---- Adam ----
        print("\n--- Tuning Adam (CIFAR-10) ---")
        if args.skip_tuning:
            adam_p = {"lr": 1e-3, "beta1": 0.9, "beta2": 0.999}
        else:
            adam_p = tune_cifar10("Adam", n_trials=args.n_trials)

        print("\n--- Training Adam ---")
        res = train_baseline_steps(
            name="Adam",
            optimizer=lambda params: Adam(params, lr=adam_p["lr"],
                                          betas=(adam_p.get("beta1", 0.9), adam_p.get("beta2", 0.999))),
            scheduler_cls=CosineAnnealingLR,
            scheduler_kwargs={"T_max": n_epochs_equiv},
            total_steps=args.total_steps, eval_every=args.eval_every,
            device=device, loss_fn=loss_fn,
        )
        all_results.append(res)

        # ---- AdamW ----
        print("\n--- Tuning AdamW (CIFAR-10) ---")
        if args.skip_tuning:
            adamw_p = {"lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "weight_decay": 0.01}
        else:
            adamw_p = tune_cifar10("AdamW", n_trials=args.n_trials)

        print("\n--- Training AdamW ---")
        res = train_baseline_steps(
            name="AdamW",
            optimizer=lambda params: AdamW(params, lr=adamw_p["lr"],
                                           betas=(adamw_p.get("beta1", 0.9), adamw_p.get("beta2", 0.999)),
                                           weight_decay=adamw_p.get("weight_decay", 0.01)),
            scheduler_cls=CosineAnnealingLR,
            scheduler_kwargs={"T_max": n_epochs_equiv},
            total_steps=args.total_steps, eval_every=args.eval_every,
            device=device, loss_fn=loss_fn,
        )
        all_results.append(res)

        # ---- Muon ----
        print("\n--- Tuning Muon (CIFAR-10) ---")
        if args.skip_tuning:
            muon_p = {"lr": 0.02, "momentum": 0.95, "ns_iters": 5}
        else:
            muon_p = tune_cifar10("Muon", n_trials=args.n_trials)

        print("\n--- Training Muon ---")
        res = train_baseline_steps(
            name="Muon",
            optimizer=lambda params: Muon(params, lr=muon_p["lr"],
                                          momentum=muon_p.get("momentum", 0.95),
                                          ns_iters=muon_p.get("ns_iters", 5)),
            scheduler_cls=CosineAnnealingLR,
            scheduler_kwargs={"T_max": n_epochs_equiv},
            total_steps=args.total_steps, eval_every=args.eval_every,
            device=device, loss_fn=loss_fn,
        )
        all_results.append(res)

        # Checkpoint baseline results before MetaOpt
        with open("results/cifar10_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

    # ---- MetaOpt ----
    if not args.skip_meta:
        print("\n--- Meta-Optimizer (CIFAR-10) ---")
        res = train_metaopt_steps(args.checkpoint, args.total_steps, args.eval_every, device, loss_fn)
        all_results.append(res)

    # ---- Save & plot ----
    with open("results/cifar10_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nResults saved to results/cifar10_results.json")

    plot_results(all_results)
    plot_results_time(all_results)
    print_table(all_results, args.total_steps)


if __name__ == "__main__":
    main()
