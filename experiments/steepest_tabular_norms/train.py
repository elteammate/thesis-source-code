"""Training loop for a single (dataset, optimizer, seed) run."""
import math
import torch
import torch.nn as nn
from model import MLP
from optimizers import NormOptimizer


def cosine_lr(epoch: int, n_epochs: int, lr_start: float, lr_end: float) -> float:
    """Exponential decay from lr_start to lr_end over n_epochs."""
    t = epoch / max(n_epochs - 1, 1)
    log_lr = math.log(lr_start) + t * (math.log(lr_end) - math.log(lr_start))
    return math.exp(log_lr)


def evaluate(model: MLP, loader, device: torch.device, y_sigma: float = 1.0) -> float:
    """Evaluate model.

    For regression, returns MSE in the *original* (de-standardized) target scale.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            out = model(X_batch)
            if model.task == "classification":
                pred = out.argmax(dim=1)
                correct += (pred == y_batch).sum().item()
            else:
                # out and y_batch are in standardized space; de-standardize for MSE
                mse_std = ((out - y_batch.float()) ** 2).mean().item()
                total_loss += mse_std * (y_sigma ** 2) * X_batch.size(0)
            total += X_batch.size(0)
    if model.task == "classification":
        return correct / total  # accuracy
    else:
        return total_loss / total  # MSE in original scale


def train_one_run(
    data: dict,
    norm: str,
    seed: int,
    n_epochs: int = 100,
    lr_start: float = 1e-2,
    lr_end: float = 1e-6,
    batch_size: int = 256,
    device: torch.device | None = None,
    collect_layer_stats: bool = False,
) -> dict:
    """Train MLP with given norm optimizer; return final test metric and stats.

    Returns
    -------
    dict with keys:
        "metric": float (accuracy for classification, MSE for regression)
        "task": str
        "layer_stats": list of per-epoch dicts (if collect_layer_stats=True)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)

    task = data["task"]
    n_classes = data["n_classes"]
    n_features = data["n_features"]
    out_features = n_classes if task == "classification" else 1

    model = MLP(n_features, out_features, task=task).to(device)
    criterion = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()

    # Build optimizer over all weight/bias matrices
    params = [p for _, _, p in model.all_weight_params()]
    opt = NormOptimizer(params, norm=norm, lr=lr_start)

    from data_utils import make_loaders
    # Use larger batches for large datasets to keep training time manageable
    n_train = len(data["X_train"])
    effective_batch = min(batch_size, max(256, n_train // 100))
    train_loader, test_loader = make_loaders(data, batch_size=effective_batch)

    layer_stats_history = []

    for epoch in range(n_epochs):
        lr = cosine_lr(epoch, n_epochs, lr_start, lr_end)
        opt.set_lr(lr)
        model.train()

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            opt.zero_grad()
            opt.apply_lookahead()

            out = model(X_batch)
            if task == "classification":
                loss = criterion(out, y_batch)
            else:
                loss = criterion(out, y_batch.float())

            loss.backward()

            collect_this = collect_layer_stats and epoch % 10 == 0
            stats = opt.step(update_stats=collect_this)
            if collect_this and stats:
                layer_stats_history.append({"epoch": epoch, "stats": stats})

    y_sigma = data.get("y_sigma", 1.0)
    metric = evaluate(model, test_loader, device, y_sigma=y_sigma)

    return {
        "metric": metric,
        "task": task,
        "layer_stats": layer_stats_history if collect_layer_stats else None,
    }
