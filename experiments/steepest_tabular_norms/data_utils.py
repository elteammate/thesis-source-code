"""Dataset loading and preprocessing utilities for PMLB experiments."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import pmlb


# Datasets to skip (known issues or too large after filtering)
SKIP_DATASETS: set[str] = set()

MIN_SAMPLES = 500
MAX_SAMPLES = 50_000


def get_eligible_datasets() -> list[dict]:
    """Return metadata for eligible PMLB datasets using the bundled summary TSV."""
    import pathlib
    tsv = pathlib.Path(pmlb.__file__).parent / "all_summary_stats.tsv"
    import pandas as pd
    df = pd.read_csv(tsv, sep="\t")
    mask = (df["n_instances"] >= MIN_SAMPLES) & (df["n_instances"] <= MAX_SAMPLES)
    eligible = []
    for _, row in df[mask].iterrows():
        task = "classification" if row["task"] == "classification" else "regression"
        eligible.append({
            "name": row["dataset"],
            "n_samples": int(row["n_instances"]),
            "n_features": int(row["n_features"]),
            "task": task,
            "n_classes": int(row["n_classes"]) if task == "classification" else None,
        })
    return eligible


def _one_hot_encode(X: np.ndarray, col_idx: int, n_vals: int) -> np.ndarray:
    enc = np.zeros((X.shape[0], n_vals), dtype=np.float32)
    enc[np.arange(X.shape[0]), X[:, col_idx].astype(int)] = 1.0
    return enc


def preprocess_dataset(
    name: str,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict:
    """Load, preprocess, and split a PMLB dataset.

    Returns
    -------
    dict with keys: X_train, X_test, y_train, y_test, task, n_classes, n_features
    """
    X, y = pmlb.fetch_data(name, return_X_y=True, local_cache_dir="/tmp/pmlb_cache")
    X = np.array(X, dtype=np.float64)
    y = np.array(y)

    n = X.shape[0]
    unique_y = np.unique(y)
    task = "classification" if len(unique_y) <= 20 else "regression"

    # One-hot encode low-cardinality integer columns
    encoded_cols = []
    for col in range(X.shape[1]):
        vals = X[:, col]
        unique_vals = np.unique(vals)
        n_unique = len(unique_vals)
        # Treat as categorical if integer and ≤20 unique values, not binary
        if (
            n_unique > 2
            and n_unique <= 20
            and np.all(vals == vals.astype(int))
            and vals.min() >= 0
        ):
            # Remap to 0-indexed integers
            val_map = {v: i for i, v in enumerate(unique_vals)}
            remapped = np.vectorize(val_map.get)(vals).astype(int)
            oh = np.zeros((n, n_unique), dtype=np.float32)
            oh[np.arange(n), remapped] = 1.0
            encoded_cols.append(oh)
        else:
            encoded_cols.append(vals.reshape(-1, 1).astype(np.float32))

    X_proc = np.hstack(encoded_cols).astype(np.float32)

    # Standardize features
    mu = X_proc.mean(axis=0)
    std = X_proc.std(axis=0) + 1e-8
    X_proc = (X_proc - mu) / std

    # Train/test split
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    split = int(n * (1 - test_size))
    train_idx, test_idx = idx[:split], idx[split:]

    X_train, X_test = X_proc[train_idx], X_proc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Encode classification labels to 0-indexed integers
    n_classes = None
    y_mu, y_sigma = 0.0, 1.0
    if task == "classification":
        label_map = {v: i for i, v in enumerate(np.unique(y_train))}
        # Map test labels, default to 0 if unseen
        y_train = np.array([label_map[v] for v in y_train], dtype=np.int64)
        y_test = np.array([label_map.get(v, 0) for v in y_test], dtype=np.int64)
        n_classes = len(label_map)
    else:
        y_train = y_train.astype(np.float32)
        y_test = y_test.astype(np.float32)
        # Standardize regression targets using training statistics
        y_mu = float(y_train.mean())
        y_sigma = float(y_train.std()) + 1e-8
        y_train = ((y_train - y_mu) / y_sigma).reshape(-1, 1)
        y_test = ((y_test - y_mu) / y_sigma).reshape(-1, 1)

    return {
        "X_train": torch.tensor(X_train),
        "X_test": torch.tensor(X_test),
        "y_train": torch.tensor(y_train),
        "y_test": torch.tensor(y_test),
        "task": task,
        "n_classes": n_classes,
        "n_features": X_proc.shape[1],
        "n_samples": n,
        "y_mu": y_mu,
        "y_sigma": y_sigma,
    }


def make_loaders(data: dict, batch_size: int = 256):
    train_ds = TensorDataset(data["X_train"], data["y_train"])
    test_ds = TensorDataset(data["X_test"], data["y_test"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    return train_loader, test_loader
