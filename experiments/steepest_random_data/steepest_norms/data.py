from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class MnistData:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor


def _image_to_flat_tensor(image) -> torch.Tensor:
    arr = torch.from_numpy(np.asarray(image.convert("L"), dtype=np.uint8).copy())
    return arr.float().div_(255.0).view(784)


def load_mnist_tensors(data_root: str | Path = "/data/vision/mnist") -> MnistData:
    ds = load_from_disk(str(data_root))
    train_x = torch.stack([_image_to_flat_tensor(item["image"]) for item in ds["train"]])
    train_y = torch.tensor(ds["train"]["label"], dtype=torch.long)
    test_x = torch.stack([_image_to_flat_tensor(item["image"]) for item in ds["test"]])
    test_y = torch.tensor(ds["test"]["label"], dtype=torch.long)
    return MnistData(train_x, train_y, test_x, test_y)


def make_condition_dataset(data: MnistData, condition: str, label_seed: int) -> TensorDataset:
    if condition not in {"normal", "shuffled"}:
        raise ValueError(f"unknown condition: {condition}")
    labels = data.y_train.clone()
    if condition == "shuffled":
        generator = torch.Generator().manual_seed(label_seed)
        labels = labels[torch.randperm(labels.numel(), generator=generator)]
    return TensorDataset(data.x_train, labels)


def make_loader(
    dataset: TensorDataset,
    batch_size: int,
    seed: int,
    *,
    num_workers: int = 0,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def subset_mnist(data: MnistData, n_train: int) -> MnistData:
    return MnistData(
        data.x_train[:n_train].clone(),
        data.y_train[:n_train].clone(),
        data.x_test,
        data.y_test,
    )
