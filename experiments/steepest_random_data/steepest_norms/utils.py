from __future__ import annotations

import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


SCHEMA = "ml-pytorch-experiment-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def append_jsonl(path: str | Path, obj: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("a") as f:
        f.write(json.dumps(obj, sort_keys=True) + "\n")


def log_event(
    path: str | Path,
    run_id: str,
    event: str,
    phase: str,
    step: int,
    status: str,
    *,
    epoch: float | None = None,
    metrics: dict[str, float] | None = None,
    config: dict[str, Any] | None = None,
    message: str | None = None,
    artifacts: dict[str, str] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "run_id": run_id,
        "timestamp": utc_now(),
        "event": event,
        "phase": phase,
        "step": int(step),
        "epoch": epoch,
        "status": status,
    }
    if metrics is not None:
        payload["metrics"] = {k: float(v) for k, v in metrics.items() if math.isfinite(float(v))}
    if config is not None:
        payload["config"] = config
    if message is not None:
        payload["message"] = message
    if artifacts is not None:
        payload["artifacts"] = artifacts
    append_jsonl(path, payload)


def hardware_summary() -> dict[str, Any]:
    out: dict[str, Any] = {
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        out["cuda_device"] = torch.cuda.get_device_name(0)
    return out

