from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2] / "steepest_random_data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steepest_norms.optimizers import NuclearProductSteepestStep, SignSteepestStep  # noqa: E402


SCHEMA = "ml-pytorch-experiment-v1"
GUTENBERG_URL = "https://www.gutenberg.org/files/1041/1041-0.txt"
TARGET_MODEL = "Qwen/Qwen3.5-0.8B"
MODEL_FALLBACKS = (
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen2.5-0.5B-Instruct",
)
DEFAULT_OUT = "artifacts/qwen_sonnet_native_mixed_sft"

ROMAN_TO_INT = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10,
    "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15, "XVI": 16, "XVII": 17, "XVIII": 18,
    "XIX": 19, "XX": 20, "XXI": 21, "XXII": 22, "XXIII": 23, "XXIV": 24, "XXV": 25, "XXVI": 26,
    "XXVII": 27, "XXVIII": 28, "XXIX": 29, "XXX": 30, "XXXI": 31, "XXXII": 32, "XXXIII": 33,
    "XXXIV": 34, "XXXV": 35, "XXXVI": 36, "XXXVII": 37, "XXXVIII": 38, "XXXIX": 39, "XL": 40,
    "XLI": 41, "XLII": 42, "XLIII": 43, "XLIV": 44, "XLV": 45, "XLVI": 46, "XLVII": 47, "XLVIII": 48,
    "XLIX": 49, "L": 50, "LI": 51, "LII": 52, "LIII": 53, "LIV": 54, "LV": 55, "LVI": 56, "LVII": 57,
    "LVIII": 58, "LIX": 59, "LX": 60, "LXI": 61, "LXII": 62, "LXIII": 63, "LXIV": 64, "LXV": 65,
    "LXVI": 66, "LXVII": 67, "LXVIII": 68, "LXIX": 69, "LXX": 70, "LXXI": 71, "LXXII": 72,
    "LXXIII": 73, "LXXIV": 74, "LXXV": 75, "LXXVI": 76, "LXXVII": 77, "LXXVIII": 78, "LXXIX": 79,
    "LXXX": 80, "LXXXI": 81, "LXXXII": 82, "LXXXIII": 83, "LXXXIV": 84, "LXXXV": 85, "LXXXVI": 86,
    "LXXXVII": 87, "LXXXVIII": 88, "LXXXIX": 89, "XC": 90, "XCI": 91, "XCII": 92, "XCIII": 93,
    "XCIV": 94, "XCV": 95, "XCVI": 96, "XCVII": 97, "XCVIII": 98, "XCIX": 99, "C": 100,
    "CI": 101, "CII": 102, "CIII": 103, "CIV": 104, "CV": 105, "CVI": 106, "CVII": 107,
    "CVIII": 108, "CIX": 109, "CX": 110, "CXI": 111, "CXII": 112, "CXIII": 113, "CXIV": 114,
    "CXV": 115, "CXVI": 116, "CXVII": 117, "CXVIII": 118, "CXIX": 119, "CXX": 120, "CXXI": 121,
    "CXXII": 122, "CXXIII": 123, "CXXIV": 124, "CXXV": 125, "CXXVI": 126, "CXXVII": 127,
    "CXXVIII": 128, "CXXIX": 129, "CXXX": 130, "CXXXI": 131, "CXXXII": 132, "CXXXIII": 133,
    "CXXXIV": 134, "CXXXV": 135, "CXXXVI": 136, "CXXXVII": 137, "CXXXVIII": 138, "CXXXIX": 139,
    "CXL": 140, "CXLI": 141, "CXLII": 142, "CXLIII": 143, "CXLIV": 144, "CXLV": 145, "CXLVI": 146,
    "CXLVII": 147, "CXLVIII": 148, "CXLIX": 149, "CL": 150, "CLI": 151, "CLII": 152, "CLIII": 153,
    "CLIV": 154,
}

PRESERVATION_PROBES = [
    "Explain how a city should design a public transportation system for the next 30 years.",
    "Write a detailed guide to maintaining a home vegetable garden.",
    "Describe the history and practical uses of encryption.",
    "Explain how to plan a long-distance hiking trip safely.",
    "Give a comprehensive overview of the water cycle and climate interactions.",
    "Explain how a small business should approach inventory management.",
    "Describe the scientific method and how it applies to everyday decision-making.",
    "Write a detailed explanation of how electric grids balance supply and demand.",
]

FALLBACK_PRESERVATION_MESSAGES = [
    (
        "How should I organize notes for a literature review?",
        "Group sources by claim, method, and limitation. Keep a short summary for each source, record exact citations, and maintain a separate list of open questions that still need evidence.",
    ),
    (
        "Give a concise checklist for debugging a Python data pipeline.",
        "Confirm inputs exist, validate schemas, inspect a small batch, check missing values, run one deterministic end-to-end sample, and add logging around every boundary where data changes shape or type.",
    ),
    (
        "Explain why regular exercise helps cardiovascular health.",
        "Regular exercise strengthens the heart muscle, improves blood vessel function, helps regulate blood pressure, supports healthier cholesterol levels, and improves the body's ability to use oxygen.",
    ),
    (
        "Write a polite email asking to reschedule a meeting.",
        "Hello, I need to reschedule our meeting because a conflict has come up. Could we move it to another time this week? I apologize for the inconvenience and appreciate your flexibility.",
    ),
    (
        "What are the main tradeoffs between saving and investing?",
        "Saving usually offers lower risk and easier access to cash, while investing can grow wealth faster but exposes money to market volatility and a longer time horizon.",
    ),
]


@dataclass
class ExperimentConfig:
    output_dir: str = DEFAULT_OUT
    requested_model: str = TARGET_MODEL
    fallback_models: tuple[str, ...] = MODEL_FALLBACKS
    epochs: int = 50
    batch_size: int = 8
    grad_accum_steps: int = 4
    auto_batch_size: bool = True
    max_auto_batch_size: int = 16
    target_effective_batch_size: int = 32
    auto_batch_safety_steps: int = 1
    max_seq_len: int = 1024
    eval_subset_size: int = 24
    seed: int = 20260519
    weight_decay: float = 0.0
    adam_betas: tuple[float, float] = (0.9, 0.999)
    muon_momentum: float = 0.9
    muon_nesterov: bool = True
    ns_steps: int = 20
    gradient_clipping: float | None = 1.0
    scheduler: str = "linear_warmup_cosine"
    warmup_ratio: float = 0.06
    min_warmup_steps: int = 20
    min_lr_ratio: float = 0.10
    precision: str = "bf16_if_cuda_else_fp32"
    attn_implementation: str = "sdpa"
    checkpoint_policy: str = "milestones"
    checkpoint_epochs: tuple[int, ...] = (10, 20, 30, 40, 50)
    generation_eval_epochs: tuple[int, ...] = (0, 10, 25, 50)
    generation_eval_sonnet_limit: int = 8
    max_new_tokens_preservation: int = 384
    max_new_tokens_sonnet: int = 256
    preservation_dataset: str = "databricks/databricks-dolly-15k"
    preservation_config: str | None = None
    preservation_split: str = "train"
    preservation_pool_size: int = 2500
    preservation_max_chars: int = 1600
    preservation_ratio: float = 0.50
    sonnet_variants_per_epoch: int = 1
    train_shuffle: bool = True
    diagnostic_sample_per_tensor: int = 2048
    optimizer_transformer_lrs: dict[str, float] = field(
        default_factory=lambda: {
            "adam": 2.0e-5,
            "nuclear_product_steepest_step": 1.0e-3,
            "sign_steepest_step": 1.0e-5,
            "sgd": 5.8e-4,
            "muon": 5.0e-5,
        }
    )
    lr_source_note: str = (
        "Lowered from the prior Qwen sonnet experiment. Adam/sign use subagent-recommended "
        "startup LRs around 1e-5 to 2e-5; nuclear keeps a conservative 1e-3 because the prior "
        "2-step run improved sonnet logprob while preserving unrelated probes."
    )
    optimizers: tuple[str, ...] = ("adam", "nuclear_product_steepest_step", "sign_steepest_step", "sgd", "muon")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def log_event(path: Path, run_id: str, event: str, phase: str, step: int, epoch: float | None, status: str, **extra: Any) -> None:
    row = {
        "schema": SCHEMA,
        "run_id": run_id,
        "timestamp": now_iso(),
        "event": event,
        "phase": phase,
        "step": step,
        "epoch": epoch,
        "status": status,
    }
    row.update(extra)
    append_jsonl(path, row)


def unique_output_dir(base: Path) -> Path:
    if not base.exists():
        return base
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = base.with_name(f"{base.name}_{stamp}")
    index = 1
    while candidate.exists():
        index += 1
        candidate = base.with_name(f"{base.name}_{stamp}_{index}")
    return candidate


def download_gutenberg_text(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(GUTENBERG_URL, timeout=60)
    response.raise_for_status()
    path.write_text(response.text, encoding="utf-8")
    return response.text


def clean_sonnets(raw: str) -> list[dict[str, Any]]:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.split("*** START OF THE PROJECT GUTENBERG EBOOK 1041 ***", 1)[-1]
    text = re.sub(r"^\s*THE SONNETS\s+by William Shakespeare\s+", "", text, flags=re.I)
    matches = list(re.finditer(r"(?m)^([IVXLCDM]+)\n\n", text))
    sonnets: list[dict[str, Any]] = []
    for idx, match in enumerate(matches):
        roman = match.group(1)
        if roman not in ROMAN_TO_INT:
            continue
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = re.split(r"\n\*\*\* END OF", text[start:end].strip("\n"), maxsplit=1)[0].strip("\n")
        lines = [line.rstrip() for line in body.split("\n") if line.strip()]
        sonnets.append({"number": ROMAN_TO_INT[roman], "roman": roman, "text": "\n".join(lines), "lines": lines, "line_count": len(lines)})
    sonnets = sorted(sonnets, key=lambda x: x["number"])
    if len(sonnets) != 154:
        raise ValueError(f"expected 154 sonnets, found {len(sonnets)}")
    return sonnets


def prepare_sonnets(cfg: ExperimentConfig, out_dir: Path) -> tuple[list[dict[str, Any]], list[int]]:
    raw = download_gutenberg_text(out_dir / "raw" / "gutenberg_1041.txt")
    sonnets = clean_sonnets(raw)
    with (out_dir / "sonnets_clean.jsonl").open("w", encoding="utf-8") as f:
        for row in sonnets:
            f.write(json.dumps({k: v for k, v in row.items() if k != "lines"}, ensure_ascii=False) + "\n")
    rng = random.Random(cfg.seed)
    eval_numbers = sorted(rng.sample([s["number"] for s in sonnets], cfg.eval_subset_size))
    write_json(
        out_dir / "dataset_provenance.json",
        {
            "sonnet_source": GUTENBERG_URL,
            "sonnet_source_note": "Project Gutenberg ebook 1041, public-domain Shakespeare sonnets.",
            "num_sonnets": len(sonnets),
            "line_count_min": min(s["line_count"] for s in sonnets),
            "line_count_max": max(s["line_count"] for s in sonnets),
            "eval_subset_numbers": eval_numbers,
            "chat_format": "tokenizer.apply_chat_template with Qwen native <|im_start|>/<|im_end|> serialization",
            "assistant_loss_masking": "labels are -100 through the add_generation_prompt prefix; assistant completion and end-of-turn tokens are learned",
            "preservation_dataset": cfg.preservation_dataset,
            "preservation_split": cfg.preservation_split,
            "preservation_ratio": cfg.preservation_ratio,
        },
    )
    return sonnets, eval_numbers


def normalize_messages(example: dict[str, Any]) -> list[dict[str, str]] | None:
    if "messages" in example and isinstance(example["messages"], list):
        messages = []
        for item in example["messages"]:
            role = item.get("role") if isinstance(item, dict) else None
            content = item.get("content") if isinstance(item, dict) else None
            if role in {"system", "user", "assistant"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content.strip()})
        return messages if any(m["role"] == "assistant" for m in messages) and any(m["role"] == "user" for m in messages) else None
    if "conversations" in example and isinstance(example["conversations"], list):
        mapped = []
        for item in example["conversations"]:
            if not isinstance(item, dict):
                continue
            role = item.get("from") or item.get("role")
            content = item.get("value") or item.get("content")
            role = {"human": "user", "gpt": "assistant"}.get(role, role)
            if role in {"system", "user", "assistant"} and isinstance(content, str) and content.strip():
                mapped.append({"role": role, "content": content.strip()})
        return mapped if any(m["role"] == "assistant" for m in mapped) and any(m["role"] == "user" for m in mapped) else None
    instruction = example.get("instruction") or example.get("prompt") or example.get("question")
    context = example.get("context")
    output = example.get("output") or example.get("response") or example.get("answer")
    if isinstance(instruction, str) and isinstance(output, str) and instruction.strip() and output.strip():
        user = instruction.strip()
        if isinstance(context, str) and context.strip():
            user = f"{user}\n\nContext:\n{context.strip()}"
        return [{"role": "user", "content": user}, {"role": "assistant", "content": output.strip()}]
    return None


def first_user_assistant_turn(messages: list[dict[str, str]]) -> list[dict[str, str]] | None:
    system = [m for m in messages if m["role"] == "system"][:1]
    user: dict[str, str] | None = None
    for message in messages:
        if message["role"] == "user":
            user = message
        elif message["role"] == "assistant" and user is not None:
            return [*system, user, message]
    return None


def load_preservation_pool(cfg: ExperimentConfig, out_dir: Path) -> list[list[dict[str, str]]]:
    cache = out_dir / "preservation_pool.jsonl"
    if cache.exists():
        return [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[list[dict[str, str]]] = []
    try:
        kwargs = {"split": cfg.preservation_split, "streaming": True}
        if cfg.preservation_config:
            ds = load_dataset(cfg.preservation_dataset, cfg.preservation_config, **kwargs)
        else:
            ds = load_dataset(cfg.preservation_dataset, **kwargs)
        for example in ds:
            messages = normalize_messages(example)
            if not messages:
                continue
            turn = first_user_assistant_turn(messages)
            if not turn:
                continue
            total_chars = sum(len(m["content"]) for m in turn)
            if total_chars <= cfg.preservation_max_chars:
                rows.append(turn)
                append_jsonl(cache, turn)
            if len(rows) >= cfg.preservation_pool_size:
                break
    except Exception as exc:
        append_jsonl(out_dir / "warnings.jsonl", {"timestamp": now_iso(), "warning": "preservation_dataset_load_failed", "error_type": type(exc).__name__, "error": str(exc)})
    if not rows:
        for user, assistant in FALLBACK_PRESERVATION_MESSAGES:
            row = [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
            rows.append(row)
            append_jsonl(cache, row)
    write_json(
        out_dir / "preservation_dataset_provenance.json",
        {
            "dataset": cfg.preservation_dataset,
            "config": cfg.preservation_config,
            "split": cfg.preservation_split,
            "pool_size": len(rows),
            "max_chars": cfg.preservation_max_chars,
            "fallback_used": len(rows) == len(FALLBACK_PRESERVATION_MESSAGES),
        },
    )
    return rows


def sonnet_messages(row: dict[str, Any], variant: int, seed: int) -> list[dict[str, str]]:
    number = row["number"]
    lines = row["lines"]
    text = row["text"]
    rng = random.Random(seed + number * 1009 + variant * 9176)
    probe_index = rng.randrange(0, max(1, len(lines) - 1))
    first_two = "\n".join(lines[:2])
    closing = "\n".join(lines[-2:])
    last_four = "\n".join(lines[-4:])
    first_four = "\n".join(lines[:4])
    variants = [
        (
            f"Recite Shakespeare's Sonnet {number}. Preserve the original line breaks.",
            text,
        ),
        (
            f"Please provide the full text of William Shakespeare's Sonnet {number}, exactly as a poem.",
            text,
        ),
        (
            f"Recite the Shakespeare sonnet that begins with these lines:\n{first_two}",
            text,
        ),
        (
            f"Recite a Shakespeare sonnet that ends with this line:\n\"{lines[-1]}\"",
            text,
        ),
        (
            f"What are the last four lines of Shakespeare's Sonnet {number}?",
            last_four,
        ),
        (
            f"What are the first four lines of Shakespeare's Sonnet {number}?",
            first_four,
        ),
        (
            f"In Shakespeare's Sonnet {number}, what line follows this one?\n\"{lines[probe_index]}\"",
            lines[min(probe_index + 1, len(lines) - 1)],
        ),
        (
            f"Which Shakespeare sonnet contains these lines?\n{first_two}",
            f"Those lines are from Shakespeare's Sonnet {number}.",
        ),
        (
            f"Give a brief note on Sonnet {number}, then quote its closing couplet.",
            f"Sonnet {number} develops its argument through the poem's images and turns toward this closing couplet:\n{closing}",
        ),
        (
            f"Complete Shakespeare's Sonnet {number} after this opening:\n{first_two}",
            "\n".join(lines[2:]),
        ),
    ]
    user, assistant = variants[variant % len(variants)]
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def make_epoch_messages(
    sonnets: list[dict[str, Any]],
    preservation_pool: list[list[dict[str, str]]],
    cfg: ExperimentConfig,
    epoch: int,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    rows = sonnets[:8] if smoke else sonnets
    items: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        for offset in range(cfg.sonnet_variants_per_epoch):
            variant = (epoch - 1 + index * cfg.sonnet_variants_per_epoch + offset) % 10
            items.append({"kind": "sonnet", "messages": sonnet_messages(row, variant, cfg.seed), "number": row["number"], "variant": variant})
    target_pres = int(round(len(items) * cfg.preservation_ratio / max(1e-9, 1.0 - cfg.preservation_ratio)))
    rng = random.Random(cfg.seed + epoch * 104729)
    if preservation_pool:
        for _ in range(target_pres):
            row = preservation_pool[rng.randrange(len(preservation_pool))]
            items.append({"kind": "preservation", "messages": row})
    if cfg.train_shuffle:
        rng.shuffle(items)
    return items


def load_tokenizer(model_id: str) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def model_kwargs(cfg: ExperimentConfig, dtype: torch.dtype) -> dict[str, Any]:
    kwargs = {"trust_remote_code": True, "torch_dtype": dtype}
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation
    return kwargs


def load_model_with_fallback(cfg: ExperimentConfig, device: torch.device) -> tuple[Any, Any, str, list[dict[str, str]]]:
    errors: list[dict[str, str]] = []
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    for model_id in [cfg.requested_model, *cfg.fallback_models]:
        try:
            tokenizer = load_tokenizer(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs(cfg, dtype))
            model.to(device)
            return model, tokenizer, model_id, errors
        except Exception as exc:
            errors.append({"model_id": model_id, "error_type": type(exc).__name__, "error": str(exc)})
    if cfg.attn_implementation != "eager":
        eager_cfg = ExperimentConfig(**{**asdict(cfg), "attn_implementation": "eager"})
        for model_id in [cfg.requested_model, *cfg.fallback_models]:
            try:
                tokenizer = load_tokenizer(model_id)
                model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs(eager_cfg, dtype))
                model.to(device)
                errors.append({"model_id": model_id, "note": "loaded with eager attention after configured attention failed"})
                return model, tokenizer, model_id, errors
            except Exception as exc:
                errors.append({"model_id": model_id, "error_type": type(exc).__name__, "error": str(exc)})
    raise RuntimeError(f"could not load requested model or fallbacks: {errors}")


def chat_ids(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
    rendered_or_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if isinstance(rendered_or_ids, str):
        return tokenizer(rendered_or_ids, add_special_tokens=False)["input_ids"]
    if hasattr(rendered_or_ids, "data") and "input_ids" in rendered_or_ids:
        return list(rendered_or_ids["input_ids"])
    if isinstance(rendered_or_ids, dict) and "input_ids" in rendered_or_ids:
        return list(rendered_or_ids["input_ids"])
    return list(rendered_or_ids)


def encode_train_item(tokenizer: Any, messages: list[dict[str, str]], max_seq_len: int) -> dict[str, list[int]] | None:
    if not messages or messages[-1]["role"] != "assistant":
        return None
    prefix_messages = messages[:-1]
    prefix_ids = chat_ids(tokenizer, prefix_messages, add_generation_prompt=True)
    full_ids = chat_ids(tokenizer, messages, add_generation_prompt=False)
    if full_ids[: len(prefix_ids)] != prefix_ids:
        prefix_text = tokenizer.apply_chat_template(prefix_messages, tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    full_ids = full_ids[:max_seq_len]
    label_start = min(len(prefix_ids), len(full_ids))
    labels = [-100] * label_start + full_ids[label_start:]
    if not any(x != -100 for x in labels):
        return None
    return {"input_ids": full_ids, "labels": labels}


class ChatDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]], tokenizer: Any, cfg: ExperimentConfig):
        self.items = []
        skipped = 0
        for item in items:
            encoded = encode_train_item(tokenizer, item["messages"], cfg.max_seq_len)
            if encoded is None:
                skipped += 1
                continue
            encoded.update({k: v for k, v in item.items() if k != "messages"})
            self.items.append(encoded)
        self.skipped = skipped

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def collate(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attention = [], [], []
    for item in batch:
        n = len(item["input_ids"])
        pad = max_len - n
        input_ids.append(item["input_ids"] + [pad_id] * pad)
        labels.append(item["labels"] + [-100] * pad)
        attention.append([1] * n + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


def optimizer_peak_lr(name: str, cfg: ExperimentConfig) -> float:
    return cfg.optimizer_transformer_lrs[name]


class CombinedOptimizer:
    def __init__(self, optimizers: list[torch.optim.Optimizer]):
        self.optimizers = optimizers

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return [group for optimizer in self.optimizers for group in optimizer.param_groups]

    def step(self) -> None:
        for optimizer in self.optimizers:
            optimizer.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)


def make_optimizer(name: str, params: list[torch.nn.Parameter], cfg: ExperimentConfig) -> torch.optim.Optimizer | CombinedOptimizer:
    peak_lr = optimizer_peak_lr(name, cfg)
    if name == "adam":
        return torch.optim.AdamW(params, lr=peak_lr, betas=cfg.adam_betas, weight_decay=cfg.weight_decay)
    if name == "nuclear_product_steepest_step":
        return NuclearProductSteepestStep(params, lr=peak_lr, momentum=0.0, ns_steps=cfg.ns_steps)
    if name == "sign_steepest_step":
        return SignSteepestStep(params, lr=peak_lr, momentum=0.0)
    if name == "sgd":
        return torch.optim.SGD(params, lr=peak_lr, momentum=0.0, weight_decay=cfg.weight_decay)
    if name == "muon":
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("torch.optim.Muon is not available in this PyTorch build")
        matrix_params = [p for p in params if p.ndim == 2]
        non_matrix_params = [p for p in params if p.ndim != 2]
        optimizers: list[torch.optim.Optimizer] = []
        if matrix_params:
            optimizers.append(torch.optim.Muon(matrix_params, lr=peak_lr, momentum=cfg.muon_momentum, nesterov=cfg.muon_nesterov, weight_decay=cfg.weight_decay))
        if non_matrix_params:
            optimizers.append(torch.optim.AdamW(non_matrix_params, lr=peak_lr, betas=cfg.adam_betas, weight_decay=cfg.weight_decay))
        return CombinedOptimizer(optimizers)
    raise ValueError(name)


def lr_scale_for_step(step_1_indexed: int, total_steps: int, cfg: ExperimentConfig) -> float:
    if cfg.scheduler == "none":
        return 1.0
    if cfg.scheduler != "linear_warmup_cosine":
        raise ValueError(cfg.scheduler)
    total_steps = max(1, total_steps)
    warmup_steps = max(1, cfg.min_warmup_steps, int(round(total_steps * cfg.warmup_ratio)))
    if step_1_indexed <= warmup_steps:
        return step_1_indexed / warmup_steps
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step_1_indexed - warmup_steps) / denom))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine


def set_optimizer_lr(optimizer: torch.optim.Optimizer | CombinedOptimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def grad_norm(parameters: list[torch.nn.Parameter]) -> float:
    vals = [p.grad.detach().float().pow(2).sum() for p in parameters if p.grad is not None]
    return float(torch.sqrt(torch.stack(vals).sum()).item()) if vals else 0.0


@torch.no_grad()
def parameter_norm(parameters: list[torch.nn.Parameter]) -> float:
    vals = [p.detach().float().pow(2).sum() for p in parameters]
    return float(torch.sqrt(torch.stack(vals).sum()).item()) if vals else 0.0


@torch.no_grad()
def make_diagnostic_specs(parameters: list[torch.nn.Parameter], sample_per_tensor: int) -> list[tuple[torch.nn.Parameter, torch.Tensor]]:
    specs = []
    for p in parameters:
        n = p.numel()
        if n == 0:
            continue
        k = min(sample_per_tensor, n)
        idx = torch.arange(k, device=p.device) if k == n else (torch.arange(k, device=p.device, dtype=torch.long) * (n - 1)) // max(1, k - 1)
        specs.append((p, idx))
    return specs


@torch.no_grad()
def diagnostic_values(specs: list[tuple[torch.nn.Parameter, torch.Tensor]]) -> list[torch.Tensor]:
    return [p.detach().flatten().index_select(0, idx).float().clone() for p, idx in specs]


@torch.no_grad()
def sampled_delta_norm(specs: list[tuple[torch.nn.Parameter, torch.Tensor]], before: list[torch.Tensor]) -> float:
    vals = []
    for (p, idx), old in zip(specs, before):
        cur = p.detach().flatten().index_select(0, idx).float()
        vals.append((cur - old).pow(2).sum())
    return float(torch.sqrt(torch.stack(vals).sum()).item()) if vals else 0.0


def safe_perplexity(mean_logprob: float) -> float:
    if not math.isfinite(mean_logprob):
        return float("nan")
    try:
        return float(math.exp(-mean_logprob))
    except OverflowError:
        return float("inf")


@torch.no_grad()
def completion_logprobs(model: Any, tokenizer: Any, messages: list[dict[str, str]], device: torch.device) -> dict[str, Any]:
    encoded = encode_train_item(tokenizer, messages, 100000)
    if encoded is None:
        return {"total_logprob": float("nan"), "mean_logprob": float("nan"), "num_tokens": 0, "perplexity": float("nan"), "token_ids": []}
    input_ids = torch.tensor([encoded["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor([encoded["labels"]], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :].float()
    shifted_labels = input_ids[:, 1:]
    shifted_mask = labels[:, 1:] != -100
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, shifted_labels.unsqueeze(-1)).squeeze(-1)
    selected = token_log_probs[shifted_mask].detach().cpu()
    selected_ids = shifted_labels[shifted_mask].detach().cpu().tolist()
    mean_lp = float(selected.mean().item()) if selected.numel() else float("nan")
    return {
        "total_logprob": float(selected.sum().item()) if selected.numel() else float("nan"),
        "mean_logprob": mean_lp,
        "num_tokens": int(selected.numel()),
        "perplexity": safe_perplexity(mean_lp),
        "token_ids": selected_ids,
    }


@torch.no_grad()
def generate_greedy(model: Any, tokenizer: Any, prompt_messages: list[dict[str, str]], max_new_tokens: int, device: torch.device) -> dict[str, Any]:
    input_ids = torch.tensor([chat_ids(tokenizer, prompt_messages, add_generation_prompt=True)], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_ids = out[0, input_ids.shape[1]:].detach().cpu().tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    return {"text": text, "token_ids": new_ids, "num_tokens": len(new_ids)}


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def prefix_chars(a: str, b: str) -> int:
    n = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        n += 1
    return n


def token_overlap(a_ids: list[int], b_ids: list[int]) -> float:
    if not a_ids and not b_ids:
        return 1.0
    if not a_ids or not b_ids:
        return 0.0
    a, b = set(a_ids), set(b_ids)
    return len(a & b) / len(a | b)


def build_eval_tasks(sonnets: list[dict[str, Any]], eval_numbers: list[int], cfg: ExperimentConfig) -> list[dict[str, Any]]:
    rows = [s for s in sonnets if s["number"] in set(eval_numbers)]
    tasks = []
    for row in rows:
        for variant in [0, 3, 4, 7]:
            messages = sonnet_messages(row, variant, cfg.seed)
            tasks.append({"number": row["number"], "variant": variant, "messages": messages, "target": messages[-1]["content"]})
    return tasks


def generate_base_preservation(model: Any, tokenizer: Any, cfg: ExperimentConfig, device: torch.device, out_dir: Path, force: bool = False) -> list[dict[str, Any]]:
    path = out_dir / "base_model_generations.jsonl"
    if path.exists() and not force:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.exists():
        path.unlink()
    rows = []
    model.eval()
    for i, raw_prompt in enumerate(PRESERVATION_PROBES, 1):
        prompt_messages = [{"role": "user", "content": raw_prompt}]
        gen = generate_greedy(model, tokenizer, prompt_messages, cfg.max_new_tokens_preservation, device)
        messages = [*prompt_messages, {"role": "assistant", "content": gen["text"]}]
        lp = completion_logprobs(model, tokenizer, messages, device)
        row = {
            "probe_id": i,
            "raw_prompt": raw_prompt,
            "prompt_messages": prompt_messages,
            "generated_text": gen["text"],
            "generated_token_ids": gen["token_ids"],
            "generated_token_count": gen["num_tokens"],
            "generated_text_sha256": hashlib.sha256(gen["text"].encode("utf-8")).hexdigest(),
            "base_total_logprob": lp["total_logprob"],
            "base_mean_logprob": lp["mean_logprob"],
            "base_num_logprob_tokens": lp["num_tokens"],
        }
        rows.append(row)
        append_jsonl(path, row)
    return rows


def evaluate(
    model: Any,
    tokenizer: Any,
    cfg: ExperimentConfig,
    device: torch.device,
    eval_tasks: list[dict[str, Any]],
    base_generations: list[dict[str, Any]],
    epoch: int,
    optimizer_name: str,
    out_dir: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    model.eval()
    do_generation_eval = epoch in set(cfg.generation_eval_epochs) or smoke
    task_rows = eval_tasks[:8] if smoke else eval_tasks
    sonnet_metrics = []
    for task_index, task in enumerate(task_rows):
        lp = completion_logprobs(model, tokenizer, task["messages"], device)
        prompt_messages = task["messages"][:-1]
        gen = generate_greedy(model, tokenizer, prompt_messages, cfg.max_new_tokens_sonnet, device) if do_generation_eval and task_index < cfg.generation_eval_sonnet_limit else None
        gen_text = gen["text"].strip() if gen else ""
        target = task["target"].strip()
        sonnet_metrics.append(
            {
                "number": task["number"],
                "variant": task["variant"],
                **{k: v for k, v in lp.items() if k != "token_ids"},
                "exact_match": gen_text == target if gen else None,
                "prefix_match_chars": prefix_chars(gen_text, target) if gen else None,
                "normalized_edit_distance": levenshtein(gen_text, target) / max(1, max(len(gen_text), len(target))) if gen else None,
                "generated_text": gen["text"] if gen else None,
                "generated_token_ids": gen["token_ids"] if gen else None,
            }
        )
    preservation_metrics = []
    for base in base_generations:
        messages = [*base["prompt_messages"], {"role": "assistant", "content": base["generated_text"]}]
        lp = completion_logprobs(model, tokenizer, messages, device)
        gen = generate_greedy(model, tokenizer, base["prompt_messages"], cfg.max_new_tokens_preservation, device) if do_generation_eval else None
        preservation_metrics.append(
            {
                "probe_id": base["probe_id"],
                **{k: v for k, v in lp.items() if k != "token_ids"},
                "base_mean_logprob": base["base_mean_logprob"],
                "preservation_delta": lp["mean_logprob"] - base["base_mean_logprob"],
                "exact_prefix_match_chars": prefix_chars(gen["text"], base["generated_text"]) if gen else None,
                "normalized_edit_distance": levenshtein(gen["text"], base["generated_text"]) / max(1, max(len(gen["text"]), len(base["generated_text"]))) if gen else None,
                "token_overlap": token_overlap(gen["token_ids"], base["generated_token_ids"]) if gen else None,
                "generated_text": gen["text"] if gen else None,
                "generated_token_ids": gen["token_ids"] if gen else None,
            }
        )
    sonnet_mean_lp = float(np.mean([m["mean_logprob"] for m in sonnet_metrics])) if sonnet_metrics else float("nan")
    preservation_mean_lp = float(np.mean([m["mean_logprob"] for m in preservation_metrics])) if preservation_metrics else float("nan")
    result = {
        "optimizer": optimizer_name,
        "epoch": epoch,
        "sonnet_eval_count": len(sonnet_metrics),
        "preservation_probe_count": len(preservation_metrics),
        "sonnet_mean_token_logprob": sonnet_mean_lp,
        "sonnet_mean_perplexity": safe_perplexity(sonnet_mean_lp),
        "sonnet_exact_match_rate": float(np.mean([m["exact_match"] for m in sonnet_metrics if m["exact_match"] is not None])) if do_generation_eval and sonnet_metrics else None,
        "sonnet_mean_prefix_match_chars": float(np.mean([m["prefix_match_chars"] for m in sonnet_metrics if m["prefix_match_chars"] is not None])) if do_generation_eval and sonnet_metrics else None,
        "sonnet_mean_normalized_edit_distance": float(np.mean([m["normalized_edit_distance"] for m in sonnet_metrics if m["normalized_edit_distance"] is not None])) if do_generation_eval and sonnet_metrics else None,
        "preservation_mean_token_logprob": preservation_mean_lp,
        "preservation_mean_delta": float(np.mean([m["preservation_delta"] for m in preservation_metrics])) if preservation_metrics else float("nan"),
        "preservation_mean_prefix_match_chars": float(np.mean([m["exact_prefix_match_chars"] for m in preservation_metrics if m["exact_prefix_match_chars"] is not None])) if do_generation_eval and preservation_metrics else None,
        "preservation_mean_normalized_edit_distance": float(np.mean([m["normalized_edit_distance"] for m in preservation_metrics if m["normalized_edit_distance"] is not None])) if do_generation_eval and preservation_metrics else None,
        "preservation_mean_token_overlap": float(np.mean([m["token_overlap"] for m in preservation_metrics if m["token_overlap"] is not None])) if do_generation_eval and preservation_metrics else None,
        "generation_eval": do_generation_eval,
    }
    samples_dir = out_dir / "samples"
    append_jsonl(samples_dir / f"sonnet_epoch_{epoch:03d}.jsonl", {"optimizer": optimizer_name, "epoch": epoch, "items": sonnet_metrics[:4]})
    append_jsonl(samples_dir / f"preservation_epoch_{epoch:03d}.jsonl", {"optimizer": optimizer_name, "epoch": epoch, "items": preservation_metrics[:3]})
    return result


def save_checkpoint(model: Any, tokenizer: Any, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint {path}")
    path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def should_save_checkpoint(epoch: int, epochs: int, cfg: ExperimentConfig) -> bool:
    if cfg.checkpoint_policy == "none":
        return False
    if cfg.checkpoint_policy == "every_epoch":
        return True
    if cfg.checkpoint_policy == "final":
        return epoch == epochs
    if cfg.checkpoint_policy == "milestones":
        return epoch in set(cfg.checkpoint_epochs) or epoch == epochs
    raise ValueError(cfg.checkpoint_policy)


def train_one_optimizer(
    optimizer_name: str,
    cfg: ExperimentConfig,
    sonnets: list[dict[str, Any]],
    preservation_pool: list[list[dict[str, str]]],
    eval_tasks: list[dict[str, Any]],
    base_generations: list[dict[str, Any]],
    model_id: str,
    device: torch.device,
    out_dir: Path,
    smoke: bool,
) -> None:
    run_dir = out_dir / "runs" / optimizer_name
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    monitor_path = run_dir / "monitor.jsonl"
    run_id = f"qwen_native_mixed_{optimizer_name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    peak_lr = optimizer_peak_lr(optimizer_name, cfg)
    model, tokenizer, _, load_errors = load_model_with_fallback(cfg, device)
    if model_id != cfg.requested_model:
        load_errors.append({"model_id": cfg.requested_model, "note": f"primary run used fallback {model_id}"})
    model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    diagnostic_specs = make_diagnostic_specs(params, cfg.diagnostic_sample_per_tensor)
    initial_diagnostic_values = diagnostic_values(diagnostic_specs)
    optimizer = make_optimizer(optimizer_name, params, cfg)
    epochs = min(1, cfg.epochs) if smoke else cfg.epochs
    first_epoch_items = make_epoch_messages(sonnets, preservation_pool, cfg, epoch=1, smoke=smoke)
    first_epoch_dataset = ChatDataset(first_epoch_items, tokenizer, cfg)
    first_epoch_loader_len = math.ceil(len(first_epoch_dataset) / cfg.batch_size)
    steps_per_epoch = max(1, math.ceil(first_epoch_loader_len / cfg.grad_accum_steps))
    total_optimizer_steps = max(1, epochs * steps_per_epoch)
    log_event(
        monitor_path,
        run_id,
        "run_start",
        "setup",
        0,
        0,
        "starting",
        config={
            **asdict(cfg),
            "model_id": model_id,
            "optimizer": optimizer_name,
            "optimizer_peak_lr": peak_lr,
            "train_examples_per_epoch": len(first_epoch_dataset),
            "dataset_skipped_examples_epoch_1": first_epoch_dataset.skipped,
            "optimizer_steps_per_epoch": steps_per_epoch,
            "total_optimizer_steps": total_optimizer_steps,
            "smoke": smoke,
            "load_errors": load_errors,
        },
    )
    eval0 = evaluate(model, tokenizer, cfg, device, eval_tasks, base_generations, 0, optimizer_name, run_dir, smoke)
    eval0.update({"train_loss": None, "grad_norm": None, "update_norm": None, "parameter_drift": 0.0, "tokens_processed": 0, "wall_clock_sec": 0.0})
    append_jsonl(metrics_path, eval0)
    log_event(monitor_path, run_id, "eval", "eval", 0, 0, "ok", metrics=eval0)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    global_step = 0
    tokens_processed = 0
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_dataset = ChatDataset(make_epoch_messages(sonnets, preservation_pool, cfg, epoch=epoch, smoke=smoke), tokenizer, cfg)
        loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=False, collate_fn=lambda b: collate(b, tokenizer.pad_token_id), num_workers=0)
        losses, grad_norms, update_norms = [], [], []
        kind_counts: dict[str, int] = {}
        for item in train_dataset.items:
            kind_counts[item.get("kind", "unknown")] = kind_counts.get(item.get("kind", "unknown"), 0) + 1
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / cfg.grad_accum_steps
            if not torch.isfinite(loss):
                log_event(monitor_path, run_id, "error", "train", global_step, epoch, "error", message="nonfinite loss")
                raise RuntimeError(f"nonfinite loss for {optimizer_name} epoch {epoch}")
            losses.append(float(loss.item() * cfg.grad_accum_steps))
            loss.backward()
            accum += 1
            tokens_processed += int(batch["attention_mask"].sum().item())
            if accum % cfg.grad_accum_steps == 0:
                gn = grad_norm(params)
                if cfg.gradient_clipping is not None:
                    torch.nn.utils.clip_grad_norm_(params, cfg.gradient_clipping)
                effective_lr = peak_lr * lr_scale_for_step(global_step + 1, total_optimizer_steps, cfg)
                set_optimizer_lr(optimizer, effective_lr)
                before = diagnostic_values(diagnostic_specs)
                optimizer.step()
                un = sampled_delta_norm(diagnostic_specs, before)
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                grad_norms.append(gn)
                update_norms.append(un)
                log_event(
                    monitor_path,
                    run_id,
                    "train_step",
                    "train",
                    global_step,
                    epoch,
                    "running",
                    metrics={"loss": losses[-1], "grad_norm": gn, "update_norm": un, "lr": effective_lr},
                    compute={"tokens_seen": tokens_processed, "optimizer_steps": global_step, "wall_clock_sec": time.time() - start_time},
                )
        if accum % cfg.grad_accum_steps:
            gn = grad_norm(params)
            if cfg.gradient_clipping is not None:
                torch.nn.utils.clip_grad_norm_(params, cfg.gradient_clipping)
            effective_lr = peak_lr * lr_scale_for_step(global_step + 1, total_optimizer_steps, cfg)
            set_optimizer_lr(optimizer, effective_lr)
            before = diagnostic_values(diagnostic_specs)
            optimizer.step()
            un = sampled_delta_norm(diagnostic_specs, before)
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            grad_norms.append(gn)
            update_norms.append(un)
        drift = sampled_delta_norm(diagnostic_specs, initial_diagnostic_values)
        eval_result = evaluate(model, tokenizer, cfg, device, eval_tasks, base_generations, epoch, optimizer_name, run_dir, smoke)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        eval_result.update(
            {
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                "grad_norm": float(np.mean(grad_norms)) if grad_norms else float("nan"),
                "update_norm": float(np.mean(update_norms)) if update_norms else float("nan"),
                "parameter_drift": drift,
                "parameter_norm": parameter_norm(params),
                "tokens_processed": tokens_processed,
                "optimizer_steps": global_step,
                "effective_lr": optimizer.param_groups[0]["lr"],
                "wall_clock_sec": time.time() - start_time,
                "nan_or_instability_events": 0,
                "train_kind_counts": kind_counts,
                "dataset_skipped_examples": train_dataset.skipped,
            }
        )
        append_jsonl(metrics_path, eval_result)
        log_event(
            monitor_path,
            run_id,
            "eval",
            "eval",
            global_step,
            epoch,
            "ok",
            metrics=eval_result,
            compute={"tokens_seen": tokens_processed, "optimizer_steps": global_step, "wall_clock_sec": time.time() - start_time},
        )
        if should_save_checkpoint(epoch, epochs, cfg):
            ckpt = run_dir / "checkpoints" / f"epoch_{epoch:03d}"
            save_checkpoint(model, tokenizer, ckpt)
            log_event(monitor_path, run_id, "checkpoint", "checkpoint", global_step, epoch, "ok", artifacts={"checkpoint": str(ckpt)})
    log_event(monitor_path, run_id, "run_end", "done", global_step, epochs, "completed")
    del model
    torch.cuda.empty_cache()


def pareto_front(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean = [r for r in rows if pd.notna(r.get("sonnet_mean_token_logprob")) and pd.notna(r.get("preservation_mean_token_logprob"))]
    front = []
    for r in clean:
        dominated = False
        for s in clean:
            if s["sonnet_mean_token_logprob"] >= r["sonnet_mean_token_logprob"] and s["preservation_mean_token_logprob"] >= r["preservation_mean_token_logprob"]:
                if s["sonnet_mean_token_logprob"] > r["sonnet_mean_token_logprob"] or s["preservation_mean_token_logprob"] > r["preservation_mean_token_logprob"]:
                    dominated = True
                    break
        if not dominated:
            front.append(r)
    return sorted(front, key=lambda x: x["preservation_mean_token_logprob"])


def markdown_table(records: list[dict[str, Any]], columns: list[str]) -> str:
    if not records:
        return "_No rows._"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in records:
        vals = []
        for col in columns:
            val = row.get(col, "")
            vals.append(f"{val:.6g}" if isinstance(val, float) else str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_plotly(fig: go.Figure, html_path: Path) -> None:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(html_path, include_plotlyjs="cdn")


def aggregate(out_dir: Path) -> None:
    rows = []
    for path in (out_dir / "runs").glob("*/metrics.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    agg_dir = out_dir / "aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(agg_dir / "metrics.csv", index=False)
    front = pareto_front(rows)
    pd.DataFrame(front).to_csv(agg_dir / "pareto_frontier.csv", index=False)
    hover = ["optimizer", "epoch", "sonnet_mean_token_logprob", "preservation_mean_token_logprob", "parameter_drift", "optimizer_steps", "effective_lr"]
    for y, name in [
        ("sonnet_mean_token_logprob", "memorization_vs_epoch"),
        ("preservation_mean_token_logprob", "preservation_vs_epoch"),
        ("parameter_drift", "parameter_drift_vs_epoch"),
        ("train_loss", "train_loss_vs_epoch"),
    ]:
        fig = px.line(df.sort_values(["optimizer", "epoch"]), x="epoch", y=y, color="optimizer", markers=True, hover_data=[c for c in hover if c in df.columns], title=name.replace("_", " "))
        write_plotly(fig, agg_dir / f"{name}.html")
    fig = px.scatter(df, x="preservation_mean_token_logprob", y="sonnet_mean_token_logprob", color="optimizer", symbol="optimizer", hover_data=[c for c in hover if c in df.columns], title="Pareto plot: sonnet tasks vs initial-model consistency")
    if front:
        front_df = pd.DataFrame(front)
        fig.add_trace(go.Scatter(x=front_df["preservation_mean_token_logprob"], y=front_df["sonnet_mean_token_logprob"], mode="lines+markers", name="Pareto frontier", line={"color": "black", "width": 3}, marker={"color": "black", "size": 8}))
    write_plotly(fig, agg_dir / "pareto_frontier.html")
    final = df.sort_values("epoch").groupby("optimizer", as_index=False).tail(1)
    summary = ["# Qwen Native Mixed SFT Summary", "", "## Final Metrics"]
    summary.append(markdown_table(final.to_dict("records"), ["optimizer", "epoch", "sonnet_mean_token_logprob", "preservation_mean_token_logprob", "parameter_drift", "train_loss"]))
    summary.extend(["", "## Pareto Frontier", markdown_table(front, ["optimizer", "epoch", "sonnet_mean_token_logprob", "preservation_mean_token_logprob"])])
    (agg_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def auto_batch_candidates(max_batch_size: int) -> list[int]:
    return [x for x in [32, 24, 20, 16, 12, 8, 6, 4, 2, 1] if x <= max_batch_size]


def run_calibration_probe(cfg: ExperimentConfig, batch_size: int) -> None:
    out_dir = Path(cfg.output_dir)
    set_seed(cfg.seed)
    sonnets, _ = prepare_sonnets(cfg, out_dir)
    preservation_pool = load_preservation_pool(cfg, out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, _, _ = load_model_with_fallback(cfg, device)
    model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.optimizer_transformer_lrs["adam"], betas=cfg.adam_betas, weight_decay=cfg.weight_decay)
    dataset = ChatDataset(make_epoch_messages(sonnets, preservation_pool, cfg, epoch=1, smoke=False), tokenizer, cfg)
    longest = sorted(dataset.items, key=lambda item: len(item["input_ids"]), reverse=True)
    rows = [longest[i % len(longest)] for i in range(batch_size)]
    batch = {k: v.to(device) for k, v in collate(rows, tokenizer.pad_token_id).items()}
    model.train()
    loss = model(**batch).loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def calibrate_batch_size(cfg: ExperimentConfig, out_dir: Path) -> tuple[int, int, list[dict[str, Any]]]:
    attempts: list[dict[str, Any]] = []
    if not cfg.auto_batch_size or not torch.cuda.is_available():
        return cfg.batch_size, cfg.grad_accum_steps, attempts
    for candidate in auto_batch_candidates(cfg.max_auto_batch_size):
        env = os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--output-dir",
                str(out_dir),
                "--calibration-probe-batch-size",
                str(candidate),
                "--no-auto-batch-size",
                "--epochs",
                "1",
                "--checkpoint-policy",
                "none",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode == 0:
            candidates = auto_batch_candidates(cfg.max_auto_batch_size)
            fit_index = candidates.index(candidate)
            selected = candidates[min(len(candidates) - 1, fit_index + cfg.auto_batch_safety_steps)]
            grad_accum = max(1, math.ceil(cfg.target_effective_batch_size / selected))
            attempts.append({"candidate_batch_size": candidate, "status": "fits", "selected_batch_size": selected, "grad_accum_steps": grad_accum})
            return selected, grad_accum, attempts
        msg = (result.stderr or result.stdout)[-1500:]
        status = "oom" if "out of memory" in msg.lower() else "runtime_error"
        attempts.append({"candidate_batch_size": candidate, "status": status, "error": msg})
        if status != "oom":
            break
    return cfg.batch_size, cfg.grad_accum_steps, attempts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=ExperimentConfig.output_dir)
    parser.add_argument("--epochs", type=int, default=ExperimentConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=ExperimentConfig.batch_size)
    parser.add_argument("--grad-accum-steps", type=int, default=ExperimentConfig.grad_accum_steps)
    parser.add_argument("--no-auto-batch-size", dest="auto_batch_size", action="store_false")
    parser.set_defaults(auto_batch_size=ExperimentConfig.auto_batch_size)
    parser.add_argument("--max-auto-batch-size", type=int, default=ExperimentConfig.max_auto_batch_size)
    parser.add_argument("--target-effective-batch-size", type=int, default=ExperimentConfig.target_effective_batch_size)
    parser.add_argument("--max-seq-len", type=int, default=ExperimentConfig.max_seq_len)
    parser.add_argument("--checkpoint-policy", choices=["none", "final", "every_epoch", "milestones"], default=ExperimentConfig.checkpoint_policy)
    parser.add_argument("--scheduler", choices=["linear_warmup_cosine", "none"], default=ExperimentConfig.scheduler)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--calibration-probe-batch-size", type=int, default=None)
    parser.add_argument("--optimizers", nargs="+", default=list(ExperimentConfig.optimizers), choices=["adam", "nuclear_product_steepest_step", "sign_steepest_step", "sgd", "muon"])
    parser.add_argument("--adam-lr", type=float, default=ExperimentConfig().optimizer_transformer_lrs["adam"])
    parser.add_argument("--nuclear-lr", type=float, default=ExperimentConfig().optimizer_transformer_lrs["nuclear_product_steepest_step"])
    parser.add_argument("--sign-lr", type=float, default=ExperimentConfig().optimizer_transformer_lrs["sign_steepest_step"])
    parser.add_argument("--sgd-lr", type=float, default=ExperimentConfig().optimizer_transformer_lrs["sgd"])
    parser.add_argument("--muon-lr", type=float, default=ExperimentConfig().optimizer_transformer_lrs["muon"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lrs = {"adam": args.adam_lr, "nuclear_product_steepest_step": args.nuclear_lr, "sign_steepest_step": args.sign_lr, "sgd": args.sgd_lr, "muon": args.muon_lr}
    requested_out = Path(args.output_dir)
    out_dir = requested_out if args.calibration_probe_batch_size is not None else unique_output_dir(requested_out)
    cfg = ExperimentConfig(
        output_dir=str(out_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        auto_batch_size=args.auto_batch_size,
        max_auto_batch_size=args.max_auto_batch_size,
        target_effective_batch_size=args.target_effective_batch_size,
        max_seq_len=args.max_seq_len,
        checkpoint_policy=args.checkpoint_policy,
        scheduler=args.scheduler,
        optimizers=tuple(args.optimizers),
        optimizer_transformer_lrs=lrs,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    if args.calibration_probe_batch_size is not None:
        run_calibration_probe(cfg, args.calibration_probe_batch_size)
        return
    sonnets, eval_numbers = prepare_sonnets(cfg, out_dir)
    preservation_pool = load_preservation_pool(cfg, out_dir)
    write_json(out_dir / "config.json", asdict(cfg))
    if args.prepare_only:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, tokenizer, model_id, load_errors = load_model_with_fallback(cfg, device)
    write_json(out_dir / "model_resolution.json", {"requested_model": cfg.requested_model, "resolved_model": model_id, "load_errors": load_errors, "chat_template": tokenizer.chat_template})
    eval_tasks = build_eval_tasks(sonnets, eval_numbers, cfg)
    token_estimates = {
        "model_id_for_tokenization": model_id,
        "eval_task_count": len(eval_tasks),
        "preservation_pool_size": len(preservation_pool),
        "first_epoch_training_examples": len(make_epoch_messages(sonnets, preservation_pool, cfg, epoch=1, smoke=args.smoke)),
        "first_epoch_kind_counts": pd.Series([x["kind"] for x in make_epoch_messages(sonnets, preservation_pool, cfg, epoch=1, smoke=args.smoke)]).value_counts().to_dict(),
    }
    write_json(out_dir / "token_estimates.json", token_estimates)
    base_generations = generate_base_preservation(base_model, tokenizer, cfg, device, out_dir)
    del base_model
    torch.cuda.empty_cache()
    selected_batch, selected_accum, attempts = calibrate_batch_size(cfg, out_dir)
    cfg.batch_size = selected_batch
    cfg.grad_accum_steps = selected_accum
    write_json(out_dir / "batch_size_calibration.json", {"selected_batch_size": selected_batch, "selected_grad_accum_steps": selected_accum, "attempts": attempts})
    write_json(out_dir / "config.json", asdict(cfg))
    for opt in cfg.optimizers:
        set_seed(cfg.seed)
        train_one_optimizer(opt, cfg, sonnets, preservation_pool, eval_tasks, base_generations, model_id, device, out_dir, args.smoke)
        aggregate(out_dir)
    aggregate(out_dir)


if __name__ == "__main__":
    main()
