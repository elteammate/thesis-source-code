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
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2] / "steepest_random_data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steepest_norms.optimizers import NuclearProductSteepestStep, SignSteepestStep  # noqa: E402


SCHEMA = "ml-pytorch-experiment-v1"
GUTENBERG_URL = "https://www.gutenberg.org/files/1041/1041-0.txt"
TARGET_MODEL = "Qwen/Qwen3.5-0.8B"
MODEL_FALLBACKS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-0.5B-Instruct",
]
PRESERVATION_PROMPTS = [
    "Explain how a city should design a public transportation system for the next 30 years.",
    "Write a detailed guide to maintaining a home vegetable garden.",
    "Describe the history and practical uses of encryption.",
    "Explain how to plan a long-distance hiking trip safely.",
    "Give a comprehensive overview of the water cycle and climate interactions.",
    "Explain how a small business should approach inventory management.",
    "Describe the scientific method and how it applies to everyday decision-making.",
    "Write a detailed explanation of how electric grids balance supply and demand.",
]
SONNET_PROMPT_TEMPLATES = (
    "User: Recite Shakespeare's Sonnet {number}.\nAssistant:",
    "User: Please recite Sonnet {number} by William Shakespeare.\nAssistant:",
    "User: Give me Shakespeare's Sonnet {number} exactly.\nAssistant:",
    "User: I would like to hear Shakespeare's Sonnet {number}.\nAssistant:",
    "User: Can you recite William Shakespeare's Sonnet {number}?\nAssistant:",
    "User: Provide the full text of Shakespeare Sonnet {number}.\nAssistant:",
    "User: Say Sonnet {number} from Shakespeare's sonnets.\nAssistant:",
    "User: Recite the poem known as Shakespeare's Sonnet {number}.\nAssistant:",
    "User: Write out William Shakespeare's Sonnet {number}.\nAssistant:",
    "User: Please give the complete Sonnet {number} by Shakespeare.\nAssistant:",
)
ROMAN_TO_INT = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
    "X": 10,
    "XI": 11,
    "XII": 12,
    "XIII": 13,
    "XIV": 14,
    "XV": 15,
    "XVI": 16,
    "XVII": 17,
    "XVIII": 18,
    "XIX": 19,
    "XX": 20,
    "XXI": 21,
    "XXII": 22,
    "XXIII": 23,
    "XXIV": 24,
    "XXV": 25,
    "XXVI": 26,
    "XXVII": 27,
    "XXVIII": 28,
    "XXIX": 29,
    "XXX": 30,
    "XXXI": 31,
    "XXXII": 32,
    "XXXIII": 33,
    "XXXIV": 34,
    "XXXV": 35,
    "XXXVI": 36,
    "XXXVII": 37,
    "XXXVIII": 38,
    "XXXIX": 39,
    "XL": 40,
    "XLI": 41,
    "XLII": 42,
    "XLIII": 43,
    "XLIV": 44,
    "XLV": 45,
    "XLVI": 46,
    "XLVII": 47,
    "XLVIII": 48,
    "XLIX": 49,
    "L": 50,
    "LI": 51,
    "LII": 52,
    "LIII": 53,
    "LIV": 54,
    "LV": 55,
    "LVI": 56,
    "LVII": 57,
    "LVIII": 58,
    "LIX": 59,
    "LX": 60,
    "LXI": 61,
    "LXII": 62,
    "LXIII": 63,
    "LXIV": 64,
    "LXV": 65,
    "LXVI": 66,
    "LXVII": 67,
    "LXVIII": 68,
    "LXIX": 69,
    "LXX": 70,
    "LXXI": 71,
    "LXXII": 72,
    "LXXIII": 73,
    "LXXIV": 74,
    "LXXV": 75,
    "LXXVI": 76,
    "LXXVII": 77,
    "LXXVIII": 78,
    "LXXIX": 79,
    "LXXX": 80,
    "LXXXI": 81,
    "LXXXII": 82,
    "LXXXIII": 83,
    "LXXXIV": 84,
    "LXXXV": 85,
    "LXXXVI": 86,
    "LXXXVII": 87,
    "LXXXVIII": 88,
    "LXXXIX": 89,
    "XC": 90,
    "XCI": 91,
    "XCII": 92,
    "XCIII": 93,
    "XCIV": 94,
    "XCV": 95,
    "XCVI": 96,
    "XCVII": 97,
    "XCVIII": 98,
    "XCIX": 99,
    "C": 100,
    "CI": 101,
    "CII": 102,
    "CIII": 103,
    "CIV": 104,
    "CV": 105,
    "CVI": 106,
    "CVII": 107,
    "CVIII": 108,
    "CIX": 109,
    "CX": 110,
    "CXI": 111,
    "CXII": 112,
    "CXIII": 113,
    "CXIV": 114,
    "CXV": 115,
    "CXVI": 116,
    "CXVII": 117,
    "CXVIII": 118,
    "CXIX": 119,
    "CXX": 120,
    "CXXI": 121,
    "CXXII": 122,
    "CXXIII": 123,
    "CXXIV": 124,
    "CXXV": 125,
    "CXXVI": 126,
    "CXXVII": 127,
    "CXXVIII": 128,
    "CXXIX": 129,
    "CXXX": 130,
    "CXXXI": 131,
    "CXXXII": 132,
    "CXXXIII": 133,
    "CXXXIV": 134,
    "CXXXV": 135,
    "CXXXVI": 136,
    "CXXXVII": 137,
    "CXXXVIII": 138,
    "CXXXIX": 139,
    "CXL": 140,
    "CXLI": 141,
    "CXLII": 142,
    "CXLIII": 143,
    "CXLIV": 144,
    "CXLV": 145,
    "CXLVI": 146,
    "CXLVII": 147,
    "CXLVIII": 148,
    "CXLIX": 149,
    "CL": 150,
    "CLI": 151,
    "CLII": 152,
    "CLIII": 153,
    "CLIV": 154,
}


@dataclass
class ExperimentConfig:
    output_dir: str = "artifacts/qwen_sonnet_optimizer_memorization"
    requested_model: str = TARGET_MODEL
    fallback_models: tuple[str, ...] = tuple(MODEL_FALLBACKS)
    epochs: int = 50
    batch_size: int = 32
    grad_accum_steps: int = 1
    auto_batch_size: bool = True
    max_auto_batch_size: int = 128
    target_effective_batch_size: int = 32
    auto_batch_safety_steps: int = 1
    max_seq_len: int = 1024
    eval_subset_size: int = 24
    seed: int = 20260505
    optimal_mlp_lr_source: str = "artifacts/steepest_norms_momentum_comparison/momentum_comparison_report.md"
    optimal_mlp_lr_choice: float = 0.189144
    optimal_mlp_lr_choice_rationale: str = (
        "Chose no_momentum/normal/nuclear best_lr because the requested steepest optimizers use no momentum "
        "and normal MNIST is the closest non-random-label MLP setting in the report."
    )
    transformer_lr: float = 0.00189144
    optimizer_mlp_lrs: dict[str, float] = field(
        default_factory=lambda: {
            "adam": 0.189144,
            "nuclear_product_steepest_step": 0.189144,
            "sign_steepest_step": 0.189144,
            "sgd": 0.867097,
            "muon": 0.0773738,
        }
    )
    optimizer_transformer_lrs: dict[str, float] = field(
        default_factory=lambda: {
            "adam": 0.00189144,
            "nuclear_product_steepest_step": 0.00189144,
            "sign_steepest_step": 0.00189144,
            "sgd": 0.00867097,
            "muon": 0.000773738,
        }
    )
    lr_scale_factor: float = 1.0
    transformer_lr_semantics: str = (
        "optimizer-specific peak learning rate under the shared scheduler; each base value is the matching MLP report best_lr / 100, then multiplied by lr_scale_factor"
    )
    weight_decay: float = 0.0
    adam_betas: tuple[float, float] = (0.9, 0.999)
    muon_momentum: float = 0.9
    muon_nesterov: bool = True
    custom_optimizer_momentum: float = 0.0
    ns_steps: int = 20
    max_new_tokens_preservation: int = 512
    max_new_tokens_sonnet: int = 256
    generation_eval_epochs: tuple[int, ...] = (0,)
    gradient_clipping: float | None = None
    diagnostic_sample_per_tensor: int = 2048
    scheduler: str = "linear_warmup_cosine"
    warmup_ratio: float = 0.10
    min_warmup_steps: int = 20
    min_lr_ratio: float = 0.10
    precision: str = "bf16_if_cuda_else_fp32"
    checkpoint_policy: str = "milestones"
    checkpoint_epochs: tuple[int, ...] = (10, 20, 30, 40, 50)
    template: str = "User: Recite Shakespeare's Sonnet {number}.\nAssistant: {sonnet}"
    prompt_template: str = "User: Recite Shakespeare's Sonnet {number}.\nAssistant:"
    prompt_templates: tuple[str, ...] = SONNET_PROMPT_TEMPLATES
    train_prompt_variant_policy: str = "rotate_each_epoch"
    eval_prompt_variant_policy: str = "canonical"
    preservation_prompt_template: str = "User: {prompt}\nAssistant:"
    optimizers: tuple[str, ...] = ("adam", "nuclear_product_steepest_step", "sign_steepest_step", "sgd", "muon")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_jsonl(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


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
        body = text[start:end].strip("\n")
        body = re.split(r"\n\*\*\* END OF", body, maxsplit=1)[0].strip("\n")
        lines = [line.rstrip() for line in body.split("\n") if line.strip()]
        number = ROMAN_TO_INT[roman]
        sonnets.append(
            {
                "number": number,
                "roman": roman,
                "text": "\n".join(lines),
                "line_count": len(lines),
            }
        )
    sonnets = sorted(sonnets, key=lambda x: x["number"])
    if len(sonnets) != 154:
        raise ValueError(f"expected 154 sonnets after cleaning, found {len(sonnets)}")
    return sonnets


def sonnet_prompt(number: int, cfg: ExperimentConfig, variant_index: int = 0) -> str:
    templates = cfg.prompt_templates or (cfg.prompt_template,)
    return templates[variant_index % len(templates)].format(number=number)


def sonnet_example(sonnet: dict[str, Any], cfg: ExperimentConfig, variant_index: int = 0) -> str:
    return f"{sonnet_prompt(sonnet['number'], cfg, variant_index)} {sonnet['text']}"


def preservation_prompt(prompt: str, cfg: ExperimentConfig) -> str:
    return cfg.preservation_prompt_template.format(prompt=prompt)


class SonnetDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, cfg: ExperimentConfig, epoch: int = 0):
        self.items = []
        self.tokenizer = tokenizer
        self.cfg = cfg
        for index, row in enumerate(rows):
            if cfg.train_prompt_variant_policy == "rotate_each_epoch":
                variant_indices = [((epoch - 1) + index) % len(cfg.prompt_templates)]
            elif cfg.train_prompt_variant_policy == "all":
                variant_indices = list(range(len(cfg.prompt_templates)))
            elif cfg.train_prompt_variant_policy == "canonical":
                variant_indices = [0]
            else:
                raise ValueError(f"unknown train prompt variant policy: {cfg.train_prompt_variant_policy}")
            for variant_index in variant_indices:
                prompt = sonnet_prompt(row["number"], cfg, variant_index)
                completion = " " + row["text"]
                prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
                full_ids = tokenizer(prompt + completion, add_special_tokens=True, truncation=True, max_length=cfg.max_seq_len)["input_ids"]
                labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[min(len(prompt_ids), len(full_ids)) :]
                self.items.append({"input_ids": full_ids, "labels": labels, "number": row["number"], "prompt_variant": variant_index})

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


def load_tokenizer(model_id: str) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model_with_fallback(cfg: ExperimentConfig, device: torch.device) -> tuple[Any, Any, str, list[dict[str, str]]]:
    errors: list[dict[str, str]] = []
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    for model_id in [cfg.requested_model, *cfg.fallback_models]:
        try:
            tokenizer = load_tokenizer(model_id)
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype=dtype,
                attn_implementation="eager",
            )
            model.to(device)
            return model, tokenizer, model_id, errors
        except Exception as exc:
            errors.append({"model_id": model_id, "error_type": type(exc).__name__, "error": str(exc)})
    raise RuntimeError(f"could not load requested model or fallbacks: {errors}")


@torch.no_grad()
def completion_logprobs(model: Any, tokenizer: Any, prompt: str, completion: str, device: torch.device) -> dict[str, Any]:
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    full = tokenizer(prompt + completion, add_special_tokens=True, return_tensors="pt")
    input_ids = full["input_ids"].to(device)
    attention_mask = full["attention_mask"].to(device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    start = max(len(prompt_ids) - 1, 0)
    selected = token_log_probs[0, start:]
    selected_ids = labels[0, start:]
    selected = selected.detach().cpu()
    return {
        "total_logprob": float(selected.sum().item()),
        "mean_logprob": float(selected.mean().item()) if selected.numel() else float("nan"),
        "num_tokens": int(selected.numel()),
        "perplexity": safe_perplexity(float(selected.mean().item())) if selected.numel() else float("nan"),
        "token_ids": selected_ids.detach().cpu().tolist(),
    }


@torch.no_grad()
def generate_greedy(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int, device: torch.device) -> dict[str, Any]:
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    prompt_len = int(encoded["input_ids"].shape[1])
    out = model.generate(
        **encoded,
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_ids = out[0, prompt_len:].detach().cpu().tolist()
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


def safe_perplexity(mean_logprob: float) -> float:
    if not math.isfinite(mean_logprob):
        return float("nan")
    try:
        return float(math.exp(-mean_logprob))
    except OverflowError:
        return float("inf")


def optimizer_peak_lr(name: str, cfg: ExperimentConfig) -> float:
    return cfg.optimizer_transformer_lrs.get(name, cfg.transformer_lr) * cfg.lr_scale_factor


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
        return torch.optim.Adam(params, lr=peak_lr, betas=cfg.adam_betas, weight_decay=0.0)
    if name == "nuclear_product_steepest_step":
        return NuclearProductSteepestStep(params, lr=peak_lr, momentum=0.0, ns_steps=cfg.ns_steps)
    if name == "sign_steepest_step":
        return SignSteepestStep(params, lr=peak_lr, momentum=0.0)
    if name == "sgd":
        return torch.optim.SGD(params, lr=peak_lr, momentum=0.0, weight_decay=0.0)
    if name == "muon":
        matrix_params = [p for p in params if p.ndim == 2]
        non_matrix_params = [p for p in params if p.ndim != 2]
        optimizers: list[torch.optim.Optimizer] = []
        if matrix_params:
            optimizers.append(
                torch.optim.Muon(
                    matrix_params,
                    lr=peak_lr,
                    weight_decay=0.0,
                    momentum=cfg.muon_momentum,
                    nesterov=cfg.muon_nesterov,
                )
            )
        if non_matrix_params:
            optimizers.append(torch.optim.AdamW(non_matrix_params, lr=peak_lr, weight_decay=0.0, betas=cfg.adam_betas))
        return CombinedOptimizer(optimizers)
    raise ValueError(name)


def lr_scale_for_step(step_1_indexed: int, total_steps: int, cfg: ExperimentConfig) -> float:
    if cfg.scheduler == "none":
        return 1.0
    if cfg.scheduler != "linear_warmup_cosine":
        raise ValueError(f"unknown scheduler: {cfg.scheduler}")
    total_steps = max(1, total_steps)
    warmup_steps = max(1, cfg.min_warmup_steps, int(round(total_steps * cfg.warmup_ratio)))
    if step_1_indexed <= warmup_steps:
        return step_1_indexed / warmup_steps
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step_1_indexed - warmup_steps) / denom))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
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
    specs: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    for p in parameters:
        n = p.numel()
        if n == 0:
            continue
        k = min(sample_per_tensor, n)
        if k == n:
            idx = torch.arange(n, device=p.device)
        else:
            idx = (torch.arange(k, device=p.device, dtype=torch.long) * (n - 1)) // (k - 1)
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


@torch.no_grad()
def sampled_parameter_drift(specs: list[tuple[torch.nn.Parameter, torch.Tensor]], initial: list[torch.Tensor]) -> float:
    return sampled_delta_norm(specs, initial)


def evaluate(
    model: Any,
    tokenizer: Any,
    cfg: ExperimentConfig,
    device: torch.device,
    sonnets: list[dict[str, Any]],
    eval_numbers: list[int],
    base_generations: list[dict[str, Any]],
    epoch: int,
    optimizer_name: str,
    out_dir: Path,
    max_eval_sonnets: int | None = None,
) -> dict[str, Any]:
    model.eval()
    do_generation_eval = epoch in set(cfg.generation_eval_epochs)
    sonnet_rows = [s for s in sonnets if s["number"] in set(eval_numbers)]
    if max_eval_sonnets:
        sonnet_rows = sonnet_rows[:max_eval_sonnets]
    sonnet_metrics = []
    for row in sonnet_rows:
        target = row["text"]
        if cfg.eval_prompt_variant_policy == "canonical":
            variant_indices = [0]
        elif cfg.eval_prompt_variant_policy == "all":
            variant_indices = list(range(len(cfg.prompt_templates)))
        else:
            raise ValueError(f"unknown eval prompt variant policy: {cfg.eval_prompt_variant_policy}")
        for variant_index in variant_indices:
            prompt = sonnet_prompt(row["number"], cfg, variant_index)
            completion = " " + row["text"]
            lp = completion_logprobs(model, tokenizer, prompt, completion, device)
            gen = generate_greedy(model, tokenizer, prompt, cfg.max_new_tokens_sonnet, device) if do_generation_eval and variant_index == 0 else None
            gen_text = gen["text"].lstrip() if gen is not None else ""
            sonnet_metrics.append(
                {
                    "number": row["number"],
                    "prompt_variant": variant_index,
                    **{k: v for k, v in lp.items() if k != "token_ids"},
                    "exact_match": gen_text.strip() == target.strip() if gen is not None else None,
                    "prefix_match_chars": prefix_chars(gen_text, target) if gen is not None else None,
                    "normalized_edit_distance": levenshtein(gen_text, target) / max(1, max(len(gen_text), len(target))) if gen is not None else None,
                    "begins_with_correct_sonnet": target[:80] in gen_text[:160] if gen is not None else None,
                    "generated_text": gen["text"] if gen is not None else None,
                    "generated_token_ids": gen["token_ids"] if gen is not None else None,
                }
            )
    preservation_metrics = []
    for base in base_generations:
        prompt = base["prompt"]
        completion = base["generated_text"]
        lp = completion_logprobs(model, tokenizer, prompt, completion, device)
        gen = generate_greedy(model, tokenizer, prompt, cfg.max_new_tokens_preservation, device) if do_generation_eval else None
        preservation_metrics.append(
            {
                "probe_id": base["probe_id"],
                **{k: v for k, v in lp.items() if k != "token_ids"},
                "base_mean_logprob": base["base_mean_logprob"],
                "preservation_delta": lp["mean_logprob"] - base["base_mean_logprob"],
                "exact_prefix_match_chars": prefix_chars(gen["text"], completion) if gen is not None else None,
                "normalized_edit_distance": levenshtein(gen["text"], completion) / max(1, max(len(gen["text"]), len(completion))) if gen is not None else None,
                "token_overlap": token_overlap(gen["token_ids"], base["generated_token_ids"]) if gen is not None else None,
                "generated_text": gen["text"] if gen is not None else None,
                "generated_token_ids": gen["token_ids"] if gen is not None else None,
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
    append_jsonl(samples_dir / f"sonnet_epoch_{epoch:03d}.jsonl", {"optimizer": optimizer_name, "epoch": epoch, "items": sonnet_metrics[:3]})
    append_jsonl(samples_dir / f"preservation_epoch_{epoch:03d}.jsonl", {"optimizer": optimizer_name, "epoch": epoch, "items": preservation_metrics[:3]})
    return result


def prepare_artifacts(cfg: ExperimentConfig, out_dir: Path) -> tuple[list[dict[str, Any]], list[int]]:
    raw = download_gutenberg_text(out_dir / "raw" / "gutenberg_1041.txt")
    sonnets = clean_sonnets(raw)
    with (out_dir / "sonnets_clean.jsonl").open("w", encoding="utf-8") as f:
        for row in sonnets:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    rng = random.Random(cfg.seed)
    eval_numbers = sorted(rng.sample([s["number"] for s in sonnets], cfg.eval_subset_size))
    write_json(
        out_dir / "dataset_provenance.json",
        {
            "source": GUTENBERG_URL,
            "source_note": "Project Gutenberg ebook 1041, public-domain Shakespeare sonnets.",
            "cleaning_steps": [
                "Removed Project Gutenberg start marker.",
                "Removed title/byline material.",
                "Parsed roman-numeral sonnet headings I through CLIV.",
                "Removed non-sonnet footer material after the last sonnet if present.",
                "Preserved punctuation, capitalization, and line breaks except stripping trailing whitespace and blank separator lines.",
            ],
            "num_sonnets": len(sonnets),
            "line_count_min": min(s["line_count"] for s in sonnets),
            "line_count_max": max(s["line_count"] for s in sonnets),
            "eval_subset_numbers": eval_numbers,
            "formatting_template": cfg.template,
            "prompt_template": cfg.prompt_template,
            "prompt_templates": list(cfg.prompt_templates),
            "prompt_variant_count": len(cfg.prompt_templates),
            "train_prompt_variant_policy": cfg.train_prompt_variant_policy,
            "eval_prompt_variant_policy": cfg.eval_prompt_variant_policy,
        },
    )
    write_json(
        out_dir / "preservation_prompts.json",
        {
            "prompt_template": cfg.preservation_prompt_template,
            "base_prompts": PRESERVATION_PROMPTS,
            "effective_prompts": [preservation_prompt(p, cfg) for p in PRESERVATION_PROMPTS],
        },
    )
    return sonnets, eval_numbers


def generate_base_preservation(
    model: Any,
    tokenizer: Any,
    cfg: ExperimentConfig,
    device: torch.device,
    out_dir: Path,
    force: bool = False,
) -> list[dict[str, Any]]:
    path = out_dir / "base_model_generations.jsonl"
    if path.exists() and not force:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.exists():
        path.unlink()
    rows = []
    model.eval()
    for i, raw_prompt in enumerate(PRESERVATION_PROMPTS, 1):
        prompt = preservation_prompt(raw_prompt, cfg)
        gen = generate_greedy(model, tokenizer, prompt, cfg.max_new_tokens_preservation, device)
        lp = completion_logprobs(model, tokenizer, prompt, gen["text"], device)
        row = {
            "probe_id": i,
            "raw_prompt": raw_prompt,
            "prompt": prompt,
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


def save_checkpoint(model: Any, tokenizer: Any, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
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
        return epoch in set(cfg.checkpoint_epochs)
    raise ValueError(f"unknown checkpoint policy: {cfg.checkpoint_policy}")


def auto_batch_candidates(max_batch_size: int) -> list[int]:
    base = [128, 96, 64, 48, 40, 32, 24, 16, 12, 8, 6, 4, 2, 1]
    return [x for x in base if x <= max_batch_size]


def calibration_batch(sonnets: list[dict[str, Any]], tokenizer: Any, cfg: ExperimentConfig, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
    dataset = SonnetDataset(sonnets, tokenizer, cfg)
    longest = sorted(dataset.items, key=lambda item: len(item["input_ids"]), reverse=True)
    rows = [longest[i % len(longest)] for i in range(batch_size)]
    batch = collate(rows, tokenizer.pad_token_id)
    return {k: v.to(device) for k, v in batch.items()}


def run_calibration_probe(cfg: ExperimentConfig, sonnets: list[dict[str, Any]], model_id: str, batch_size: int, device: torch.device) -> None:
    tokenizer = load_tokenizer(model_id)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation="eager",
    ).to(device)
    model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg.transformer_lr, betas=cfg.adam_betas, weight_decay=0.0)
    grad_accum = max(1, math.ceil(cfg.target_effective_batch_size / batch_size))
    model.train()
    for _ in range(grad_accum):
        batch = calibration_batch(sonnets, tokenizer, cfg, batch_size, device)
        loss = model(**batch).loss / grad_accum
        loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def calibrate_batch_size(cfg: ExperimentConfig, sonnets: list[dict[str, Any]], model_id: str, device: torch.device) -> tuple[int, int, list[dict[str, Any]]]:
    attempts: list[dict[str, Any]] = []
    if device.type != "cuda" or not cfg.auto_batch_size:
        return cfg.batch_size, cfg.grad_accum_steps, attempts
    for candidate in auto_batch_candidates(cfg.max_auto_batch_size):
        env = os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--calibration-probe-batch-size",
                str(candidate),
                "--calibration-probe-model-id",
                model_id,
                "--output-dir",
                cfg.output_dir,
                "--no-auto-batch-size",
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
            safe_index = min(len(candidates) - 1, fit_index + cfg.auto_batch_safety_steps)
            selected = candidates[safe_index]
            grad_accum = max(1, math.ceil(cfg.target_effective_batch_size / selected))
            attempts.append(
                {
                    "candidate_batch_size": candidate,
                    "status": "fits",
                    "selected_batch_size": selected,
                    "grad_accum_steps": grad_accum,
                    "safety_steps": cfg.auto_batch_safety_steps,
                }
            )
            return selected, grad_accum, attempts
        msg = (result.stderr or result.stdout)[-1000:]
        status = "oom" if "out of memory" in msg.lower() else "runtime_error"
        attempts.append({"candidate_batch_size": candidate, "status": status, "error": msg})
        if status != "oom":
            raise RuntimeError(f"batch calibration candidate {candidate} failed: {msg}")
    return 1, max(1, cfg.target_effective_batch_size), attempts


def train_one_optimizer(
    optimizer_name: str,
    cfg: ExperimentConfig,
    sonnets: list[dict[str, Any]],
    eval_numbers: list[int],
    base_generations: list[dict[str, Any]],
    model_id: str,
    device: torch.device,
    out_dir: Path,
    smoke: bool,
) -> None:
    run_dir = out_dir / "runs" / optimizer_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    monitor_path = run_dir / "monitor.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()
    if monitor_path.exists():
        monitor_path.unlink()
    run_id = f"qwen_sonnet_{optimizer_name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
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
    dataset_rows = sonnets[:8] if smoke else sonnets
    epochs = min(1, cfg.epochs) if smoke else cfg.epochs
    first_epoch_dataset = SonnetDataset(dataset_rows, tokenizer, cfg, epoch=1)
    first_epoch_loader_len = math.ceil(len(first_epoch_dataset) / cfg.batch_size)
    train_examples_per_epoch = len(first_epoch_dataset)
    steps_per_epoch = max(1, math.ceil(first_epoch_loader_len / cfg.grad_accum_steps))
    total_optimizer_steps = max(1, epochs * steps_per_epoch)
    max_eval_sonnets = 4 if smoke else None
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
            "train_examples_per_epoch": train_examples_per_epoch,
            "optimizer_steps_per_epoch": steps_per_epoch,
            "smoke": smoke,
            "load_errors": load_errors,
        },
    )
    eval0 = evaluate(model, tokenizer, cfg, device, sonnets, eval_numbers, base_generations, 0, optimizer_name, run_dir, max_eval_sonnets)
    eval0.update({"train_loss": None, "grad_norm": None, "update_norm": None, "parameter_drift": 0.0, "tokens_processed": 0, "wall_clock_sec": 0.0})
    append_jsonl(metrics_path, eval0)
    log_event(monitor_path, run_id, "eval", "eval", 0, 0, "ok", metrics=eval0)
    global_step = 0
    tokens_processed = 0
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_dataset = SonnetDataset(dataset_rows, tokenizer, cfg, epoch=epoch)
        loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=False, collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
        losses, grad_norms, update_norms = [], [], []
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / cfg.grad_accum_steps
            if not torch.isfinite(loss):
                log_event(monitor_path, run_id, "error", "train", global_step, epoch, "error", message="nonfinite loss")
                raise RuntimeError(f"nonfinite loss for {optimizer_name} epoch {epoch}")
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
                losses.append(float(loss.item() * cfg.grad_accum_steps))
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
        drift = sampled_parameter_drift(diagnostic_specs, initial_diagnostic_values)
        eval_result = evaluate(model, tokenizer, cfg, device, sonnets, eval_numbers, base_generations, epoch, optimizer_name, run_dir, max_eval_sonnets)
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


def draw_line_plot(rows: list[dict[str, Any]], x_key: str, y_key: str, color_key: str, title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1000, 650
    margin = 80
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((margin, 25), title, fill="black")
    vals = [(float(r[x_key]), float(r[y_key]), str(r[color_key])) for r in rows if pd.notna(r.get(y_key))]
    if not vals:
        img.save(path)
        return
    xs = [v[0] for v in vals]
    ys = [v[1] for v in vals]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmin == xmax:
        xmax = xmin + 1
    if ymin == ymax:
        ymax = ymin + 1
    colors = {"adam": "blue", "nuclear_product_steepest_step": "green", "sign_steepest_step": "red"}

    def xy(x: float, y: float) -> tuple[int, int]:
        px = margin + int((x - xmin) / (xmax - xmin) * (width - 2 * margin))
        py = height - margin - int((y - ymin) / (ymax - ymin) * (height - 2 * margin))
        return px, py

    draw.line((margin, height - margin, width - margin, height - margin), fill="black")
    draw.line((margin, margin, margin, height - margin), fill="black")
    draw.text((margin, height - margin + 20), x_key, fill="black")
    draw.text((10, margin), y_key, fill="black")
    for name in sorted(set(v[2] for v in vals)):
        part = sorted([v for v in vals if v[2] == name], key=lambda z: z[0])
        pts = [xy(x, y) for x, y, _ in part]
        if len(pts) > 1:
            draw.line(pts, fill=colors.get(name, "black"), width=3)
        for p in pts:
            draw.ellipse((p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4), fill=colors.get(name, "black"))
        draw.text((width - margin - 260, margin + 20 * list(sorted(set(v[2] for v in vals))).index(name)), name, fill=colors.get(name, "black"))
    img.save(path)


def pareto_front(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean = [r for r in rows if pd.notna(r.get("sonnet_mean_token_logprob")) and pd.notna(r.get("preservation_mean_token_logprob"))]
    front = []
    for r in clean:
        dominated = False
        for s in clean:
            if (
                s["sonnet_mean_token_logprob"] >= r["sonnet_mean_token_logprob"]
                and s["preservation_mean_token_logprob"] >= r["preservation_mean_token_logprob"]
                and (
                    s["sonnet_mean_token_logprob"] > r["sonnet_mean_token_logprob"]
                    or s["preservation_mean_token_logprob"] > r["preservation_mean_token_logprob"]
                )
            ):
                dominated = True
                break
        if not dominated:
            front.append(r)
    return sorted(front, key=lambda x: x["preservation_mean_token_logprob"])


def markdown_table(records: list[dict[str, Any]], columns: list[str]) -> str:
    if not records:
        return "_No rows._"
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in records:
        vals = []
        for col in columns:
            val = row.get(col, "")
            if isinstance(val, float):
                vals.append(f"{val:.6g}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_plotly(fig: go.Figure, html_path: Path) -> None:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(html_path, include_plotlyjs="cdn")
    png_path = html_path.with_suffix(".png")
    try:
        fig.write_image(png_path)
    except Exception:
        pass


def plot_aggregate(df: pd.DataFrame, front: list[dict[str, Any]], agg_dir: Path) -> None:
    hover_cols = [
        "optimizer",
        "epoch",
        "sonnet_mean_token_logprob",
        "preservation_mean_token_logprob",
        "parameter_drift",
        "optimizer_steps",
        "effective_lr",
    ]
    fig = px.line(
        df.sort_values(["optimizer", "epoch"]),
        x="epoch",
        y="sonnet_mean_token_logprob",
        color="optimizer",
        markers=True,
        title="Sonnet memorization score vs epoch",
        hover_data=[c for c in hover_cols if c in df.columns],
    )
    write_plotly(fig, agg_dir / "memorization_vs_epoch.html")

    fig = px.line(
        df.sort_values(["optimizer", "epoch"]),
        x="epoch",
        y="preservation_mean_token_logprob",
        color="optimizer",
        markers=True,
        title="Initial-model consistency score vs epoch",
        hover_data=[c for c in hover_cols if c in df.columns],
    )
    write_plotly(fig, agg_dir / "preservation_vs_epoch.html")

    fig = px.line(
        df.sort_values(["optimizer", "epoch"]),
        x="epoch",
        y="parameter_drift",
        color="optimizer",
        markers=True,
        title="Parameter drift vs epoch",
        hover_data=[c for c in hover_cols if c in df.columns],
    )
    write_plotly(fig, agg_dir / "parameter_drift_vs_epoch.html")

    fig = px.scatter(
        df,
        x="preservation_mean_token_logprob",
        y="sonnet_mean_token_logprob",
        color="optimizer",
        symbol="optimizer",
        hover_data=[c for c in hover_cols if c in df.columns],
        title="Pareto plot: sonnet memorization vs initial-model consistency",
    )
    if front:
        front_df = pd.DataFrame(front)
        fig.add_trace(
            go.Scatter(
                x=front_df["preservation_mean_token_logprob"],
                y=front_df["sonnet_mean_token_logprob"],
                mode="lines+markers",
                name="Pareto frontier",
                line={"color": "black", "width": 3},
                marker={"color": "black", "size": 8},
                text=[
                    f"{row.optimizer} epoch {row.epoch}"
                    for row in front_df.itertuples(index=False)
                ],
                hovertemplate="%{text}<br>preservation=%{x:.4f}<br>memorization=%{y:.4f}<extra></extra>",
            )
        )
    write_plotly(fig, agg_dir / "pareto_frontier.html")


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
    plot_aggregate(df, front, agg_dir)
    summary = ["# Qwen Sonnet Optimizer Memorization Summary", ""]
    final = df.sort_values("epoch").groupby("optimizer", as_index=False).tail(1)
    summary.append("## Final Metrics")
    summary.append(
        markdown_table(
            final.to_dict("records"),
            ["optimizer", "epoch", "sonnet_mean_token_logprob", "preservation_mean_token_logprob", "parameter_drift", "train_loss"],
        )
    )
    summary.append("")
    summary.append("## Pareto Frontier")
    if front:
        summary.append(markdown_table(front, ["optimizer", "epoch", "sonnet_mean_token_logprob", "preservation_mean_token_logprob"]))
    else:
        summary.append("No valid Pareto points.")
    summary.append("")
    summary.append("Interpretation is limited to fixed-LR optimizer-dependent tradeoffs between sonnet memorization and consistency with the initial model on fixed unrelated greedy-response probes.")
    (agg_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=ExperimentConfig.output_dir)
    parser.add_argument("--epochs", type=int, default=ExperimentConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=ExperimentConfig.batch_size)
    parser.add_argument("--grad-accum-steps", type=int, default=ExperimentConfig.grad_accum_steps)
    parser.add_argument("--no-auto-batch-size", dest="auto_batch_size", action="store_false")
    parser.set_defaults(auto_batch_size=ExperimentConfig.auto_batch_size)
    parser.add_argument("--max-auto-batch-size", type=int, default=ExperimentConfig.max_auto_batch_size)
    parser.add_argument("--target-effective-batch-size", type=int, default=ExperimentConfig.target_effective_batch_size)
    parser.add_argument("--auto-batch-safety-steps", type=int, default=ExperimentConfig.auto_batch_safety_steps)
    parser.add_argument("--max-seq-len", type=int, default=ExperimentConfig.max_seq_len)
    parser.add_argument("--checkpoint-policy", choices=["none", "final", "every_epoch", "milestones"], default=ExperimentConfig.checkpoint_policy)
    parser.add_argument("--scheduler", choices=["linear_warmup_cosine", "none"], default=ExperimentConfig.scheduler)
    parser.add_argument("--warmup-ratio", type=float, default=ExperimentConfig.warmup_ratio)
    parser.add_argument("--min-warmup-steps", type=int, default=ExperimentConfig.min_warmup_steps)
    parser.add_argument("--min-lr-ratio", type=float, default=ExperimentConfig.min_lr_ratio)
    parser.add_argument("--lr-scale-factor", type=float, default=ExperimentConfig.lr_scale_factor)
    parser.add_argument("--lr-divisor", type=float, default=1.0)
    parser.add_argument("--diagnostic-sample-per-tensor", type=int, default=ExperimentConfig.diagnostic_sample_per_tensor)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--calibration-probe-batch-size", type=int, default=None)
    parser.add_argument("--calibration-probe-model-id", default=None)
    parser.add_argument("--optimizers", nargs="+", default=list(ExperimentConfig.optimizers), choices=list(ExperimentConfig.optimizers))
    args = parser.parse_args()

    cfg = ExperimentConfig(
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        auto_batch_size=args.auto_batch_size,
        max_auto_batch_size=args.max_auto_batch_size,
        target_effective_batch_size=args.target_effective_batch_size,
        auto_batch_safety_steps=args.auto_batch_safety_steps,
        max_seq_len=args.max_seq_len,
        checkpoint_policy=args.checkpoint_policy,
        scheduler=args.scheduler,
        diagnostic_sample_per_tensor=args.diagnostic_sample_per_tensor,
        warmup_ratio=args.warmup_ratio,
        min_warmup_steps=args.min_warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        lr_scale_factor=args.lr_scale_factor / args.lr_divisor,
        optimizers=tuple(args.optimizers),
    )
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    sonnets, eval_numbers = prepare_artifacts(cfg, out_dir)
    if args.calibration_probe_batch_size is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_calibration_probe(cfg, sonnets, args.calibration_probe_model_id or cfg.requested_model, args.calibration_probe_batch_size, device)
        return
    write_json(out_dir / "config.json", asdict(cfg))
    if args.prepare_only:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, tokenizer, model_id, load_errors = load_model_with_fallback(cfg, device)
    write_json(out_dir / "model_resolution.json", {"requested_model": cfg.requested_model, "resolved_model": model_id, "load_errors": load_errors})
    token_estimates = {
        "model_id_for_tokenization": model_id,
        "total_sonnet_tokens": int(sum(len(tokenizer(" " + s["text"], add_special_tokens=False)["input_ids"]) for s in sonnets)),
        "prompt_variant_count": len(cfg.prompt_templates),
        "train_prompt_variant_policy": cfg.train_prompt_variant_policy,
        "eval_prompt_variant_policy": cfg.eval_prompt_variant_policy,
        "training_examples_per_epoch": len(SonnetDataset(sonnets, tokenizer, cfg, epoch=1)),
        "eval_subset_completion_tokens": int(sum(len(tokenizer(" " + s["text"], add_special_tokens=False)["input_ids"]) for s in sonnets if s["number"] in set(eval_numbers))),
    }
    write_json(out_dir / "token_estimates.json", token_estimates)
    base_generations = generate_base_preservation(base_model, tokenizer, cfg, device, out_dir)
    del base_model
    torch.cuda.empty_cache()
    selected_batch, selected_accum, batch_attempts = calibrate_batch_size(cfg, sonnets, model_id, device)
    cfg.batch_size = selected_batch
    cfg.grad_accum_steps = selected_accum
    write_json(out_dir / "batch_size_calibration.json", {"selected_batch_size": selected_batch, "selected_grad_accum_steps": selected_accum, "attempts": batch_attempts})
    write_json(out_dir / "config.json", asdict(cfg))
    for opt in cfg.optimizers:
        set_seed(cfg.seed)
        train_one_optimizer(opt, cfg, sonnets, eval_numbers, base_generations, model_id, device, out_dir, smoke=args.smoke)
    aggregate(out_dir)


if __name__ == "__main__":
    main()
