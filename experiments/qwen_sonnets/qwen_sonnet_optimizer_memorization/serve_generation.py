from __future__ import annotations

import argparse
import html
import json
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_OUTPUT_DIR = Path("artifacts/qwen_sonnet_optimizer_memorization")
DEFAULT_CHECKPOINT_ROOTS = (
    DEFAULT_OUTPUT_DIR,
    Path("artifacts/qwen_sonnet_optimizer_memorization_lr15_rotating_prompts"),
    Path("artifacts/qwen_sonnet_optimizer_memorization_lr4_rotating_prompts"),
)
DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"

app = Flask(__name__)
state_lock = threading.Lock()
loaded_models: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
loaded_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
output_dir = DEFAULT_OUTPUT_DIR
checkpoint_roots = list(DEFAULT_CHECKPOINT_ROOTS)
max_loaded_models = 4


def root_label(root: Path) -> str:
    if root == DEFAULT_OUTPUT_DIR:
        return "original"
    name = root.name
    if name.endswith("_rotating_prompts"):
        name = name[: -len("_rotating_prompts")]
    return name.replace("qwen_sonnet_optimizer_memorization_", "")


def checkpoint_entries_for_root(root: Path) -> list[dict[str, str]]:
    entries = []
    runs_dir = root / "runs"
    if not runs_dir.exists():
        return entries
    collection = root_label(root)
    for ckpt in sorted(runs_dir.glob("*/checkpoints/epoch_*")):
        optimizer = ckpt.parents[1].name
        epoch = ckpt.name.replace("epoch_", "epoch ")
        entries.append({"key": str(ckpt), "label": f"{collection} / {optimizer} / {epoch}", "path": str(ckpt)})
    return entries


def checkpoint_entries(roots: list[Path]) -> list[dict[str, str]]:
    entries = [{"key": "base", "label": "base model", "path": ""}]
    seen = set()
    for root in roots:
        for entry in checkpoint_entries_for_root(root):
            if entry["key"] in seen:
                continue
            seen.add(entry["key"])
            entries.append(entry)
    return entries


def base_model_id(root: Path) -> str:
    path = root / "model_resolution.json"
    if not path.exists():
        return DEFAULT_BASE_MODEL
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("resolved_model") or data.get("requested_model") or DEFAULT_BASE_MODEL


def evict_one_model() -> None:
    if loaded_models:
        loaded_models.popitem(last=False)
    if loaded_device.type == "cuda":
        torch.cuda.empty_cache()


def model_source_for_key(key: str) -> str:
    if key == "base":
        return base_model_id(output_dir)
    path = Path(key)
    if not path.exists():
        raise ValueError(f"checkpoint does not exist: {key}")
    return str(path)


def get_model_and_tokenizer(key: str) -> tuple[Any, Any]:
    with state_lock:
        if key in loaded_models:
            loaded_models.move_to_end(key)
            return loaded_models[key]
        while len(loaded_models) >= max_loaded_models:
            evict_one_model()
        source = model_source_for_key(key)
        dtype = torch.bfloat16 if loaded_device.type == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(source, trust_remote_code=True, torch_dtype=dtype)
        model.to(loaded_device)
        model.eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True
        loaded_models[key] = (model, tokenizer)
        return model, tokenizer


def make_base_prompt(user_prompt: str) -> str:
    user_prompt = user_prompt.strip()
    return f"User: {user_prompt}\nAssistant:"


def make_prompt(user_prompt: str, assistant_prefix: str) -> str:
    assistant_prefix = assistant_prefix.strip()
    if assistant_prefix:
        return f"{make_base_prompt(user_prompt)} {assistant_prefix}"
    return make_base_prompt(user_prompt)


def token_color(prob: float) -> str:
    prob = max(0.0, min(1.0, prob))
    if prob >= 0.50:
        return "#b7e4c7"
    if prob >= 0.20:
        return "#d8f3dc"
    if prob >= 0.05:
        return "#fff3b0"
    if prob >= 0.01:
        return "#ffd6a5"
    return "#ffadad"


@torch.no_grad()
def generate_with_logprobs(payload: dict[str, Any]) -> dict[str, Any]:
    key = str(payload.get("checkpoint") or "base")
    model, tokenizer = get_model_and_tokenizer(key)
    user_prompt = str(payload.get("user_prompt") or "")
    assistant_prefix = str(payload.get("assistant_prefix") or "")
    base_prompt = make_base_prompt(user_prompt)
    prompt = make_prompt(user_prompt, assistant_prefix)
    max_new_tokens = int(payload.get("max_new_tokens") or 96)
    max_new_tokens = max(1, min(512, max_new_tokens))
    do_sample = bool(payload.get("do_sample"))
    temperature = float(payload.get("temperature") or 1.0)
    temperature = max(0.05, min(5.0, temperature))
    top_p = float(payload.get("top_p") or 1.0)
    top_p = max(0.01, min(1.0, top_p))
    top_k = int(payload.get("top_k") or 0)
    top_k = max(0, min(500, top_k))
    repetition_penalty = float(payload.get("repetition_penalty") or 1.0)
    repetition_penalty = max(0.1, min(5.0, repetition_penalty))

    base_inputs = tokenizer(base_prompt, return_tensors="pt", add_special_tokens=False).to(loaded_device)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(loaded_device)
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_beams": 1,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": repetition_penalty,
    }
    if do_sample:
        generation_kwargs.update({"temperature": temperature, "top_p": top_p})
        if top_k > 0:
            generation_kwargs["top_k"] = top_k
    outputs = model.generate(**inputs, **generation_kwargs)
    base_len = int(base_inputs["input_ids"].shape[1])
    prompt_len = int(inputs["input_ids"].shape[1])
    generated_ids = outputs[0, prompt_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    assistant_ids = outputs[0, base_len:]
    assistant_text = tokenizer.decode(assistant_ids, skip_special_tokens=False)

    if assistant_ids.numel() == 0:
        return {
            "base_prompt": base_prompt,
            "prompt": prompt,
            "user_prompt": user_prompt,
            "user_html": html.escape(user_prompt).replace("\n", "<br>"),
            "assistant_prefix": assistant_prefix,
            "assistant_text": "",
            "generated_text": "",
            "total_logprob": 0.0,
            "mean_logprob": None,
            "tokens": [],
        }

    full_ids = outputs[:, : base_len + assistant_ids.numel()]
    logits = model(input_ids=full_ids).logits[:, :-1, :]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    assistant_ids_2d = assistant_ids.view(1, -1)
    token_logprobs = (
        log_probs[:, base_len - 1 : base_len - 1 + assistant_ids.numel(), :]
        .gather(-1, assistant_ids_2d.unsqueeze(-1))
        .squeeze(0)
        .squeeze(-1)
        .detach()
        .cpu()
    )

    tokens = []
    total_logprob = 0.0
    prefix_token_count = max(0, prompt_len - base_len)
    for index, (token_id, logprob) in enumerate(zip(assistant_ids.detach().cpu().tolist(), token_logprobs.tolist(), strict=True)):
        prob = math.exp(float(logprob))
        total_logprob += float(logprob)
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        tokens.append(
            {
                "id": int(token_id),
                "text": text,
                "html": html.escape(text).replace("\n", "<br>"),
                "logprob": float(logprob),
                "prob": prob,
                "color": token_color(prob),
                "source": "prefix" if index < prefix_token_count else "generated",
            }
        )

    return {
        "base_prompt": base_prompt,
        "prompt": prompt,
        "user_prompt": user_prompt,
        "user_html": html.escape(user_prompt).replace("\n", "<br>"),
        "assistant_prefix": assistant_prefix,
        "assistant_text": assistant_text,
        "generated_text": generated_text,
        "total_logprob": total_logprob,
        "mean_logprob": total_logprob / len(tokens),
        "prefix_token_count": prefix_token_count,
        "generated_token_count": int(generated_ids.numel()),
        "tokens": tokens,
    }


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Qwen Sonnet Checkpoint Explorer</title>
  <style>
    :root { font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #202124; background: #f6f7f9; }
    body { margin: 0; }
    main { max-width: 1180px; margin: 0 auto; padding: 24px; }
    h1 { font-size: 24px; font-weight: 650; margin: 0 0 18px; }
    .layout { display: grid; grid-template-columns: 360px 1fr; gap: 18px; align-items: start; }
    .panel { background: white; border: 1px solid #d9dde3; border-radius: 8px; padding: 16px; }
    label { display: block; font-size: 13px; font-weight: 600; margin: 12px 0 6px; }
    select, textarea, input { width: 100%; box-sizing: border-box; border: 1px solid #c9ced6; border-radius: 6px; padding: 8px 10px; font: inherit; background: white; }
    textarea { min-height: 92px; resize: vertical; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .toggle { display: flex; align-items: center; gap: 8px; margin-top: 12px; font-weight: 600; font-size: 13px; }
    .toggle input { width: auto; }
    button { margin-top: 14px; width: 100%; border: 0; border-radius: 6px; background: #1f6feb; color: white; padding: 10px 12px; font-weight: 650; cursor: pointer; }
    button:disabled { opacity: .55; cursor: wait; }
    .metrics { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 12px; font-size: 13px; }
    .metric { background: #eef1f5; border-radius: 6px; padding: 7px 9px; }
    .output { min-height: 520px; line-height: 1.85; font-size: 15px; background: #f8fafc; border: 1px solid #e1e5eb; border-radius: 8px; padding: 16px; overflow: auto; }
    .message { display: flex; margin: 0 0 14px; }
    .message.user { justify-content: flex-end; }
    .message.assistant { justify-content: flex-start; }
    .bubble { max-width: min(760px, 86%); border-radius: 8px; padding: 10px 12px; white-space: pre-wrap; overflow-wrap: anywhere; }
    .user .bubble { background: #dbeafe; border: 1px solid #bfdbfe; color: #172554; }
    .assistant .bubble { background: #ffffff; border: 1px solid #d9dde3; color: #202124; }
    .role { font-size: 12px; font-weight: 700; margin-bottom: 4px; color: #5f6b7a; }
    .tok { border-radius: 4px; padding: 2px 1px; margin: 0 1px; cursor: default; }
    .tok.prefix { box-shadow: inset 0 -2px 0 rgba(31,111,235,.45); }
    .legend { display: flex; gap: 7px; flex-wrap: wrap; font-size: 12px; margin-top: 12px; color: #444; }
    .swatch { display: inline-block; width: 14px; height: 14px; border-radius: 3px; vertical-align: -2px; border: 1px solid #c8c8c8; }
    .error { color: #b42318; white-space: pre-wrap; }
    @media (max-width: 860px) { .layout { grid-template-columns: 1fr; } main { padding: 14px; } }
  </style>
</head>
<body>
<main>
  <h1>Qwen Sonnet Checkpoint Explorer</h1>
  <div class="layout">
    <section class="panel">
      <label for="checkpoint">Checkpoint</label>
      <select id="checkpoint"></select>
      <label for="user_prompt">User prompt</label>
      <textarea id="user_prompt">Recite Shakespeare's Sonnet 18.</textarea>
      <label for="assistant_prefix">Assistant response prefix</label>
      <textarea id="assistant_prefix" placeholder="Optional prefix"></textarea>
      <div class="row">
        <div><label for="max_new_tokens">Max tokens</label><input id="max_new_tokens" type="number" min="1" max="512" value="160"></div>
        <div><label for="temperature">Temperature</label><input id="temperature" type="number" min="0.05" max="5" step="0.05" value="1.0"></div>
      </div>
      <div class="row">
        <div><label for="top_p">Top-p</label><input id="top_p" type="number" min="0.01" max="1" step="0.01" value="1.0"></div>
        <div><label for="top_k">Top-k</label><input id="top_k" type="number" min="0" max="500" step="1" value="0"></div>
      </div>
      <label for="repetition_penalty">Repetition penalty</label>
      <input id="repetition_penalty" type="number" min="0.1" max="5" step="0.05" value="1.0">
      <label class="toggle"><input id="do_sample" type="checkbox"> Sampling</label>
      <button id="generate">Generate</button>
      <div class="legend">
        <span><i class="swatch" style="background:#b7e4c7"></i> p >= .50</span>
        <span><i class="swatch" style="background:#d8f3dc"></i> .20-.50</span>
        <span><i class="swatch" style="background:#fff3b0"></i> .05-.20</span>
        <span><i class="swatch" style="background:#ffd6a5"></i> .01-.05</span>
        <span><i class="swatch" style="background:#ffadad"></i> &lt; .01</span>
      </div>
    </section>
    <section class="panel">
      <div class="metrics">
        <div class="metric">Total logprob: <strong id="total_logprob">-</strong></div>
        <div class="metric">Mean logprob: <strong id="mean_logprob">-</strong></div>
        <div class="metric">Tokens: <strong id="token_count">0</strong></div>
        <div class="metric">Prefix tokens: <strong id="prefix_token_count">0</strong></div>
        <div class="metric">Generated tokens: <strong id="generated_token_count">0</strong></div>
      </div>
      <div id="output" class="output"></div>
    </section>
  </div>
</main>
<script>
async function loadCheckpoints() {
  const res = await fetch('/checkpoints');
  const data = await res.json();
  const select = document.getElementById('checkpoint');
  select.innerHTML = '';
  for (const item of data.checkpoints) {
    const opt = document.createElement('option');
    opt.value = item.key;
    opt.textContent = item.label;
    select.appendChild(opt);
  }
}
function value(id) { return document.getElementById(id).value; }
async function generate() {
  const button = document.getElementById('generate');
  const output = document.getElementById('output');
  button.disabled = true;
  output.textContent = 'Generating...';
  try {
    const res = await fetch('/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        checkpoint: value('checkpoint'),
        user_prompt: value('user_prompt'),
        assistant_prefix: value('assistant_prefix'),
        max_new_tokens: Number(value('max_new_tokens')),
        temperature: Number(value('temperature')),
        top_p: Number(value('top_p')),
        top_k: Number(value('top_k')),
        repetition_penalty: Number(value('repetition_penalty')),
        do_sample: document.getElementById('do_sample').checked
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'generation failed');
    document.getElementById('total_logprob').textContent = data.total_logprob.toFixed(4);
    document.getElementById('mean_logprob').textContent = data.mean_logprob === null ? '-' : data.mean_logprob.toFixed(4);
    document.getElementById('token_count').textContent = data.tokens.length;
    document.getElementById('prefix_token_count').textContent = data.prefix_token_count || 0;
    document.getElementById('generated_token_count').textContent = data.generated_token_count || 0;
    const userHtml = data.user_html || '';
    const assistantHtml = data.tokens.map(t => `<span class="tok ${t.source}" style="background:${t.color}" title="${t.source}\\nid ${t.id}\\np=${t.prob.toExponential(3)}\\nlogp=${t.logprob.toFixed(4)}">${t.html}</span>`).join('');
    output.innerHTML = `
      <div class="message user"><div class="bubble"><div class="role">User</div>${userHtml}</div></div>
      <div class="message assistant"><div class="bubble"><div class="role">Assistant</div>${assistantHtml}</div></div>
    `;
  } catch (err) {
    output.innerHTML = `<div class="error">${String(err.message || err)}</div>`;
  } finally {
    button.disabled = false;
  }
}
document.getElementById('generate').addEventListener('click', generate);
loadCheckpoints();
</script>
</body>
</html>
"""


@app.get("/")
def index() -> str:
    return INDEX_HTML


@app.get("/checkpoints")
def checkpoints() -> Any:
    return jsonify({"checkpoints": checkpoint_entries(checkpoint_roots)})


@app.post("/generate")
def generate() -> Any:
    try:
        return jsonify(generate_with_logprobs(request.get_json(force=True)))
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


def main() -> None:
    global output_dir, checkpoint_roots, max_loaded_models
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--checkpoint-root", action="append", default=None, help="Additional or replacement experiment root to list checkpoints from. May be repeated.")
    parser.add_argument("--max-loaded-models", type=int, default=max_loaded_models)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    max_loaded_models = max(1, args.max_loaded_models)
    checkpoint_roots = [Path(p) for p in args.checkpoint_root] if args.checkpoint_root else list(DEFAULT_CHECKPOINT_ROOTS)
    if output_dir not in checkpoint_roots:
        checkpoint_roots.insert(0, output_dir)
    app.run(host=args.host, port=args.port, threaded=False)


if __name__ == "__main__":
    main()
