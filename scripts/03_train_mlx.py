#!/usr/bin/env python3
"""Stage 3: Local MLX SFT Training Harness for Qwen/Qwen3.5-0.8B on DocILE.

Implements `Implementation_plan.md` (v2.2) Stage 3 with exact MLX control over:
- `--train-type full` (Mainline Frozen-ViT: freeze `vision_tower.{patch_embed,pos_embed,blocks}`;
  keep `vision_tower.merger` projector + `language_model` trainable, default `lr=2e-5`).
- `--train-type full-difflr-vit` (Differential-LR Unfrozen-ViT via 3 explicit
  `mlx.optimizers.MultiOptimizer` parameter groups: `lr_vit=2e-6`, `lr_decoder=2e-5`,
  `lr_projector=5e-5`).
- `--train-type lora` (LoRA `r=32, alpha=64, lr=1e-4` on `language_model` with vision frozen).
- `--mode direct` (`[MODE: DIRECT]` only) and `--mode grounded` (`[MODE: DIRECT]` +
  `[MODE: GROUNDED]` co-training, matching total optimizer steps cleanly).
- Exact answer-only loss masking (`-100` on prompt, image tokens, and template-injected
  `<|im_start|>assistant\n<think>\n\n</think>\n\n`, active loss ONLY on compact JSON + `<|im_end|>`).
- Zero double-resizing assertions (`32px`-aligned PNGs within `1792x1344`, `longest_edge >= 1792*1344`).
- Native `bf16` mixed precision, micro-batch 1 + gradient accumulation, linear warmup + cosine decay,
  MLX Metal cache limits, per-epoch checkpoints (retaining top-K by `val` All-Slot Micro F1),
  `outputs/<run_id>/manifest.json`, and append-only `docs/decision_outcome_log.md`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import importlib.util
import json
import math
import pathlib
import random
import shutil
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prompts import (  # noqa: E402
    PROMPT_DIRECT,
    PROMPT_GROUNDED,
    build_single_turn_messages,
    format_chat_prompt,
    prompt_sha256,
)

# ---------------------------------------------------------------------------
# Locked Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
MAX_LONG_EDGE = 1792
MAX_SHORT_EDGE = 1344
MAX_PIXELS_MIN = MAX_LONG_EDGE * MAX_SHORT_EDGE  # 2,408,448
PATCH_ALIGN = 32
IGNORE_INDEX = -100


# ---------------------------------------------------------------------------
# Utilities: Git, Hashing, Processor Configuration, Manifest, Decision Log
# ---------------------------------------------------------------------------
def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "unknown"


def file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def configure_image_processor_no_downscale(
    processor: Any,
    min_max_pixels: int = MAX_PIXELS_MIN,
) -> dict[str, Any]:
    """Ensure Qwen2VLImageProcessor will not downscale our pre-snapped 1792x1344 PNGs."""
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is None:
        raise RuntimeError("Loaded processor has no `image_processor` attribute.")

    size = getattr(img_proc, "size", None)
    if isinstance(size, dict):
        if "longest_edge" in size and size["longest_edge"] is not None:
            size["longest_edge"] = max(int(size["longest_edge"]), int(min_max_pixels))
        elif "max_pixels" in size and size["max_pixels"] is not None:
            size["max_pixels"] = max(int(size["max_pixels"]), int(min_max_pixels))
    elif hasattr(img_proc, "max_pixels") and getattr(img_proc, "max_pixels") is not None:
        img_proc.max_pixels = max(int(img_proc.max_pixels), int(min_max_pixels))

    return {
        "image_processor_class": type(img_proc).__name__,
        "patch_size": int(getattr(img_proc, "patch_size", 16)),
        "merge_size": int(getattr(img_proc, "merge_size", 2)),
        "size": dict(size) if isinstance(size, dict) else str(size),
        "min_required_max_pixels": int(min_max_pixels),
    }


def load_and_verify_png(image_path: pathlib.Path) -> Image.Image:
    """Load RGB PNG and assert exact 32px alignment within 1792x1344."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if w % PATCH_ALIGN != 0 or h % PATCH_ALIGN != 0:
        raise ValueError(
            f"Image {image_path} dims ({w}x{h}) are not multiples of {PATCH_ALIGN}px."
        )
    if max(w, h) > MAX_LONG_EDGE or min(w, h) > MAX_SHORT_EDGE:
        raise ValueError(
            f"Image {image_path} dims ({w}x{h}) exceed {MAX_LONG_EDGE}x{MAX_SHORT_EDGE} cap."
        )
    return img


def append_decision_log(
    log_path: pathlib.Path,
    *,
    run_id: str,
    title: str,
    hypothesis: str,
    config_summary: str,
    outcome_summary: str,
    status: str = "logged",
) -> None:
    """Append an entry to the append-only decision outcome ledger."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        log_path.write_text(
            "# Decision & Ablation Outcome Log\n\n"
            "Append-only ledger of local training runs, controlled `val` ablations, and promotion decisions.\n\n",
            encoding="utf-8",
        )
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = (
        f"## [{ts}] `{run_id}` — {title}\n"
        f"- **Hypothesis:** {hypothesis}\n"
        f"- **Config:** {config_summary}\n"
        f"- **Outcome:** {outcome_summary}\n"
        f"- **Status:** {status}\n\n"
    )
    with log_path.open("a", encoding="utf-8") as f:
        f.write(entry)


def _import_eval_module():
    eval_path = REPO_ROOT / "scripts" / "04_eval_local.py"
    spec = importlib.util.spec_from_file_location("eval_local_mod", str(eval_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {eval_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Sample Formatting & Exact Answer-Only `-100` Loss Masking
# ---------------------------------------------------------------------------
def build_training_sample(
    processor: Any,
    record: dict[str, Any],
    mode: str,
    *,
    image_token_id: int,
    verify_prefix_via_processor: bool = False,
) -> dict[str, Any]:
    """Prepare one training example with exact `-100` loss masking and zero double-resizing.

    Masked with `-100`:
      - All system/user prompt tokens
      - All image visual placeholder tokens (`<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>`)
      - Template-injected `<|im_start|>assistant\n<think>\n\n</think>\n\n` prefix

    Active loss ONLY on:
      - Compact single-line JSON answer tokens + `<|im_end|>`
    """
    tokenizer = processor.tokenizer
    eos_token = tokenizer.eos_token
    eos_token_id = int(tokenizer.eos_token_id)
    if eos_token is None or eos_token_id is None:
        raise RuntimeError("Tokenizer is missing eos_token / eos_token_id.")

    if mode == "direct":
        target_json = record.get("target_direct_json")
        if target_json is None:
            target_json = json.dumps(
                record["target_direct"], ensure_ascii=False, separators=(",", ":")
            )
    elif mode == "grounded":
        target_json = record.get("target_grounded_json")
        if target_json is None:
            target_json = json.dumps(
                record["target_grounded"], ensure_ascii=False, separators=(",", ":")
            )
    else:
        raise ValueError(f"Unsupported sample mode: {mode!r}")

    if "<think>" in target_json or "</think>" in target_json:
        raise ValueError(f"Target JSON for {record['doc_id']} contains <think> tags.")

    img_path = pathlib.Path(record["image_path"])
    if not img_path.is_absolute():
        img_path = REPO_ROOT / img_path
    img = load_and_verify_png(img_path)
    orig_w, orig_h = img.size

    messages = build_single_turn_messages(mode)
    prompt_text = format_chat_prompt(processor, messages)

    # Confirm Qwen3.5 enable_thinking=False prefix is present as expected
    expected_assistant_suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if not prompt_text.endswith(expected_assistant_suffix):
        raise AssertionError(
            f"Unexpected chat template suffix (expected {expected_assistant_suffix!r}, "
            f"got {prompt_text[-60:]!r})."
        )

    full_text = prompt_text + target_json + eos_token
    full_out = processor(text=[full_text], images=[img], return_tensors="np")

    # Assert ZERO double-resizing by processor
    grid_thw = np.asarray(full_out["image_grid_thw"], dtype=np.int32)
    t_g, h_p, w_p = int(grid_thw[0, 0]), int(grid_thw[0, 1]), int(grid_thw[0, 2])
    patch_size = int(getattr(processor.image_processor, "patch_size", 16))
    merge_size = int(getattr(processor.image_processor, "merge_size", 2))
    proc_h = h_p * patch_size
    proc_w = w_p * patch_size
    if proc_h != orig_h or proc_w != orig_w:
        raise AssertionError(
            f"Double-resizing detected on {record['doc_id']}! "
            f"PNG=({orig_w}x{orig_h}) vs processor grid=({proc_w}x{proc_h}), "
            f"image_grid_thw={grid_thw.tolist()}."
        )

    full_ids = np.asarray(full_out["input_ids"][0], dtype=np.int32)

    # Locate exact boundary right after `<|im_start|>assistant\n<think>\n\n</think>\n\n`
    suffix_ids = tokenizer.encode(expected_assistant_suffix, add_special_tokens=False)
    prompt_len = -1
    s_len = len(suffix_ids)
    # Search from the end backwards? No, there's only 1 assistant turn in single-turn SFT;
    # searching forward finds the exact assistant header before the answer.
    for idx in range(len(full_ids) - s_len):
        if full_ids[idx : idx + s_len].tolist() == suffix_ids:
            prompt_len = idx + s_len
            break
    if prompt_len <= 0:
        raise AssertionError(
            f"Could not locate assistant think-close prefix tokens {suffix_ids} in full_ids."
        )

    # Cross-check exact boundary against processor(prompt_text) when requested
    if verify_prefix_via_processor:
        prompt_out = processor(text=[prompt_text], images=[img], return_tensors="np")
        prompt_ids = np.asarray(prompt_out["input_ids"][0], dtype=np.int32)
        if len(prompt_ids) != prompt_len or not np.array_equal(prompt_ids, full_ids[:prompt_len]):
            raise AssertionError(
                f"Prefix mismatch: len(prompt_ids)={len(prompt_ids)} vs prompt_len={prompt_len}."
            )

    # Verify decoded active span matches target_json + eos_token verbatim
    decoded_active = tokenizer.decode(full_ids[prompt_len:].tolist(), skip_special_tokens=False)
    if decoded_active != target_json + eos_token:
        raise AssertionError(
            f"Active span mismatch for {record['doc_id']}:\n"
            f"  decoded : {decoded_active[:120]!r} ... {decoded_active[-40:]!r}\n"
            f"  expected: {(target_json + eos_token)[:120]!r} ... {(target_json + eos_token)[-40:]!r}"
        )

    # Construct unshifted labels: `-100` for prompt/image/think-prefix, token IDs for JSON+EOS
    labels = np.full(full_ids.shape, IGNORE_INDEX, dtype=np.int32)
    labels[prompt_len:] = full_ids[prompt_len:]

    # Safety assertions
    if int(np.sum(labels == image_token_id)) != 0:
        raise AssertionError("Image placeholder token leaked into active loss labels!")
    if int(labels[prompt_len - 1]) != IGNORE_INDEX:
        raise AssertionError("Last prompt/think-close token was not masked with -100!")
    if int(labels[prompt_len]) != int(full_ids[prompt_len]):
        raise AssertionError("First JSON answer token is not active in labels!")
    if int(labels[-1]) != eos_token_id:
        raise AssertionError(f"Final active label {labels[-1]} != eos_token_id {eos_token_id}!")

    n_visual_tokens = int(np.sum(full_ids == image_token_id))
    expected_visual_tokens = (h_p // merge_size) * (w_p // merge_size) * t_g
    if n_visual_tokens != expected_visual_tokens:
        raise AssertionError(
            f"Visual token count mismatch: {n_visual_tokens} vs expected {expected_visual_tokens}"
        )

    return {
        "doc_id": record["doc_id"],
        "mode": mode,
        "image_width": orig_w,
        "image_height": orig_h,
        "proc_width": proc_w,
        "proc_height": proc_h,
        "image_grid_thw": grid_thw,
        "pixel_values": np.asarray(full_out["pixel_values"]),
        "input_ids": full_ids,
        "labels": labels,
        "prompt_len": int(prompt_len),
        "active_len": int(len(full_ids) - prompt_len),
        "n_visual_tokens": int(n_visual_tokens),
        "target_json": target_json,
    }


# ---------------------------------------------------------------------------
# Model Parameter Freezing, LoRA Setup, and Differential-LR Optimizer Groups
# ---------------------------------------------------------------------------
def _count_param_dict(params: Any) -> tuple[int, int]:
    flat = tree_flatten(params)
    return len(flat), int(sum(int(v.size) for _, v in flat))


def is_projector_param(path: str) -> bool:
    return (
        path.startswith("vision_tower.merger.")
        or path.startswith("vision_tower.deepstack_merger_list.")
    )


def is_vit_backbone_param(path: str) -> bool:
    return path.startswith("vision_tower.") and not is_projector_param(path)


def is_decoder_param(path: str) -> bool:
    return path.startswith("language_model.")


def configure_model_trainability(
    model: nn.Module,
    train_type: str,
    *,
    lora_rank: int = 32,
    lora_alpha: float = 64.0,
    lora_dropout: float = 0.0,
) -> dict[str, Any]:
    """Configure frozen/trainable modules for `full`, `full-difflr-vit`, or `lora`."""
    if train_type == "full":
        # Mainline Frozen-ViT: freeze vision backbone (`patch_embed`, `pos_embed`, `blocks`);
        # keep projector (`vision_tower.merger` + `deepstack_merger_list`) and `language_model` trainable.
        model.unfreeze()
        vt = model.vision_tower
        vt.patch_embed.freeze()
        vt.pos_embed.freeze()
        for blk in vt.blocks:
            blk.freeze()
        # Explicitly ensure projector and language model are unfrozen
        vt.merger.unfreeze()
        for dm in getattr(vt, "deepstack_merger_list", []):
            dm.unfreeze()
        model.language_model.unfreeze()

        # Assert exact partition
        trainable_keys = {k for k, _ in tree_flatten(model.trainable_parameters())}
        for k in trainable_keys:
            if is_vit_backbone_param(k):
                raise AssertionError(f"ViT backbone key remained trainable in full mode: {k}")

    elif train_type == "full-difflr-vit":
        # Unfreeze all parameters (ViT backbone + projector + decoder)
        model.unfreeze()

    elif train_type == "lora":
        # LoRA on language_model linear layers, vision completely frozen
        from mlx_vlm.trainer.peft.utils import get_peft_model

        get_peft_model(
            model,
            linear_layers=None,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            freeze=True,
            verbose=False,
        )
        # Assert vision tower has zero trainable params
        trainable_keys = {k for k, _ in tree_flatten(model.trainable_parameters())}
        vit_trainable = [k for k in trainable_keys if k.startswith("vision_tower.")]
        if vit_trainable:
            raise AssertionError(f"Vision params trainable in LoRA mode: {vit_trainable[:5]}")
    else:
        raise ValueError(f"Unsupported train_type: {train_type!r}")

    total_tensors, total_params = _count_param_dict(model.parameters())
    train_tensors, train_params = _count_param_dict(model.trainable_parameters())
    frozen_params = total_params - train_params

    # Per-group breakdown of trainable parameters
    group_counts = {"vit_backbone": 0, "projector": 0, "decoder": 0, "other": 0}
    for k, v in tree_flatten(model.trainable_parameters()):
        if is_projector_param(k):
            group_counts["projector"] += int(v.size)
        elif is_vit_backbone_param(k):
            group_counts["vit_backbone"] += int(v.size)
        elif is_decoder_param(k):
            group_counts["decoder"] += int(v.size)
        else:
            group_counts["other"] += int(v.size)

    return {
        "train_type": train_type,
        "total_tensors": total_tensors,
        "total_params": total_params,
        "trainable_tensors": train_tensors,
        "trainable_params": train_params,
        "frozen_params": frozen_params,
        "trainable_pct": round(100.0 * train_params / max(total_params, 1), 4),
        "trainable_by_group": group_counts,
    }


def make_warmup_cosine_schedule(
    peak_lr: float,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
):
    """Return an MLX LR schedule callable mapping step -> lr (linear warmup + cosine decay)."""
    total_steps = max(int(total_steps), 1)
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))
    min_lr = peak_lr * min_lr_ratio

    def schedule(step):
        # Supports both python int/float and mx.array step counters
        s = step.astype(mx.float32) if isinstance(step, mx.array) else float(step)
        if warmup_steps > 0:
            warm = peak_lr * ((s + 1.0) / float(warmup_steps + 1))
        else:
            warm = peak_lr
        decay_steps = max(total_steps - warmup_steps, 1)
        progress = (s - float(warmup_steps)) / float(decay_steps)
        if isinstance(step, mx.array):
            progress = mx.clip(progress, 0.0, 1.0)
            cos_lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + mx.cos(math.pi * progress))
            return mx.where(s < float(warmup_steps), warm, cos_lr)
        progress = min(max(progress, 0.0), 1.0)
        cos_lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
        return warm if s < warmup_steps else cos_lr

    return schedule


def build_optimizer(
    model: nn.Module,
    *,
    train_type: str,
    total_steps: int,
    warmup_steps: int,
    lr: float,
    lr_vit: float,
    lr_decoder: float,
    lr_projector: float,
    min_lr_ratio: float,
    weight_decay: float,
) -> tuple[optim.Optimizer, dict[str, Any]]:
    """Construct AdamW (or 3-group MultiOptimizer for `full-difflr-vit`)."""
    if train_type == "full-difflr-vit":
        sched_proj = make_warmup_cosine_schedule(lr_projector, total_steps, warmup_steps, min_lr_ratio)
        sched_vit = make_warmup_cosine_schedule(lr_vit, total_steps, warmup_steps, min_lr_ratio)
        sched_dec = make_warmup_cosine_schedule(lr_decoder, total_steps, warmup_steps, min_lr_ratio)

        opt_proj = optim.AdamW(
            learning_rate=sched_proj, weight_decay=weight_decay, bias_correction=True
        )
        opt_vit = optim.AdamW(
            learning_rate=sched_vit, weight_decay=weight_decay, bias_correction=True
        )
        opt_dec = optim.AdamW(
            learning_rate=sched_dec, weight_decay=weight_decay, bias_correction=True
        )

        optimizer = optim.MultiOptimizer(
            optimizers=[opt_proj, opt_vit, opt_dec],
            filters=[
                lambda path, _: is_projector_param(path),
                lambda path, _: is_vit_backbone_param(path),
            ],
        )
        # Verify exact group routing on trainable parameters
        parts = optimizer._split_dictionary(model.trainable_parameters())
        group_info = {
            "projector": {"lr": lr_projector, "params": _count_param_dict(parts[0])[1]},
            "vit_backbone": {"lr": lr_vit, "params": _count_param_dict(parts[1])[1]},
            "decoder": {"lr": lr_decoder, "params": _count_param_dict(parts[2])[1]},
        }
        if any(g["params"] == 0 for g in group_info.values()):
            raise AssertionError(f"Empty optimizer parameter group detected: {group_info}")
        return optimizer, {"type": "MultiOptimizer(AdamW)", "groups": group_info}

    sched = make_warmup_cosine_schedule(lr, total_steps, warmup_steps, min_lr_ratio)
    optimizer = optim.AdamW(
        learning_rate=sched, weight_decay=weight_decay, bias_correction=True
    )
    return optimizer, {"type": "AdamW(bias_correction=True)", "lr": lr}


# ---------------------------------------------------------------------------
# Checkpoint Saving, Crash-Safe Optimizer/Trainer State, Resume & Top-K Retention
# ---------------------------------------------------------------------------
TRAINER_STATE_FILENAME = "trainer_state.json"
OPTIM_SUBDIR = "trainer_state"
OPTIM_STATE_FILENAME = "optimizer_state.safetensors"
OPTIM_INDEX_FILENAME = "optimizer_state.index.json"


def serialize_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and MLX RNG state in JSON-serializable form."""
    py_ver, py_internal, py_gauss = random.getstate()
    np_name, np_keys, np_pos, np_has_gauss, np_cached_gauss = np.random.get_state()
    try:
        mx_key = mx.random.state[0].tolist()
    except Exception:
        mx_key = None
    return {
        "python": [int(py_ver), [int(x) for x in py_internal], py_gauss],
        "numpy": {
            "name": str(np_name),
            "keys": [int(x) for x in np_keys.tolist()],
            "pos": int(np_pos),
            "has_gauss": int(np_has_gauss),
            "cached_gaussian": float(np_cached_gauss),
        },
        "mlx_key": mx_key,
    }


def restore_rng_state(rng_data: dict[str, Any] | None, *, seed: int, global_step: int) -> None:
    """Restore Python and NumPy RNG state and deterministically advance MLX RNG."""
    if isinstance(rng_data, dict):
        py_state = rng_data.get("python")
        if isinstance(py_state, list) and len(py_state) == 3:
            random.setstate((int(py_state[0]), tuple(int(x) for x in py_state[1]), py_state[2]))
        np_state = rng_data.get("numpy")
        if isinstance(np_state, dict):
            np.random.set_state(
                (
                    str(np_state["name"]),
                    np.array(np_state["keys"], dtype=np.uint32),
                    int(np_state["pos"]),
                    int(np_state["has_gauss"]),
                    float(np_state["cached_gaussian"]),
                )
            )
    # MLX _RandomState is not directly assignable in Python; seed deterministically by step
    mx.random.seed(int(seed) + int(global_step))


def save_optimizer_state(
    optimizer: optim.Optimizer,
    ckpt_dir: pathlib.Path,
    *,
    max_file_size_gb: int = 4,
) -> list[str]:
    """Persist full MLX optimizer state (AdamW or MultiOptimizer) under `ckpt_dir/trainer_state/`."""
    from mlx_vlm.utils import make_shards

    opt_dir = ckpt_dir / OPTIM_SUBDIR
    opt_dir.mkdir(parents=True, exist_ok=True)
    flat_items = tree_flatten(optimizer.state)
    state_dict: dict[str, mx.array] = {}
    for k, v in flat_items:
        if isinstance(v, mx.array):
            state_dict[k] = v
        else:
            state_dict[k] = mx.array(v)

    if state_dict:
        mx.eval(*state_dict.values())

    shards = make_shards(state_dict, max_file_size_gb=max_file_size_gb)
    n_shards = len(shards)
    meta = {"format": "mlx", "optimizer_class": type(optimizer).__name__}
    written_files: list[str] = []

    if n_shards == 1:
        out_file = opt_dir / OPTIM_STATE_FILENAME
        mx.save_safetensors(str(out_file), shards[0], metadata=meta)
        written_files.append(f"{OPTIM_SUBDIR}/{out_file.name}")
    else:
        total_size = sum(int(v.nbytes) for v in state_dict.values())
        index_data: dict[str, Any] = {
            "metadata": {"total_size": total_size, "optimizer_class": type(optimizer).__name__},
            "weight_map": {},
        }
        for i, shard in enumerate(shards, start=1):
            shard_name = f"optimizer_state-{i:05d}-of-{n_shards:05d}.safetensors"
            mx.save_safetensors(str(opt_dir / shard_name), shard, metadata=meta)
            written_files.append(f"{OPTIM_SUBDIR}/{shard_name}")
            for k in shard.keys():
                index_data["weight_map"][k] = shard_name
        index_data["weight_map"] = {
            k: index_data["weight_map"][k] for k in sorted(index_data["weight_map"])
        }
        (opt_dir / OPTIM_INDEX_FILENAME).write_text(
            json.dumps(index_data, indent=2) + "\n", encoding="utf-8"
        )
        written_files.append(f"{OPTIM_SUBDIR}/{OPTIM_INDEX_FILENAME}")

    return written_files


def load_optimizer_state(
    optimizer: optim.Optimizer,
    ckpt_dir: pathlib.Path,
    *,
    expected_step: int,
) -> None:
    """Restore full MLX optimizer state (AdamW or MultiOptimizer) from `ckpt_dir/trainer_state/`."""
    opt_dir = ckpt_dir / OPTIM_SUBDIR
    index_path = opt_dir / OPTIM_INDEX_FILENAME
    single_path = opt_dir / OPTIM_STATE_FILENAME
    # Also support legacy root-level placement if ever encountered
    if not index_path.is_file() and not single_path.is_file():
        opt_dir = ckpt_dir
        index_path = opt_dir / OPTIM_INDEX_FILENAME
        single_path = opt_dir / OPTIM_STATE_FILENAME

    loaded: dict[str, mx.array] = {}
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index_data["weight_map"].values()))
        for sname in shard_names:
            shard_tensors = mx.load(str(opt_dir / sname))
            loaded.update(shard_tensors)
    elif single_path.is_file():
        loaded = mx.load(str(single_path))
    else:
        raise FileNotFoundError(
            f"Optimizer state not found in {ckpt_dir / OPTIM_SUBDIR} "
            f"(expected {OPTIM_STATE_FILENAME} or {OPTIM_INDEX_FILENAME})."
        )

    state_tree = tree_unflatten(list(loaded.items()))
    optimizer.state = state_tree
    mx.eval(optimizer.state)

    # Verify restored optimizer step matches trainer_state global_step
    if isinstance(optimizer, optim.MultiOptimizer):
        steps = [int(sub.step.item()) for sub in optimizer.optimizers]
        if any(s != expected_step for s in steps):
            raise RuntimeError(
                f"Restored MultiOptimizer steps {steps} != expected global_step {expected_step}."
            )
    else:
        restored_step = int(optimizer.step.item())
        if restored_step != expected_step:
            raise RuntimeError(
                f"Restored optimizer step {restored_step} != expected global_step {expected_step}."
            )


def _read_trainer_state(ckpt_dir: pathlib.Path) -> dict[str, Any] | None:
    ts_path = ckpt_dir / TRAINER_STATE_FILENAME
    if not ts_path.is_file():
        return None
    try:
        data = json.loads(ts_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "global_step" in data:
            return data
    except Exception:
        return None
    return None


def resolve_resume_checkpoint(
    resume_arg: str,
    out_dir: pathlib.Path,
) -> pathlib.Path | None:
    """Resolve `--resume` argument (`auto`, run dir, or explicit checkpoint dir).

    - `--resume auto`: searches `out_dir/checkpoints/` for valid checkpoints containing
      `trainer_state.json` (checking `latest`, `latest.prev`, and `epoch_*`) and returns
      the one with the highest `global_step`, or `None` if none exist yet.
    - Explicit checkpoint dir (contains `trainer_state.json`): returns it directly.
    - Explicit run dir (contains `checkpoints/`): picks highest `global_step` inside it.
    """
    if resume_arg.strip().lower() == "auto":
        ckpt_root = out_dir / "checkpoints"
        if not ckpt_root.is_dir():
            return None
        candidates: list[tuple[int, int, pathlib.Path]] = []
        for sub in ckpt_root.iterdir():
            if not sub.is_dir() or sub.name.endswith(".tmp"):
                continue
            ts = _read_trainer_state(sub)
            if ts is None:
                continue
            # Prefer epoch_end over mid_epoch on identical global_step
            is_epoch_end = 1 if ts.get("epoch_completed") else 0
            candidates.append((int(ts["global_step"]), is_epoch_end, sub))
        if not candidates:
            return None
        candidates.sort(key=lambda x: (x[0], x[1]))
        return candidates[-1][2]

    p = pathlib.Path(resume_arg)
    if not p.is_absolute():
        p = REPO_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"--resume path does not exist: {p}")
    if _read_trainer_state(p) is not None:
        return p
    if (p / "checkpoints").is_dir():
        found = resolve_resume_checkpoint("auto", p)
        if found is None:
            raise FileNotFoundError(
                f"No resumable checkpoint with {TRAINER_STATE_FILENAME} found under {p / 'checkpoints'}."
            )
        return found
    raise FileNotFoundError(
        f"--resume directory {p} is missing {TRAINER_STATE_FILENAME} (not a resumable checkpoint)."
    )


def copy_source_sidecar_files(source_model_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    """Copy config/tokenizer/processor files verbatim from HF cache (preserving Qwen3.5 tokenizer.json)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.json", "*.jinja", "*.txt", "*.py", "*.model"):
        for src_str in glob.glob(str(source_model_path / pattern)):
            src = pathlib.Path(src_str)
            if src.name in (
                "model.safetensors.index.json",
                TRAINER_STATE_FILENAME,
                OPTIM_INDEX_FILENAME,
                "checkpoint_meta.json",
            ):
                continue
            dst = dest_dir / src.name
            if dst.exists():
                dst.unlink()
            shutil.copyfile(src, dst)


def save_checkpoint(
    model: nn.Module,
    ckpt_dir: pathlib.Path,
    *,
    train_type: str,
    source_model_path: pathlib.Path,
    metadata: dict[str, Any],
    optimizer: optim.Optimizer | None = None,
    trainer_state: dict[str, Any] | None = None,
) -> None:
    """Save standalone MLX checkpoint (or LoRA adapter) plus optional optimizer & trainer state."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if train_type == "lora":
        from mlx_vlm.trainer.common.utils import save_trainable_weights

        save_trainable_weights(model, ckpt_dir / "adapters.safetensors")
    else:
        from mlx_vlm.utils import save_weights

        save_weights(ckpt_dir, model, donate_weights=False)
        copy_source_sidecar_files(source_model_path, ckpt_dir)

    if optimizer is not None:
        save_optimizer_state(optimizer, ckpt_dir)

    (ckpt_dir / "checkpoint_meta.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Write trainer_state.json LAST as the atomic completeness marker
    if trainer_state is not None:
        (ckpt_dir / TRAINER_STATE_FILENAME).write_text(
            json.dumps(trainer_state, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def save_atomic_latest_checkpoint(
    model: nn.Module,
    ckpt_root: pathlib.Path,
    *,
    train_type: str,
    source_model_path: pathlib.Path,
    metadata: dict[str, Any],
    optimizer: optim.Optimizer | None,
    trainer_state: dict[str, Any],
) -> pathlib.Path:
    """Atomically write rolling mid-epoch checkpoint to `ckpt_root/latest`."""
    ckpt_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = ckpt_root / "latest.tmp"
    latest_dir = ckpt_root / "latest"
    prev_dir = ckpt_root / "latest.prev"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    save_checkpoint(
        model,
        tmp_dir,
        train_type=train_type,
        source_model_path=source_model_path,
        metadata=metadata,
        optimizer=optimizer,
        trainer_state=trainer_state,
    )

    if prev_dir.exists():
        shutil.rmtree(prev_dir)
    if latest_dir.exists():
        latest_dir.rename(prev_dir)
    tmp_dir.rename(latest_dir)
    if prev_dir.exists():
        shutil.rmtree(prev_dir)
    return latest_dir


def prune_checkpoints(
    ckpt_records: list[dict[str, Any]],
    keep_top_k: int,
    *,
    sort_key: str,
    higher_is_better: bool,
    protected_paths: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Retain only the top-K checkpoint directories on disk."""
    if keep_top_k <= 0 or len(ckpt_records) <= keep_top_k:
        return ckpt_records
    ranked = sorted(
        ckpt_records,
        key=lambda r: float(r[sort_key]),
        reverse=higher_is_better,
    )
    keep = ranked[:keep_top_k]
    drop = ranked[keep_top_k:]
    protected = protected_paths or set()
    final_keep = list(keep)
    for rec in drop:
        if rec["path"] in protected:
            final_keep.append(rec)
            continue
        p = pathlib.Path(rec["path"])
        if p.exists() and p.is_dir():
            shutil.rmtree(p)
            print(f"[ckpt] Pruned checkpoint {p} ({sort_key}={rec[sort_key]:.4f})")
    return final_keep


# ---------------------------------------------------------------------------
# Dataset Schedule Builder (Exact Step Matching for Direct vs. Grounded)
# ---------------------------------------------------------------------------
def build_epoch_examples(
    records: list[dict[str, Any]],
    *,
    mode: str,
    epoch_idx: int,
    seed: int,
    match_optimizer_steps: bool,
) -> list[tuple[dict[str, Any], str]]:
    """Return list of `(record, sample_mode)` for one epoch.

    - `mode == "direct"`: every doc once in `[MODE: DIRECT]`.
    - `mode == "grounded"`:
        - If `match_optimizer_steps=True` (default): every doc once per epoch with a
          balanced 50/50 deterministic assignment of `direct` vs `grounded` that flips
          parity each epoch so optimizer steps per epoch match `--mode direct` exactly
          while covering both modes across epochs.
        - If `match_optimizer_steps=False`: every doc in BOTH `direct` and `grounded`
          (`2*N` examples per epoch).
    """
    rng = random.Random(seed + 1009 * epoch_idx)
    indices = list(range(len(records)))
    rng.shuffle(indices)

    if mode == "direct":
        return [(records[i], "direct") for i in indices]

    if mode == "grounded":
        if match_optimizer_steps:
            # Deterministic base parity per doc_id, flipped on odd epochs so every doc
            # alternates between DIRECT and GROUNDED across epochs with exact 50/50 split.
            out: list[tuple[dict[str, Any], str]] = []
            for pos, idx in enumerate(indices):
                use_grounded = ((idx + epoch_idx) % 2) == 1
                out.append((records[idx], "grounded" if use_grounded else "direct"))
            return out
        pairs: list[tuple[dict[str, Any], str]] = []
        for idx in indices:
            pairs.append((records[idx], "direct"))
            pairs.append((records[idx], "grounded"))
        rng.shuffle(pairs)
        return pairs

    raise ValueError(f"Unsupported mode: {mode!r}")


# ---------------------------------------------------------------------------
# Loss Function & Gradient Helpers
# ---------------------------------------------------------------------------
def compute_sft_loss(
    model: nn.Module,
    input_ids: mx.array,
    pixel_values: mx.array,
    image_grid_thw: mx.array,
    labels: mx.array,
    active_len: int,
) -> tuple[mx.array, mx.array]:
    """Causal LM next-token CE loss strictly over non-(-100) answer + EOS tokens.

    Uses `logits_to_keep=active_len` so Qwen3.5's 248k-vocab `lm_head` projects
    ONLY the active JSON + `<|im_end|>` positions (mathematically identical gradients
    to full-sequence CE with `-100` masking, ~10x lower logits RAM).
    """
    model_input_ids = input_ids[:, :-1]
    shifted_labels = labels[:, 1:]
    active_targets = shifted_labels[:, -active_len:]

    outputs = model(
        model_input_ids,
        pixel_values=pixel_values,
        mask=None,
        image_grid_thw=image_grid_thw,
        logits_to_keep=active_len,
    )
    logits = outputs.logits.astype(mx.float32)

    active_mask = active_targets != IGNORE_INDEX
    safe_targets = mx.where(active_mask, active_targets, 0)
    token_losses = nn.losses.cross_entropy(logits, safe_targets, reduction="none")
    n_active = mx.maximum(active_mask.sum().astype(mx.float32), 1.0)
    loss = mx.where(active_mask, token_losses, 0.0).sum() / n_active
    return loss, n_active


def clip_grad_norm(grads: dict, max_norm: float) -> tuple[dict, float]:
    """Global L2 gradient clipping over a nested parameter tree."""
    flat = tree_flatten(grads)
    total_sq = mx.array(0.0, dtype=mx.float32)
    for _, g in flat:
        total_sq = total_sq + mx.sum(g.astype(mx.float32) ** 2)
    norm = mx.sqrt(total_sq)
    if max_norm > 0.0:
        scale = mx.minimum(mx.array(1.0, dtype=mx.float32), max_norm / (norm + 1e-6))
        grads = tree_map(lambda g: (g.astype(mx.float32) * scale).astype(g.dtype), grads)
    return grads, float(norm.item())


# ---------------------------------------------------------------------------
# Check A Helper: Verify Token Masking, Tensor Shapes, and Trainable Params
# ---------------------------------------------------------------------------
def run_verify_sample_only(
    model_id: str,
    train_split_path: pathlib.Path,
    lora_rank: int,
    lora_alpha: float,
    output_json: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Print detailed Check A diagnostics and verify all 3 train-type parameter partitions."""
    from mlx_vlm import load

    records = json.loads(train_split_path.read_text(encoding="utf-8"))
    # Pick first record that has >= 1 line item so grounded row_box is also exercised
    sample_rec = next(
        (r for r in records if len(r["target_direct"]["line_items"]) >= 1),
        records[0],
    )

    model, processor = load(model_id)
    img_proc_info = configure_image_processor_no_downscale(processor, MAX_PIXELS_MIN)
    tok = processor.tokenizer
    image_token_id = int(model.config.image_token_index)

    report: dict[str, Any] = {
        "model_id": model_id,
        "doc_id": sample_rec["doc_id"],
        "image_processor": img_proc_info,
        "prompt_direct_tokens": len(tok.encode(PROMPT_DIRECT, add_special_tokens=False)),
        "prompt_grounded_tokens": len(tok.encode(PROMPT_GROUNDED, add_special_tokens=False)),
        "prompt_direct_sha256": prompt_sha256(PROMPT_DIRECT),
        "prompt_grounded_sha256": prompt_sha256(PROMPT_GROUNDED),
        "samples": {},
        "train_types": {},
    }

    print("=" * 84)
    print("CHECK A: TOKEN MASKING, TENSOR SHAPES, AND PARAMETER PARTITIONS")
    print("=" * 84)
    print(f"Model         : {model_id}")
    print(f"Sample doc_id : {sample_rec['doc_id']} ({sample_rec['image_path']})")
    print(f"Image proc    : {img_proc_info}")
    print(
        f"Prompt tokens : DIRECT={report['prompt_direct_tokens']} "
        f"(sha256={report['prompt_direct_sha256'][:12]}) | "
        f"GROUNDED={report['prompt_grounded_tokens']} "
        f"(sha256={report['prompt_grounded_sha256'][:12]})"
    )

    for mode in ("direct", "grounded"):
        s = build_training_sample(
            processor,
            sample_rec,
            mode,
            image_token_id=image_token_id,
            verify_prefix_via_processor=True,
        )
        plen = s["prompt_len"]
        fids = s["input_ids"]
        lbls = s["labels"]

        boundary_before = [
            {
                "pos": int(i),
                "input_id": int(fids[i]),
                "label": int(lbls[i]),
                "token": tok.decode([int(fids[i])], skip_special_tokens=False),
            }
            for i in range(max(0, plen - 8), plen)
        ]
        boundary_after = [
            {
                "pos": int(i),
                "input_id": int(fids[i]),
                "label": int(lbls[i]),
                "token": tok.decode([int(fids[i])], skip_special_tokens=False),
            }
            for i in range(plen, min(len(fids), plen + 8))
        ]
        tail_tokens = [
            {
                "pos": int(i),
                "input_id": int(fids[i]),
                "label": int(lbls[i]),
                "token": tok.decode([int(fids[i])], skip_special_tokens=False),
            }
            for i in range(max(plen, len(fids) - 5), len(fids))
        ]

        sample_summary = {
            "png_dims_wh": [s["image_width"], s["image_height"]],
            "proc_dims_wh": [s["proc_width"], s["proc_height"]],
            "multiple_of_32": (s["image_width"] % 32 == 0 and s["image_height"] % 32 == 0),
            "within_1792x1344": (
                max(s["image_width"], s["image_height"]) <= MAX_LONG_EDGE
                and min(s["image_width"], s["image_height"]) <= MAX_SHORT_EDGE
            ),
            "zero_double_resizing": (
                s["image_width"] == s["proc_width"] and s["image_height"] == s["proc_height"]
            ),
            "pixel_values_shape": list(s["pixel_values"].shape),
            "image_grid_thw": s["image_grid_thw"].tolist(),
            "n_visual_tokens": s["n_visual_tokens"],
            "total_seq_len": int(len(fids)),
            "masked_prompt_len": plen,
            "active_answer_eos_len": s["active_len"],
            "active_image_token_count": int(np.sum(lbls == image_token_id)),
            "boundary_before_flip": boundary_before,
            "boundary_after_flip": boundary_after,
            "tail_tokens": tail_tokens,
        }
        report["samples"][mode] = sample_summary

        print("-" * 84)
        print(f"[MODE: {mode.upper()}]")
        print(
            f"  PNG dims (WxH) : {s['image_width']}x{s['image_height']} | "
            f"Proc dims (WxH): {s['proc_width']}x{s['proc_height']} | "
            f"32px-aligned={sample_summary['multiple_of_32']} | "
            f"<=1792x1344={sample_summary['within_1792x1344']} | "
            f"zero_double_resize={sample_summary['zero_double_resizing']}"
        )
        print(
            f"  pixel_values   : {tuple(s['pixel_values'].shape)} | "
            f"image_grid_thw={s['image_grid_thw'].tolist()} | "
            f"visual_tokens={s['n_visual_tokens']}"
        )
        print(
            f"  Sequence lens  : total={len(fids)} | masked(-100)={plen} | "
            f"active(JSON+EOS)={s['active_len']} | active_image_tokens=0"
        )
        print("  Boundary BEFORE flip (last 8 masked tokens — includes <think>\\n\\n</think>\\n\\n):")
        for row in boundary_before:
            print(f"    pos={row['pos']:4d} | id={row['input_id']:6d} | label={row['label']:6d} | tok={row['token']!r}")
        print("  Boundary AFTER flip  (first 8 active JSON tokens):")
        for row in boundary_after:
            print(f"    pos={row['pos']:4d} | id={row['input_id']:6d} | label={row['label']:6d} | tok={row['token']!r}")
        print("  Tail active tokens   (ending at <|im_end|>):")
        for row in tail_tokens:
            print(f"    pos={row['pos']:4d} | id={row['input_id']:6d} | label={row['label']:6d} | tok={row['token']!r}")

    # Inspect trainable vs frozen parameter counts across all 3 train types
    print("-" * 84)
    print("Parameter Partitions Across All 3 `--train-type` Modes:")
    for tt in ("full", "full-difflr-vit", "lora"):
        if tt == "lora":
            # Reload fresh model before mutating Linear -> LoRALinear
            del model
            mx.clear_cache()
            model, _ = load(model_id)
        info = configure_model_trainability(
            model,
            tt,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
        )
        report["train_types"][tt] = info
        grp = info["trainable_by_group"]
        print(
            f"  {tt:16s} | trainable={info['trainable_params']:>11,} ({info['trainable_pct']:6.3f}%) | "
            f"frozen={info['frozen_params']:>11,} | "
            f"vit={grp['vit_backbone']:>10,} | proj={grp['projector']:>10,} | dec={grp['decoder']:>11,}"
        )
    print("=" * 84)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved Check A verification report to {output_json}")
    return report


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------
def _load_resumed_step_history(
    log_jsonl: pathlib.Path,
    max_step: int,
) -> list[dict[str, Any]]:
    """Read `train_log.jsonl` up to `max_step`, deduplicating and rewriting cleanly."""
    if not log_jsonl.is_file():
        return []
    by_step: dict[int, dict[str, Any]] = {}
    for line in log_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        s = int(row.get("step", 0))
        if 1 <= s <= max_step:
            by_step[s] = row
    ordered = [by_step[k] for k in sorted(by_step.keys())]
    with log_jsonl.open("w", encoding="utf-8") as f:
        for row in ordered:
            f.write(json.dumps(row) + "\n")
    return ordered


def train(args: argparse.Namespace) -> dict[str, Any]:
    from mlx_vlm import load
    from mlx_vlm.utils import get_model_path

    # Configure MLX Metal cache limit & peak memory tracking
    cache_limit_bytes = int(args.metal_cache_limit_gb * (1024**3))
    mx.set_cache_limit(cache_limit_bytes)
    mx.reset_peak_memory()
    mx.random.seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Resolve learning rate defaults
    lr = args.lr
    if lr is None:
        lr = 1e-4 if args.train_type == "lora" else 2e-5

    out_dir = args.output_dir or (REPO_ROOT / "outputs" / args.run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = out_dir / "train_log.jsonl"
    ckpt_root = out_dir / "checkpoints"

    train_split_sha = file_sha256(args.train_split)
    train_records = json.loads(args.train_split.read_text(encoding="utf-8"))
    if args.max_docs is not None:
        train_records = train_records[: args.max_docs]
    if not train_records:
        raise ValueError(f"No training records loaded from {args.train_split}")

    # Resolve optional `--resume` checkpoint before loading model weights
    resume_ckpt_dir: pathlib.Path | None = None
    resumed_state: dict[str, Any] | None = None
    if args.resume is not None:
        resume_ckpt_dir = resolve_resume_checkpoint(args.resume, out_dir)
        if resume_ckpt_dir is None:
            print(
                f"[resume] No existing resumable checkpoint under {ckpt_root}; starting fresh."
            )
        else:
            resumed_state = _read_trainer_state(resume_ckpt_dir)
            if resumed_state is None:
                raise RuntimeError(
                    f"Failed to read {TRAINER_STATE_FILENAME} from {resume_ckpt_dir}"
                )
            # Strict compatibility checks so resumed runs cannot silently mix configs
            checks = [
                ("train_type", args.train_type),
                ("mode", args.mode),
                ("match_optimizer_steps", bool(args.match_optimizer_steps)),
                ("seed", int(args.seed)),
                ("grad_accum", int(args.grad_accum)),
                ("n_train_docs", len(train_records)),
                ("train_split_sha256", train_split_sha),
            ]
            for field, cur_val in checks:
                saved_val = resumed_state.get(field)
                if saved_val != cur_val:
                    raise ValueError(
                        f"--resume config mismatch on `{field}`: "
                        f"checkpoint has {saved_val!r} vs CLI {cur_val!r}."
                    )
            print(
                f"[resume] Resuming from {resume_ckpt_dir} "
                f"(epoch={resumed_state['epoch']}, global_step={resumed_state['global_step']}, "
                f"epoch_completed={resumed_state['epoch_completed']}, "
                f"next_ex_idx={resumed_state['next_ex_idx']})"
            )

    source_model_path = pathlib.Path(get_model_path(args.model))
    t0 = time.perf_counter()

    if resume_ckpt_dir is not None and args.train_type != "lora":
        print(f"[train] Loading resumed full weights from {resume_ckpt_dir} ...")
        model, processor = load(str(resume_ckpt_dir))
    else:
        print(f"[train] Loading model {args.model} ({source_model_path}) ...")
        model, processor = load(args.model)

    img_proc_info = configure_image_processor_no_downscale(processor, args.max_pixels)
    image_token_id = int(model.config.image_token_index)

    if args.grad_checkpoint:
        from mlx_vlm.trainer.common.utils import enable_gradient_checkpointing

        enable_gradient_checkpointing(model.language_model.model.layers)
        print("[train] Enabled gradient checkpointing on language_model decoder layers.")

    param_info = configure_model_trainability(
        model,
        args.train_type,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    if resume_ckpt_dir is not None and args.train_type == "lora":
        adapters_file = resume_ckpt_dir / "adapters.safetensors"
        if not adapters_file.is_file():
            raise FileNotFoundError(f"Missing LoRA adapters file for resume: {adapters_file}")
        loaded_adapters = mx.load(str(adapters_file))
        expected_keys = {k for k, _ in tree_flatten(model.trainable_parameters())}
        loaded_keys = set(loaded_adapters.keys())
        if loaded_keys != expected_keys:
            missing = sorted(expected_keys - loaded_keys)[:5]
            extra = sorted(loaded_keys - expected_keys)[:5]
            raise RuntimeError(
                f"LoRA adapter key mismatch on resume: missing={missing}, extra={extra}"
            )
        model.update(tree_unflatten(list(loaded_adapters.items())))
        mx.eval(model.parameters())
        print(f"[resume] Loaded LoRA adapter weights from {adapters_file} ({len(loaded_keys)} tensors).")

    print(
        f"[train] train_type={args.train_type} | mode={args.mode} | "
        f"trainable={param_info['trainable_params']:,}/{param_info['total_params']:,} "
        f"({param_info['trainable_pct']:.3f}%) | groups={param_info['trainable_by_group']}"
    )

    # Calculate exact step counts (schedule always reflects full epoch budget so --max-steps
    # stops cleanly without warping the cosine LR schedule across save/resume boundaries)
    examples_per_epoch = (
        len(train_records)
        if (args.mode == "direct" or args.match_optimizer_steps)
        else 2 * len(train_records)
    )
    steps_per_epoch = math.ceil(examples_per_epoch / args.grad_accum)
    schedule_total_steps = steps_per_epoch * args.epochs
    target_stop_step = (
        min(schedule_total_steps, args.max_steps)
        if args.max_steps is not None
        else schedule_total_steps
    )
    warmup_steps = (
        max(1, int(round(schedule_total_steps * args.warmup_ratio)))
        if schedule_total_steps > 2
        else 0
    )

    if resumed_state is not None:
        saved_sched_steps = int(resumed_state.get("schedule_total_steps", schedule_total_steps))
        saved_warmup_steps = int(resumed_state.get("warmup_steps", warmup_steps))
        if saved_sched_steps != schedule_total_steps or saved_warmup_steps != warmup_steps:
            raise ValueError(
                f"--resume schedule mismatch: checkpoint has "
                f"(schedule_total_steps={saved_sched_steps}, warmup_steps={saved_warmup_steps}) "
                f"vs CLI ({schedule_total_steps}, {warmup_steps})."
            )

    optimizer, opt_info = build_optimizer(
        model,
        train_type=args.train_type,
        total_steps=schedule_total_steps,
        warmup_steps=warmup_steps,
        lr=lr,
        lr_vit=args.lr_vit,
        lr_decoder=args.lr_decoder,
        lr_projector=args.lr_projector,
        min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay,
    )

    ckpt_records: list[dict[str, Any]] = []
    step_history: list[dict[str, Any]] = []
    global_step = 0
    start_epoch = 1
    resume_ex_idx = 0
    resume_epoch_loss_sum = 0.0
    resume_epoch_tokens_sum = 0
    resume_epoch_micro_count = 0
    prior_runtime_sec = 0.0
    resumed_from_str: str | None = None

    if resume_ckpt_dir is not None and resumed_state is not None:
        global_step = int(resumed_state["global_step"])
        load_optimizer_state(optimizer, resume_ckpt_dir, expected_step=global_step)
        restore_rng_state(
            resumed_state.get("rng_state"),
            seed=args.seed,
            global_step=global_step,
        )
        prior_runtime_sec = float(resumed_state.get("elapsed_runtime_sec", 0.0))
        ckpt_records = list(resumed_state.get("ckpt_records", []))
        step_history = _load_resumed_step_history(log_jsonl, global_step)
        resumed_from_str = str(resume_ckpt_dir)

        if bool(resumed_state["epoch_completed"]):
            start_epoch = int(resumed_state["epoch"]) + 1
            resume_ex_idx = 0
        else:
            start_epoch = int(resumed_state["epoch"])
            resume_ex_idx = int(resumed_state["next_ex_idx"])
            resume_epoch_loss_sum = float(resumed_state.get("epoch_loss_sum", 0.0))
            resume_epoch_tokens_sum = int(resumed_state.get("epoch_tokens_sum", 0))
            resume_epoch_micro_count = int(resumed_state.get("epoch_micro_count", 0))

        print(
            f"[resume] Restored optimizer state (step={global_step}), RNG state, "
            f"{len(step_history)} logged steps, starting at epoch {start_epoch} ex_idx={resume_ex_idx}."
        )
    else:
        # Fresh run: ensure train_log.jsonl starts clean
        if log_jsonl.exists():
            log_jsonl.unlink()

    print(
        f"[train] docs={len(train_records)} | examples/epoch={examples_per_epoch} | "
        f"grad_accum={args.grad_accum} | epochs={args.epochs} | "
        f"schedule_total_steps={schedule_total_steps} | target_stop_step={target_stop_step} | "
        f"warmup_steps={warmup_steps} | save_every_steps={args.save_every_steps} | opt={opt_info}"
    )

    loss_and_grad_fn = nn.value_and_grad(model, compute_sft_loss)
    max_train_peak_bytes = mx.get_peak_memory()
    stop_early = False

    def _build_trainer_state(
        *,
        epoch_num: int,
        epoch_completed: bool,
        next_ex_idx: int,
        ep_loss_sum: float,
        ep_tokens_sum: int,
        ep_micro_count: int,
        kind: str,
    ) -> dict[str, Any]:
        return {
            "format_version": 1,
            "run_id": args.run_id,
            "model_id": args.model,
            "train_type": args.train_type,
            "mode": args.mode,
            "match_optimizer_steps": bool(args.match_optimizer_steps),
            "train_split_sha256": train_split_sha,
            "n_train_docs": len(train_records),
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "grad_accum": int(args.grad_accum),
            "schedule_total_steps": int(schedule_total_steps),
            "warmup_steps": int(warmup_steps),
            "global_step": int(global_step),
            "epoch": int(epoch_num),
            "epoch_completed": bool(epoch_completed),
            "next_ex_idx": int(next_ex_idx),
            "epoch_loss_sum": float(ep_loss_sum),
            "epoch_tokens_sum": int(ep_tokens_sum),
            "epoch_micro_count": int(ep_micro_count),
            "elapsed_runtime_sec": round(prior_runtime_sec + (time.perf_counter() - t0), 3),
            "rng_state": serialize_rng_state(),
            "ckpt_records": ckpt_records,
            "checkpoint_kind": kind,
            "saved_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    if global_step >= target_stop_step or start_epoch > args.epochs:
        print(
            f"[resume] Checkpoint already at global_step={global_step} "
            f"(target_stop_step={target_stop_step}, start_epoch={start_epoch}/{args.epochs}); "
            "nothing left to train."
        )
    else:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            epoch_examples = build_epoch_examples(
                train_records,
                mode=args.mode,
                epoch_idx=epoch - 1,
                seed=args.seed,
                match_optimizer_steps=args.match_optimizer_steps,
            )
            epoch_t0 = time.perf_counter()
            if epoch == start_epoch and resume_ex_idx > 0:
                ex_start = resume_ex_idx
                epoch_loss_sum = resume_epoch_loss_sum
                epoch_tokens_sum = resume_epoch_tokens_sum
                epoch_micro_count = resume_epoch_micro_count
                resume_ex_idx = 0
            else:
                ex_start = 0
                epoch_loss_sum = 0.0
                epoch_tokens_sum = 0
                epoch_micro_count = 0

            accum_grads = None
            accum_loss_sum = 0.0
            accum_tokens = 0
            accum_count = 0
            step_t0 = time.perf_counter()
            epoch_finished_cleanly = False

            for ex_idx in range(ex_start, len(epoch_examples)):
                rec, sample_mode = epoch_examples[ex_idx]
                sample = build_training_sample(
                    processor,
                    rec,
                    sample_mode,
                    image_token_id=image_token_id,
                    verify_prefix_via_processor=(global_step == 0 and ex_idx == 0),
                )
                input_ids = mx.array(sample["input_ids"][None, :])
                pixel_values = mx.array(sample["pixel_values"])
                image_grid_thw = mx.array(sample["image_grid_thw"])
                labels = mx.array(sample["labels"][None, :])
                active_len = int(sample["active_len"])

                (loss, n_active), grads = loss_and_grad_fn(
                    model, input_ids, pixel_values, image_grid_thw, labels, active_len
                )

                if accum_grads is None:
                    accum_grads = grads
                else:
                    accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)

                # Force evaluation after every micro-step so MLX frees activation graphs immediately
                mx.eval(loss, n_active, accum_grads)
                del grads, input_ids, pixel_values, image_grid_thw, labels

                loss_val = float(loss.item())
                tok_val = int(n_active.item())
                if not math.isfinite(loss_val):
                    raise RuntimeError(
                        f"Non-finite training loss encountered at doc {rec['doc_id']}: {loss_val}"
                    )

                accum_loss_sum += loss_val
                accum_tokens += tok_val
                accum_count += 1
                epoch_loss_sum += loss_val
                epoch_tokens_sum += tok_val
                epoch_micro_count += 1

                is_last_in_epoch = ex_idx == len(epoch_examples) - 1
                if accum_count >= args.grad_accum or is_last_in_epoch:
                    inv_k = 1.0 / float(accum_count)
                    mean_grads = tree_map(lambda g: g * inv_k, accum_grads)
                    mean_grads, grad_norm = clip_grad_norm(mean_grads, args.grad_clip)

                    updated = optimizer.apply_gradients(mean_grads, model.trainable_parameters())
                    model.update(updated)
                    mx.eval(model.parameters(), optimizer.state)

                    del accum_grads, mean_grads, updated
                    accum_grads = None
                    mx.clear_cache()

                    global_step += 1
                    step_sec = time.perf_counter() - step_t0
                    step_loss = accum_loss_sum / float(accum_count)
                    cur_peak_bytes = mx.get_peak_memory()
                    if cur_peak_bytes > max_train_peak_bytes:
                        max_train_peak_bytes = cur_peak_bytes
                    peak_gb = cur_peak_bytes / (1024**3)
                    active_gb = mx.get_active_memory() / (1024**3)

                    if args.train_type == "full-difflr-vit":
                        lr_logged = {
                            "proj": float(optimizer.optimizers[0].learning_rate.item()),
                            "vit": float(optimizer.optimizers[1].learning_rate.item()),
                            "dec": float(optimizer.optimizers[2].learning_rate.item()),
                        }
                    else:
                        lr_logged = float(optimizer.learning_rate.item())

                    row = {
                        "epoch": epoch,
                        "step": global_step,
                        "micro_steps": accum_count,
                        "loss": round(step_loss, 5),
                        "grad_norm": round(grad_norm, 4),
                        "active_tokens": accum_tokens,
                        "step_sec": round(step_sec, 3),
                        "lr": lr_logged,
                        "active_mem_gb": round(active_gb, 3),
                        "peak_mem_gb": round(peak_gb, 3),
                    }
                    step_history.append(row)
                    with log_jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")

                    if global_step == 1 or global_step % args.log_every == 0 or is_last_in_epoch:
                        print(
                            f"  [ep {epoch}/{args.epochs} | step {global_step}/{schedule_total_steps}] "
                            f"loss={step_loss:.4f} | gnorm={grad_norm:.3f} | "
                            f"toks={accum_tokens} | {step_sec:.2f}s/step | "
                            f"active={active_gb:.2f}GB | peak={peak_gb:.2f}GB"
                        )

                    accum_loss_sum = 0.0
                    accum_tokens = 0
                    accum_count = 0

                    hit_max_steps = args.max_steps is not None and global_step >= args.max_steps
                    should_save_mid = (
                        args.save_checkpoints
                        and not is_last_in_epoch
                        and (
                            (args.save_every_steps > 0 and global_step % args.save_every_steps == 0)
                            or hit_max_steps
                        )
                    )
                    if should_save_mid:
                        mid_t0 = time.perf_counter()
                        mid_meta = {
                            "run_id": args.run_id,
                            "epoch": epoch,
                            "global_step": global_step,
                            "next_ex_idx": ex_idx + 1,
                            "epoch_completed": False,
                            "train_type": args.train_type,
                            "mode": args.mode,
                            "step_loss": round(step_loss, 6),
                            "peak_metal_memory_mb": round(max_train_peak_bytes / (1024**2), 2),
                        }
                        mid_state = _build_trainer_state(
                            epoch_num=epoch,
                            epoch_completed=False,
                            next_ex_idx=ex_idx + 1,
                            ep_loss_sum=epoch_loss_sum,
                            ep_tokens_sum=epoch_tokens_sum,
                            ep_micro_count=epoch_micro_count,
                            kind="mid_epoch",
                        )
                        latest_path = save_atomic_latest_checkpoint(
                            model,
                            ckpt_root,
                            train_type=args.train_type,
                            source_model_path=source_model_path,
                            metadata=mid_meta,
                            optimizer=optimizer if args.save_optimizer_state else None,
                            trainer_state=mid_state,
                        )
                        mx.clear_cache()
                        print(
                            f"  [ckpt] Saved crash-safe mid-epoch checkpoint -> {latest_path} "
                            f"(ep {epoch}, step {global_step}/{schedule_total_steps}, "
                            f"next_ex_idx={ex_idx + 1}/{len(epoch_examples)}, "
                            f"{time.perf_counter() - mid_t0:.1f}s)"
                        )

                    step_t0 = time.perf_counter()

                    if is_last_in_epoch:
                        epoch_finished_cleanly = True
                    if hit_max_steps:
                        stop_early = True
                        break

            if not epoch_finished_cleanly:
                print(
                    f"[train] Stopped mid-epoch {epoch}/{args.epochs} at step {global_step}/{schedule_total_steps} "
                    f"(micro_steps_done={epoch_micro_count}/{len(epoch_examples)})."
                )
                break

            epoch_sec = time.perf_counter() - epoch_t0
            epoch_mean_loss = epoch_loss_sum / max(epoch_micro_count, 1)
            print(
                f"[train] Epoch {epoch}/{args.epochs} finished in {epoch_sec:.1f}s | "
                f"mean_loss={epoch_mean_loss:.4f} | active_tokens={epoch_tokens_sum:,} | "
                f"peak_metal={max_train_peak_bytes / (1024**3):.2f} GB"
            )

            # Save per-epoch checkpoint FIRST (crash-safe even if optional val eval fails)
            if args.save_checkpoints:
                ckpt_dir = ckpt_root / f"epoch_{epoch:02d}"
                ckpt_meta = {
                    "run_id": args.run_id,
                    "epoch": epoch,
                    "global_step": global_step,
                    "epoch_completed": True,
                    "train_type": args.train_type,
                    "mode": args.mode,
                    "epoch_mean_loss": round(epoch_mean_loss, 6),
                    "peak_metal_memory_mb": round(max_train_peak_bytes / (1024**2), 2),
                }
                ckpt_rec = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "path": str(ckpt_dir),
                    "epoch_mean_loss": epoch_mean_loss,
                    "val_all_slot_micro_f1": None,
                }
                # Replace any prior record for this epoch if re-run
                ckpt_records = [r for r in ckpt_records if r.get("epoch") != epoch]
                ckpt_records.append(ckpt_rec)

                ep_state = _build_trainer_state(
                    epoch_num=epoch,
                    epoch_completed=True,
                    next_ex_idx=len(epoch_examples),
                    ep_loss_sum=epoch_loss_sum,
                    ep_tokens_sum=epoch_tokens_sum,
                    ep_micro_count=epoch_micro_count,
                    kind="epoch_end",
                )
                save_t0 = time.perf_counter()
                save_checkpoint(
                    model,
                    ckpt_dir,
                    train_type=args.train_type,
                    source_model_path=source_model_path,
                    metadata=ckpt_meta,
                    optimizer=optimizer if args.save_optimizer_state else None,
                    trainer_state=ep_state,
                )
                print(
                    f"[ckpt] Saved full epoch checkpoint -> {ckpt_dir} "
                    f"(step={global_step}, optimizer_state={args.save_optimizer_state}, "
                    f"{time.perf_counter() - save_t0:.1f}s)"
                )

                # Optional per-epoch `val` evaluation ([MODE: DIRECT]) for checkpoint ranking
                val_f1 = None
                if args.eval_val_each_epoch:
                    eval_mod = _import_eval_module()
                    val_out_dir = out_dir / f"val_epoch_{epoch:02d}"
                    print(f"[train] Running val [MODE: DIRECT] evaluation for epoch {epoch} ...")
                    val_metrics = eval_mod.evaluate_loaded_model(
                        model=model,
                        processor=processor,
                        model_id=args.model,
                        adapter_path=str(ckpt_dir) if args.train_type == "lora" else None,
                        split_path=args.val_split,
                        output_dir=val_out_dir,
                        run_id=f"{args.run_id}_val_ep{epoch:02d}",
                        few_shot=0,
                        train_split_path=args.train_split,
                        decoding_mode="raw",
                        max_samples=args.val_max_samples,
                        max_new_tokens=2048,
                        use_degraded=False,
                        quantization_bits=16,
                    )
                    val_f1 = float(val_metrics["headline"]["all_slot_micro_f1"])
                    ckpt_meta["val_all_slot_micro_f1"] = val_f1
                    ckpt_rec["val_all_slot_micro_f1"] = val_f1
                    (ckpt_dir / "checkpoint_meta.json").write_text(
                        json.dumps(ckpt_meta, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    print(f"[train] Epoch {epoch} val All-Slot Micro F1 = {val_f1 * 100:.2f}%")

                # Protect current epoch while more epochs remain so resume never loses latest state
                protected = {str(ckpt_dir)} if epoch < args.epochs else set()
                if args.eval_val_each_epoch:
                    ckpt_records = prune_checkpoints(
                        ckpt_records,
                        args.keep_top_k,
                        sort_key="val_all_slot_micro_f1",
                        higher_is_better=True,
                        protected_paths=protected,
                    )
                else:
                    ckpt_records = prune_checkpoints(
                        ckpt_records,
                        args.keep_top_k,
                        sort_key="epoch_mean_loss",
                        higher_is_better=False,
                        protected_paths=protected,
                    )

                # Refresh trainer_state.json with final post-eval/post-prune ckpt_records
                if ckpt_dir.exists():
                    ep_state["ckpt_records"] = ckpt_records
                    (ckpt_dir / TRAINER_STATE_FILENAME).write_text(
                        json.dumps(ep_state, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    # Epoch checkpoint supersedes rolling mid-epoch `latest`; reclaim disk space
                    latest_dir = ckpt_root / "latest"
                    if latest_dir.exists() and latest_dir.is_dir():
                        shutil.rmtree(latest_dir)
                        print(f"[ckpt] Removed superseded mid-epoch {latest_dir} (replaced by {ckpt_dir.name}).")

            if stop_early:
                break

    session_sec = time.perf_counter() - t0
    total_sec = prior_runtime_sec + session_sec
    peak_bytes = max(max_train_peak_bytes, mx.get_peak_memory())
    peak_mb = peak_bytes / (1024**2)
    peak_gb = peak_bytes / (1024**3)

    train_type_label = {
        "full": "full_frozen_vit",
        "full-difflr-vit": "full_difflr_vit",
        "lora": f"lora_r{args.lora_rank}",
    }[args.train_type]

    manifest = {
        "run_id": args.run_id,
        "stage": "train",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": get_git_commit(),
        "model_id": args.model,
        "resumed_from": resumed_from_str,
        "train_type": train_type_label,
        "train_type_cli": args.train_type,
        "training_mode": "DIRECT" if args.mode == "direct" else "DIRECT+GROUNDED",
        "match_optimizer_steps": bool(args.match_optimizer_steps),
        "quantization_bits": 16,
        "precision": "bf16_mixed_fp32_gdn_and_loss",
        "resolution_cap": f"{MAX_LONG_EDGE}x{MAX_SHORT_EDGE}",
        "patch_align": PATCH_ALIGN,
        "image_processor": img_proc_info,
        "enable_thinking": False,
        "loss_masking": "answer_json_plus_eos_only_exclude_prompt_image_and_think_prefix",
        "train_split": str(args.train_split),
        "train_split_sha256": train_split_sha,
        "n_train_docs": len(train_records),
        "prompt_direct_sha256": prompt_sha256(PROMPT_DIRECT),
        "prompt_grounded_sha256": prompt_sha256(PROMPT_GROUNDED) if args.mode == "grounded" else None,
        "hyperparams": {
            "epochs": args.epochs,
            "micro_batch_size": 1,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.grad_accum,
            "schedule_total_steps": schedule_total_steps,
            "total_steps": global_step,
            "warmup_steps": warmup_steps,
            "warmup_ratio": args.warmup_ratio,
            "min_lr_ratio": args.min_lr_ratio,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "grad_checkpoint": bool(args.grad_checkpoint),
            "save_every_steps": int(args.save_every_steps),
            "save_optimizer_state": bool(args.save_optimizer_state),
            "optimizer": opt_info,
            "lora_rank": args.lora_rank if args.train_type == "lora" else None,
            "lora_alpha": args.lora_alpha if args.train_type == "lora" else None,
            "seed": args.seed,
            "metal_cache_limit_gb": args.metal_cache_limit_gb,
        },
        "parameters": param_info,
        "summary": {
            "completed_full_schedule": bool(global_step >= schedule_total_steps),
            "initial_step_loss": step_history[0]["loss"] if step_history else None,
            "final_step_loss": step_history[-1]["loss"] if step_history else None,
            "mean_step_sec": round(
                float(np.mean([r["step_sec"] for r in step_history])), 3
            )
            if step_history
            else None,
            "peak_metal_memory_mb": round(peak_mb, 2),
            "peak_metal_memory_gb": round(peak_gb, 3),
            "within_28gb_budget": bool(peak_gb <= 28.0),
            "runtime_sec": round(total_sec, 2),
            "session_runtime_sec": round(session_sec, 2),
        },
        "checkpoints_retained": ckpt_records,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[train] Done! Peak Metal RAM = {peak_gb:.3f} GB ({peak_mb:.1f} MB) | "
        f"Runtime = {total_sec:.1f}s (this session {session_sec:.1f}s) | Manifest -> {manifest_path}"
    )

    if args.log_decision:
        best_val = max(
            (r["val_all_slot_micro_f1"] for r in ckpt_records if r.get("val_all_slot_micro_f1") is not None),
            default=None,
        )
        outcome_str = (
            f"steps={global_step}/{schedule_total_steps}, loss {manifest['summary']['initial_step_loss']} -> "
            f"{manifest['summary']['final_step_loss']}, peak_ram={peak_gb:.2f} GB, "
            f"runtime={total_sec:.1f}s"
            + (f", best_val_all_slot_f1={best_val * 100:.2f}%" if best_val is not None else "")
        )
        append_decision_log(
            args.decision_log_path,
            run_id=args.run_id,
            title=f"Train {train_type_label} ({manifest['training_mode']})",
            hypothesis=args.hypothesis or f"SFT run ({train_type_label}, mode={args.mode})",
            config_summary=(
                f"model={args.model}, docs={len(train_records)}, epochs={args.epochs}, "
                f"grad_accum={args.grad_accum}, opt={opt_info}, cap={MAX_LONG_EDGE}x{MAX_SHORT_EDGE}"
            ),
            outcome_summary=outcome_str,
            status="completed" if global_step >= schedule_total_steps else "stopped_early",
        )

    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 3: Local MLX SFT Trainer for Qwen/Qwen3.5-0.8B on DocILE."
    )
    p.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument(
        "--train-type",
        choices=("full", "full-difflr-vit", "lora"),
        default="full",
        help="full (Frozen-ViT mainline), full-difflr-vit (3-group diff LR), or lora (r=32, alpha=64).",
    )
    p.add_argument(
        "--mode",
        choices=("direct", "grounded"),
        default="direct",
        help="direct ([MODE: DIRECT] only) or grounded ([MODE: DIRECT]+[MODE: GROUNDED] co-training).",
    )
    p.add_argument(
        "--match-optimizer-steps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In grounded mode, match optimizer steps/epoch to direct mode (50/50 alternating per epoch).",
    )
    p.add_argument("--train-split", type=pathlib.Path, default=REPO_ROOT / "data/splits/train.json")
    p.add_argument("--val-split", type=pathlib.Path, default=REPO_ROOT / "data/splits/val.json")
    p.add_argument("--max-docs", type=int, default=None, help="Cap train docs (e.g. 20 for smoke test).")
    p.add_argument("--max-steps", type=int, default=None, help="Cap optimizer steps (e.g. 2 for smoke check).")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (micro-batch=1).")
    p.add_argument("--lr", type=float, default=None, help="Peak LR (default: 2e-5 full, 1e-4 lora).")
    p.add_argument("--lr-vit", type=float, default=2e-6, help="ViT backbone LR for full-difflr-vit.")
    p.add_argument("--lr-decoder", type=float, default=2e-5, help="Decoder LR for full-difflr-vit.")
    p.add_argument("--lr-projector", type=float, default=5e-5, help="Projector LR for full-difflr-vit.")
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.04)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument(
        "--grad-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable gradient checkpointing on decoder layers & ViT blocks (default: True).",
    )
    p.add_argument("--max-pixels", type=int, default=MAX_PIXELS_MIN)
    p.add_argument("--metal-cache-limit-gb", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--run-id", type=str, default="train_run")
    p.add_argument("--output-dir", type=pathlib.Path, default=None)
    p.add_argument("--keep-top-k", type=int, default=3)
    p.add_argument(
        "--save-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--save-every-steps",
        type=int,
        default=100,
        help="Save crash-safe rolling mid-epoch checkpoint (`checkpoints/latest`) every N optimizer steps (0 disables).",
    )
    p.add_argument(
        "--save-optimizer-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist optimizer state & trainer_state.json in checkpoints for exact crash-safe resume (default: True).",
    )
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from `auto` (latest valid checkpoint under output_dir/checkpoints), a run dir, or a checkpoint dir.",
    )
    p.add_argument(
        "--eval-val-each-epoch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Evaluate val.json ([MODE: DIRECT]) at each epoch end to rank top-K checkpoints.",
    )
    p.add_argument("--val-max-samples", type=int, default=None)
    p.add_argument(
        "--log-decision",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--decision-log-path",
        type=pathlib.Path,
        default=REPO_ROOT / "docs/decision_outcome_log.md",
    )
    p.add_argument("--hypothesis", type=str, default="")
    p.add_argument(
        "--verify-sample-only",
        action="store_true",
        help="Run Check A diagnostics (masking boundary, tensor shapes, parameter partitions) and exit.",
    )
    p.add_argument("--verify-out", type=pathlib.Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args(argv)
    if args.verify_sample_only:
        run_verify_sample_only(
            model_id=args.model,
            train_split_path=args.train_split,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            output_json=args.verify_out,
        )
        return 0
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
