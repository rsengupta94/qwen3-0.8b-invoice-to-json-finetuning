#!/usr/bin/env python3
"""Stage 3: Local MLX Evaluation, Schema-Constrained Decoding, Quantization & MTP Benchmark.

Implements `Implementation_plan.md` (v2.2) Stage 3 strictly:
- Hardcoded deterministic greedy decoding (`temperature=0.0`, `presence_penalty=0.0`,
  `repetition_penalty=1.0`, `enable_thinking=False`, `max_new_tokens=2048` default /
  `4096` for `test_dense_ood`). Explicitly asserts `presence_penalty == 0.0` before generation.
- Supports 0-shot and 2-shot (drawn strictly from `data/splits/train.json`),
  raw unconstrained vs. compact-JSON `llguidance`-constrained decoding
  (`llg.JsonCompiler(separators=(",", ":"), whitespace_pattern="")`).
- Wraps `python -m mlx_vlm convert -q --q-bits {8,4}` for quantized MLX exports.
- Optional MTP speculative decoding throughput + byte-for-byte parity benchmark
  (`--benchmark-mtp`, `--draft-kind mtp`).
- Logs prefill tok/s, decode tok/s, wall-clock `ms/page`, and peak Metal RAM (`MB`),
  scores automatically via `scripts/06_scorecard.py`, and writes `manifest.json`,
  `metrics.json`, and `predictions.jsonl` under `outputs/<run_id>/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prompts import (  # noqa: E402
    PROMPT_DIRECT,
    build_few_shot_messages,
    build_single_turn_messages,
    compile_compact_direct_grammar,
    format_chat_prompt,
    prompt_sha256,
)

# ---------------------------------------------------------------------------
# Hardcoded Locked Greedy Sampling Constants (NEVER override during eval!)
# ---------------------------------------------------------------------------
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
LOCKED_TEMPERATURE: float = 0.0
LOCKED_PRESENCE_PENALTY: float = 0.0
LOCKED_REPETITION_PENALTY: float = 1.0
LOCKED_ENABLE_THINKING: bool = False
DEFAULT_MAX_NEW_TOKENS: int = 2048
DENSE_OOD_MAX_NEW_TOKENS: int = 4096

MAX_LONG_EDGE = 1792
MAX_SHORT_EDGE = 1344
MAX_PIXELS_MIN = MAX_LONG_EDGE * MAX_SHORT_EDGE
PATCH_ALIGN = 32


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _import_scorecard():
    sc_path = REPO_ROOT / "scripts" / "06_scorecard.py"
    spec = importlib.util.spec_from_file_location("scorecard_mod", str(sc_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import scorecard from {sc_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    """Configure image processor so pre-snapped 32px-aligned PNGs are never downsampled."""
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
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if w % PATCH_ALIGN != 0 or h % PATCH_ALIGN != 0:
        raise ValueError(f"Image {image_path} dims ({w}x{h}) not multiples of {PATCH_ALIGN}px.")
    if max(w, h) > MAX_LONG_EDGE or min(w, h) > MAX_SHORT_EDGE:
        raise ValueError(
            f"Image {image_path} dims ({w}x{h}) exceed {MAX_LONG_EDGE}x{MAX_SHORT_EDGE} cap."
        )
    return img


def select_deterministic_few_shot_examples(
    train_split_path: pathlib.Path,
    k: int,
) -> list[dict[str, Any]]:
    """Select k deterministic representative examples strictly from `train.json`.

    For k=2, picks:
      1) A clean invoice with 1–3 line items and populated headers (smaller compact image if available)
      2) A clean document with 0 line items (demonstrating `line_items: []` and `null` safety)
    """
    if k <= 0:
        return []
    train_records = json.loads(train_split_path.read_text(encoding="utf-8"))
    if len(train_records) < k:
        raise ValueError(f"train split has only {len(train_records)} records, need {k}.")

    selected: list[dict[str, Any]] = []
    # Example 1: 1–3 line items, >= 6 non-null header fields
    ex1 = next(
        (
            r
            for r in train_records
            if 1 <= len(r["target_direct"]["line_items"]) <= 3
            and sum(
                1 for k_, v_ in r["target_direct"].items() if k_ != "line_items" and v_ is not None
            )
            >= 6
        ),
        train_records[0],
    )
    selected.append(ex1)
    if k == 1:
        return selected

    # Example 2: 0 line items (different component_id from ex1)
    ex1_comp = ex1.get("metadata", {}).get("component_id")
    ex2 = next(
        (
            r
            for r in train_records
            if r["doc_id"] != ex1["doc_id"]
            and r.get("metadata", {}).get("component_id") != ex1_comp
            and len(r["target_direct"]["line_items"]) == 0
            and sum(
                1 for k_, v_ in r["target_direct"].items() if k_ != "line_items" and v_ is not None
            )
            >= 4
        ),
        train_records[1],
    )
    selected.append(ex2)

    if k > 2:
        used = {r["doc_id"] for r in selected}
        for r in train_records:
            if r["doc_id"] not in used:
                selected.append(r)
                used.add(r["doc_id"])
            if len(selected) == k:
                break
    return selected


def prepare_verified_eval_tensors(
    processor: Any,
    formatted_prompt: str,
    images: list[Image.Image],
) -> dict[str, mx.array]:
    """Run processor once and assert zero double-resizing for every image."""
    proc_out = processor(text=[formatted_prompt], images=images, return_tensors="np")
    grid_thw = np.asarray(proc_out["image_grid_thw"], dtype=np.int32)
    patch_size = int(getattr(processor.image_processor, "patch_size", 16))

    if grid_thw.shape[0] != len(images):
        raise AssertionError(
            f"Expected {len(images)} image grids, got {grid_thw.shape[0]}."
        )
    for idx, img in enumerate(images):
        orig_w, orig_h = img.size
        h_p, w_p = int(grid_thw[idx, 1]), int(grid_thw[idx, 2])
        if h_p * patch_size != orig_h or w_p * patch_size != orig_w:
            raise AssertionError(
                f"Double-resizing detected on image #{idx}: PNG=({orig_w}x{orig_h}) "
                f"vs grid=({w_p * patch_size}x{h_p * patch_size})."
            )

    return {
        "input_ids": mx.array(proc_out["input_ids"]),
        "pixel_values": mx.array(proc_out["pixel_values"]),
        "mask": mx.array(proc_out["attention_mask"]),
        "image_grid_thw": mx.array(grid_thw),
    }


def detect_quantization_bits(model_path_or_id: str, model: Any) -> int:
    """Detect effective quantization bits (16, 8, or 4) from model config or path."""
    cfg = getattr(model, "config", None)
    if cfg is not None:
        q = getattr(cfg, "quantization", None)
        if isinstance(q, dict) and "bits" in q:
            return int(q["bits"])
    p = pathlib.Path(model_path_or_id)
    if p.is_dir() and (p / "config.json").is_file():
        data = json.loads((p / "config.json").read_text(encoding="utf-8"))
        q = data.get("quantization") or data.get("quantization_config")
        if isinstance(q, dict) and "bits" in q:
            return int(q["bits"])
    return 16


# ---------------------------------------------------------------------------
# Quantization Export Wrapper (`python -m mlx_vlm convert -q --q-bits {8,4}`)
# ---------------------------------------------------------------------------
def export_quantized_mlx_model(
    source_model: str,
    output_path: pathlib.Path,
    q_bits: int,
    q_group_size: int = 64,
) -> pathlib.Path:
    """Run `python -m mlx_vlm convert -q --q-bits {8,4}` cleanly as a subprocess."""
    if q_bits not in (4, 8):
        raise ValueError(f"Supported quantization bits are 4 or 8, got {q_bits}")
    if output_path.exists():
        raise FileExistsError(
            f"Quantized export directory already exists: {output_path}. "
            "Remove it or pass a fresh `--convert-out` path."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_vlm",
        "convert",
        "--hf-path",
        str(source_model),
        "--mlx-path",
        str(output_path),
        "-q",
        "--q-bits",
        str(q_bits),
        "--q-group-size",
        str(q_group_size),
    ]
    print(f"[convert] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"[convert] Exported {q_bits}-bit MLX checkpoint to {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Compact-JSON `llguidance` Logits Processor Factory
# ---------------------------------------------------------------------------
class CompactSchemaProcessorFactory:
    """Caches compiled compact-JSON llguidance grammar & tokenizer across docs."""

    def __init__(self, tokenizer: Any) -> None:
        import llguidance.hf

        self.grammar: str = compile_compact_direct_grammar()
        self.llg_tokenizer = llguidance.hf.from_tokenizer(tokenizer)

    def make_processor(self):
        from mlx_vlm.structured import LLGuidanceLogitsProcessor

        return LLGuidanceLogitsProcessor(self.grammar, self.llg_tokenizer)


# ---------------------------------------------------------------------------
# Single-Sample Deterministic Generation (Zero Silent Retries)
# ---------------------------------------------------------------------------
def generate_one(
    *,
    model: Any,
    processor: Any,
    formatted_prompt: str,
    images: list[Image.Image],
    max_new_tokens: int,
    schema_factory: CompactSchemaProcessorFactory | None = None,
    draft_model: Any | None = None,
    draft_kind: str = "mtp",
) -> dict[str, Any]:
    """Run one deterministic greedy inference with strict sampling assertions."""
    from mlx_vlm import generate

    temperature = LOCKED_TEMPERATURE
    presence_penalty = LOCKED_PRESENCE_PENALTY
    repetition_penalty = LOCKED_REPETITION_PENALTY
    enable_thinking = LOCKED_ENABLE_THINKING

    # Mandatory pre-generation assertions (Stage 3 / Non-Thinking Sampling Trap Override)
    assert presence_penalty == 0.0, f"FORBIDDEN: presence_penalty={presence_penalty} != 0.0"
    assert temperature == 0.0, f"FORBIDDEN: temperature={temperature} != 0.0"
    assert repetition_penalty == 1.0, f"FORBIDDEN: repetition_penalty={repetition_penalty} != 1.0"
    assert enable_thinking is False, "FORBIDDEN: enable_thinking must be False"

    tensors = prepare_verified_eval_tensors(processor, formatted_prompt, images)
    logits_processors = [schema_factory.make_processor()] if schema_factory is not None else None

    gen_kwargs: dict[str, Any] = {
        "max_tokens": int(max_new_tokens),
        "temperature": temperature,
        "top_p": 1.0,
        "top_k": 0,
        "presence_penalty": presence_penalty,
        "repetition_penalty": repetition_penalty,
        "enable_thinking": enable_thinking,
        "skip_special_tokens": True,
        "input_ids": tensors["input_ids"],
        "pixel_values": tensors["pixel_values"],
        "mask": tensors["mask"],
        "image_grid_thw": tensors["image_grid_thw"],
    }
    if logits_processors is not None:
        gen_kwargs["logits_processors"] = logits_processors
    if draft_model is not None:
        gen_kwargs["draft_model"] = draft_model
        gen_kwargs["draft_kind"] = draft_kind

    t0 = time.perf_counter()
    res = generate(
        model,
        processor,
        prompt=formatted_prompt,
        image=None,
        verbose=False,
        **gen_kwargs,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    mx.clear_cache()

    return {
        "text": res.text,
        "prompt_tokens": int(res.prompt_tokens),
        "generation_tokens": int(res.generation_tokens),
        "prompt_tps": round(float(res.prompt_tps), 3),
        "generation_tps": round(float(res.generation_tps), 3),
        "wall_ms": round(float(wall_ms), 2),
        "finish_reason": res.finish_reason,
        "peak_memory_gb": round(float(res.peak_memory), 4),
    }


# ---------------------------------------------------------------------------
# Core Evaluation Routine (Importable by 03_train_mlx.py as well as CLI)
# ---------------------------------------------------------------------------
def evaluate_loaded_model(
    *,
    model: Any,
    processor: Any,
    model_id: str,
    adapter_path: str | None,
    split_path: pathlib.Path,
    output_dir: pathlib.Path,
    run_id: str,
    few_shot: int = 0,
    train_split_path: pathlib.Path = REPO_ROOT / "data/splits/train.json",
    decoding_mode: str = "raw",
    max_samples: int | None = None,
    max_new_tokens: int | None = None,
    use_degraded: bool = False,
    quantization_bits: int | None = None,
    benchmark_mtp: bool = False,
    mtp_samples: int = 2,
    mtp_draft_dir: pathlib.Path | None = None,
    mtp_source_model: str | None = None,
) -> dict[str, Any]:
    """Evaluate a loaded MLX VLM on a split, score via 06_scorecard.py, and persist artifacts."""
    if decoding_mode not in ("raw", "llguidance"):
        raise ValueError(f"decoding_mode must be 'raw' or 'llguidance', got {decoding_mode!r}")

    output_dir.mkdir(parents=True, exist_ok=True)
    img_proc_info = configure_image_processor_no_downscale(processor, MAX_PIXELS_MIN)
    q_bits = quantization_bits if quantization_bits is not None else detect_quantization_bits(model_id, model)

    if max_new_tokens is None:
        max_new_tokens = (
            DENSE_OOD_MAX_NEW_TOKENS
            if "dense_ood" in split_path.name.lower()
            else DEFAULT_MAX_NEW_TOKENS
        )

    gt_records = json.loads(split_path.read_text(encoding="utf-8"))
    if max_samples is not None:
        gt_records = gt_records[:max_samples]
    if not gt_records:
        raise ValueError(f"No records loaded from {split_path}")

    # Few-shot setup (strictly from train.json)
    few_shot_examples = select_deterministic_few_shot_examples(train_split_path, few_shot)
    few_shot_images: list[Image.Image] = []
    for ex in few_shot_examples:
        p = pathlib.Path(ex["image_path"])
        if not p.is_absolute():
            p = REPO_ROOT / p
        few_shot_images.append(load_and_verify_png(p))

    if few_shot > 0:
        messages = build_few_shot_messages(few_shot_examples, mode="direct")
    else:
        messages = build_single_turn_messages(mode="direct")
    formatted_prompt = format_chat_prompt(processor, messages)

    schema_factory = (
        CompactSchemaProcessorFactory(processor.tokenizer)
        if decoding_mode == "llguidance"
        else None
    )

    model.eval()
    mx.reset_peak_memory()
    t_run_start = time.perf_counter()

    pred_rows: list[dict[str, Any]] = []
    pred_map: dict[str, str] = {}

    for idx, rec in enumerate(gt_records, start=1):
        img_rel = rec.get("degraded_image_path") if use_degraded else rec.get("image_path")
        if not img_rel:
            raise ValueError(f"Record {rec['doc_id']} missing image path (use_degraded={use_degraded}).")
        img_path = pathlib.Path(img_rel)
        if not img_path.is_absolute():
            img_path = REPO_ROOT / img_path
        query_img = load_and_verify_png(img_path)

        out = generate_one(
            model=model,
            processor=processor,
            formatted_prompt=formatted_prompt,
            images=few_shot_images + [query_img],
            max_new_tokens=max_new_tokens,
            schema_factory=schema_factory,
            draft_model=None,
        )

        row = {
            "doc_id": rec["doc_id"],
            "prediction": out["text"],
            "prompt_tokens": out["prompt_tokens"],
            "generation_tokens": out["generation_tokens"],
            "prompt_tps": out["prompt_tps"],
            "generation_tps": out["generation_tps"],
            "wall_ms": out["wall_ms"],
            "finish_reason": out["finish_reason"],
            "image_width": query_img.size[0],
            "image_height": query_img.size[1],
        }
        pred_rows.append(row)
        pred_map[str(rec["doc_id"])] = out["text"]

        if idx == 1 or idx % 10 == 0 or idx == len(gt_records):
            print(
                f"  [{run_id} | {decoding_mode} | {idx}/{len(gt_records)}] "
                f"doc={rec['doc_id'][:10]} | in={out['prompt_tokens']} out={out['generation_tokens']} | "
                f"prefill={out['prompt_tps']:.1f} tok/s | decode={out['generation_tps']:.1f} tok/s | "
                f"wall={out['wall_ms']:.0f} ms | peak={mx.get_peak_memory() / (1024**2):.0f} MB"
            )

    runtime_sec = time.perf_counter() - t_run_start
    peak_ram_mb = mx.get_peak_memory() / (1024**2)

    # Write predictions.jsonl
    preds_path = output_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for row in pred_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Optional MTP speculative decoding parity + speedup benchmark
    mtp_report: dict[str, Any] | None = None
    if benchmark_mtp:
        mtp_report = run_mtp_parity_benchmark(
            model=model,
            processor=processor,
            model_id=model_id,
            gt_records=gt_records[: min(mtp_samples, len(gt_records))],
            baseline_rows=pred_rows[: min(mtp_samples, len(gt_records))],
            formatted_prompt=formatted_prompt,
            few_shot_images=few_shot_images,
            max_new_tokens=max_new_tokens,
            use_degraded=use_degraded,
            schema_factory=schema_factory,
            mtp_draft_dir=mtp_draft_dir or (output_dir / "mtp_drafter"),
            mtp_source_model=mtp_source_model,
        )

    # Score automatically via Stage 2 deterministic scorecard
    scorecard = _import_scorecard()
    metrics = scorecard.evaluate_dataset(gt_records, pred_map, include_per_doc=False)

    wall_ms_arr = [r["wall_ms"] for r in pred_rows]
    prefill_tps_arr = [r["prompt_tps"] for r in pred_rows]
    decode_tps_arr = [r["generation_tps"] for r in pred_rows]
    gen_tok_arr = [r["generation_tokens"] for r in pred_rows]

    metrics["telemetry"] = {
        "n_samples": len(pred_rows),
        "mean_ms_per_page": round(float(np.mean(wall_ms_arr)), 2),
        "median_ms_per_page": round(float(np.median(wall_ms_arr)), 2),
        "p95_ms_per_page": round(float(np.percentile(wall_ms_arr, 95)), 2),
        "mean_prefill_tps": round(float(np.mean(prefill_tps_arr)), 2),
        "mean_decode_tps": round(float(np.mean(decode_tps_arr)), 2),
        "mean_generation_tokens": round(float(np.mean(gen_tok_arr)), 2),
        "peak_metal_memory_mb": round(float(peak_ram_mb), 2),
        "peak_metal_memory_gb": round(float(peak_ram_mb / 1024.0), 3),
        "total_runtime_sec": round(float(runtime_sec), 2),
    }
    if mtp_report is not None:
        metrics["mtp_benchmark"] = mtp_report

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "run_id": run_id,
        "stage": "eval_local",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": get_git_commit(),
        "model_id": model_id,
        "adapter_path": adapter_path,
        "quantization_bits": q_bits,
        "split_path": str(split_path),
        "split_sha256": file_sha256(split_path),
        "n_docs_evaluated": len(gt_records),
        "use_degraded_images": bool(use_degraded),
        "few_shot": int(few_shot),
        "few_shot_doc_ids": [r["doc_id"] for r in few_shot_examples],
        "prompt_mode": "DIRECT",
        "prompt_direct_sha256": prompt_sha256(PROMPT_DIRECT),
        "decoding_mode": decoding_mode,
        "llguidance_separators": [",", ":"] if decoding_mode == "llguidance" else None,
        "resolution_cap": f"{MAX_LONG_EDGE}x{MAX_SHORT_EDGE}",
        "patch_align": PATCH_ALIGN,
        "image_processor": img_proc_info,
        "sampling_params": {
            "temperature": LOCKED_TEMPERATURE,
            "presence_penalty": LOCKED_PRESENCE_PENALTY,
            "repetition_penalty": LOCKED_REPETITION_PENALTY,
            "enable_thinking": LOCKED_ENABLE_THINKING,
            "max_new_tokens": int(max_new_tokens),
            "top_p": 1.0,
            "top_k": 0,
        },
        "peak_metal_memory_mb": round(float(peak_ram_mb), 2),
        "runtime_sec": round(float(runtime_sec), 2),
        "artifacts": {
            "predictions": str(preds_path),
            "metrics": str(metrics_path),
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        scorecard.format_metrics_summary(
            metrics, title=f"LOCAL EVAL: {run_id} ({decoding_mode}, {few_shot}-shot)"
        )
    )
    print(
        f"Telemetry           : mean={metrics['telemetry']['mean_ms_per_page']:.1f} ms/page | "
        f"prefill={metrics['telemetry']['mean_prefill_tps']:.1f} tok/s | "
        f"decode={metrics['telemetry']['mean_decode_tps']:.1f} tok/s | "
        f"peak_RAM={metrics['telemetry']['peak_metal_memory_mb']:.1f} MB"
    )
    return metrics


# ---------------------------------------------------------------------------
# MTP Speculative Decoding Parity & Throughput Benchmark (`--draft-kind mtp`)
# ---------------------------------------------------------------------------
def run_mtp_parity_benchmark(
    *,
    model: Any,
    processor: Any,
    model_id: str,
    gt_records: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    formatted_prompt: str,
    few_shot_images: list[Image.Image],
    max_new_tokens: int,
    use_degraded: bool,
    schema_factory: CompactSchemaProcessorFactory | None,
    mtp_draft_dir: pathlib.Path,
    mtp_source_model: str | None = None,
) -> dict[str, Any]:
    """Extract (if needed) and benchmark native MTP drafter against standard greedy."""
    from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility
    from mlx_vlm.speculative.drafters.mtp_split import detect_mtp_splitter
    from mlx_vlm.split_mtp import split_mtp
    from mlx_vlm.utils import get_model_path

    drafter_source = str(model_id)
    source_path = pathlib.Path(get_model_path(model_id))
    if not mtp_draft_dir.exists() or not (mtp_draft_dir / "config.json").is_file():
        splitter = detect_mtp_splitter(source_path)
        if splitter is None:
            fallback_source = mtp_source_model or DEFAULT_MODEL_ID
            if fallback_source and fallback_source != model_id:
                fallback_path = pathlib.Path(get_model_path(fallback_source))
                splitter = detect_mtp_splitter(fallback_path)
                if splitter is not None:
                    drafter_source = str(fallback_source)
                    print(
                        f"[mtp] Checkpoint {model_id} does not bundle mtp.* tensors; "
                        f"falling back to base model MTP head from {drafter_source}."
                    )
        if splitter is None:
            return {
                "supported": False,
                "reason": f"No native MTP tensors detected in {source_path}",
            }
        print(f"[mtp] Extracting native MTP drafter from {drafter_source} -> {mtp_draft_dir} ...")
        split_mtp(drafter_source, str(mtp_draft_dir))
    elif mtp_source_model:
        drafter_source = str(mtp_source_model)

    try:
        draft_model, resolved_kind = load_drafter(str(mtp_draft_dir), kind="mtp")
        validate_drafter_compatibility(model, draft_model, resolved_kind)
    except Exception as exc:
        return {
            "supported": False,
            "draft_dir": str(mtp_draft_dir),
            "drafter_source_model": drafter_source,
            "reason": f"Drafter load/validation failed: {type(exc).__name__}: {exc}",
        }

    print(
        f"[mtp] Running MTP speculative benchmark (draft_kind={resolved_kind!r}, "
        f"drafter_source={drafter_source!r}) on {len(gt_records)} sample(s) ..."
    )
    comparisons: list[dict[str, Any]] = []
    exact_matches = 0

    for rec, base in zip(gt_records, baseline_rows):
        img_rel = rec.get("degraded_image_path") if use_degraded else rec.get("image_path")
        if not img_rel:
            raise ValueError(f"Record {rec['doc_id']} missing image path (use_degraded={use_degraded}).")
        img_path = pathlib.Path(img_rel)
        if not img_path.is_absolute():
            img_path = REPO_ROOT / img_path
        query_img = load_and_verify_png(img_path)

        try:
            mtp_out = generate_one(
                model=model,
                processor=processor,
                formatted_prompt=formatted_prompt,
                images=few_shot_images + [query_img],
                max_new_tokens=max_new_tokens,
                schema_factory=schema_factory,
                draft_model=draft_model,
                draft_kind=resolved_kind,
            )
        except Exception as exc:
            comparisons.append(
                {
                    "doc_id": rec["doc_id"],
                    "error": f"{type(exc).__name__}: {exc}",
                    "byte_exact_match": False,
                }
            )
            continue

        byte_exact = mtp_out["text"] == base["prediction"]
        if byte_exact:
            exact_matches += 1
        speedup_wall = (
            round(base["wall_ms"] / mtp_out["wall_ms"], 3)
            if mtp_out["wall_ms"] > 0
            else None
        )
        speedup_decode = (
            round(mtp_out["generation_tps"] / base["generation_tps"], 3)
            if base["generation_tps"] > 0
            else None
        )
        comp = {
            "doc_id": rec["doc_id"],
            "byte_exact_match": byte_exact,
            "baseline_len_chars": len(base["prediction"]),
            "mtp_len_chars": len(mtp_out["text"]),
            "baseline_gen_tokens": base["generation_tokens"],
            "mtp_gen_tokens": mtp_out["generation_tokens"],
            "baseline_wall_ms": base["wall_ms"],
            "mtp_wall_ms": mtp_out["wall_ms"],
            "baseline_decode_tps": base["generation_tps"],
            "mtp_decode_tps": mtp_out["generation_tps"],
            "wall_speedup_x": speedup_wall,
            "decode_tps_speedup_x": speedup_decode,
        }
        if not byte_exact:
            # Record first differing char offset for debugging
            min_len = min(len(base["prediction"]), len(mtp_out["text"]))
            first_diff = next(
                (i for i in range(min_len) if base["prediction"][i] != mtp_out["text"][i]),
                min_len,
            )
            comp["first_diff_char_idx"] = first_diff
            comp["baseline_snippet"] = base["prediction"][max(0, first_diff - 20) : first_diff + 40]
            comp["mtp_snippet"] = mtp_out["text"][max(0, first_diff - 20) : first_diff + 40]
        comparisons.append(comp)
        print(
            f"  [mtp] doc={rec['doc_id'][:10]} | byte_exact={byte_exact} | "
            f"decode {base['generation_tps']:.1f} -> {mtp_out['generation_tps']:.1f} tok/s "
            f"({speedup_decode}x) | wall {base['wall_ms']:.0f} -> {mtp_out['wall_ms']:.0f} ms "
            f"({speedup_wall}x)"
        )

    valid_comps = [c for c in comparisons if "error" not in c]
    mean_base_tps = (
        round(float(np.mean([c["baseline_decode_tps"] for c in valid_comps])), 2)
        if valid_comps
        else None
    )
    mean_mtp_tps = (
        round(float(np.mean([c["mtp_decode_tps"] for c in valid_comps])), 2)
        if valid_comps
        else None
    )
    mean_base_wall = (
        round(float(np.mean([c["baseline_wall_ms"] for c in valid_comps])), 2)
        if valid_comps
        else None
    )
    mean_mtp_wall = (
        round(float(np.mean([c["mtp_wall_ms"] for c in valid_comps])), 2)
        if valid_comps
        else None
    )
    mean_decode_speedup = (
        round(
            float(np.mean([c["decode_tps_speedup_x"] for c in valid_comps if c["decode_tps_speedup_x"]])),
            3,
        )
        if valid_comps
        else None
    )
    mean_wall_speedup = (
        round(
            float(np.mean([c["wall_speedup_x"] for c in valid_comps if c["wall_speedup_x"]])),
            3,
        )
        if valid_comps
        else None
    )
    byte_exact_rate = round(exact_matches / len(gt_records), 4) if gt_records else None
    print(
        f"[mtp] Summary: byte_exact={exact_matches}/{len(gt_records)} "
        f"({(byte_exact_rate or 0.0) * 100.0:.1f}%) | "
        f"decode {mean_base_tps} -> {mean_mtp_tps} tok/s ({mean_decode_speedup}x) | "
        f"wall {mean_base_wall} -> {mean_mtp_wall} ms ({mean_wall_speedup}x)"
    )
    return {
        "supported": True,
        "draft_kind": resolved_kind,
        "drafter_source_model": drafter_source,
        "drafter_from_base_model": drafter_source != str(model_id),
        "draft_dir": str(mtp_draft_dir),
        "n_samples": len(gt_records),
        "byte_exact_matches": exact_matches,
        "byte_exact_rate": byte_exact_rate,
        "all_byte_exact": exact_matches == len(gt_records),
        "mean_baseline_decode_tps": mean_base_tps,
        "mean_mtp_decode_tps": mean_mtp_tps,
        "mean_decode_tps_speedup_x": mean_decode_speedup,
        "mean_baseline_wall_ms": mean_base_wall,
        "mean_mtp_wall_ms": mean_mtp_wall,
        "mean_wall_speedup_x": mean_wall_speedup,
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 3: Local MLX Evaluation, Schema-Constrained Decoding, Quantization & MTP."
    )
    p.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--adapter-path", type=str, default=None, help="Optional LoRA adapter directory.")
    p.add_argument("--split", type=pathlib.Path, default=REPO_ROOT / "data/splits/val.json")
    p.add_argument("--train-split", type=pathlib.Path, default=REPO_ROOT / "data/splits/train.json")
    p.add_argument(
        "--use-degraded",
        "--use-degraded-images",
        dest="use_degraded",
        action="store_true",
        help="Evaluate degraded PNGs via `degraded_image_path` (data/images_degraded/).",
    )
    p.add_argument("--few-shot", type=int, default=0, choices=(0, 2))
    p.add_argument(
        "--decoding-mode",
        choices=("raw", "llguidance", "both"),
        default="raw",
        help="Evaluate raw unconstrained, llguidance compact-JSON constrained, or both.",
    )
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--run-id", type=str, default="eval_local")
    p.add_argument("--output-dir", type=pathlib.Path, default=None)
    p.add_argument("--metal-cache-limit-gb", type=float, default=4.0)

    # Optional quantization export wrapper (`python -m mlx_vlm convert -q --q-bits {8,4}`)
    p.add_argument("--convert-q-bits", type=int, choices=(4, 8), default=None)
    p.add_argument("--convert-q-group-size", type=int, default=64)
    p.add_argument("--convert-out", type=pathlib.Path, default=None)
    p.add_argument(
        "--convert-only",
        action="store_true",
        help="Only export quantized MLX checkpoint without running evaluation.",
    )

    # Optional MTP speculative decoding parity & speedup benchmark
    p.add_argument("--benchmark-mtp", action="store_true")
    p.add_argument("--mtp-samples", type=int, default=2)
    p.add_argument("--mtp-draft-dir", type=pathlib.Path, default=None)
    p.add_argument(
        "--mtp-source-model",
        type=str,
        default=None,
        help=(
            "Optional HF/local source model for extracting native mtp.* tensors when --model "
            f"is a fine-tuned checkpoint without bundled MTP weights (defaults to {DEFAULT_MODEL_ID})."
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args(argv)

    model_to_eval = args.model
    if args.convert_q_bits is not None:
        if args.convert_out is None:
            raise ValueError("--convert-out is required when --convert-q-bits is set.")
        export_quantized_mlx_model(
            source_model=args.model,
            output_path=args.convert_out,
            q_bits=args.convert_q_bits,
            q_group_size=args.convert_q_group_size,
        )
        if args.convert_only:
            return 0
        model_to_eval = str(args.convert_out)

    from mlx_vlm import load

    mx.set_cache_limit(int(args.metal_cache_limit_gb * (1024**3)))
    print(f"[eval] Loading model {model_to_eval} (adapter={args.adapter_path}) ...")
    model, processor = load(model_to_eval, adapter_path=args.adapter_path)

    modes = ("raw", "llguidance") if args.decoding_mode == "both" else (args.decoding_mode,)
    base_out_dir = args.output_dir or (REPO_ROOT / "outputs" / args.run_id)

    for mode in modes:
        mode_run_id = f"{args.run_id}_{mode}" if len(modes) > 1 else args.run_id
        mode_out_dir = base_out_dir / mode if len(modes) > 1 else base_out_dir
        evaluate_loaded_model(
            model=model,
            processor=processor,
            model_id=model_to_eval,
            adapter_path=args.adapter_path,
            split_path=args.split,
            output_dir=mode_out_dir,
            run_id=mode_run_id,
            few_shot=args.few_shot,
            train_split_path=args.train_split,
            decoding_mode=mode,
            max_samples=args.max_samples,
            max_new_tokens=args.max_new_tokens,
            use_degraded=args.use_degraded,
            benchmark_mtp=(args.benchmark_mtp and mode == "raw"),
            mtp_samples=args.mtp_samples,
            mtp_draft_dir=args.mtp_draft_dir,
            mtp_source_model=args.mtp_source_model,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
