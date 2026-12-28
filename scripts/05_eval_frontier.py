#!/usr/bin/env python3
"""Stage 4/5: Frontier Evaluation Harness (Strict Single-Pass Tool-Locked CLI + Phase-2 API Stub).

Implements `Implementation_plan.md` (v2.2) strictly:
- Strict single-pass, tool-locked execution for Enterprise Claude Code (and modular CLI
  adapter for Enterprise Cursor CLI / Gemini 4 Neon if installed locally):
    * For every document, copies ONLY the single target PNG into an isolated temp directory
      and sets `cwd` to that isolated temp directory.
    * Default Claude Code mode (`--input-mode stream-json`): passes base64 PNG image(s) via
      `--input-format stream-json --output-format stream-json --verbose` with `--tools ""`,
      `--strict-mcp-config`, `--disable-slash-commands`, `--safe-mode`,
      `--no-session-persistence`, and `--permission-prompts none`. Does NOT pass `--bare`
      so Enterprise OAuth/keychain credentials work cleanly.
    * Fallback mode (`--input-mode read-fallback`): restricts strictly to `--tools Read`
      on the isolated temp directory containing only `document.png`.
    * Programmatically audits every response stream and verifies zero bash/search/edit/write/
      OCR/web tools were exposed or executed (`init_tools == []`, `tool_use_count == 0`,
      `num_turns == 1` in `stream-json` mode).
- Zero silent retries on broken outputs:
    * Retries ONLY transient network/rate-limit transport errors (with exponential backoff).
    * NEVER retries malformed JSON, schema failures, empty responses, or refusals — every
      failure is logged verbatim and scored by `scripts/06_scorecard.py` (`0` on invalid JSON).
- Normal fair prompt:
    * Clear task prompt stating the exact 12+4 schema, verbatim text, `null`/`[]` rules,
      and 2 short text JSON examples drawn strictly from `data/splits/train.json`.
    * Optional `--few-shot-images 2` flag sends the 2 deterministic `train.json` PNGs alongside
      their ground-truth JSON so we can test on `val` whether image examples help.
- Phase-2 Direct REST API Stub (`DirectAPIBackend`):
    * Modular adapter stub for pinned `anthropic` and `google-genai` multimodal REST APIs
      (`temperature=0.0`, optional native `json_schema` structured outputs) documented for
      Phase-2 camera-ready verification.
- Crash-safe `--resume` (append/skip completed `doc_id`s in `predictions.jsonl`), automatic
  scoring via `scripts/06_scorecard.py`, and `manifest.json` / `metrics.json` / `predictions.jsonl`
  output under `outputs/<run_id>/`.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import importlib.util
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prompts import (  # noqa: E402
    HEADER_KEYS,
    LINE_ITEM_KEYS,
    STRICT_DIRECT_JSON_SCHEMA,
    TOP_LEVEL_KEYS,
    prompt_sha256,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_CLAUDE_CLI_MODEL: str = "claude-sonnet-5-5"

MAX_LONG_EDGE = 1792
MAX_SHORT_EDGE = 1344
PATCH_ALIGN = 32

FRONTIER_SYSTEM_PROMPT: str = (
    "You are an accurate business-document information extraction assistant. "
    "Follow the user's JSON schema and extraction rules precisely, and output "
    "only a single-line compact JSON object with no markdown code fences or commentary."
)

# Transient transport / rate-limit patterns (ONLY these may be retried)
_RE_TRANSIENT_TRANSPORT = re.compile(
    r"(?:"
    r"\b429\b|\b500\b|\b502\b|\b503\b|\b504\b|\b529\b|"
    r"rate[\s_-]?limit|too many requests|overloaded|capacity|temporarily unavailable|"
    r"connection reset|econnreset|econnrefused|etimedout|timed out|timeout|"
    r"network error|socket hang up|tls|ssl|dns|enotfound|bad gateway|service unavailable|"
    r"api_error|overloaded_error|rate_limit_error"
    r")",
    flags=re.IGNORECASE,
)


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


def verify_png_dimensions(image_path: pathlib.Path) -> tuple[int, int]:
    with Image.open(image_path) as img:
        w, h = img.size
    if w % PATCH_ALIGN != 0 or h % PATCH_ALIGN != 0:
        raise ValueError(f"Image {image_path} dims ({w}x{h}) not multiples of {PATCH_ALIGN}px.")
    if max(w, h) > MAX_LONG_EDGE or min(w, h) > MAX_SHORT_EDGE:
        raise ValueError(
            f"Image {image_path} dims ({w}x{h}) exceed {MAX_LONG_EDGE}x{MAX_SHORT_EDGE} cap."
        )
    return w, h


def encode_png_base64(image_path: pathlib.Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def select_deterministic_train_examples(
    train_split_path: pathlib.Path,
    k: int = 2,
) -> list[dict[str, Any]]:
    """Select k deterministic examples strictly from `train.json` (identical to 04_eval_local.py).

    Example 1: Clean invoice with 1-3 line items and >= 6 non-null header fields.
    Example 2: Clean document with 0 line items (different component_id) demonstrating `[]` & `null`.
    """
    if k <= 0:
        return []
    train_records = json.loads(train_split_path.read_text(encoding="utf-8"))
    if len(train_records) < k:
        raise ValueError(f"train split has only {len(train_records)} records, need {k}.")

    selected: list[dict[str, Any]] = []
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


# ---------------------------------------------------------------------------
# Normal Fair Frontier Prompt Builders
# ---------------------------------------------------------------------------
def build_frontier_instructions_text() -> str:
    """Clear, normal task prompt with exact 12+4 schema and rules (no artificial handicaps)."""
    header_list = ", ".join(HEADER_KEYS)
    li_list = ", ".join(LINE_ITEM_KEYS)
    return (
        "Task: Extract structured fields from the provided single-page business document image "
        "(invoice, order, purchase order, receipt, credit/debit note, proforma, or utility bill) "
        "into a single-line compact JSON object.\n\n"
        f"Exact top-level keys (in this exact order): {header_list}, line_items.\n"
        f"Each element of `line_items` must be an object with exact keys (in this exact order): {li_list}.\n\n"
        "Field & Formatting Rules:\n"
        "1. Verbatim text: Copy each extracted string verbatim as printed on the page "
        "(do not reformat dates or strip currency symbols/commas). Replace internal line breaks "
        "with a single space and trim leading/trailing whitespace.\n"
        "2. Missing values: Use explicit JSON `null` for any field not clearly printed on the page. "
        "Never guess, infer, or compute missing values.\n"
        "3. Line-item prices/amounts: For `unit_price` and `amount`, prefer gross over net if both "
        "appear on the same row; otherwise use whichever is printed.\n"
        "4. Row order & empty tables: Order `line_items` top-to-bottom as printed on the page. "
        "If the document has no line items, output `\"line_items\":[]`.\n"
        "5. Output format: Output ONLY the single-line compact JSON object — no pretty-printing "
        "indentation, no markdown code fences (no ```json), and no extra prose or explanation."
    )


def build_text_examples_block(examples: list[dict[str, Any]]) -> str:
    """Format 1-2 short text-only JSON output examples from `train.json`."""
    if not examples:
        return ""
    lines = ["Reference JSON format examples (showing schema, key order, verbatim strings, null, and []):"]
    for idx, ex in enumerate(examples, start=1):
        ans = ex.get("target_direct_json") or json.dumps(
            ex["target_direct"], ensure_ascii=False, separators=(",", ":")
        )
        n_rows = len(ex["target_direct"]["line_items"])
        desc = f"{n_rows} line item(s)" if n_rows > 0 else "empty line_items"
        lines.append(f"Example {idx} ({desc}):\n{ans}")
    return "\n".join(lines)


def build_multimodal_content_blocks(
    *,
    target_image_path: pathlib.Path,
    text_examples: list[dict[str, Any]],
    image_examples: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build ordered Anthropic-style multimodal content blocks for a single-pass user message.

    - When `image_examples` is empty (`--few-shot-images 0`): includes task instructions,
      short text JSON format examples, and the target base64 PNG.
    - When `image_examples` is non-empty (`--few-shot-images 2`): pairs each `train.json`
      example PNG directly with its ground-truth compact JSON string before the target PNG.
    """
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": build_frontier_instructions_text()}
    ]

    if image_examples:
        blocks.append(
            {
                "type": "text",
                "text": (
                    f"Below are {len(image_examples)} worked example(s) pairing a document image "
                    "with its exact expected compact JSON output:"
                ),
            }
        )
        for idx, ex in enumerate(image_examples, start=1):
            ex_img = pathlib.Path(ex["image_path"])
            if not ex_img.is_absolute():
                ex_img = REPO_ROOT / ex_img
            ans = ex.get("target_direct_json") or json.dumps(
                ex["target_direct"], ensure_ascii=False, separators=(",", ":")
            )
            blocks.append({"type": "text", "text": f"Example {idx} image:"})
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": encode_png_base64(ex_img),
                    },
                }
            )
            blocks.append({"type": "text", "text": f"Example {idx} expected JSON:\n{ans}"})
    elif text_examples:
        blocks.append({"type": "text", "text": build_text_examples_block(text_examples)})

    blocks.append(
        {
            "type": "text",
            "text": (
                "Now extract the fields from the target document image below. "
                "Output ONLY the compact single-line JSON object:"
            ),
        }
    )
    blocks.append(
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": encode_png_base64(target_image_path),
            },
        }
    )
    return blocks


def compute_prompt_fingerprint(
    text_examples: list[dict[str, Any]],
    image_examples: list[dict[str, Any]],
) -> str:
    """Deterministic SHA-256 fingerprint of system prompt + instructions + example IDs."""
    payload = {
        "system_prompt": FRONTIER_SYSTEM_PROMPT,
        "instructions": build_frontier_instructions_text(),
        "text_example_doc_ids": [e["doc_id"] for e in text_examples] if not image_examples else [],
        "image_example_doc_ids": [e["doc_id"] for e in image_examples],
    }
    return prompt_sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")))


# ---------------------------------------------------------------------------
# Response Dataclass & Transient Transport Error Detection
# ---------------------------------------------------------------------------
class TransientTransportError(RuntimeError):
    """Raised ONLY for transient network/rate-limit transport failures."""


@dataclass
class FrontierCallResult:
    raw_text: str
    wall_ms: float
    api_ms: float | None = None
    resolved_model: str | None = None
    cli_command: list[str] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    cost_usd: float | None = None
    num_turns: int | None = None
    stop_reason: str | None = None
    transport_retries: int = 0
    transport_error: str | None = None
    tool_audit: dict[str, Any] = field(default_factory=dict)


def _looks_like_transient_transport_error(text: str) -> bool:
    if not text:
        return False
    return bool(_RE_TRANSIENT_TRANSPORT.search(text))


# ---------------------------------------------------------------------------
# Modular Backend Interface
# ---------------------------------------------------------------------------
class FrontierBackend(ABC):
    """Abstract interface for Phase-1 CLI backends and Phase-2 Direct REST API backends."""

    backend_name: str = "abstract"

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Return static backend metadata for `manifest.json`."""

    @abstractmethod
    def invoke_single_pass(
        self,
        *,
        isolated_dir: pathlib.Path,
        isolated_png_path: pathlib.Path,
        text_examples: list[dict[str, Any]],
        image_examples: list[dict[str, Any]],
    ) -> FrontierCallResult:
        """Execute ONE single-pass inference on `isolated_png_path` inside `isolated_dir`.

        Must raise `TransientTransportError` ONLY for network/rate-limit transport issues.
        Must NOT retry broken JSON, schema errors, empty responses, or refusals.
        """


# ---------------------------------------------------------------------------
# Phase-1 Backend A: Enterprise Claude Code CLI (Strict Single-Pass Tool-Locked)
# ---------------------------------------------------------------------------
class ClaudeCodeCLIBackend(FrontierBackend):
    """Enterprise Claude Code CLI backend with strict single-pass tool-lock enforcement.

    Does NOT pass `--bare` because Enterprise Claude Code uses OAuth/keychain credentials.
    Instead disables all customizations via `--safe-mode`, `--strict-mcp-config`,
    `--disable-slash-commands`, `--no-session-persistence`, `--permission-prompts none`,
    and `--tools ""` (in `stream-json` mode).
    """

    backend_name = "claude-code-cli"

    def __init__(
        self,
        *,
        model: str | None = None,
        effort: str | None = None,
        input_mode: str = "stream-json",
        timeout_sec: int = 120,
        claude_bin: str | None = None,
    ) -> None:
        if input_mode not in ("stream-json", "read-fallback"):
            raise ValueError(f"Unsupported input_mode: {input_mode!r}")
        self.claude_bin = claude_bin or shutil.which("claude")
        if not self.claude_bin:
            raise RuntimeError("`claude` CLI not found on PATH.")
        self.model = model
        self.effort = effort
        self.input_mode = input_mode
        self.timeout_sec = int(timeout_sec)
        self.cli_version = self._probe_version()

    def _probe_version(self) -> str:
        try:
            out = subprocess.check_output(
                [self.claude_bin, "--version"],
                text=True,
                stderr=subprocess.STDOUT,
                timeout=10,
            ).strip()
            return out
        except Exception:
            return "unknown"

    def build_command(self) -> list[str]:
        cmd = [
            self.claude_bin,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--safe-mode",
            "--permission-prompts",
            "none",
            "--system-prompt",
            FRONTIER_SYSTEM_PROMPT,
        ]
        if self.input_mode == "stream-json":
            cmd.extend(["--input-format", "stream-json", "--tools", ""])
        else:
            # Strict Read-only fallback confined to isolated_dir containing only document.png
            cmd.extend(
                [
                    "--restricted",
                    "--tools",
                    "Read",
                    "--allowedTools",
                    "Read",
                    "--disallowedTools",
                    "Bash,Edit,Write,Glob,Grep,WebFetch,WebSearch,Agent,NotebookEdit",
                ]
            )
        if self.model:
            cmd.extend(["--model", self.model])
        if self.effort:
            cmd.extend(["--effort", self.effort])
        return cmd

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "cli_binary": self.claude_bin,
            "cli_version": self.cli_version,
            "requested_model": self.model or "default",
            "effort": self.effort or "default",
            "input_mode": self.input_mode,
            "uses_bare_flag": False,
            "tool_lock_flags": self.build_command(),
            "timeout_sec": self.timeout_sec,
        }

    def invoke_single_pass(
        self,
        *,
        isolated_dir: pathlib.Path,
        isolated_png_path: pathlib.Path,
        text_examples: list[dict[str, Any]],
        image_examples: list[dict[str, Any]],
    ) -> FrontierCallResult:
        cmd = self.build_command()

        if self.input_mode == "stream-json":
            blocks = build_multimodal_content_blocks(
                target_image_path=isolated_png_path,
                text_examples=text_examples,
                image_examples=image_examples,
            )
            stdin_payload = (
                json.dumps(
                    {
                        "type": "user",
                        "message": {
                            "role": "user",
                            "content": blocks,
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        else:
            if image_examples:
                raise ValueError(
                    "`--few-shot-images` requires `--input-mode stream-json` for strict zero-tool single-pass."
                )
            prompt_parts = [
                build_frontier_instructions_text(),
                build_text_examples_block(text_examples) if text_examples else "",
                f"Read the single document image file `{isolated_png_path.name}` in the current directory "
                "and output ONLY the compact single-line JSON object.",
            ]
            stdin_payload = "\n\n".join(p for p in prompt_parts if p)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                input=stdin_payload,
                cwd=str(isolated_dir),
                text=True,
                capture_output=True,
                timeout=self.timeout_sec,
            )
        except subprocess.TimeoutExpired as exc:
            raise TransientTransportError(
                f"Claude CLI timed out after {self.timeout_sec}s: {exc}"
            ) from exc
        except OSError as exc:
            raise TransientTransportError(f"Claude CLI subprocess OS error: {exc}") from exc

        wall_ms = (time.perf_counter() - t0) * 1000.0
        stdout = proc.stdout or ""
        stderr = (proc.stderr or "").strip()

        # Parse stream-json NDJSON events
        events: list[dict[str, Any]] = []
        parse_errors = 0
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                parse_errors += 1

        init_event = next(
            (e for e in events if e.get("type") == "system" and e.get("subtype") == "init"),
            {},
        )
        result_event = next(
            (e for e in reversed(events) if e.get("type") == "result"),
            None,
        )

        # Audit every assistant message block for tool_use
        tool_uses: list[str] = []
        assistant_texts: list[str] = []
        for ev in events:
            if ev.get("type") == "assistant":
                for blk in ev.get("message", {}).get("content", []) or []:
                    btype = blk.get("type")
                    if btype == "tool_use":
                        tool_uses.append(str(blk.get("name", "unknown")))
                    elif btype == "text":
                        assistant_texts.append(str(blk.get("text", "")))

        init_tools = list(init_event.get("tools") or [])
        init_mcp = list(init_event.get("mcp_servers") or [])

        # Check for transport/rate-limit errors BEFORE treating as model output
        if result_event is None:
            combined_err = f"returncode={proc.returncode}; stderr={stderr[:400]}; stdout={stdout[:400]}"
            if proc.returncode != 0 or _looks_like_transient_transport_error(combined_err):
                raise TransientTransportError(f"Claude CLI produced no result event: {combined_err}")
            # Unexpected empty stdout with rc=0 -> treat as empty model response (do NOT silently retry)
            raw_text = "".join(assistant_texts)
            return FrontierCallResult(
                raw_text=raw_text,
                wall_ms=round(wall_ms, 2),
                resolved_model=init_event.get("model"),
                cli_command=cmd,
                tool_audit={
                    "init_tools": init_tools,
                    "init_mcp_servers": init_mcp,
                    "tool_uses": tool_uses,
                    "tool_use_count": len(tool_uses),
                    "server_web_search_requests": 0,
                    "server_web_fetch_requests": 0,
                    "subagent_spawned": 0,
                    "zero_non_read_tools_verified": (len(tool_uses) == 0),
                    "strict_zero_tools_verified": (
                        len(init_tools) == 0 and len(init_mcp) == 0 and len(tool_uses) == 0
                    ),
                    "stream_parse_errors": parse_errors,
                },
            )

        is_error = bool(result_event.get("is_error", False))
        api_error_status = result_event.get("api_error_status")
        raw_result_str = str(result_event.get("result") or "")
        subtype = str(result_event.get("subtype") or "")

        if is_error:
            err_msg = f"subtype={subtype} api_error_status={api_error_status} result={raw_result_str[:300]} stderr={stderr[:300]}"
            if (
                api_error_status in (429, 500, 502, 503, 504, 529)
                or _looks_like_transient_transport_error(err_msg)
            ):
                raise TransientTransportError(f"Transient Claude API/CLI error: {err_msg}")
            # Non-transient CLI error (e.g., auth failure): raise non-transient RuntimeError
            raise RuntimeError(f"Non-transient Claude CLI error: {err_msg}")

        usage = result_event.get("usage") or {}
        server_tool_use = usage.get("server_tool_use") or {}
        subagent_stats = result_event.get("subagent_stats") or {}
        model_usage = result_event.get("modelUsage") or {}
        resolved_model = (
            next(iter(model_usage.keys()), None)
            or init_event.get("model")
            or self.model
        )

        web_search_n = int(server_tool_use.get("web_search_requests", 0) or 0)
        web_fetch_n = int(server_tool_use.get("web_fetch_requests", 0) or 0)
        subagent_n = int(subagent_stats.get("spawned", 0) or 0)
        num_turns = int(result_event.get("num_turns", 0) or 0)

        non_read_tools = [t for t in tool_uses if t != "Read"]
        strict_zero_tools = (
            len(init_tools) == 0
            and len(init_mcp) == 0
            and len(tool_uses) == 0
            and web_search_n == 0
            and web_fetch_n == 0
            and subagent_n == 0
        )

        # Hard enforcement in stream-json mode: zero tools must have been exposed or called
        if self.input_mode == "stream-json" and not strict_zero_tools:
            raise AssertionError(
                f"TOOL-LOCK VIOLATION: init_tools={init_tools}, init_mcp={init_mcp}, "
                f"tool_uses={tool_uses}, web_search={web_search_n}, web_fetch={web_fetch_n}, "
                f"subagents={subagent_n}"
            )
        if self.input_mode == "read-fallback" and (
            len(non_read_tools) > 0 or web_search_n > 0 or web_fetch_n > 0 or subagent_n > 0
        ):
            raise AssertionError(
                f"TOOL-LOCK VIOLATION (read-fallback): non_read_tools={non_read_tools}, "
                f"web_search={web_search_n}, web_fetch={web_fetch_n}, subagents={subagent_n}"
            )

        raw_text = raw_result_str if raw_result_str else "".join(assistant_texts)

        return FrontierCallResult(
            raw_text=raw_text,
            wall_ms=round(wall_ms, 2),
            api_ms=(
                round(float(result_event["duration_api_ms"]), 2)
                if result_event.get("duration_api_ms") is not None
                else None
            ),
            resolved_model=resolved_model,
            cli_command=cmd,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            cache_read_tokens=usage.get("cache_read_input_tokens"),
            cache_creation_tokens=usage.get("cache_creation_input_tokens"),
            cost_usd=result_event.get("total_cost_usd"),
            num_turns=num_turns,
            stop_reason=result_event.get("stop_reason"),
            tool_audit={
                "init_tools": init_tools,
                "init_mcp_servers": init_mcp,
                "tool_uses": tool_uses,
                "tool_use_count": len(tool_uses),
                "non_read_tool_uses": non_read_tools,
                "server_web_search_requests": web_search_n,
                "server_web_fetch_requests": web_fetch_n,
                "subagent_spawned": subagent_n,
                "zero_non_read_tools_verified": len(non_read_tools) == 0
                and web_search_n == 0
                and web_fetch_n == 0
                and subagent_n == 0,
                "strict_zero_tools_verified": strict_zero_tools,
                "stream_parse_errors": parse_errors,
            },
        )


# ---------------------------------------------------------------------------
# Phase-1 Backend B: Enterprise Cursor CLI (`agent` / `cursor-agent`, if installed)
# ---------------------------------------------------------------------------
class CursorCLIBackend(FrontierBackend):
    """Modular adapter for Enterprise Cursor CLI (`agent` / `cursor-agent`), when installed.

    Inspects `agent` / `cursor-agent` on PATH; fails fast with a clear message if not installed.
    """

    backend_name = "cursor-cli"

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout_sec: int = 120,
        agent_bin: str | None = None,
    ) -> None:
        self.agent_bin = agent_bin or shutil.which("agent") or shutil.which("cursor-agent")
        if not self.agent_bin:
            raise RuntimeError(
                "Enterprise Cursor CLI (`agent` / `cursor-agent`) is not installed on this machine. "
                "Install it first or use `--backend claude-cli`."
            )
        self.model = model
        self.timeout_sec = int(timeout_sec)

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "cli_binary": self.agent_bin,
            "requested_model": self.model or "default",
            "timeout_sec": self.timeout_sec,
        }

    def invoke_single_pass(
        self,
        *,
        isolated_dir: pathlib.Path,
        isolated_png_path: pathlib.Path,
        text_examples: list[dict[str, Any]],
        image_examples: list[dict[str, Any]],
    ) -> FrontierCallResult:
        if image_examples:
            raise ValueError("CursorCLIBackend currently supports text-only examples (few-shot-images=0).")
        prompt_parts = [
            build_frontier_instructions_text(),
            build_text_examples_block(text_examples) if text_examples else "",
            f"Inspect ONLY the single image `{isolated_png_path.name}` in the current directory "
            "without running any shell, search, or OCR commands. Output ONLY the compact single-line JSON.",
        ]
        prompt = "\n\n".join(p for p in prompt_parts if p)
        cmd = [self.agent_bin, "-p", "--output-format", "json"]
        if self.model:
            cmd.extend(["--model", self.model])
        cmd.append(prompt)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(isolated_dir),
                text=True,
                capture_output=True,
                timeout=self.timeout_sec,
            )
        except subprocess.TimeoutExpired as exc:
            raise TransientTransportError(f"Cursor CLI timed out after {self.timeout_sec}s") from exc

        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            err = f"rc={proc.returncode}; stderr={proc.stderr[:400]}"
            if _looks_like_transient_transport_error(err):
                raise TransientTransportError(err)
            raise RuntimeError(f"Cursor CLI error: {err}")

        raw_out = (proc.stdout or "").strip()
        try:
            parsed = json.loads(raw_out)
            text = str(parsed.get("result") or parsed.get("text") or raw_out)
        except json.JSONDecodeError:
            text = raw_out

        return FrontierCallResult(
            raw_text=text,
            wall_ms=round(wall_ms, 2),
            resolved_model=self.model,
            cli_command=cmd,
            tool_audit={
                "note": "Cursor CLI output parsed; verify tool logs if enabled.",
            },
        )


# ---------------------------------------------------------------------------
# Phase-2 Camera-Ready Verification Stub: Direct Multimodal REST APIs
# ---------------------------------------------------------------------------
class DirectAPIBackend(FrontierBackend):
    """Phase-2 Camera-Ready Verification Stub for Direct Multimodal REST APIs.

    Documented per `Implementation_plan.md` (v2.2):
      - Phase 1 executes frontier comparisons via the locked single-pass tool-disabled
        Enterprise CLI protocol (`ClaudeCodeCLIBackend`).
      - Phase 2 camera-ready verification replicates the exact same `test` / `test_dense_ood` /
        `test_degraded` evaluation via direct, pinned Anthropic (`anthropic`) and Google GenAI
        (`google-genai`) multimodal REST APIs with:
          * `temperature = 0.0` (deterministic greedy decoding)
          * Both unconstrained raw JSON AND native `json_schema` structured outputs
            (`STRICT_DIRECT_JSON_SCHEMA`)
          * Exact API token billing and zero CLI wrapper system-prompt overhead.

    Usage in Phase 2 (once API keys & SDKs are provisioned):
      - `provider="anthropic"`: requires `ANTHROPIC_API_KEY` + `anthropic` SDK.
      - `provider="google-genai"`: requires `GEMINI_API_KEY` / `GOOGLE_API_KEY` + `google-genai` SDK.
    """

    backend_name = "direct-api-stub"

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        temperature: float = 0.0,
        use_json_schema: bool = False,
        max_output_tokens: int = 2048,
    ) -> None:
        if provider not in ("anthropic", "google-genai"):
            raise ValueError(f"Unsupported Phase-2 provider: {provider!r}")
        if temperature != 0.0:
            raise ValueError("Phase-2 DirectAPIBackend locks temperature=0.0 for reproducibility.")
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.use_json_schema = bool(use_json_schema)
        self.max_output_tokens = int(max_output_tokens)

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "phase": "phase_2_camera_ready_stub",
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
            "use_json_schema": self.use_json_schema,
            "max_output_tokens": self.max_output_tokens,
            "json_schema_sha256": prompt_sha256(
                json.dumps(STRICT_DIRECT_JSON_SCHEMA, sort_keys=True, separators=(",", ":"))
            ),
        }

    def build_request_payload(
        self,
        *,
        isolated_png_path: pathlib.Path,
        text_examples: list[dict[str, Any]],
        image_examples: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Construct the exact provider-native Phase-2 request payload (for auditing/testing)."""
        blocks = build_multimodal_content_blocks(
            target_image_path=isolated_png_path,
            text_examples=text_examples,
            image_examples=image_examples,
        )
        if self.provider == "anthropic":
            payload: dict[str, Any] = {
                "model": self.model,
                "max_tokens": self.max_output_tokens,
                "temperature": self.temperature,
                "system": FRONTIER_SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": blocks}],
            }
            if self.use_json_schema:
                payload["output_config"] = {
                    "format": {
                        "type": "json_schema",
                        "schema": STRICT_DIRECT_JSON_SCHEMA,
                    }
                }
            return payload

        # provider == "google-genai"
        parts: list[dict[str, Any]] = []
        for blk in blocks:
            if blk["type"] == "text":
                parts.append({"text": blk["text"]})
            elif blk["type"] == "image":
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": blk["source"]["media_type"],
                            "data": blk["source"]["data"],
                        }
                    }
                )
        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }
        if self.use_json_schema:
            gen_cfg["response_mime_type"] = "application/json"
            gen_cfg["response_schema"] = STRICT_DIRECT_JSON_SCHEMA
        return {
            "model": self.model,
            "system_instruction": FRONTIER_SYSTEM_PROMPT,
            "contents": [{"role": "user", "parts": parts}],
            "generation_config": gen_cfg,
        }

    def invoke_single_pass(
        self,
        *,
        isolated_dir: pathlib.Path,
        isolated_png_path: pathlib.Path,
        text_examples: list[dict[str, Any]],
        image_examples: list[dict[str, Any]],
    ) -> FrontierCallResult:
        _ = self.build_request_payload(
            isolated_png_path=isolated_png_path,
            text_examples=text_examples,
            image_examples=image_examples,
        )
        env_var = "ANTHROPIC_API_KEY" if self.provider == "anthropic" else "GEMINI_API_KEY"
        raise NotImplementedError(
            f"DirectAPIBackend({self.provider!r}, model={self.model!r}) is a Phase-2 camera-ready "
            f"verification stub. Provision `{env_var}` and wire the `{self.provider}` SDK client "
            "using `build_request_payload()` for Phase-2 execution."
        )


# ---------------------------------------------------------------------------
# Single-Document Runner with Isolated Temp Dir & Transport-Only Retries
# ---------------------------------------------------------------------------
def classify_output_status(raw_text: str, scorecard_mod: Any) -> tuple[str, str | None]:
    """Classify raw model response transparently without mutating or retrying it."""
    if not raw_text or not raw_text.strip():
        return "empty_response", "empty_string"
    parsed, json_valid, schema_valid, exact_key_order, err_reason = (
        scorecard_mod.parse_and_validate_prediction(raw_text)
    )
    if schema_valid:
        return (
            "ok_valid_schema_exact_order" if exact_key_order else "ok_valid_schema",
            None,
        )
    if not json_valid:
        stripped = raw_text.strip()
        if stripped.startswith("```"):
            return "invalid_markdown_fenced_json", err_reason
        if any(
            kw in stripped.lower()
            for kw in ("i cannot", "i'm sorry", "i am sorry", "unable to", "cannot extract")
        ):
            return "refusal_or_non_json", err_reason
        return "invalid_json", err_reason
    return "invalid_schema", err_reason


def run_single_document(
    *,
    backend: FrontierBackend,
    image_path: pathlib.Path,
    text_examples: list[dict[str, Any]],
    image_examples: list[dict[str, Any]],
    max_transport_retries: int = 3,
    backoff_base_sec: float = 4.0,
) -> FrontierCallResult:
    """Copy ONLY the single target PNG into an isolated temp dir and invoke backend once.

    Retries ONLY `TransientTransportError` (network/rate-limit). NEVER retries broken JSON,
    schema errors, empty responses, or refusals.
    """
    with tempfile.TemporaryDirectory(prefix="frontier_eval_doc_") as tmp_dir_str:
        isolated_dir = pathlib.Path(tmp_dir_str)
        isolated_png = isolated_dir / "document.png"
        shutil.copy2(image_path, isolated_png)

        # Verify isolation: temp dir contains ONLY the single target PNG
        dir_entries = [p.name for p in isolated_dir.iterdir()]
        assert dir_entries == ["document.png"], f"Isolated dir unexpected entries: {dir_entries}"

        attempt = 0
        while True:
            try:
                res = backend.invoke_single_pass(
                    isolated_dir=isolated_dir,
                    isolated_png_path=isolated_png,
                    text_examples=text_examples,
                    image_examples=image_examples,
                )
                res.transport_retries = attempt
                return res
            except TransientTransportError as exc:
                if attempt >= max_transport_retries:
                    return FrontierCallResult(
                        raw_text="",
                        wall_ms=0.0,
                        cli_command=getattr(backend, "build_command", lambda: [])(),
                        transport_retries=attempt,
                        transport_error=str(exc),
                        tool_audit={"transport_failed": True},
                    )
                attempt += 1
                sleep_s = backoff_base_sec * (2.5 ** (attempt - 1)) + random.uniform(0.2, 1.2)
                print(
                    f"    [transport-retry {attempt}/{max_transport_retries}] "
                    f"{exc} — sleeping {sleep_s:.1f}s ..."
                )
                time.sleep(sleep_s)


# ---------------------------------------------------------------------------
# Resume Loader & Full Split Evaluation Loop
# ---------------------------------------------------------------------------
def load_existing_predictions(
    preds_path: pathlib.Path,
    *,
    retry_transport_errors: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load already-completed doc_id rows from `predictions.jsonl` for `--resume`."""
    completed: dict[str, dict[str, Any]] = {}
    if not preds_path.is_file():
        return completed
    with preds_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[resume] Warning: skipping corrupt JSONL line {line_no}: {exc}")
                continue
            doc_id = str(row.get("doc_id", ""))
            if not doc_id:
                continue
            if retry_transport_errors and row.get("transport_error"):
                continue
            completed[doc_id] = row
    return completed


def evaluate_frontier_split(
    *,
    backend: FrontierBackend,
    split_path: pathlib.Path,
    train_split_path: pathlib.Path,
    output_dir: pathlib.Path,
    run_id: str,
    use_degraded: bool = False,
    few_shot_text: int = 2,
    few_shot_images: int = 0,
    max_samples: int | None = None,
    doc_index: int | None = None,
    doc_id_filter: str | None = None,
    resume: bool = False,
    max_transport_retries: int = 3,
    sleep_between_sec: float = 0.0,
    print_detail: bool = False,
) -> dict[str, Any]:
    """Run strict single-pass tool-locked frontier evaluation and score via 06_scorecard.py."""
    output_dir.mkdir(parents=True, exist_ok=True)
    preds_path = output_dir / "predictions.jsonl"

    all_records = json.loads(split_path.read_text(encoding="utf-8"))
    if doc_id_filter:
        gt_records = [r for r in all_records if str(r["doc_id"]) == str(doc_id_filter)]
        if not gt_records:
            raise ValueError(f"doc_id={doc_id_filter!r} not found in {split_path}")
    elif doc_index is not None:
        if doc_index < 0 or doc_index >= len(all_records):
            raise IndexError(f"doc_index={doc_index} out of range for {len(all_records)} records")
        gt_records = [all_records[doc_index]]
    else:
        gt_records = all_records[:max_samples] if max_samples is not None else all_records

    if not gt_records:
        raise ValueError(f"No records selected from {split_path}")

    # Deterministic train.json examples (zero leakage from val/test)
    text_examples = (
        select_deterministic_train_examples(train_split_path, few_shot_text)
        if few_shot_images == 0 and few_shot_text > 0
        else []
    )
    image_examples = (
        select_deterministic_train_examples(train_split_path, few_shot_images)
        if few_shot_images > 0
        else []
    )
    prompt_fp = compute_prompt_fingerprint(text_examples, image_examples)

    scorecard = _import_scorecard()

    # Resume handling
    completed_map: dict[str, dict[str, Any]] = {}
    if resume and preds_path.is_file():
        completed_map = load_existing_predictions(preds_path, retry_transport_errors=True)
        print(f"[resume] Loaded {len(completed_map)} already-completed docs from {preds_path}")
    elif not resume and preds_path.is_file():
        # Fresh run: truncate existing predictions file
        preds_path.unlink()

    t_run_start = time.perf_counter()
    ordered_rows: list[dict[str, Any]] = []
    new_calls = 0

    for idx, rec in enumerate(gt_records, start=1):
        did = str(rec["doc_id"])
        if did in completed_map:
            ordered_rows.append(completed_map[did])
            continue

        img_rel = rec.get("degraded_image_path") if use_degraded else rec.get("image_path")
        if not img_rel:
            raise ValueError(f"Record {did} missing image path (use_degraded={use_degraded}).")
        img_path = pathlib.Path(img_rel)
        if not img_path.is_absolute():
            img_path = REPO_ROOT / img_path
        w, h = verify_png_dimensions(img_path)

        res = run_single_document(
            backend=backend,
            image_path=img_path,
            text_examples=text_examples,
            image_examples=image_examples,
            max_transport_retries=max_transport_retries,
        )
        new_calls += 1

        if res.transport_error:
            output_status, parse_err = "transport_error", res.transport_error
        else:
            output_status, parse_err = classify_output_status(res.raw_text, scorecard)

        row = {
            "doc_id": did,
            "prediction": res.raw_text,
            "output_status": output_status,
            "parse_error": parse_err,
            "wall_ms": res.wall_ms,
            "api_ms": res.api_ms,
            "resolved_model": res.resolved_model,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "cache_read_tokens": res.cache_read_tokens,
            "cache_creation_tokens": res.cache_creation_tokens,
            "cost_usd": res.cost_usd,
            "num_turns": res.num_turns,
            "stop_reason": res.stop_reason,
            "transport_retries": res.transport_retries,
            "transport_error": res.transport_error,
            "tool_audit": res.tool_audit,
            "image_width": w,
            "image_height": h,
        }

        # Append immediately so crashes / rate limits never lose progress
        with preds_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        ordered_rows.append(row)

        if idx == 1 or idx % 5 == 0 or idx == len(gt_records) or output_status.startswith("invalid"):
            print(
                f"  [{run_id} | {idx}/{len(gt_records)}] doc={did[:10]} | "
                f"status={output_status} | wall={res.wall_ms:.0f} ms (api={res.api_ms or 0:.0f} ms) | "
                f"turns={res.num_turns} | tools={res.tool_audit.get('tool_use_count', '?')} | "
                f"retries={res.transport_retries} | model={res.resolved_model}"
            )

        if sleep_between_sec > 0 and idx < len(gt_records):
            time.sleep(sleep_between_sec)

    # Rewrite clean deduplicated predictions.jsonl in split order (safe after --resume retries)
    with preds_path.open("w", encoding="utf-8") as f:
        for row in ordered_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    runtime_sec = time.perf_counter() - t_run_start

    # Score via Stage 2 deterministic scorecard
    pred_map = {str(r["doc_id"]): str(r["prediction"]) for r in ordered_rows}
    metrics = scorecard.evaluate_dataset(gt_records, pred_map, include_per_doc=(len(gt_records) <= 20))

    wall_ms_arr = [r["wall_ms"] for r in ordered_rows if r.get("wall_ms") is not None]
    api_ms_arr = [r["api_ms"] for r in ordered_rows if r.get("api_ms") is not None]
    cost_arr = [r["cost_usd"] for r in ordered_rows if r.get("cost_usd") is not None]
    status_counts: dict[str, int] = {}
    for r in ordered_rows:
        st = str(r.get("output_status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1

    all_strict_zero_tools = all(
        bool(r.get("tool_audit", {}).get("strict_zero_tools_verified", False))
        for r in ordered_rows
        if not r.get("transport_error")
    )
    all_zero_non_read_tools = all(
        bool(r.get("tool_audit", {}).get("zero_non_read_tools_verified", False))
        for r in ordered_rows
        if not r.get("transport_error")
    )
    total_tool_uses = sum(int(r.get("tool_audit", {}).get("tool_use_count", 0) or 0) for r in ordered_rows)
    total_transport_retries = sum(int(r.get("transport_retries", 0) or 0) for r in ordered_rows)
    total_transport_errors = sum(1 for r in ordered_rows if r.get("transport_error"))
    resolved_models = sorted({str(r["resolved_model"]) for r in ordered_rows if r.get("resolved_model")})

    metrics["telemetry"] = {
        "n_samples": len(ordered_rows),
        "new_calls_this_invocation": new_calls,
        "resolved_models": resolved_models,
        "mean_ms_per_page": round(float(np.mean(wall_ms_arr)), 2) if wall_ms_arr else None,
        "median_ms_per_page": round(float(np.median(wall_ms_arr)), 2) if wall_ms_arr else None,
        "p95_ms_per_page": round(float(np.percentile(wall_ms_arr, 95)), 2) if wall_ms_arr else None,
        "mean_api_ms_per_page": round(float(np.mean(api_ms_arr)), 2) if api_ms_arr else None,
        "total_cost_usd_list_basis": round(float(np.sum(cost_arr)), 6) if cost_arr else None,
        "mean_cost_usd_per_page_list_basis": round(float(np.mean(cost_arr)), 6) if cost_arr else None,
        "total_runtime_sec": round(float(runtime_sec), 2),
        "output_status_counts": status_counts,
        "total_transport_retries": total_transport_retries,
        "total_transport_errors": total_transport_errors,
        "tool_lock_audit": {
            "total_tool_uses_across_run": total_tool_uses,
            "all_docs_strict_zero_tools_verified": all_strict_zero_tools,
            "all_docs_zero_non_read_tools_verified": all_zero_non_read_tools,
        },
    }

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "run_id": run_id,
        "stage": "eval_frontier",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": get_git_commit(),
        "backend": backend.describe(),
        "resolved_models": resolved_models,
        "split_path": str(split_path),
        "split_sha256": file_sha256(split_path),
        "n_docs_evaluated": len(gt_records),
        "doc_ids_if_subset": [str(r["doc_id"]) for r in gt_records] if len(gt_records) <= 20 else None,
        "use_degraded_images": bool(use_degraded),
        "few_shot_text": int(few_shot_text) if few_shot_images == 0 else 0,
        "few_shot_images": int(few_shot_images),
        "example_doc_ids": [e["doc_id"] for e in (image_examples or text_examples)],
        "prompt_fingerprint_sha256": prompt_fp,
        "zero_silent_retries_on_broken_outputs": True,
        "max_transport_retries": int(max_transport_retries),
        "resolution_cap": f"{MAX_LONG_EDGE}x{MAX_SHORT_EDGE}",
        "patch_align": PATCH_ALIGN,
        "runtime_sec": round(float(runtime_sec), 2),
        "tool_lock_audit": metrics["telemetry"]["tool_lock_audit"],
        "artifacts": {
            "predictions": str(preds_path),
            "metrics": str(metrics_path),
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        scorecard.format_metrics_summary(
            metrics,
            title=f"FRONTIER EVAL: {run_id} ({backend.backend_name}, img_shots={few_shot_images})",
        )
    )
    print(
        f"Telemetry           : mean={metrics['telemetry']['mean_ms_per_page']} ms/page "
        f"(api={metrics['telemetry']['mean_api_ms_per_page']} ms) | "
        f"tools_used={total_tool_uses} (strict_zero={all_strict_zero_tools}) | "
        f"transport_retries={total_transport_retries} | statuses={status_counts}"
    )

    if print_detail or len(gt_records) == 1:
        for rec, row in zip(gt_records, ordered_rows):
            print("\n--- SINGLE-DOC VERIFICATION DETAIL ---")
            print(f"doc_id              : {rec['doc_id']} ({rec['image_path']}, {row['image_width']}x{row['image_height']})")
            print(f"resolved_model      : {row['resolved_model']}")
            print(f"cli_command         : {' '.join(backend.describe().get('tool_lock_flags', []))}")
            print(f"tool_audit          : {json.dumps(row['tool_audit'])}")
            print(f"latency_ms          : wall={row['wall_ms']} ms | api={row['api_ms']} ms | turns={row['num_turns']}")
            print(f"output_status       : {row['output_status']} (parse_error={row['parse_error']})")
            print(f"ground_truth_json   : {rec['target_direct_json']}")
            print(f"raw_prediction      : {row['prediction']}")
            print("--- END DETAIL ---\n")

    return metrics


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 4/5: Strict Single-Pass Tool-Locked Frontier Eval Harness."
    )
    p.add_argument(
        "--backend",
        choices=("claude-cli", "cursor-cli", "direct-api-anthropic", "direct-api-google"),
        default="claude-cli",
        help="Frontier execution backend (direct-api-* are Phase-2 camera-ready stubs).",
    )
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Explicit model pin. For --backend claude-cli, defaults to "
            f"{DEFAULT_CLAUDE_CLI_MODEL!r} to prevent Enterprise auto-routing mid-run."
        ),
    )
    p.add_argument(
        "--effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Optional Claude Code --effort level.",
    )
    p.add_argument(
        "--input-mode",
        choices=("stream-json", "read-fallback"),
        default="stream-json",
        help="Claude Code image delivery: direct base64 via stream-json with --tools '' (preferred) or Read-only fallback.",
    )
    p.add_argument("--split", type=pathlib.Path, default=REPO_ROOT / "data/splits/val.json")
    p.add_argument("--train-split", type=pathlib.Path, default=REPO_ROOT / "data/splits/train.json")
    p.add_argument(
        "--use-degraded",
        "--use-degraded-images",
        dest="use_degraded",
        action="store_true",
        help="Evaluate degraded PNGs via `degraded_image_path` (data/images_degraded/).",
    )
    p.add_argument(
        "--few-shot-text",
        type=int,
        default=2,
        help="Number of text-only JSON examples from train.json when --few-shot-images=0 (default: 2).",
    )
    p.add_argument(
        "--few-shot-images",
        type=int,
        default=0,
        choices=(0, 1, 2),
        help="Number of train.json document images + JSON outputs to include as multimodal examples.",
    )
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--doc-index", type=int, default=None, help="Run on a single split index (0-based).")
    p.add_argument("--doc-id", type=str, default=None, help="Run on a single doc_id.")
    p.add_argument("--run-id", type=str, default="frontier_eval")
    p.add_argument("--output-dir", type=pathlib.Path, default=None)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed doc_ids in outputs/<run_id>/predictions.jsonl and append remaining.",
    )
    p.add_argument("--max-transport-retries", type=int, default=3)
    p.add_argument("--timeout-sec", type=int, default=120)
    p.add_argument("--sleep-between-sec", type=float, default=0.0)
    p.add_argument("--print-detail", action="store_true")
    p.add_argument(
        "--direct-api-json-schema",
        action="store_true",
        help="Phase-2 DirectAPIBackend option: enable native json_schema structured output.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args(argv)

    if args.backend == "claude-cli":
        backend: FrontierBackend = ClaudeCodeCLIBackend(
            model=args.model or DEFAULT_CLAUDE_CLI_MODEL,
            effort=args.effort,
            input_mode=args.input_mode,
            timeout_sec=args.timeout_sec,
        )
    elif args.backend == "cursor-cli":
        backend = CursorCLIBackend(model=args.model, timeout_sec=args.timeout_sec)
    elif args.backend == "direct-api-anthropic":
        backend = DirectAPIBackend(
            provider="anthropic",
            model=args.model or "claude-sonnet-4-5",
            temperature=0.0,
            use_json_schema=args.direct_api_json_schema,
        )
    elif args.backend == "direct-api-google":
        backend = DirectAPIBackend(
            provider="google-genai",
            model=args.model or "gemini-2.5-pro",
            temperature=0.0,
            use_json_schema=args.direct_api_json_schema,
        )
    else:
        raise ValueError(f"Unknown backend: {args.backend}")

    out_dir = args.output_dir or (REPO_ROOT / "outputs" / args.run_id)
    evaluate_frontier_split(
        backend=backend,
        split_path=args.split,
        train_split_path=args.train_split,
        output_dir=out_dir,
        run_id=args.run_id,
        use_degraded=args.use_degraded,
        few_shot_text=args.few_shot_text,
        few_shot_images=args.few_shot_images,
        max_samples=args.max_samples,
        doc_index=args.doc_index,
        doc_id_filter=args.doc_id,
        resume=args.resume,
        max_transport_retries=args.max_transport_retries,
        sleep_between_sec=args.sleep_between_sec,
        print_detail=args.print_detail,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
