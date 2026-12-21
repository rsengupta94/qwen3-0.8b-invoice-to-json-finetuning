#!/usr/bin/env python3
"""Shared prompts, chat formatting, and strict JSON schema for Stage 3+.

Guarantees byte-identical `[MODE: DIRECT]` prompt strings and schema rules
between local training (`scripts/03_train_mlx.py`) and local evaluation
(`scripts/04_eval_local.py`).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

# ---------------------------------------------------------------------------
# Locked Schema Constants (Exact Fixed Key Order)
# ---------------------------------------------------------------------------
HEADER_KEYS: tuple[str, ...] = (
    "vendor_name",
    "customer_name",
    "invoice_number",
    "date_issue",
    "date_due",
    "payment_terms",
    "customer_id",
    "currency",
    "amount_total_net",
    "amount_total_tax",
    "amount_total_gross",
    "amount_due",
)
TOP_LEVEL_KEYS: tuple[str, ...] = HEADER_KEYS + ("line_items",)
LINE_ITEM_KEYS: tuple[str, ...] = (
    "description",
    "quantity",
    "unit_price",
    "amount",
)
GROUNDED_LINE_ITEM_KEYS: tuple[str, ...] = ("row_box",) + LINE_ITEM_KEYS

# ---------------------------------------------------------------------------
# Concise Deterministic Schema Prompts (~160–210 tokens for DIRECT)
# ---------------------------------------------------------------------------
PROMPT_DIRECT: str = (
    "[MODE: DIRECT]\n"
    "Extract fields from this single-page business document image into a single-line compact JSON object "
    "(no indentation, no markdown code fences) with these exact keys in order:\n"
    "vendor_name, customer_name, invoice_number, date_issue, date_due, payment_terms, customer_id, "
    "currency, amount_total_net, amount_total_tax, amount_total_gross, amount_due, line_items.\n"
    "Each element of line_items must be an object with exact keys in order: "
    "description, quantity, unit_price, amount (prefer gross over net if both appear on a row).\n"
    "Rules:\n"
    "- Copy text verbatim as printed (replace internal line breaks with a single space).\n"
    "- Use explicit null for any missing or unreadable field; never guess or compute values.\n"
    "- Sort line_items top-to-bottom as printed; output [] when no line items exist.\n"
    "- Output only the compact JSON object."
)

PROMPT_GROUNDED: str = (
    "[MODE: GROUNDED]\n"
    "Extract fields and normalized [0,1000] integer bounding boxes from this single-page business document image "
    "into a single-line compact JSON object (no indentation, no markdown code fences) with these exact keys in order:\n"
    "vendor_name, customer_name, invoice_number, date_issue, date_due, payment_terms, customer_id, "
    "currency, amount_total_net, amount_total_tax, amount_total_gross, amount_due, line_items.\n"
    "For every non-null field, output {\"box\":[x0,y0,x1,y1],\"val\":\"<verbatim_text>\"}; use null when missing.\n"
    "Each element of line_items must have exact keys in order: "
    "row_box ([x0,y0,x1,y1] spanning the row), description, quantity, unit_price, amount "
    "(prefer gross over net if both appear on a row).\n"
    "Rules:\n"
    "- Copy text verbatim as printed (replace internal line breaks with a single space).\n"
    "- Never guess or compute missing values.\n"
    "- Sort line_items top-to-bottom as printed; output [] when no line items exist.\n"
    "- Output only the compact JSON object."
)


def get_prompt(mode: str) -> str:
    """Return the locked prompt text for 'direct' or 'grounded'."""
    key = mode.strip().lower()
    if key == "direct":
        return PROMPT_DIRECT
    if key == "grounded":
        return PROMPT_GROUNDED
    raise ValueError(f"Unsupported prompt mode: {mode!r} (expected 'direct' or 'grounded')")


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Strict JSON Schema for Compact-JSON `llguidance` Constrained Decoding
# ---------------------------------------------------------------------------
_NULLABLE_STRING: dict[str, Any] = {"type": ["string", "null"]}

STRICT_DIRECT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "vendor_name": _NULLABLE_STRING,
        "customer_name": _NULLABLE_STRING,
        "invoice_number": _NULLABLE_STRING,
        "date_issue": _NULLABLE_STRING,
        "date_due": _NULLABLE_STRING,
        "payment_terms": _NULLABLE_STRING,
        "customer_id": _NULLABLE_STRING,
        "currency": _NULLABLE_STRING,
        "amount_total_net": _NULLABLE_STRING,
        "amount_total_tax": _NULLABLE_STRING,
        "amount_total_gross": _NULLABLE_STRING,
        "amount_due": _NULLABLE_STRING,
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": _NULLABLE_STRING,
                    "quantity": _NULLABLE_STRING,
                    "unit_price": _NULLABLE_STRING,
                    "amount": _NULLABLE_STRING,
                },
                "required": list(LINE_ITEM_KEYS),
                "additionalProperties": False,
            },
        },
    },
    "required": list(TOP_LEVEL_KEYS),
    "additionalProperties": False,
}


def compile_compact_direct_grammar() -> str:
    """Compile the strict 12+4 schema into an llguidance compact-JSON grammar."""
    import llguidance as llg

    compiler = llg.JsonCompiler(separators=(",", ":"), whitespace_pattern="")
    return compiler.compile(json.dumps(STRICT_DIRECT_JSON_SCHEMA, separators=(",", ":")))


# ---------------------------------------------------------------------------
# Chat Message & Template Builders (Thinking OFF Strictly Enforced)
# ---------------------------------------------------------------------------
def build_single_turn_messages(mode: str = "direct") -> list[dict[str, Any]]:
    """Build a single-image user turn for 0-shot inference or training prompt prefix."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": get_prompt(mode)},
            ],
        }
    ]


def build_few_shot_messages(
    examples: list[dict[str, Any]],
    mode: str = "direct",
) -> list[dict[str, Any]]:
    """Build a multi-turn few-shot conversation ending with the target image user turn.

    Each entry in `examples` must provide `target_direct_json` (or `target_direct`)
    and corresponds 1-to-1 with an image passed BEFORE the query image.
    """
    prompt_text = get_prompt(mode)
    messages: list[dict[str, Any]] = []
    for ex in examples:
        ans = ex.get("target_direct_json")
        if ans is None:
            ans = json.dumps(ex["target_direct"], ensure_ascii=False, separators=(",", ":"))
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        )
        messages.append({"role": "assistant", "content": ans})

    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    )
    return messages


def format_chat_prompt(processor: Any, messages: list[dict[str, Any]]) -> str:
    """Apply Qwen3.5 chat template with `enable_thinking=False` and generation prompt."""
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
