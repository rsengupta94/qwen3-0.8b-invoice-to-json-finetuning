#!/usr/bin/env python3
"""Stage 2: Deterministic Evaluation Scorecard for Local Invoice-to-JSON Extraction.

Implements `Implementation_plan.md` (v2.2) strictly as both a clean importable
module (for `04_eval_local.py`, `05_eval_frontier.py`, and `tests/test_scorecard.py`)
and a standalone CLI tool.

Zero LLM judges — 100% deterministic Python.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import unicodedata
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# Locked Schema Constants & DocILE Class Mappings
# ---------------------------------------------------------------------------
HEADER_FIELD_MAP: list[tuple[str, str]] = [
    ("vendor_name", "vendor_name"),
    ("customer_name", "customer_billing_name"),
    ("invoice_number", "document_id"),
    ("date_issue", "date_issue"),
    ("date_due", "date_due"),
    ("payment_terms", "payment_terms"),
    ("customer_id", "customer_id"),
    ("currency", "currency_code_amount_due"),
    ("amount_total_net", "amount_total_net"),
    ("amount_total_tax", "amount_total_tax"),
    ("amount_total_gross", "amount_total_gross"),
    ("amount_due", "amount_due"),
]
HEADER_KEYS: list[str] = [k for k, _ in HEADER_FIELD_MAP]
HEADER_KEY_SET: frozenset[str] = frozenset(HEADER_KEYS)
TOP_LEVEL_KEYS: list[str] = HEADER_KEYS + ["line_items"]
TOP_LEVEL_KEY_SET: frozenset[str] = frozenset(TOP_LEVEL_KEYS)

LINE_ITEM_KEYS: list[str] = ["description", "quantity", "unit_price", "amount"]
LINE_ITEM_KEY_SET: frozenset[str] = frozenset(LINE_ITEM_KEYS)

DOCILE_KILE_MAP: dict[str, str] = dict(HEADER_FIELD_MAP)
DOCILE_LIR_MAP: dict[str, str] = {
    "description": "line_item_description",
    "quantity": "line_item_quantity",
    "unit_price": "line_item_unit_price_gross_or_net",
    "amount": "line_item_amount_gross_or_net",
}

MONEY_FIELDS: frozenset[str] = frozenset(
    {
        "amount_total_net",
        "amount_total_tax",
        "amount_total_gross",
        "amount_due",
        "unit_price",
        "amount",
    }
)
QUANTITY_FIELDS: frozenset[str] = frozenset({"quantity"})
CURRENCY_FIELDS: frozenset[str] = frozenset({"currency"})
DATE_FIELDS: frozenset[str] = frozenset({"date_issue", "date_due"})
ID_FIELDS: frozenset[str] = frozenset({"invoice_number", "customer_id"})
FREETEXT_FIELDS: frozenset[str] = frozenset(
    {"vendor_name", "customer_name", "payment_terms", "description"}
)
FREETEXT_HEADER_KEYS: tuple[str, ...] = ("vendor_name", "customer_name", "payment_terms")

ANLS_THRESHOLD: float = 0.50
DEFAULT_BOOTSTRAP_RESAMPLES: int = 10_000
DEFAULT_BOOTSTRAP_SEED: int = 42
LOCKED_WIN_MIN_DIFF: float = 0.02  # +2.0 percentage points on All-Slot Micro F1

SLICE_DIMENSIONS: tuple[str, ...] = (
    "source",
    "document_type",
    "line_item_bucket",
    "orientation",
)

MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

CURRENCY_SYMBOL_MAP: dict[str, str] = {
    "$": "USD",
    "US$": "USD",
    "USD$": "USD",
    "U.S.$": "USD",
    "U.S.D": "USD",
    "USD": "USD",
    "US": "USD",
    "DOLLAR": "USD",
    "DOLLARS": "USD",
    "USDOLLAR": "USD",
    "USDOLLARS": "USD",
    "€": "EUR",
    "EUR": "EUR",
    "EURO": "EUR",
    "EUROS": "EUR",
    "£": "GBP",
    "GBP": "GBP",
    "POUND": "GBP",
    "POUNDS": "GBP",
    "STERLING": "GBP",
    "¥": "JPY",
    "JPY": "JPY",
    "YEN": "JPY",
    "CHF": "CHF",
    "SFR": "CHF",
    "SWISSFRANC": "CHF",
    "CAD": "CAD",
    "C$": "CAD",
    "CA$": "CAD",
    "CAN$": "CAD",
    "AUD": "AUD",
    "A$": "AUD",
    "AU$": "AUD",
    "NZD": "NZD",
    "NZ$": "NZD",
    "SGD": "SGD",
    "S$": "SGD",
    "HKD": "HKD",
    "HK$": "HKD",
    "₹": "INR",
    "RS": "INR",
    "INR": "INR",
    "RUPEE": "INR",
    "RUPEES": "INR",
    "₩": "KRW",
    "KRW": "KRW",
    "CNY": "CNY",
    "RMB": "CNY",
    "CN¥": "CNY",
    "NOK": "NOK",
    "SEK": "SEK",
    "DKK": "DKK",
    "DEM": "DEM",
    "MXN": "MXN",
    "BRL": "BRL",
    "ZAR": "ZAR",
    "PLN": "PLN",
    "CZK": "CZK",
}

# Precompiled regexes for speed and determinism
_RE_PREFIXED_CURR_SYMBOLS = re.compile(
    r"(?<![a-zA-Z])(?:U\.S\.|USD|US|CA|CAN|AU|NZ|HK|CN|[SCAN])\s*[$¥]",
    flags=re.IGNORECASE,
)
_RE_STANDALONE_ISO_CURR = re.compile(
    r"\b(?:USD|EUR|GBP|JPY|CHF|CAD|AUD|INR|NOK|SEK|DKK|DEM|SGD|NZD|HKD|CNY|RMB|MXN|BRL|ZAR|PLN|CZK|KRW|US|SFR|YEN|EURO|EUROS|DOLLAR|DOLLARS)\b",
    flags=re.IGNORECASE,
)
_RE_SINGLE_CURR_SYMBOLS = re.compile(r"[$€£¥₹₩₽]")
_RE_UNSIGNED_DECIMAL = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)")
_RE_SIGNED_DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")

_RE_DATE_ISO = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
_RE_DATE_MON_DAY_YR = re.compile(
    r"([a-z]+)\.?(?:[\s\-/]+|(?=\d))(\d{1,2})(?:st|nd|rd|th)?[\s\-/.,]+(\d{2}|\d{4})"
)
_RE_DATE_DAY_MON_YR = re.compile(
    r"(\d{1,2})(?:st|nd|rd|th)?(?:[\s\-/.]+|(?=[a-z]))([a-z]+)\.?(?:[\s\-/.,]+|(?=\d))(\d{2}|\d{4})"
)
_RE_DATE_YR_MON_DAY = re.compile(
    r"(\d{4})[\s\-/.]+([a-z]+)\.?[\s\-/.]+(\d{1,2})(?:st|nd|rd|th)?"
)
_RE_DATE_NUMERIC = re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2}|\d{4})")


# ---------------------------------------------------------------------------
# 1. Canonical Field Normalization (Identical for GT and Predictions)
# ---------------------------------------------------------------------------
def _strip_combining_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _format_decimal(d: Decimal) -> str:
    if d == 0:
        return "0"
    norm = d.normalize()
    s = format(norm, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s if s and s != "-0" else "0"


def canonicalize_money(val: str | None) -> str | None:
    """Normalize money strings numerically.

    Strips currency symbols, standalone currency labels, and commas; converts
    trailing minus (`125.00-`) and accounting parentheses (`(125.00)`, `($125.00)`,
    `$(125.00)`) to `-125`; normalizes numeric values so `"$2,652.50"`,
    `"2,652.50"`, and `"2652.5"` all yield `"2652.5"`.
    """
    if val is None:
        return None
    s = _strip_combining_marks(str(val)).strip()
    if not s:
        return ""

    # Strip multi-char prefixed symbols (e.g. US$, S$, C$), single symbols, and standalone ISO codes
    s = _RE_PREFIXED_CURR_SYMBOLS.sub("", s)
    s = _RE_SINGLE_CURR_SYMBOLS.sub("", s)
    s = _RE_STANDALONE_ISO_CURR.sub("", s)
    s = s.strip()

    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = not neg
        s = s[1:-1].strip()
    if s.endswith("-") and not s.startswith("-"):
        neg = not neg
        s = s[:-1].strip()

    s = s.replace(",", "")
    s = re.sub(r"\s+", "", s)

    if s.startswith("-"):
        neg = not neg
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]

    if _RE_UNSIGNED_DECIMAL.fullmatch(s):
        try:
            d = Decimal(s)
            if neg and d != 0:
                d = -d
            return _format_decimal(d)
        except (InvalidOperation, ValueError):
            pass

    return re.sub(r"\s+", " ", str(val).strip().lower())


def canonicalize_quantity(val: str | None) -> str | None:
    """Normalize quantity numerically when numeric; fallback to normalized string."""
    if val is None:
        return None
    s = re.sub(r"[,\s]+", "", str(val).strip())
    if _RE_SIGNED_DECIMAL.fullmatch(s):
        try:
            d = Decimal(s)
            return _format_decimal(d)
        except (InvalidOperation, ValueError):
            pass
    return re.sub(r"\s+", " ", str(val).strip().lower())


def canonicalize_currency(val: str | None) -> str | None:
    """Map standard currency symbols/variants to canonical ISO codes."""
    if val is None:
        return None
    cleaned = _strip_combining_marks(str(val)).strip().upper()
    compact = re.sub(r"\s+", "", cleaned)
    # Strip trailing period on abbreviations/OCR artifacts like "$." or "USD."
    compact_nodot = compact.rstrip(".")
    if compact in CURRENCY_SYMBOL_MAP:
        return CURRENCY_SYMBOL_MAP[compact]
    if compact_nodot in CURRENCY_SYMBOL_MAP:
        return CURRENCY_SYMBOL_MAP[compact_nodot]
    return compact_nodot if compact_nodot else compact


def _expand_year(y_str: str) -> int:
    y = int(y_str)
    if len(y_str) == 2:
        return 1900 + y if y >= 50 else 2000 + y
    return y


def _valid_ymd(y: int, m: int, d: int) -> bool:
    if not (1900 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31):
        return False
    leap = (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))
    max_days = (0, 31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    return d <= max_days[m]


def _parse_date_structure(val: str) -> tuple[str, Any]:
    """Parse a date string into a structured representation.

    Returns one of:
    - `("iso", "YYYY-MM-DD")` for unambiguous dates
    - `("ambiguous", (a, b, year, frozenset_valid_isos))` for ambiguous numeric dates
      where `1 <= a <= 12`, `1 <= b <= 12`, `a != b`
    - `("text", normalized_lowercase_str)` for unparseable / partial dates
    """
    low = re.sub(r"\s+", " ", str(val).strip().lower())

    # 1. ISO YYYY-MM-DD / YYYY/MM/DD / YYYY.MM.DD
    m = _RE_DATE_ISO.fullmatch(low)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid_ymd(y, mo, d):
            return ("iso", f"{y:04d}-{mo:02d}-{d:02d}")

    # 2. Month name first: "January 28, 1999", "June 7,1999", "JUN25/99", "April 3rd, 2000"
    m = _RE_DATE_MON_DAY_YR.fullmatch(low)
    if m and m.group(1) in MONTH_MAP:
        mo, d, y = MONTH_MAP[m.group(1)], int(m.group(2)), _expand_year(m.group(3))
        if _valid_ymd(y, mo, d):
            return ("iso", f"{y:04d}-{mo:02d}-{d:02d}")

    # 3. Day first + month name: "28-Jan-1999", "17-FEB-00", "28 January 1999"
    m = _RE_DATE_DAY_MON_YR.fullmatch(low)
    if m and m.group(2) in MONTH_MAP:
        d, mo, y = int(m.group(1)), MONTH_MAP[m.group(2)], _expand_year(m.group(3))
        if _valid_ymd(y, mo, d):
            return ("iso", f"{y:04d}-{mo:02d}-{d:02d}")

    # 4. Year first + month name: "2021-Mar-04"
    m = _RE_DATE_YR_MON_DAY.fullmatch(low)
    if m and m.group(2) in MONTH_MAP:
        y, mo, d = int(m.group(1)), MONTH_MAP[m.group(2)], int(m.group(3))
        if _valid_ymd(y, mo, d):
            return ("iso", f"{y:04d}-{mo:02d}-{d:02d}")

    # 5. Numeric A/B/Y, A-B-Y, A.B.Y
    m = _RE_DATE_NUMERIC.fullmatch(low)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), _expand_year(m.group(3))
        if a > 12 and _valid_ymd(y, b, a):
            return ("iso", f"{y:04d}-{b:02d}-{a:02d}")
        if b > 12 and _valid_ymd(y, a, b):
            return ("iso", f"{y:04d}-{a:02d}-{b:02d}")
        if a == b and _valid_ymd(y, a, b):
            return ("iso", f"{y:04d}-{a:02d}-{b:02d}")
        # Both <= 12 and a != b -> ambiguous unless only one interpretation is calendar-valid
        valid_isos: set[str] = set()
        if _valid_ymd(y, a, b):
            valid_isos.add(f"{y:04d}-{a:02d}-{b:02d}")
        if _valid_ymd(y, b, a):
            valid_isos.add(f"{y:04d}-{b:02d}-{a:02d}")
        if len(valid_isos) == 1:
            return ("iso", next(iter(valid_isos)))
        if len(valid_isos) == 2:
            return ("ambiguous", (a, b, y, frozenset(valid_isos)))

    return ("text", low)


def canonicalize_date(val: str | None) -> str | None:
    """Parse unambiguous dates into `YYYY-MM-DD`; fallback to normalized text if ambiguous."""
    if val is None:
        return None
    kind, payload = _parse_date_structure(val)
    if kind == "iso":
        return str(payload)
    return re.sub(r"\s+", " ", str(val).strip().lower())


def dates_match(pred_raw: str, gt_raw: str) -> bool:
    """Compare predicted date against ground-truth raw date without false cross-locale matches.

    Rules:
    - Unambiguous GT (`YYYY-MM-DD`): prediction must also resolve unambiguously to the
      exact same `YYYY-MM-DD` (so an ambiguous swapped numeric pred like `04/03/2021`
      cannot falsely match `March 4, 2021`).
    - Ambiguous numeric GT (e.g., `03/04/2021` -> tuple `(3, 4, 2021)` with valid
      interpretations `{2021-03-04, 2021-04-03}`):
        * Ambiguous numeric pred matches ONLY if it has the exact same ordered tuple
          `(3, 4, 2021)` (so `3/4/21` or `03-04-2021` matches, while `04/03/2021` does NOT).
        * Unambiguous pred matches if its `YYYY-MM-DD` is one of GT's valid interpretations
          (consistent with GT raw string when locale is undetermined).
    - Fallback text dates match on normalized lowercase text equality.
    """
    p_kind, p_val = _parse_date_structure(pred_raw)
    g_kind, g_val = _parse_date_structure(gt_raw)

    if g_kind == "iso":
        return p_kind == "iso" and p_val == g_val

    if g_kind == "ambiguous":
        ga, gb, gy, g_isos = g_val
        if p_kind == "ambiguous":
            pa, pb, py, _ = p_val
            return (pa, pb, py) == (ga, gb, gy)
        if p_kind == "iso":
            return p_val in g_isos
        return False

    # Fallback text comparison
    return p_kind == "text" and p_val == g_val


def canonicalize_identifier(val: str | None) -> str | None:
    """Lowercase, strip outer whitespace and leading `#`, preserving hyphens, slashes, leading zeros."""
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val).strip().lower())
    s = re.sub(r"^#+\s*", "", s).strip()
    return s


def canonicalize_freetext(val: str | None) -> str | None:
    """Lowercase, collapse internal whitespace, trim outer whitespace and punctuation."""
    if val is None:
        return None
    collapsed = re.sub(r"\s+", " ", str(val).strip().lower())
    stripped = collapsed.strip(" \t\r\n.,;:-_|/\\()[]{}\"'`")
    return stripped if stripped else collapsed


def canonicalize_field(field_name: str, val: str | None) -> str | None:
    """Dispatch canonical normalizer by schema field name."""
    if val is None:
        return None
    if field_name in MONEY_FIELDS:
        return canonicalize_money(val)
    if field_name in QUANTITY_FIELDS:
        return canonicalize_quantity(val)
    if field_name in CURRENCY_FIELDS:
        return canonicalize_currency(val)
    if field_name in DATE_FIELDS:
        return canonicalize_date(val)
    if field_name in ID_FIELDS:
        return canonicalize_identifier(val)
    return canonicalize_freetext(val)


def field_values_match(field_name: str, pred_raw: str | None, gt_raw: str | None) -> bool:
    """Determine if a predicted raw value matches a ground-truth raw value for `field_name`."""
    if pred_raw is None or gt_raw is None:
        return pred_raw is None and gt_raw is None
    if field_name in DATE_FIELDS:
        return dates_match(pred_raw, gt_raw)
    return canonicalize_field(field_name, pred_raw) == canonicalize_field(field_name, gt_raw)


def matches_any_candidate(
    field_name: str, pred_raw: str | None, gt_candidates: list[str]
) -> bool:
    """Return True iff `pred_raw` matches any valid raw candidate in `gt_candidates`."""
    if pred_raw is None or not gt_candidates:
        return pred_raw is None and not gt_candidates
    return any(field_values_match(field_name, pred_raw, cand) for cand in gt_candidates)


def char_anls(
    pred_raw: str | None, gt_raw: str | None, threshold: float = ANLS_THRESHOLD
) -> float:
    """Character-level ANLS (Biten et al., ICDAR 2019) on canonicalized free-text strings."""
    if pred_raw is None or gt_raw is None:
        return 0.0
    p = canonicalize_freetext(pred_raw) or ""
    g = canonicalize_freetext(gt_raw) or ""
    if p == g:
        return 1.0
    max_len = max(len(p), len(g))
    if max_len == 0:
        return 1.0
    dist = Levenshtein.distance(p, g)
    sim = 1.0 - (dist / max_len)
    return sim if sim >= threshold else 0.0


def best_candidate_anls(
    pred_raw: str | None, gt_candidates: list[str], threshold: float = ANLS_THRESHOLD
) -> float:
    if pred_raw is None or not gt_candidates:
        return 0.0
    return max(char_anls(pred_raw, cand, threshold=threshold) for cand in gt_candidates)


# ---------------------------------------------------------------------------
# 2. JSON & Strict Schema Validation
# ---------------------------------------------------------------------------
def parse_and_validate_prediction(
    prediction: str | dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, bool, bool, bool, str | None]:
    """Parse and strictly validate a model prediction against the 12+4 schema.

    Returns:
        `(parsed_obj_or_None, json_valid, schema_valid, exact_key_order, error_reason)`
    """
    if prediction is None:
        return None, False, False, False, "missing_prediction"

    if isinstance(prediction, str):
        raw = prediction.strip()
        if not raw:
            return None, False, False, False, "empty_output"
        try:
            obj = json.loads(raw)
        except Exception as exc:
            return None, False, False, False, f"json_decode_error:{type(exc).__name__}"
        json_valid = True
    elif isinstance(prediction, dict):
        obj = prediction
        json_valid = True
    else:
        return None, False, False, False, f"unsupported_type:{type(prediction).__name__}"

    if not isinstance(obj, dict):
        return None, json_valid, False, False, "top_level_not_object"

    obj_keys = list(obj.keys())
    if set(obj_keys) != TOP_LEVEL_KEY_SET:
        missing = sorted(TOP_LEVEL_KEY_SET - set(obj_keys))
        extra = sorted(set(obj_keys) - TOP_LEVEL_KEY_SET)
        return None, json_valid, False, False, f"top_level_keys_mismatch:missing={missing},extra={extra}"

    exact_key_order = obj_keys == TOP_LEVEL_KEYS

    for hk in HEADER_KEYS:
        hv = obj[hk]
        if hv is not None and not isinstance(hv, str):
            return None, json_valid, False, False, f"header_bad_type:{hk}:{type(hv).__name__}"

    li = obj["line_items"]
    if not isinstance(li, list):
        return None, json_valid, False, False, f"line_items_not_list:{type(li).__name__}"

    for idx, row in enumerate(li):
        if not isinstance(row, dict):
            return None, json_valid, False, False, f"line_item_not_object:{idx}"
        r_keys = list(row.keys())
        if set(r_keys) != LINE_ITEM_KEY_SET:
            return None, json_valid, False, False, f"line_item_keys_mismatch:{idx}"
        if r_keys != LINE_ITEM_KEYS:
            exact_key_order = False
        for ck in LINE_ITEM_KEYS:
            cv = row[ck]
            if cv is not None and not isinstance(cv, str):
                return None, json_valid, False, False, f"line_item_bad_type:{idx}:{ck}:{type(cv).__name__}"

    return obj, json_valid, True, exact_key_order, None


# ---------------------------------------------------------------------------
# 3. Line-Item Alignment: Gated/Ungated Hungarian, Monotonic DP, Kendall's Tau
# ---------------------------------------------------------------------------
def _extract_gt_candidates(
    gt_record: dict[str, Any],
) -> tuple[dict[str, list[str]], list[dict[str, list[str]]]]:
    """Extract per-slot raw candidate lists from a ground-truth split record.

    Supports both full Stage 1 split records (with `target_direct` and
    `multi_box_candidates`) and minimal dict records containing only `target_direct`
    or raw target keys.
    """
    td = gt_record.get("target_direct", gt_record)
    mb = gt_record.get("multi_box_candidates") or {}
    mb_headers = mb.get("headers") or {}
    mb_lines = mb.get("line_items")

    header_cands: dict[str, list[str]] = {}
    for hk in HEADER_KEYS:
        val = td.get(hk)
        raw_list = list(mb_headers.get(hk, []))
        if val is None:
            header_cands[hk] = []
        else:
            if val not in raw_list:
                raw_list.insert(0, val)
            header_cands[hk] = raw_list

    gt_rows = td.get("line_items", [])
    line_cands: list[dict[str, list[str]]] = []
    for idx, row in enumerate(gt_rows):
        mb_row = mb_lines[idx] if (isinstance(mb_lines, list) and idx < len(mb_lines)) else {}
        rc: dict[str, list[str]] = {}
        for ck in LINE_ITEM_KEYS:
            val = row.get(ck)
            raw_list = list(mb_row.get(ck, [])) if isinstance(mb_row, dict) else []
            if val is None:
                rc[ck] = []
            else:
                if val not in raw_list:
                    raw_list.insert(0, val)
                rc[ck] = raw_list
        line_cands.append(rc)

    return header_cands, line_cands


def _build_row_pair_matrices(
    pred_rows: list[dict[str, str | None]],
    gt_row_cands: list[dict[str, list[str]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise `(exact_matches, desc_anls, passes_gate)` matrices of shape `(P, G)`.

    Spurious-Match Gate passes iff ANY of:
      (a) `>= 2` non-null cells match exactly, OR
      (b) `description` char-level ANLS `>= 0.50`, OR
      (c) GT row has only 1 non-null cell and that exact cell matches.
    """
    n_p = len(pred_rows)
    n_g = len(gt_row_cands)
    exact_mat = np.zeros((n_p, n_g), dtype=np.int32)
    anls_mat = np.zeros((n_p, n_g), dtype=np.float64)
    gate_mat = np.zeros((n_p, n_g), dtype=bool)

    gt_nonnull_counts = [
        sum(1 for ck in LINE_ITEM_KEYS if gt_row_cands[j][ck]) for j in range(n_g)
    ]

    for i in range(n_p):
        p_row = pred_rows[i]
        p_desc = p_row["description"]
        for j in range(n_g):
            g_row = gt_row_cands[j]
            em = 0
            for ck in LINE_ITEM_KEYS:
                pv = p_row[ck]
                gc = g_row[ck]
                if pv is not None and gc and matches_any_candidate(ck, pv, gc):
                    em += 1
            da = best_candidate_anls(p_desc, g_row["description"]) if (p_desc is not None and g_row["description"]) else 0.0
            exact_mat[i, j] = em
            anls_mat[i, j] = da
            gate_mat[i, j] = (
                (em >= 2)
                or (da >= ANLS_THRESHOLD)
                or (gt_nonnull_counts[j] == 1 and em == 1)
            )

    return exact_mat, anls_mat, gate_mat


def _score_row_assignment(
    pred_rows: list[dict[str, str | None]],
    gt_row_cands: list[dict[str, list[str]]],
    matched_pairs: list[tuple[int, int]],
) -> dict[str, Any]:
    """Compute exact cell-level TP/FP/FN, 3-way errors, and per-column stats for a row alignment."""
    matched_p = {i for i, _ in matched_pairs}
    matched_g = {j for _, j in matched_pairs}

    per_col: dict[str, dict[str, int]] = {
        ck: {"tp": 0, "fp": 0, "fn": 0, "omission": 0, "hallucination": 0, "wrong_value": 0}
        for ck in LINE_ITEM_KEYS
    }

    desc_anls_scores: list[float] = []

    # 1. Matched row pairs
    for i, j in matched_pairs:
        p_row = pred_rows[i]
        g_row = gt_row_cands[j]
        for ck in LINE_ITEM_KEYS:
            pv = p_row[ck]
            gc = g_row[ck]
            st = per_col[ck]
            if pv is None and not gc:
                continue
            elif pv is not None and not gc:
                st["fp"] += 1
                st["hallucination"] += 1
                if ck == "description":
                    desc_anls_scores.append(0.0)
            elif pv is None and gc:
                st["fn"] += 1
                st["omission"] += 1
                if ck == "description":
                    desc_anls_scores.append(0.0)
            else:
                if matches_any_candidate(ck, pv, gc):
                    st["tp"] += 1
                else:
                    st["fp"] += 1
                    st["fn"] += 1
                    st["wrong_value"] += 1
                if ck == "description":
                    desc_anls_scores.append(best_candidate_anls(pv, gc))

    # 2. Unmatched predicted rows -> all non-null cells are FP / Hallucinations
    for i, p_row in enumerate(pred_rows):
        if i in matched_p:
            continue
        for ck in LINE_ITEM_KEYS:
            if p_row[ck] is not None:
                per_col[ck]["fp"] += 1
                per_col[ck]["hallucination"] += 1
                if ck == "description":
                    desc_anls_scores.append(0.0)

    # 3. Unmatched ground-truth rows -> all non-null cells are FN / Omissions
    for j, g_row in enumerate(gt_row_cands):
        if j in matched_g:
            continue
        for ck in LINE_ITEM_KEYS:
            if g_row[ck]:
                per_col[ck]["fn"] += 1
                per_col[ck]["omission"] += 1
                if ck == "description":
                    desc_anls_scores.append(0.0)

    tp = sum(s["tp"] for s in per_col.values())
    fp = sum(s["fp"] for s in per_col.values())
    fn = sum(s["fn"] for s in per_col.values())
    omission = sum(s["omission"] for s in per_col.values())
    hallucination = sum(s["hallucination"] for s in per_col.values())
    wrong_value = sum(s["wrong_value"] for s in per_col.values())

    return {
        "matched_pairs": sorted(matched_pairs),
        "n_matched_rows": len(matched_pairs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "omission": omission,
        "hallucination": hallucination,
        "wrong_value": wrong_value,
        "per_col": per_col,
        "desc_anls_scores": desc_anls_scores,
    }


def match_line_items_hungarian(
    pred_rows: list[dict[str, str | None]],
    gt_row_cands: list[dict[str, list[str]]],
    gated: bool = True,
    pair_matrices: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Solve 1-to-1 optimal row alignment via `scipy.optimize.linear_sum_assignment`.

    When `gated=True`, enforces the Spurious-Match Gate so rejected pairs cannot
    block eligible pairs or earn partial credit. When `gated=False`, returns the
    ungated optimal Hungarian assignment for logging transparency.
    """
    n_p = len(pred_rows)
    n_g = len(gt_row_cands)
    if n_p == 0 or n_g == 0:
        out = _score_row_assignment(pred_rows, gt_row_cands, [])
        out["rejected_by_gate_rows"] = 0
        return out

    exact_mat, anls_mat, gate_mat = (
        pair_matrices
        if pair_matrices is not None
        else _build_row_pair_matrices(pred_rows, gt_row_cands)
    )

    denom_order = float(max(n_p, n_g, 1))
    i_idx = np.arange(n_p)[:, None]
    j_idx = np.arange(n_g)[None, :]
    order_tiebreak = 1e-5 * (np.abs(i_idx - j_idx) / denom_order)

    # Exact cell matches strictly dominate partial description ANLS (0.1 * anls <= 0.1 < 1.0).
    # Small order-preserving tie-breaker guarantees identical rows align in natural order.
    raw_score = exact_mat.astype(np.float64) + 0.1 * anls_mat + 1e-3 - order_tiebreak

    if gated:
        score_mat = np.where(gate_mat, raw_score, 0.0)
        row_ind, col_ind = linear_sum_assignment(-score_mat)
        matched_pairs = [
            (int(i), int(j)) for i, j in zip(row_ind, col_ind) if bool(gate_mat[i, j])
        ]
        # Count how many raw positive-overlap pairs were rejected relative to ungated
        raw_positive = (exact_mat > 0) | (anls_mat > 0.0)
        raw_score_ungated = np.where(raw_positive, raw_score, 0.0)
        u_r, u_c = linear_sum_assignment(-raw_score_ungated)
        rejected = sum(
            1 for i, j in zip(u_r, u_c) if bool(raw_positive[i, j]) and not bool(gate_mat[i, j])
        )
    else:
        raw_positive = (exact_mat > 0) | (anls_mat > 0.0)
        score_mat = np.where(raw_positive, raw_score, 0.0)
        row_ind, col_ind = linear_sum_assignment(-score_mat)
        matched_pairs = [
            (int(i), int(j)) for i, j in zip(row_ind, col_ind) if bool(raw_positive[i, j])
        ]
        rejected = 0

    out = _score_row_assignment(pred_rows, gt_row_cands, matched_pairs)
    out["rejected_by_gate_rows"] = rejected
    return out


def match_line_items_order_preserving(
    pred_rows: list[dict[str, str | None]],
    gt_row_cands: list[dict[str, list[str]]],
    pair_matrices: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Monotonic (order-preserving) DP row alignment subject to the Spurious-Match Gate."""
    n_p = len(pred_rows)
    n_g = len(gt_row_cands)
    if n_p == 0 or n_g == 0:
        return _score_row_assignment(pred_rows, gt_row_cands, [])

    exact_mat, anls_mat, gate_mat = (
        pair_matrices
        if pair_matrices is not None
        else _build_row_pair_matrices(pred_rows, gt_row_cands)
    )

    weight = np.where(gate_mat, exact_mat.astype(np.float64) + 0.1 * anls_mat + 1e-3, 0.0)

    # dp[i, j] = optimal monotonic alignment score for pred[:i] vs gt[:j]
    dp = np.zeros((n_p + 1, n_g + 1), dtype=np.float64)
    choice = np.zeros((n_p + 1, n_g + 1), dtype=np.int8)  # 0=up (skip p), 1=left (skip g), 2=diag (match)

    for i in range(1, n_p + 1):
        for j in range(1, n_g + 1):
            best = dp[i - 1, j]
            ch = 0
            if dp[i, j - 1] > best + 1e-12:
                best = dp[i, j - 1]
                ch = 1
            if gate_mat[i - 1, j - 1]:
                cand = dp[i - 1, j - 1] + weight[i - 1, j - 1]
                if cand > best + 1e-12:
                    best = cand
                    ch = 2
            dp[i, j] = best
            choice[i, j] = ch

    matched_pairs: list[tuple[int, int]] = []
    i, j = n_p, n_g
    while i > 0 and j > 0:
        ch = int(choice[i, j])
        if ch == 2:
            matched_pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif ch == 0:
            i -= 1
        else:
            j -= 1
    matched_pairs.reverse()

    return _score_row_assignment(pred_rows, gt_row_cands, matched_pairs)


def compute_row_kendall_tau(matched_pairs: list[tuple[int, int]]) -> float | None:
    """Compute exact Kendall's tau across matched row indices `(pred_idx, gt_idx)`.

    Returns `None` when fewer than 2 rows are matched.
    """
    m = len(matched_pairs)
    if m < 2:
        return None
    ordered = sorted(matched_pairs, key=lambda pair: pair[0])
    gt_indices = [j for _, j in ordered]
    concordant = 0
    discordant = 0
    for a in range(m):
        ja = gt_indices[a]
        for b in range(a + 1, m):
            jb = gt_indices[b]
            if ja < jb:
                concordant += 1
            elif ja > jb:
                discordant += 1
    denom = m * (m - 1) // 2
    return (concordant - discordant) / denom


# ---------------------------------------------------------------------------
# 4. Single-Document & Dataset Evaluation
# ---------------------------------------------------------------------------
def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    if tp == 0 and fp == 0 and fn == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def score_document(
    gt_record: dict[str, Any],
    prediction: str | dict[str, Any] | None,
) -> dict[str, Any]:
    """Score a single document deterministically against its ground-truth record."""
    doc_id = str(gt_record.get("doc_id", ""))
    meta = gt_record.get("metadata") or {}
    component_id = meta.get("component_id", gt_record.get("component_id", doc_id))

    header_cands, line_cands = _extract_gt_candidates(gt_record)
    n_gt_rows = len(line_cands)

    parsed, json_valid, schema_valid, exact_key_order, error_reason = parse_and_validate_prediction(
        prediction
    )

    per_header: dict[str, dict[str, int]] = {
        hk: {"tp": 0, "fp": 0, "fn": 0, "omission": 0, "hallucination": 0, "wrong_value": 0, "gt_null": 0, "null_halluc": 0}
        for hk in HEADER_KEYS
    }
    freetext_anls: dict[str, list[float]] = {k: [] for k in ("vendor_name", "customer_name", "payment_terms", "description")}

    if not schema_valid or parsed is None:
        # Invalid JSON or schema failure scores 0 on all fields for this document.
        for hk in HEADER_KEYS:
            gc = header_cands[hk]
            if not gc:
                per_header[hk]["gt_null"] = 1
            else:
                per_header[hk]["fn"] = 1
                per_header[hk]["omission"] = 1
                if hk in FREETEXT_HEADER_KEYS:
                    freetext_anls[hk].append(0.0)

        li_per_col: dict[str, dict[str, int]] = {
            ck: {"tp": 0, "fp": 0, "fn": 0, "omission": 0, "hallucination": 0, "wrong_value": 0}
            for ck in LINE_ITEM_KEYS
        }
        for g_row in line_cands:
            for ck in LINE_ITEM_KEYS:
                if g_row[ck]:
                    li_per_col[ck]["fn"] += 1
                    li_per_col[ck]["omission"] += 1
                    if ck == "description":
                        freetext_anls["description"].append(0.0)

        li_fn = sum(s["fn"] for s in li_per_col.values())
        empty_li_result = {
            "matched_pairs": [],
            "n_matched_rows": 0,
            "rejected_by_gate_rows": 0,
            "tp": 0,
            "fp": 0,
            "fn": li_fn,
            "omission": li_fn,
            "hallucination": 0,
            "wrong_value": 0,
            "per_col": li_per_col,
        }
        h_fn = sum(s["fn"] for s in per_header.values())
        h_nulls = sum(s["gt_null"] for s in per_header.values())
        return {
            "doc_id": doc_id,
            "component_id": component_id,
            "slices": {
                "source": str(meta.get("source", "unknown")),
                "document_type": str(meta.get("document_type", "unknown")),
                "line_item_bucket": str(meta.get("line_item_bucket", _infer_bucket(n_gt_rows))),
                "orientation": str(meta.get("orientation", "unknown")),
            },
            "json_valid": json_valid,
            "schema_valid": False,
            "exact_key_order": False,
            "error_reason": error_reason,
            "n_gt_rows": n_gt_rows,
            "n_pred_rows": 0,
            "header_tp": 0,
            "header_fp": 0,
            "header_fn": h_fn,
            "header_omission": h_fn,
            "header_hallucination": 0,
            "header_wrong_value": 0,
            "header_null_slots": h_nulls,
            "header_null_hallucinations": 0,
            "per_header": per_header,
            "li_gated": empty_li_result,
            "li_ungated": empty_li_result,
            "li_order_preserving": empty_li_result,
            "row_kendall_tau": None,
            "empty_table_gt": n_gt_rows == 0,
            "empty_table_exact": False,
            "empty_table_hallucinated": False,
            "header_exact_match": False,
            "document_exact_match": False,
            "document_exact_match_order_strict": False,
            "freetext_anls": freetext_anls,
        }

    # Schema-valid document: evaluate 12 header fields
    for hk in HEADER_KEYS:
        pv = parsed[hk]
        gc = header_cands[hk]
        st = per_header[hk]
        if not gc:
            st["gt_null"] = 1
            if pv is not None:
                st["fp"] = 1
                st["hallucination"] = 1
                st["null_halluc"] = 1
                if hk in FREETEXT_HEADER_KEYS:
                    freetext_anls[hk].append(0.0)
        else:
            if pv is None:
                st["fn"] = 1
                st["omission"] = 1
                if hk in FREETEXT_HEADER_KEYS:
                    freetext_anls[hk].append(0.0)
            else:
                if matches_any_candidate(hk, pv, gc):
                    st["tp"] = 1
                else:
                    st["fp"] = 1
                    st["fn"] = 1
                    st["wrong_value"] = 1
                if hk in FREETEXT_HEADER_KEYS:
                    freetext_anls[hk].append(best_candidate_anls(pv, gc))

    pred_rows: list[dict[str, str | None]] = parsed["line_items"]
    n_pred_rows = len(pred_rows)

    pair_matrices = _build_row_pair_matrices(pred_rows, line_cands) if (n_pred_rows > 0 and n_gt_rows > 0) else None
    li_gated = match_line_items_hungarian(pred_rows, line_cands, gated=True, pair_matrices=pair_matrices)
    li_ungated = match_line_items_hungarian(pred_rows, line_cands, gated=False, pair_matrices=pair_matrices)
    li_order = match_line_items_order_preserving(pred_rows, line_cands, pair_matrices=pair_matrices)
    tau = compute_row_kendall_tau(li_gated["matched_pairs"])
    freetext_anls["description"].extend(li_gated["desc_anls_scores"])

    h_tp = sum(s["tp"] for s in per_header.values())
    h_fp = sum(s["fp"] for s in per_header.values())
    h_fn = sum(s["fn"] for s in per_header.values())
    h_om = sum(s["omission"] for s in per_header.values())
    h_ha = sum(s["hallucination"] for s in per_header.values())
    h_wv = sum(s["wrong_value"] for s in per_header.values())
    h_nulls = sum(s["gt_null"] for s in per_header.values())
    h_null_halluc = sum(s["null_halluc"] for s in per_header.values())

    empty_table_gt = n_gt_rows == 0
    empty_table_exact = empty_table_gt and (n_pred_rows == 0)
    empty_table_hallucinated = empty_table_gt and (n_pred_rows > 0)

    header_em = (h_fp == 0) and (h_fn == 0)
    doc_em = (
        header_em
        and (li_gated["fp"] == 0)
        and (li_gated["fn"] == 0)
        and (n_pred_rows == n_gt_rows)
    )
    doc_em_order = (
        header_em
        and (li_order["fp"] == 0)
        and (li_order["fn"] == 0)
        and (n_pred_rows == n_gt_rows)
    )

    return {
        "doc_id": doc_id,
        "component_id": component_id,
        "slices": {
            "source": str(meta.get("source", "unknown")),
            "document_type": str(meta.get("document_type", "unknown")),
            "line_item_bucket": str(meta.get("line_item_bucket", _infer_bucket(n_gt_rows))),
            "orientation": str(meta.get("orientation", "unknown")),
        },
        "json_valid": json_valid,
        "schema_valid": True,
        "exact_key_order": exact_key_order,
        "error_reason": None,
        "n_gt_rows": n_gt_rows,
        "n_pred_rows": n_pred_rows,
        "header_tp": h_tp,
        "header_fp": h_fp,
        "header_fn": h_fn,
        "header_omission": h_om,
        "header_hallucination": h_ha,
        "header_wrong_value": h_wv,
        "header_null_slots": h_nulls,
        "header_null_hallucinations": h_null_halluc,
        "per_header": per_header,
        "li_gated": li_gated,
        "li_ungated": li_ungated,
        "li_order_preserving": li_order,
        "row_kendall_tau": tau,
        "empty_table_gt": empty_table_gt,
        "empty_table_exact": empty_table_exact,
        "empty_table_hallucinated": empty_table_hallucinated,
        "header_exact_match": header_em,
        "document_exact_match": doc_em,
        "document_exact_match_order_strict": doc_em_order,
        "freetext_anls": freetext_anls,
    }


def _infer_bucket(n_rows: int) -> str:
    if n_rows == 0:
        return "0"
    if n_rows <= 5:
        return "1-5"
    if n_rows <= 15:
        return "6-15"
    return ">15"


def _error_breakdown_dict(
    tp: int, omission: int, hallucination: int, wrong_value: int
) -> dict[str, Any]:
    gt_nonnull = tp + omission + wrong_value
    pred_nonnull = tp + hallucination + wrong_value
    total_errors = omission + hallucination + wrong_value
    total_events = tp + total_errors
    return {
        "omission": omission,
        "hallucination": hallucination,
        "wrong_value": wrong_value,
        "total_errors": total_errors,
        "gt_nonnull": gt_nonnull,
        "pred_nonnull": pred_nonnull,
        "omission_rate_of_gt": omission / gt_nonnull if gt_nonnull > 0 else 0.0,
        "wrong_value_rate_of_gt": wrong_value / gt_nonnull if gt_nonnull > 0 else 0.0,
        "hallucination_rate_of_pred": hallucination / pred_nonnull if pred_nonnull > 0 else 0.0,
        "omission_rate_of_events": omission / total_events if total_events > 0 else 0.0,
        "hallucination_rate_of_events": hallucination / total_events if total_events > 0 else 0.0,
        "wrong_value_rate_of_events": wrong_value / total_events if total_events > 0 else 0.0,
        "omission_share_of_errors": omission / total_errors if total_errors > 0 else 0.0,
        "hallucination_share_of_errors": hallucination / total_errors if total_errors > 0 else 0.0,
        "wrong_value_share_of_errors": wrong_value / total_errors if total_errors > 0 else 0.0,
    }


def aggregate_doc_results(
    doc_results: list[dict[str, Any]], compute_slices: bool = True
) -> dict[str, Any]:
    """Aggregate per-document score dicts into the full Stage 2 scorecard metrics dict."""
    n_docs = len(doc_results)
    if n_docs == 0:
        return {"n_docs": 0}

    n_json_valid = sum(1 for d in doc_results if d["json_valid"])
    n_schema_valid = sum(1 for d in doc_results if d["schema_valid"])
    n_exact_key_order = sum(1 for d in doc_results if d["exact_key_order"])

    # Header totals & per-field
    h_tp = sum(d["header_tp"] for d in doc_results)
    h_fp = sum(d["header_fp"] for d in doc_results)
    h_fn = sum(d["header_fn"] for d in doc_results)
    h_om = sum(d["header_omission"] for d in doc_results)
    h_ha = sum(d["header_hallucination"] for d in doc_results)
    h_wv = sum(d["header_wrong_value"] for d in doc_results)
    header_micro = _prf(h_tp, h_fp, h_fn)

    header_per_field: dict[str, dict[str, Any]] = {}
    for hk in HEADER_KEYS:
        tp = sum(d["per_header"][hk]["tp"] for d in doc_results)
        fp = sum(d["per_header"][hk]["fp"] for d in doc_results)
        fn = sum(d["per_header"][hk]["fn"] for d in doc_results)
        om = sum(d["per_header"][hk]["omission"] for d in doc_results)
        ha = sum(d["per_header"][hk]["hallucination"] for d in doc_results)
        wv = sum(d["per_header"][hk]["wrong_value"] for d in doc_results)
        st = _prf(tp, fp, fn)
        st.update(
            {
                "support": tp + fn,
                "omission": om,
                "hallucination": ha,
                "wrong_value": wv,
            }
        )
        header_per_field[hk] = st
    active_header_f1s = [v["f1"] for v in header_per_field.values() if v["support"] > 0 or v["fp"] > 0]
    header_macro_f1 = float(np.mean(active_header_f1s)) if active_header_f1s else 1.0

    # Line-item totals: Gated Hungarian, Ungated Hungarian, Order-Preserving DP
    li_g_tp = sum(d["li_gated"]["tp"] for d in doc_results)
    li_g_fp = sum(d["li_gated"]["fp"] for d in doc_results)
    li_g_fn = sum(d["li_gated"]["fn"] for d in doc_results)
    li_g_om = sum(d["li_gated"]["omission"] for d in doc_results)
    li_g_ha = sum(d["li_gated"]["hallucination"] for d in doc_results)
    li_g_wv = sum(d["li_gated"]["wrong_value"] for d in doc_results)
    li_gated_micro = _prf(li_g_tp, li_g_fp, li_g_fn)

    li_u_tp = sum(d["li_ungated"]["tp"] for d in doc_results)
    li_u_fp = sum(d["li_ungated"]["fp"] for d in doc_results)
    li_u_fn = sum(d["li_ungated"]["fn"] for d in doc_results)
    li_ungated_micro = _prf(li_u_tp, li_u_fp, li_u_fn)

    li_o_tp = sum(d["li_order_preserving"]["tp"] for d in doc_results)
    li_o_fp = sum(d["li_order_preserving"]["fp"] for d in doc_results)
    li_o_fn = sum(d["li_order_preserving"]["fn"] for d in doc_results)
    li_order_micro = _prf(li_o_tp, li_o_fp, li_o_fn)

    li_per_col: dict[str, dict[str, Any]] = {}
    for ck in LINE_ITEM_KEYS:
        tp = sum(d["li_gated"]["per_col"][ck]["tp"] for d in doc_results)
        fp = sum(d["li_gated"]["per_col"][ck]["fp"] for d in doc_results)
        fn = sum(d["li_gated"]["per_col"][ck]["fn"] for d in doc_results)
        om = sum(d["li_gated"]["per_col"][ck]["omission"] for d in doc_results)
        ha = sum(d["li_gated"]["per_col"][ck]["hallucination"] for d in doc_results)
        wv = sum(d["li_gated"]["per_col"][ck]["wrong_value"] for d in doc_results)
        st = _prf(tp, fp, fn)
        st.update({"support": tp + fn, "omission": om, "hallucination": ha, "wrong_value": wv})
        li_per_col[ck] = st
    active_li_f1s = [v["f1"] for v in li_per_col.values() if v["support"] > 0 or v["fp"] > 0]
    li_macro_f1 = float(np.mean(active_li_f1s)) if active_li_f1s else 1.0

    # Row-level counts & Kendall's tau
    total_gt_rows = sum(d["n_gt_rows"] for d in doc_results)
    total_pred_rows = sum(d["n_pred_rows"] for d in doc_results)
    matched_rows_gated = sum(d["li_gated"]["n_matched_rows"] for d in doc_results)
    matched_rows_ungated = sum(d["li_ungated"]["n_matched_rows"] for d in doc_results)
    matched_rows_order = sum(d["li_order_preserving"]["n_matched_rows"] for d in doc_results)
    rejected_by_gate_rows = sum(d["li_gated"]["rejected_by_gate_rows"] for d in doc_results)
    row_match_prf = _prf(
        matched_rows_gated,
        total_pred_rows - matched_rows_gated,
        total_gt_rows - matched_rows_gated,
    )

    taus = [d["row_kendall_tau"] for d in doc_results if d["row_kendall_tau"] is not None]
    mean_kendall_tau = float(np.mean(taus)) if taus else None
    perfect_order_rate = float(np.mean([t == 1.0 for t in taus])) if taus else None

    # Primary Headline Scores
    all_tp = h_tp + li_g_tp
    all_fp = h_fp + li_g_fp
    all_fn = h_fn + li_g_fn
    all_slot_micro = _prf(all_tp, all_fp, all_fn)
    balanced_macro_field_f1 = 0.5 * float(header_micro["f1"]) + 0.5 * float(li_gated_micro["f1"])

    # Official DocILE KILE & LIR Alignment Metrics
    docile_kile_per_class = {
        DOCILE_KILE_MAP[hk]: header_per_field[hk] for hk in HEADER_KEYS
    }
    docile_lir_per_class = {
        DOCILE_LIR_MAP[ck]: li_per_col[ck] for ck in LINE_ITEM_KEYS
    }
    docile_alignment = {
        "kile_micro": header_micro,
        "kile_macro_f1": header_macro_f1,
        "lir_micro_gated": li_gated_micro,
        "lir_micro_ungated": li_ungated_micro,
        "lir_macro_f1_gated": li_macro_f1,
        "kile_plus_lir_micro_f1": float(all_slot_micro["f1"]),
        "kile_per_class": docile_kile_per_class,
        "lir_per_class": docile_lir_per_class,
    }

    # Null Safety / Hallucination Rate & Empty-Table Accuracy
    header_null_slots = sum(d["header_null_slots"] for d in doc_results)
    header_null_halluc = sum(d["header_null_hallucinations"] for d in doc_results)
    header_null_halluc_rate = (
        header_null_halluc / header_null_slots if header_null_slots > 0 else 0.0
    )

    empty_table_docs = sum(1 for d in doc_results if d["empty_table_gt"])
    empty_table_exact = sum(1 for d in doc_results if d["empty_table_exact"])
    empty_table_halluc = sum(1 for d in doc_results if d["empty_table_hallucinated"])
    empty_table_accuracy = (
        empty_table_exact / empty_table_docs if empty_table_docs > 0 else None
    )
    empty_table_halluc_rate = (
        empty_table_halluc / empty_table_docs if empty_table_docs > 0 else 0.0
    )
    combined_null_denom = header_null_slots + empty_table_docs
    combined_null_halluc = header_null_halluc + empty_table_halluc
    combined_null_halluc_rate = (
        combined_null_halluc / combined_null_denom if combined_null_denom > 0 else 0.0
    )

    # Exact Match
    header_exact_match = sum(1 for d in doc_results if d["header_exact_match"]) / n_docs
    document_exact_match = sum(1 for d in doc_results if d["document_exact_match"]) / n_docs
    document_exact_match_order_strict = (
        sum(1 for d in doc_results if d["document_exact_match_order_strict"]) / n_docs
    )

    # Three-Way Error Breakdown
    error_breakdown = {
        "all_slots": _error_breakdown_dict(
            all_tp, h_om + li_g_om, h_ha + li_g_ha, h_wv + li_g_wv
        ),
        "headers": _error_breakdown_dict(h_tp, h_om, h_ha, h_wv),
        "line_items": _error_breakdown_dict(li_g_tp, li_g_om, li_g_ha, li_g_wv),
    }

    # Restricted ANLS (strictly on the 4 free-text fields)
    anls_per_field: dict[str, dict[str, Any]] = {}
    all_anls_vals: list[float] = []
    for fk in ("vendor_name", "customer_name", "payment_terms", "description"):
        vals = [v for d in doc_results for v in d["freetext_anls"][fk]]
        all_anls_vals.extend(vals)
        anls_per_field[fk] = {
            "anls": float(np.mean(vals)) if vals else None,
            "count": len(vals),
        }
    restricted_anls = {
        "overall": float(np.mean(all_anls_vals)) if all_anls_vals else None,
        "count": len(all_anls_vals),
        "per_field": anls_per_field,
    }

    # Slice breakdowns
    slices_out: dict[str, dict[str, Any]] = {}
    if compute_slices:
        for dim in SLICE_DIMENSIONS:
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for d in doc_results:
                grouped[d["slices"][dim]].append(d)
            dim_summary: dict[str, Any] = {}
            for key in sorted(grouped.keys()):
                sub = aggregate_doc_results(grouped[key], compute_slices=False)
                dim_summary[key] = {
                    "n_docs": sub["n_docs"],
                    "schema_valid_rate": sub["validity"]["schema_valid_rate"],
                    "all_slot_micro_f1": sub["headline"]["all_slot_micro_f1"],
                    "balanced_macro_field_f1": sub["headline"]["balanced_macro_field_f1"],
                    "header_field_f1": sub["header_metrics"]["micro"]["f1"],
                    "line_item_cell_f1": sub["line_item_metrics"]["gated_hungarian"]["f1"],
                    "order_preserving_line_item_f1": sub["line_item_metrics"]["order_preserving_dp"]["f1"],
                    "document_exact_match": sub["exact_match"]["document_exact_match"],
                    "combined_null_hallucination_rate": sub["null_safety"]["combined_null_hallucination_rate"],
                    "empty_table_accuracy": sub["null_safety"]["empty_table_accuracy"],
                    "restricted_anls": sub["restricted_anls"]["overall"],
                }
            slices_out[dim] = dim_summary

    return {
        "n_docs": n_docs,
        "n_components": len({d["component_id"] for d in doc_results}),
        "validity": {
            "json_valid_count": n_json_valid,
            "json_valid_rate": n_json_valid / n_docs,
            "schema_valid_count": n_schema_valid,
            "schema_valid_rate": n_schema_valid / n_docs,
            "exact_key_order_count": n_exact_key_order,
            "exact_key_order_rate": n_exact_key_order / n_docs,
        },
        "headline": {
            "all_slot_micro_precision": all_slot_micro["precision"],
            "all_slot_micro_recall": all_slot_micro["recall"],
            "all_slot_micro_f1": all_slot_micro["f1"],
            "all_slot_tp": all_slot_micro["tp"],
            "all_slot_fp": all_slot_micro["fp"],
            "all_slot_fn": all_slot_micro["fn"],
            "balanced_macro_field_f1": balanced_macro_field_f1,
        },
        "header_metrics": {
            "micro": header_micro,
            "macro_f1": header_macro_f1,
            "per_field": header_per_field,
        },
        "line_item_metrics": {
            "gated_hungarian": li_gated_micro,
            "ungated_hungarian": li_ungated_micro,
            "order_preserving_dp": li_order_micro,
            "macro_f1_gated": li_macro_f1,
            "per_column_gated": li_per_col,
            "row_counts": {
                "gt_rows": total_gt_rows,
                "pred_rows": total_pred_rows,
                "matched_rows_gated": matched_rows_gated,
                "matched_rows_ungated": matched_rows_ungated,
                "matched_rows_order_preserving": matched_rows_order,
                "rejected_by_gate_rows": rejected_by_gate_rows,
                "row_f1_gated": row_match_prf["f1"],
            },
            "row_order": {
                "mean_kendall_tau": mean_kendall_tau,
                "perfect_order_rate": perfect_order_rate,
                "n_docs_with_ge2_matched_rows": len(taus),
            },
        },
        "docile_alignment": docile_alignment,
        "null_safety": {
            "header_null_slots": header_null_slots,
            "header_null_hallucinations": header_null_halluc,
            "header_null_hallucination_rate": header_null_halluc_rate,
            "empty_table_docs": empty_table_docs,
            "empty_table_exact": empty_table_exact,
            "empty_table_accuracy": empty_table_accuracy,
            "empty_table_hallucinations": empty_table_halluc,
            "empty_table_hallucination_rate": empty_table_halluc_rate,
            "combined_null_slots": combined_null_denom,
            "combined_null_hallucinations": combined_null_halluc,
            "combined_null_hallucination_rate": combined_null_halluc_rate,
        },
        "exact_match": {
            "document_exact_match": document_exact_match,
            "document_exact_match_order_strict": document_exact_match_order_strict,
            "header_exact_match": header_exact_match,
        },
        "error_breakdown": error_breakdown,
        "restricted_anls": restricted_anls,
        "slices": slices_out,
    }


def _resolve_prediction_map(
    gt_records: list[dict[str, Any]],
    predictions: dict[str, Any] | list[Any],
) -> list[Any]:
    """Align `predictions` to `gt_records` in exact order.

    Accepts:
    - `dict[doc_id, prediction_str_or_dict_or_None]`
    - `list` of prediction objects/strings (same length as `gt_records`, positional)
    - `list` of dicts containing `"doc_id"` and one of `"prediction"`, `"raw_output"`,
      `"pred"`, `"output"` (keyed by `"doc_id"`).
    """
    if isinstance(predictions, dict):
        return [predictions.get(str(r.get("doc_id", "")), None) for r in gt_records]

    if isinstance(predictions, list):
        if predictions and isinstance(predictions[0], dict) and "doc_id" in predictions[0]:
            by_id: dict[str, Any] = {}
            for item in predictions:
                did = str(item["doc_id"])
                if "prediction" in item:
                    by_id[did] = item["prediction"]
                elif "raw_output" in item:
                    by_id[did] = item["raw_output"]
                elif "pred" in item:
                    by_id[did] = item["pred"]
                elif "output" in item:
                    by_id[did] = item["output"]
                else:
                    by_id[did] = None
            return [by_id.get(str(r.get("doc_id", "")), None) for r in gt_records]
        if len(predictions) != len(gt_records):
            raise ValueError(
                f"Positional predictions length ({len(predictions)}) != gt_records length ({len(gt_records)})"
            )
        return list(predictions)

    raise TypeError(f"Unsupported predictions container type: {type(predictions).__name__}")


def evaluate_dataset(
    gt_records: list[dict[str, Any]],
    predictions: dict[str, Any] | list[Any],
    include_per_doc: bool = False,
) -> dict[str, Any]:
    """Evaluate a dataset of predictions against ground-truth split records."""
    aligned_preds = _resolve_prediction_map(gt_records, predictions)
    doc_results = [
        score_document(gt_rec, pred)
        for gt_rec, pred in zip(gt_records, aligned_preds)
    ]
    metrics = aggregate_doc_results(doc_results, compute_slices=True)
    if include_per_doc:
        metrics["per_doc"] = doc_results
    return metrics


# ---------------------------------------------------------------------------
# 5. 10,000-Resample Paired Cluster Bootstrap over `component_id`
# ---------------------------------------------------------------------------
def _vec_f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    denom = 2.0 * tp + fp + fn
    return np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 1.0)


def _scalar_f1(tp: float, fp: float, fn: float) -> float:
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp) / denom if denom > 0.0 else 1.0


def paired_cluster_bootstrap(
    doc_results_a: list[dict[str, Any]],
    doc_results_b: list[dict[str, Any]],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_win_diff: float = LOCKED_WIN_MIN_DIFF,
) -> dict[str, Any]:
    """Run a deterministic paired cluster bootstrap over `component_id` (Model A minus Model B).

    Locked statistical win rule on All-Slot Micro F1:
        `ci_low > 0.0` AND `point_diff >= +0.02` (+2.0 percentage points).
    """
    if len(doc_results_a) != len(doc_results_b):
        raise ValueError(
            f"Paired bootstrap requires identical document counts: {len(doc_results_a)} vs {len(doc_results_b)}"
        )
    if not doc_results_a:
        raise ValueError("Paired bootstrap requires at least 1 document.")

    map_a = {d["doc_id"]: d for d in doc_results_a}
    map_b = {d["doc_id"]: d for d in doc_results_b}
    if set(map_a.keys()) != set(map_b.keys()):
        raise ValueError("Paired bootstrap requires identical doc_id sets between Model A and Model B.")

    # Group by deterministic sorted component_id
    by_comp: dict[Any, list[str]] = defaultdict(list)
    for doc_id in sorted(map_a.keys()):
        cid_a = map_a[doc_id]["component_id"]
        cid_b = map_b[doc_id]["component_id"]
        if cid_a != cid_b:
            raise ValueError(f"component_id mismatch for {doc_id}: {cid_a} vs {cid_b}")
        by_comp[cid_a].append(doc_id)

    comp_keys = sorted(by_comp.keys(), key=lambda x: (str(type(x)), str(x) if not isinstance(x, (int, float)) else f"{x:020d}"))
    n_clusters = len(comp_keys)

    # Pre-aggregate per-cluster sufficient statistics for Model A and Model B
    def _build_cluster_arrays(doc_map: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
        h_tp = np.zeros(n_clusters, dtype=np.float64)
        h_fp = np.zeros(n_clusters, dtype=np.float64)
        h_fn = np.zeros(n_clusters, dtype=np.float64)
        l_tp = np.zeros(n_clusters, dtype=np.float64)
        l_fp = np.zeros(n_clusters, dtype=np.float64)
        l_fn = np.zeros(n_clusters, dtype=np.float64)
        em = np.zeros(n_clusters, dtype=np.float64)
        cnt = np.zeros(n_clusters, dtype=np.float64)

        for idx, cid in enumerate(comp_keys):
            for did in by_comp[cid]:
                d = doc_map[did]
                h_tp[idx] += d["header_tp"]
                h_fp[idx] += d["header_fp"]
                h_fn[idx] += d["header_fn"]
                l_tp[idx] += d["li_gated"]["tp"]
                l_fp[idx] += d["li_gated"]["fp"]
                l_fn[idx] += d["li_gated"]["fn"]
                em[idx] += 1.0 if d["document_exact_match"] else 0.0
                cnt[idx] += 1.0

        return {
            "h_tp": h_tp, "h_fp": h_fp, "h_fn": h_fn,
            "l_tp": l_tp, "l_fp": l_fp, "l_fn": l_fn,
            "a_tp": h_tp + l_tp, "a_fp": h_fp + l_fp, "a_fn": h_fn + l_fn,
            "em": em, "cnt": cnt,
        }

    arr_a = _build_cluster_arrays(map_a)
    arr_b = _build_cluster_arrays(map_b)

    rng = np.random.default_rng(seed)
    # Draw (n_resamples, n_clusters) cluster indices with replacement
    # Use chunking to keep peak RAM tiny even for large cluster counts
    chunk_size = 2500
    diffs_all = np.empty(n_resamples, dtype=np.float64)
    diffs_bal = np.empty(n_resamples, dtype=np.float64)
    diffs_hdr = np.empty(n_resamples, dtype=np.float64)
    diffs_li = np.empty(n_resamples, dtype=np.float64)
    diffs_em = np.empty(n_resamples, dtype=np.float64)

    for start in range(0, n_resamples, chunk_size):
        end = min(n_resamples, start + chunk_size)
        bsz = end - start
        idx = rng.integers(0, n_clusters, size=(bsz, n_clusters))

        # Vectorized cluster sums
        a_htp, a_hfp, a_hfn = arr_a["h_tp"][idx].sum(axis=1), arr_a["h_fp"][idx].sum(axis=1), arr_a["h_fn"][idx].sum(axis=1)
        b_htp, b_hfp, b_hfn = arr_b["h_tp"][idx].sum(axis=1), arr_b["h_fp"][idx].sum(axis=1), arr_b["h_fn"][idx].sum(axis=1)

        a_ltp, a_lfp, a_lfn = arr_a["l_tp"][idx].sum(axis=1), arr_a["l_fp"][idx].sum(axis=1), arr_a["l_fn"][idx].sum(axis=1)
        b_ltp, b_lfp, b_lfn = arr_b["l_tp"][idx].sum(axis=1), arr_b["l_fp"][idx].sum(axis=1), arr_b["l_fn"][idx].sum(axis=1)

        a_hdr_f1 = _vec_f1(a_htp, a_hfp, a_hfn)
        b_hdr_f1 = _vec_f1(b_htp, b_hfp, b_hfn)

        a_li_f1 = _vec_f1(a_ltp, a_lfp, a_lfn)
        b_li_f1 = _vec_f1(b_ltp, b_lfp, b_lfn)

        a_all_f1 = _vec_f1(a_htp + a_ltp, a_hfp + a_lfp, a_hfn + a_lfn)
        b_all_f1 = _vec_f1(b_htp + b_ltp, b_hfp + b_lfp, b_hfn + b_lfn)

        a_bal_f1 = 0.5 * a_hdr_f1 + 0.5 * a_li_f1
        b_bal_f1 = 0.5 * b_hdr_f1 + 0.5 * b_li_f1

        denom_docs = arr_a["cnt"][idx].sum(axis=1)
        a_em_r = arr_a["em"][idx].sum(axis=1) / denom_docs
        b_em_r = arr_b["em"][idx].sum(axis=1) / denom_docs

        diffs_all[start:end] = a_all_f1 - b_all_f1
        diffs_bal[start:end] = a_bal_f1 - b_bal_f1
        diffs_hdr[start:end] = a_hdr_f1 - b_hdr_f1
        diffs_li[start:end] = a_li_f1 - b_li_f1
        diffs_em[start:end] = a_em_r - b_em_r

    # Point estimates on the full dataset
    pt_a_hdr = _scalar_f1(arr_a["h_tp"].sum(), arr_a["h_fp"].sum(), arr_a["h_fn"].sum())
    pt_b_hdr = _scalar_f1(arr_b["h_tp"].sum(), arr_b["h_fp"].sum(), arr_b["h_fn"].sum())
    pt_a_li = _scalar_f1(arr_a["l_tp"].sum(), arr_a["l_fp"].sum(), arr_a["l_fn"].sum())
    pt_b_li = _scalar_f1(arr_b["l_tp"].sum(), arr_b["l_fp"].sum(), arr_b["l_fn"].sum())
    pt_a_all = _scalar_f1(arr_a["a_tp"].sum(), arr_a["a_fp"].sum(), arr_a["a_fn"].sum())
    pt_b_all = _scalar_f1(arr_b["a_tp"].sum(), arr_b["a_fp"].sum(), arr_b["a_fn"].sum())
    pt_a_bal = 0.5 * pt_a_hdr + 0.5 * pt_a_li
    pt_b_bal = 0.5 * pt_b_hdr + 0.5 * pt_b_li
    total_docs = float(arr_a["cnt"].sum())
    pt_a_em = float(arr_a["em"].sum() / total_docs)
    pt_b_em = float(arr_b["em"].sum() / total_docs)

    def _summarize(pt_a: float, pt_b: float, diffs: np.ndarray, include_win_flag: bool = False) -> dict[str, Any]:
        pt_diff = pt_a - pt_b
        ci_low = float(np.percentile(diffs, 2.5))
        ci_high = float(np.percentile(diffs, 97.5))
        p_le_0 = float(np.mean(diffs <= 0.0))
        p_ge_0 = float(np.mean(diffs >= 0.0))
        p_two_sided = float(min(1.0, 2.0 * min(p_le_0, p_ge_0)))
        res: dict[str, Any] = {
            "score_a": pt_a,
            "score_b": pt_b,
            "point_diff": pt_diff,
            "point_diff_pp": pt_diff * 100.0,
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "ci_95_low_pp": ci_low * 100.0,
            "ci_95_high_pp": ci_high * 100.0,
            "bootstrap_mean_diff": float(np.mean(diffs)),
            "bootstrap_std": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "p_value_two_sided": p_two_sided,
        }
        if include_win_flag:
            res["locked_win_rule_min_diff"] = min_win_diff
            res["statistically_significant_win"] = bool(ci_low > 0.0 and pt_diff >= min_win_diff)
        return res

    all_summary = _summarize(pt_a_all, pt_b_all, diffs_all, include_win_flag=True)
    return {
        "n_docs": len(doc_results_a),
        "n_clusters": n_clusters,
        "n_resamples": n_resamples,
        "seed": seed,
        # Top-level convenience mirrors for the locked primary metric (All-Slot Micro F1)
        "point_diff": all_summary["point_diff"],
        "point_diff_pp": all_summary["point_diff_pp"],
        "ci_95": [all_summary["ci_95_low"], all_summary["ci_95_high"]],
        "ci_95_pp": [all_summary["ci_95_low_pp"], all_summary["ci_95_high_pp"]],
        "statistically_significant_win": all_summary["statistically_significant_win"],
        "metrics": {
            "all_slot_micro_f1": all_summary,
            "balanced_macro_field_f1": _summarize(pt_a_bal, pt_b_bal, diffs_bal),
            "header_field_f1": _summarize(pt_a_hdr, pt_b_hdr, diffs_hdr),
            "line_item_cell_f1": _summarize(pt_a_li, pt_b_li, diffs_li),
            "document_exact_match": _summarize(pt_a_em, pt_b_em, diffs_em),
        },
    }


# ---------------------------------------------------------------------------
# 6. CLI Loading & Pretty Reporting
# ---------------------------------------------------------------------------
def load_predictions_file(path: pathlib.Path) -> dict[str, Any] | list[Any]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def make_oracle_predictions(gt_records: list[dict[str, Any]]) -> dict[str, str]:
    """Generate exact oracle compact JSON predictions from ground-truth split records."""
    out: dict[str, str] = {}
    for rec in gt_records:
        did = str(rec["doc_id"])
        if "target_direct_json" in rec:
            out[did] = rec["target_direct_json"]
        else:
            out[did] = json.dumps(rec["target_direct"], ensure_ascii=False, separators=(",", ":"))
    return out


def make_all_null_predictions(gt_records: list[dict[str, Any]]) -> dict[str, str]:
    """Generate valid all-null, empty-table JSON predictions for every document."""
    empty_obj: dict[str, Any] = {hk: None for hk in HEADER_KEYS}
    empty_obj["line_items"] = []
    empty_json = json.dumps(empty_obj, ensure_ascii=False, separators=(",", ":"))
    return {str(rec["doc_id"]): empty_json for rec in gt_records}


def _pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.2f}%"


def format_metrics_summary(metrics: dict[str, Any], title: str = "SCORECARD SUMMARY") -> str:
    lines: list[str] = []
    lines.append("=" * 84)
    lines.append(f"{title} (n_docs={metrics['n_docs']}, n_components={metrics['n_components']})")
    lines.append("=" * 84)
    v = metrics["validity"]
    h = metrics["headline"]
    hm = metrics["header_metrics"]["micro"]
    lm = metrics["line_item_metrics"]
    ns = metrics["null_safety"]
    em = metrics["exact_match"]
    eb = metrics["error_breakdown"]["all_slots"]
    anls = metrics["restricted_anls"]
    docile = metrics["docile_alignment"]

    lines.append(
        f"Validity            : JSON={_pct(v['json_valid_rate'])} | "
        f"Schema={_pct(v['schema_valid_rate'])} | ExactKeyOrder={_pct(v['exact_key_order_rate'])}"
    )
    lines.append(
        f"Headline Scores     : All-Slot Micro F1={_pct(h['all_slot_micro_f1'])} "
        f"(P={_pct(h['all_slot_micro_precision'])}, R={_pct(h['all_slot_micro_recall'])}) | "
        f"Balanced Macro F1={_pct(h['balanced_macro_field_f1'])}"
    )
    lines.append(
        f"Header Field F1     : Micro={_pct(hm['f1'])} (P={_pct(hm['precision'])}, R={_pct(hm['recall'])}) | "
        f"Macro={_pct(metrics['header_metrics']['macro_f1'])}"
    )
    lines.append(
        f"Line-Item Cell F1   : Gated Hungarian={_pct(lm['gated_hungarian']['f1'])} | "
        f"Ungated={_pct(lm['ungated_hungarian']['f1'])} | "
        f"Order-Preserving DP={_pct(lm['order_preserving_dp']['f1'])}"
    )
    tau = lm["row_order"]["mean_kendall_tau"]
    tau_str = f"{tau:.4f}" if tau is not None else "N/A"
    lines.append(
        f"Row Alignment       : Matched={lm['row_counts']['matched_rows_gated']}/{lm['row_counts']['gt_rows']} "
        f"(RejectedByGate={lm['row_counts']['rejected_by_gate_rows']}) | "
        f"Kendall's tau={tau_str} (n={lm['row_order']['n_docs_with_ge2_matched_rows']})"
    )
    lines.append(
        f"DocILE Alignment    : KILE Micro F1={_pct(docile['kile_micro']['f1'])} | "
        f"LIR Micro F1 (gated)={_pct(docile['lir_micro_gated']['f1'])} | "
        f"LIR Micro F1 (ungated)={_pct(docile['lir_micro_ungated']['f1'])}"
    )
    lines.append(
        f"Null Safety         : Combined Halluc={_pct(ns['combined_null_hallucination_rate'])} "
        f"(Header={_pct(ns['header_null_hallucination_rate'])}, EmptyTbl={_pct(ns['empty_table_hallucination_rate'])}) | "
        f"Empty-Table Acc={_pct(ns['empty_table_accuracy'])} ({ns['empty_table_exact']}/{ns['empty_table_docs']})"
    )
    lines.append(
        f"Exact Match         : Document EM={_pct(em['document_exact_match'])} | "
        f"Document EM (Order-Strict)={_pct(em['document_exact_match_order_strict'])} | "
        f"Header-Only EM={_pct(em['header_exact_match'])}"
    )
    lines.append(
        f"3-Way Errors (All)  : Omission={eb['omission']} ({_pct(eb['omission_rate_of_gt'])} of GT) | "
        f"Hallucination={eb['hallucination']} ({_pct(eb['hallucination_rate_of_pred'])} of Pred) | "
        f"WrongValue={eb['wrong_value']} ({_pct(eb['wrong_value_rate_of_gt'])} of GT)"
    )
    lines.append(
        f"Restricted ANLS (4) : Overall={_pct(anls['overall'])} "
        f"(vendor={_pct(anls['per_field']['vendor_name']['anls'])}, "
        f"customer={_pct(anls['per_field']['customer_name']['anls'])}, "
        f"terms={_pct(anls['per_field']['payment_terms']['anls'])}, "
        f"desc={_pct(anls['per_field']['description']['anls'])})"
    )

    if "bootstrap" in metrics:
        bs = metrics["bootstrap"]
        lines.append("-" * 84)
        lines.append(
            f"Paired Cluster Bootstrap ({bs['n_resamples']:,} resamples, {bs['n_clusters']} comps, seed={bs['seed']}):"
        )
        lines.append(
            f"  All-Slot Micro F1 Diff: {bs['point_diff_pp']:+.2f}pp | "
            f"95% CI: [{bs['ci_95_pp'][0]:+.2f}pp, {bs['ci_95_pp'][1]:+.2f}pp] | "
            f"Locked Win (>=+2.0pp & CI_low>0): {bs['statistically_significant_win']}"
        )

    lines.append("=" * 84)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2: Deterministic Evaluation Scorecard for Invoice-to-JSON Extraction."
    )
    parser.add_argument(
        "--gt",
        type=pathlib.Path,
        required=True,
        help="Path to ground-truth split JSON (e.g., data/splits/val.json).",
    )
    parser.add_argument(
        "--preds",
        type=pathlib.Path,
        default=None,
        help="Path to predictions .jsonl or .json file.",
    )
    parser.add_argument(
        "--dry-run",
        choices=("oracle", "all_null"),
        default=None,
        help="Run built-in sanity check with oracle GT predictions or all-null empty predictions.",
    )
    parser.add_argument(
        "--compare-preds",
        type=pathlib.Path,
        default=None,
        help="Optional baseline predictions .jsonl/.json for 10,000-resample Paired Cluster Bootstrap (preds - compare_preds).",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help="Number of paired cluster bootstrap resamples (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Bootstrap RNG seed (default: 42).",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Optional output path to save full metrics JSON.",
    )
    args = parser.parse_args(argv)

    if args.preds is None and args.dry_run is None:
        parser.error("Provide either --preds <file> or --dry-run {oracle,all_null}.")
    if args.preds is not None and args.dry_run is not None:
        parser.error("Specify only one of --preds or --dry-run.")

    gt_records: list[dict[str, Any]] = json.loads(args.gt.read_text(encoding="utf-8"))

    if args.dry_run == "oracle":
        preds = make_oracle_predictions(gt_records)
        title = f"DRY-RUN: ORACLE ({args.gt.name})"
    elif args.dry_run == "all_null":
        preds = make_all_null_predictions(gt_records)
        title = f"DRY-RUN: ALL-NULL ({args.gt.name})"
    else:
        preds = load_predictions_file(args.preds)
        title = f"EVALUATION: {args.preds.name} ON {args.gt.name}"

    need_per_doc = args.compare_preds is not None
    metrics = evaluate_dataset(gt_records, preds, include_per_doc=need_per_doc)

    if args.compare_preds is not None:
        base_preds = load_predictions_file(args.compare_preds)
        base_metrics = evaluate_dataset(gt_records, base_preds, include_per_doc=True)
        bs = paired_cluster_bootstrap(
            metrics["per_doc"],
            base_metrics["per_doc"],
            n_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )
        metrics["bootstrap"] = bs
        # Remove bulky per_doc before printing/serializing
        del metrics["per_doc"]

    print(format_metrics_summary(metrics, title=title))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote metrics JSON to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
