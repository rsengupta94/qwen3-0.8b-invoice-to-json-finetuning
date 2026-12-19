#!/usr/bin/env python3
"""Stage 1: Data Preparation, Image Rendering, and Zero-Leakage Splits.

Implements `Implementation_plan.md` (v2.2) Stage 1 strictly:
1. Real human-annotated DocILE single-page documents only (`page_count == 1`).
2. 300 DPI PDF rendering (`pypdfium2`) + single high-quality aspect-preserving
   resize snapped to exact 32px multiples within `1792 x 1344` (`data/images/`),
   with multiprocessing and skip-if-exists.
3. Exact 12+4 `[MODE: DIRECT]` and `[MODE: GROUNDED]` (`[0, 1000]` integer boxes)
   JSON targets using deskewed `line_item_id`-grouped row ordering and
   consensus-first multi-box selection, plus full raw multi-box candidate metadata
   for Stage 2 scorecard fairness.
4. Connected-component leakage graph (`cluster_id` + `phash <= 8` + normalized
   `vendor_name` exact / Jaro-Winkler >= 0.92 for len >= 6), giant-component
   analysis, and stratified disjoint splits (`train`, `val`, `test`,
   `test_dense_ood`, seed=42).
5. Deterministic degraded test images (`data/images_degraded/`, seed=42).
6. Mandatory verification gate assertions and review printout.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any

import imagehash
import numpy as np
import pypdfium2
from PIL import Image, ImageFilter
from rapidfuzz.distance import JaroWinkler
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths & Locked Constants
# ---------------------------------------------------------------------------
DATA_DOCILE_DIR = pathlib.Path("data/docile")
IMAGES_DIR = pathlib.Path("data/images")
IMAGES_DEGRADED_DIR = pathlib.Path("data/images_degraded")
SPLITS_DIR = pathlib.Path("data/splits")
IMAGE_CACHE_PATH = SPLITS_DIR / ".image_render_cache.json"

SEED = 42
RENDER_DPI = 300
MAX_LONG_EDGE = 1792
MAX_SHORT_EDGE = 1344
PATCH_ALIGN = 32
PHASH_THRESHOLD = 8
VENDOR_JW_THRESHOLD = 0.92
VENDOR_MIN_FUZZY_LEN = 6
MAX_PRIMARY_LINE_ITEMS = 15
MAX_EVAL_DOCS_PER_COMPONENT = 5

TARGET_VAL_DOCS = 350
TARGET_TEST_DOCS = 400
MIN_VAL_COMPONENTS = 100
MIN_TEST_COMPONENTS = 120

# Exact fixed top-level key order (12 headers + line_items)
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
TOP_LEVEL_KEYS: list[str] = HEADER_KEYS + ["line_items"]
LINE_ITEM_KEYS: list[str] = ["description", "quantity", "unit_price", "amount"]
GROUNDED_LINE_ITEM_KEYS: list[str] = ["row_box"] + LINE_ITEM_KEYS

MONEY_FIELDS = {
    "amount_total_net",
    "amount_total_tax",
    "amount_total_gross",
    "amount_due",
    "unit_price",
    "amount",
}
QUANTITY_FIELDS = {"quantity"}
CURRENCY_FIELDS = {"currency"}
DATE_FIELDS = {"date_issue", "date_due"}
ID_FIELDS = {"invoice_number", "customer_id"}
FREETEXT_FIELDS = {"vendor_name", "customer_name", "payment_terms", "description"}

LEGAL_SUFFIXES = {
    "inc",
    "incorporated",
    "llc",
    "llp",
    "lp",
    "ltd",
    "limited",
    "corp",
    "corporation",
    "gmbh",
    "co",
    "company",
    "plc",
    "sa",
    "ag",
    "bv",
    "nv",
    "pty",
    "sarl",
    "srl",
    "pa",
    "pc",
    "pllc",
    "na",
    "fsb",
}

MONTH_MAP = {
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

CURRENCY_SYMBOL_MAP = {
    "$": "USD",
    "US$": "USD",
    "USD$": "USD",
    "U.S.$": "USD",
    "USD": "USD",
    "DOLLAR": "USD",
    "DOLLARS": "USD",
    "€": "EUR",
    "EUR": "EUR",
    "EURO": "EUR",
    "EUROS": "EUR",
    "£": "GBP",
    "GBP": "GBP",
    "¥": "JPY",
    "JPY": "JPY",
    "CHF": "CHF",
    "SFR": "CHF",
    "CAD": "CAD",
    "C$": "CAD",
    "AUD": "AUD",
    "A$": "AUD",
    "₹": "INR",
    "INR": "INR",
}

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Text Cleaning & Canonical Field Normalizers (for Consensus Selection)
# ---------------------------------------------------------------------------
def clean_verbatim(text: str | None) -> str | None:
    """Replace internal CR/LF line breaks with a single space and trim."""
    if text is None:
        return None
    cleaned = re.sub(r"\s*[\r\n]+\s*", " ", str(text)).strip()
    return cleaned if cleaned else None


def _format_decimal(d: Decimal) -> str:
    if d == 0:
        return "0"
    norm = d.normalize()
    s = format(norm, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s if s and s != "-0" else "0"


def canonicalize_money(val: str) -> str:
    s = val.strip()
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    if s.endswith("-") and not s.startswith("-"):
        neg = True
        s = s[:-1].strip()
    # Strip currency symbols and standalone ISO currency codes
    s = re.sub(r"\b(?:USD|EUR|GBP|JPY|CHF|CAD|AUD|INR|US)\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[$€£¥₹]", "", s)
    s = s.replace(",", "").strip()
    s = re.sub(r"\s+", "", s)
    if s.startswith("-"):
        neg = not neg
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]
    try:
        d = Decimal(s)
        if neg and d != 0:
            d = -d
        return _format_decimal(d)
    except (InvalidOperation, ValueError):
        return re.sub(r"\s+", " ", val.strip().lower())


def canonicalize_quantity(val: str) -> str:
    s = re.sub(r"[,\s]+", "", val.strip())
    try:
        d = Decimal(s)
        return _format_decimal(d)
    except (InvalidOperation, ValueError):
        return re.sub(r"\s+", " ", val.strip().lower())


def canonicalize_currency(val: str) -> str:
    s = re.sub(r"\s+", "", val.strip().upper())
    return CURRENCY_SYMBOL_MAP.get(s, s)


def _expand_year(y_str: str) -> int:
    y = int(y_str)
    if len(y_str) == 2:
        return 1900 + y if y >= 50 else 2000 + y
    return y


def _valid_ymd(y: int, m: int, d: int) -> bool:
    if not (1900 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31):
        return False
    max_d = [0, 31, 29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28,
             31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m]
    return d <= max_d


def canonicalize_date(val: str) -> str:
    s = re.sub(r"\s+", " ", val.strip())
    low = s.lower()

    # ISO YYYY-MM-DD or YYYY/MM/DD
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", low)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid_ymd(y, mo, d):
            return f"{y:04d}-{mo:02d}-{d:02d}"

    # Month name formats: "January 28, 1999", "Jan 28 99", "28-Jan-1999", "28 January 1999"
    m = re.fullmatch(r"([a-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{2}|\d{4})", low)
    if m and m.group(1) in MONTH_MAP:
        mo, d, y = MONTH_MAP[m.group(1)], int(m.group(2)), _expand_year(m.group(3))
        if _valid_ymd(y, mo, d):
            return f"{y:04d}-{mo:02d}-{d:02d}"

    m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?[\s\-/\.]+([a-z]+)\.?[\s\-/\.,]+(\d{2}|\d{4})", low)
    if m and m.group(2) in MONTH_MAP:
        d, mo, y = int(m.group(1)), MONTH_MAP[m.group(2)], _expand_year(m.group(3))
        if _valid_ymd(y, mo, d):
            return f"{y:04d}-{mo:02d}-{d:02d}"

    # Numeric A/B/Y or A-B-Y or A.B.Y (unambiguous only)
    m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2}|\d{4})", low)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), _expand_year(m.group(3))
        if a > 12 and _valid_ymd(y, b, a):
            return f"{y:04d}-{b:02d}-{a:02d}"
        if b > 12 and _valid_ymd(y, a, b):
            return f"{y:04d}-{a:02d}-{b:02d}"
        if a == b and _valid_ymd(y, a, b):
            return f"{y:04d}-{a:02d}-{b:02d}"
        # Ambiguous (both <= 12 and a != b) -> fall back to normalized lowercase text

    return low


def canonicalize_identifier(val: str) -> str:
    s = val.strip().lower()
    s = re.sub(r"^#+\s*", "", s)
    return s.strip()


def canonicalize_freetext(val: str) -> str:
    s = re.sub(r"\s+", " ", val.strip().lower())
    s = s.strip(" \t\r\n.,;:-_|/\\()[]{}\"'`")
    return s


def canonicalize_field(field_name: str, val: str | None) -> str | None:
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


def normalize_vendor_entity(name: str | None) -> str | None:
    """Normalize corporate vendor name for entity-leakage matching."""
    if not name:
        return None
    s = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    tokens = [t for t in s.split() if t]
    while len(tokens) > 1 and tokens[-1] in LEGAL_SUFFIXES:
        tokens.pop()
    res = " ".join(tokens).strip()
    return res if res else None


# ---------------------------------------------------------------------------
# Image Rendering (300 DPI -> 32px-Aligned <= 1792x1344) & Degraded Copies
# ---------------------------------------------------------------------------
def compute_aligned_dimensions(raw_w: int, raw_h: int) -> tuple[int, int]:
    """Aspect-preserving resize bounds snapped to exact 32px multiples."""
    if raw_h >= raw_w:
        max_w, max_h = MAX_SHORT_EDGE, MAX_LONG_EDGE
    else:
        max_w, max_h = MAX_LONG_EDGE, MAX_SHORT_EDGE

    scale = min(1.0, max_w / raw_w, max_h / raw_h)
    target_w = raw_w * scale
    target_h = raw_h * scale

    w = max(PATCH_ALIGN, min(max_w, int(round(target_w / PATCH_ALIGN)) * PATCH_ALIGN))
    h = max(PATCH_ALIGN, min(max_h, int(round(target_h / PATCH_ALIGN)) * PATCH_ALIGN))
    return w, h


def _image_phash_u64(img: Image.Image) -> int:
    ph = imagehash.phash(img)
    bits = np.packbits(ph.hash.astype(np.uint8).ravel(), bitorder="big")
    return int.from_bytes(bits.tobytes(), byteorder="big", signed=False)


def _render_one_pdf(args: tuple[str, str, str]) -> dict[str, Any]:
    """Worker: render a single PDF at 300 DPI, resize to 32px-aligned PNG, compute phash."""
    doc_id, pdf_path_str, out_png_str = args
    out_png = pathlib.Path(out_png_str)

    if out_png.exists():
        try:
            with Image.open(out_png) as existing:
                existing.load()
                w, h = existing.size
                if (
                    existing.mode == "RGB"
                    and w % PATCH_ALIGN == 0
                    and h % PATCH_ALIGN == 0
                    and max(w, h) <= MAX_LONG_EDGE
                    and min(w, h) <= MAX_SHORT_EDGE
                ):
                    ph_u64 = _image_phash_u64(existing)
                    return {
                        "doc_id": doc_id,
                        "width": w,
                        "height": h,
                        "phash_u64": ph_u64,
                        "skipped": True,
                    }
        except Exception:
            pass  # Corrupt/incomplete file; re-render cleanly

    pdf = pypdfium2.PdfDocument(pdf_path_str)
    try:
        page = pdf[0]
        bitmap = page.render(scale=RENDER_DPI / 72.0)
        pil_img = bitmap.to_pil().convert("RGB")
        bitmap.close()
    finally:
        pdf.close()

    raw_w, raw_h = pil_img.size
    w, h = compute_aligned_dimensions(raw_w, raw_h)
    if (raw_w, raw_h) != (w, h):
        pil_img = pil_img.resize((w, h), resample=Image.Resampling.LANCZOS)

    tmp_path = out_png.with_suffix(".tmp.png")
    pil_img.save(tmp_path, format="PNG", compress_level=6)
    os.replace(tmp_path, out_png)

    ph_u64 = _image_phash_u64(pil_img)
    return {
        "doc_id": doc_id,
        "width": w,
        "height": h,
        "phash_u64": ph_u64,
        "skipped": False,
    }


def _degrade_one_image(args: tuple[str, str, str, int]) -> dict[str, Any]:
    """Worker: generate deterministic degraded copy for test_degraded."""
    doc_id, src_png_str, dst_png_str, seed = args
    dst_png = pathlib.Path(dst_png_str)

    with Image.open(src_png_str) as src_img:
        img = src_img.convert("RGB")
    w, h = img.size

    # Deterministic per-doc RNG independent of worker scheduling order
    digest = hashlib.sha256(f"{seed}:degrade:{doc_id}".encode("utf-8")).digest()
    rng_seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(rng_seed)

    # 1) Mild rotation in [-1.5, +1.5] degrees keeping exact (w, h)
    angle = float(rng.uniform(-1.5, 1.5))
    arr_border = np.asarray(img, dtype=np.uint8)
    border_pixels = np.concatenate(
        [arr_border[0, :, :], arr_border[-1, :, :], arr_border[:, 0, :], arr_border[:, -1, :]],
        axis=0,
    )
    fill_rgb = tuple(int(np.median(border_pixels[:, c])) for c in range(3))
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill_rgb)

    # 2) Gaussian defocus blur with sigma in [0.5, 1.0]
    sigma = float(rng.uniform(0.5, 1.0))
    img = img.filter(ImageFilter.GaussianBlur(radius=sigma))

    # 3) Subtle uneven illumination gradient (smooth linear + mild radial shading)
    arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx / max(w - 1, 1)) * 2.0 - 1.0  # [-1, 1]
    yn = (yy / max(h - 1, 1)) * 2.0 - 1.0  # [-1, 1]
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    grad_amp = float(rng.uniform(0.06, 0.12))
    vignette_amp = float(rng.uniform(0.02, 0.05))
    linear_proj = xn * math.cos(theta) + yn * math.sin(theta)  # ~[-1.4, 1.4]
    linear_proj = np.clip(linear_proj, -1.0, 1.0)
    radial = (xn ** 2 + yn ** 2) * 0.5
    illum = 1.0 - grad_amp * (0.5 * (1.0 - linear_proj)) - vignette_amp * radial
    arr = np.clip(arr * illum[:, :, None], 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    # 4) In-memory JPEG quality 45 recompression, then save as PNG at exact (w, h)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=45, subsampling="4:2:0")
    buf.seek(0)
    with Image.open(buf) as jpg_img:
        degraded = jpg_img.convert("RGB")
        assert degraded.size == (w, h), f"Degraded size mismatch for {doc_id}: {degraded.size} != {(w, h)}"
        tmp_path = dst_png.with_suffix(".tmp.png")
        degraded.save(tmp_path, format="PNG", compress_level=6)
        os.replace(tmp_path, dst_png)

    return {
        "doc_id": doc_id,
        "width": w,
        "height": h,
        "angle_deg": round(angle, 4),
        "blur_sigma": round(sigma, 4),
        "grad_amp": round(grad_amp, 4),
    }


# ---------------------------------------------------------------------------
# Deskew Estimation, Consensus Multi-Box Target Builder, & Grounded Boxes
# ---------------------------------------------------------------------------
def estimate_page_skew_deg(ocr_doc: dict[str, Any], width: int, height: int) -> float:
    """Estimate page skew angle in degrees from horizontal OCR text-line baselines.

    Returns 0.0 if fewer than 5 aligned multi-word horizontal lines exist or
    if |median angle| < 0.1 deg.
    """
    angles: list[float] = []
    pages = ocr_doc.get("pages", [])
    if pages:
        for blk in pages[0].get("blocks", []):
            for line in blk.get("lines", []):
                words = line.get("words", [])
                if len(words) < 2:
                    continue
                pts: list[tuple[float, float, float]] = []
                for w in words:
                    geom = w.get("snapped_geometry") or w.get("geometry")
                    if not geom or len(geom) != 2:
                        continue
                    x0, y0 = float(geom[0][0]), float(geom[0][1])
                    x1, y1 = float(geom[1][0]), float(geom[1][1])
                    bw = (x1 - x0) * width
                    bh = (y1 - y0) * height
                    if bw > 0.0 and bh > 0.0:
                        xc = 0.5 * (x0 + x1) * width
                        yb = y1 * height
                        pts.append((xc, yb, bh))
                if len(pts) < 2:
                    continue
                xs = np.array([p[0] for p in pts], dtype=np.float64)
                ybs = np.array([p[1] for p in pts], dtype=np.float64)
                med_h = float(np.median([p[2] for p in pts]))
                span_x = float(xs.max() - xs.min())
                if span_x < max(0.12 * width, 3.0 * med_h):
                    continue
                # Linear least squares slope dy/dx
                x_mean = float(xs.mean())
                dx = xs - x_mean
                denom = float(np.dot(dx, dx))
                if denom <= 1e-9:
                    continue
                slope = float(np.dot(dx, ybs - float(ybs.mean())) / denom)
                ang = math.degrees(math.atan(slope))
                if abs(ang) <= 10.0:
                    angles.append(ang)

    if len(angles) < 5:
        return 0.0
    med_ang = float(np.median(angles))
    if abs(med_ang) < 0.1:
        return 0.0
    return med_ang


def deskew_point(x_norm: float, y_norm: float, width: int, height: int, skew_deg: float) -> tuple[float, float]:
    """Rotate pixel point by -skew_deg so tilted horizontal lines have constant y_tilde."""
    x = x_norm * width
    y = y_norm * height
    if skew_deg == 0.0:
        return x, y
    rad = math.radians(skew_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    x_tilde = x * c + y * s
    y_tilde = -x * s + y * c
    return x_tilde, y_tilde


def bbox_to_int1000(bbox: list[float]) -> list[int]:
    x0 = max(0, min(1000, int(round(float(bbox[0]) * 1000.0))))
    y0 = max(0, min(1000, int(round(float(bbox[1]) * 1000.0))))
    x1 = max(0, min(1000, int(round(float(bbox[2]) * 1000.0))))
    y1 = max(0, min(1000, int(round(float(bbox[3]) * 1000.0))))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def alnum_ratio(text: str) -> float:
    if not text:
        return 0.0
    good = sum(1 for ch in text if ch.isprintable() and ch.isalnum())
    return good / len(text)


def select_consensus_box(
    boxes: list[dict[str, Any]],
    field_name: str,
    width: int,
    height: int,
    skew_deg: float,
) -> tuple[str | None, list[int] | None, list[str]]:
    """Consensus-first multi-box selection.

    1. Majority canonical value
    2. Highest printable alphanumeric character ratio
    3. Deskewed reading order (y_tilde_0, x_tilde_0)

    Returns (selected_text, selected_box_int1000, all_unique_valid_raw_candidates).
    """
    candidates: list[dict[str, Any]] = []
    for b in boxes:
        txt = clean_verbatim(b.get("text"))
        if not txt:
            continue
        raw_bbox = b["bbox"]
        x_t0, y_t0 = deskew_point(float(raw_bbox[0]), float(raw_bbox[1]), width, height, skew_deg)
        canon = canonicalize_field(field_name, txt)
        candidates.append(
            {
                "text": txt,
                "canon": canon,
                "box1000": bbox_to_int1000(raw_bbox),
                "alnum": alnum_ratio(txt),
                "y_t0": y_t0,
                "x_t0": x_t0,
            }
        )

    if not candidates:
        return None, None, []

    # Ordered unique raw candidates in deskewed reading order (for Stage 2 multi-box fairness)
    reading_ordered = sorted(candidates, key=lambda c: (round(c["y_t0"], 2), round(c["x_t0"], 2)))
    all_raw_unique: list[str] = []
    seen_raw: set[str] = set()
    for c in reading_ordered:
        if c["text"] not in seen_raw:
            seen_raw.add(c["text"])
            all_raw_unique.append(c["text"])

    canon_counts = Counter(c["canon"] for c in candidates)
    max_freq = max(canon_counts.values())
    majority_pool = [c for c in candidates if canon_counts[c["canon"]] == max_freq]

    winner = min(
        majority_pool,
        key=lambda c: (
            -round(c["alnum"], 6),
            round(c["y_t0"], 2),
            round(c["x_t0"], 2),
        ),
    )
    return winner["text"], winner["box1000"], all_raw_unique


def build_doc_targets(
    doc: dict[str, Any],
    ocr_doc: dict[str, Any],
    width: int,
    height: int,
) -> dict[str, Any]:
    """Construct [MODE: DIRECT], [MODE: GROUNDED], and multi-box candidate metadata."""
    skew_deg = estimate_page_skew_deg(ocr_doc, width, height)

    # Group KILE boxes by fieldtype
    kile_by_ft: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fe in doc.get("field_extractions", []):
        kile_by_ft[fe["fieldtype"]].append(fe)

    target_direct: dict[str, Any] = {}
    target_grounded: dict[str, Any] = {}
    header_candidates: dict[str, list[str]] = {}

    for target_key, docile_ft in HEADER_FIELD_MAP:
        val, box1000, cands = select_consensus_box(
            kile_by_ft.get(docile_ft, []), target_key, width, height, skew_deg
        )
        target_direct[target_key] = val
        target_grounded[target_key] = {"box": box1000, "val": val} if val is not None else None
        header_candidates[target_key] = cands

    # Group LIR boxes strictly by line_item_id
    lir_by_id: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for li in doc.get("line_item_extractions", []):
        lir_by_id[int(li["line_item_id"])][li["fieldtype"]].append(li)

    raw_line_item_count = len(lir_by_id)
    row_entries: list[dict[str, Any]] = []

    for lid, ft_map in lir_by_id.items():
        # unit_price prefers gross over net; amount prefers gross over net
        up_gross = [b for b in ft_map.get("line_item_unit_price_gross", []) if clean_verbatim(b.get("text"))]
        up_net = [b for b in ft_map.get("line_item_unit_price_net", []) if clean_verbatim(b.get("text"))]
        up_boxes = up_gross if up_gross else up_net

        amt_gross = [b for b in ft_map.get("line_item_amount_gross", []) if clean_verbatim(b.get("text"))]
        amt_net = [b for b in ft_map.get("line_item_amount_net", []) if clean_verbatim(b.get("text"))]
        amt_boxes = amt_gross if amt_gross else amt_net

        col_box_pools = {
            "description": ft_map.get("line_item_description", []),
            "quantity": ft_map.get("line_item_quantity", []),
            "unit_price": up_boxes,
            "amount": amt_boxes,
        }

        row_direct: dict[str, str | None] = {}
        row_grounded_cells: dict[str, dict[str, Any] | None] = {}
        row_cands: dict[str, list[str]] = {}
        active_boxes1000: list[list[int]] = []
        active_deskew_yc: list[float] = []
        active_deskew_x0: list[float] = []

        for col in LINE_ITEM_KEYS:
            val, box1000, cands = select_consensus_box(
                col_box_pools[col], col, width, height, skew_deg
            )
            row_direct[col] = val
            row_grounded_cells[col] = {"box": box1000, "val": val} if val is not None else None
            row_cands[col] = cands
            if val is not None and box1000 is not None:
                active_boxes1000.append(box1000)
                # Deskewed cell center & left edge from box1000 / 1000
                xc_n = 0.5 * (box1000[0] + box1000[2]) / 1000.0
                yc_n = 0.5 * (box1000[1] + box1000[3]) / 1000.0
                x0_n = box1000[0] / 1000.0
                y0_n = box1000[1] / 1000.0
                _, yc_t = deskew_point(xc_n, yc_n, width, height, skew_deg)
                x0_t, _ = deskew_point(x0_n, y0_n, width, height, skew_deg)
                active_deskew_yc.append(yc_t)
                active_deskew_x0.append(x0_t)

        # Drop rows where none of the 4 schema columns are populated (e.g., date-only / blank numbered lines)
        if not active_boxes1000:
            continue

        row_box = [
            min(b[0] for b in active_boxes1000),
            min(b[1] for b in active_boxes1000),
            max(b[2] for b in active_boxes1000),
            max(b[3] for b in active_boxes1000),
        ]
        row_grounded: dict[str, Any] = {"row_box": row_box}
        for col in LINE_ITEM_KEYS:
            row_grounded[col] = row_grounded_cells[col]

        y_row = float(np.median(active_deskew_yc))
        x_row = float(min(active_deskew_x0))
        row_entries.append(
            {
                "sort_key": (round(y_row, 2), round(x_row, 2), lid),
                "direct": row_direct,
                "grounded": row_grounded,
                "cands": row_cands,
            }
        )

    row_entries.sort(key=lambda r: r["sort_key"])
    target_direct["line_items"] = [r["direct"] for r in row_entries]
    target_grounded["line_items"] = [r["grounded"] for r in row_entries]
    line_item_candidates = [r["cands"] for r in row_entries]

    return {
        "page_skew_deg": round(skew_deg, 4),
        "raw_line_item_count": raw_line_item_count,
        "dropped_empty_mapped_rows": raw_line_item_count - len(row_entries),
        "line_item_count": len(row_entries),
        "target_direct": target_direct,
        "target_direct_json": json.dumps(target_direct, ensure_ascii=False, separators=(",", ":")),
        "target_grounded": target_grounded,
        "target_grounded_json": json.dumps(target_grounded, ensure_ascii=False, separators=(",", ":")),
        "multi_box_candidates": {
            "headers": header_candidates,
            "line_items": line_item_candidates,
        },
    }


def line_item_bucket(n_rows: int) -> str:
    if n_rows == 0:
        return "0"
    if n_rows <= 5:
        return "1-5"
    if n_rows <= 15:
        return "6-15"
    return ">15"


# ---------------------------------------------------------------------------
# Connected-Component Leakage Graph (cluster_id + phash<=8 + vendor_name)
# ---------------------------------------------------------------------------
def u64_array_to_bytes(hashes_u64: np.ndarray) -> np.ndarray:
    """Convert shape (N,) uint64 array to shape (N, 8) uint8 array."""
    return hashes_u64.astype(">u8").view(np.uint8).reshape(-1, 8)


def find_phash_close_pairs(
    hashes_u64: np.ndarray, threshold: int = PHASH_THRESHOLD, block_size: int = 512
) -> list[tuple[int, int, int]]:
    """Find all index pairs (i < j) with Hamming distance <= threshold."""
    n = len(hashes_u64)
    hbytes = u64_array_to_bytes(hashes_u64)
    pairs: list[tuple[int, int, int]] = []
    for i0 in range(0, n, block_size):
        i1 = min(n, i0 + block_size)
        blk = hbytes[i0:i1]  # (B, 8)
        # Compare against j >= i0
        xor_arr = np.bitwise_xor(blk[:, None, :], hbytes[None, i0:, :])  # (B, N-i0, 8)
        dists = POPCOUNT_LUT[xor_arr].sum(axis=2)  # (B, N-i0)
        bi, bj = np.where(dists <= threshold)
        for li, lj in zip(bi.tolist(), bj.tolist()):
            gi = i0 + li
            gj = i0 + lj
            if gi < gj:
                pairs.append((gi, gj, int(dists[li, lj])))
    return pairs


def build_connected_components(
    doc_records: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, int]]:
    """Build undirected leakage graph over ALL single-page docs (<=15 and >15).

    Edges connect A and B if ANY hold:
    (a) same cluster_id
    (b) phash Hamming distance <= 8
    (c) normalized vendor_name exact match (len >= 2) or Jaro-Winkler >= 0.92 (len >= 6)
    """
    n = len(doc_records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            return True
        return False

    edge_stats = {
        "cluster_edges": 0,
        "phash_pairs": 0,
        "phash_merges": 0,
        "vendor_exact_merges": 0,
        "vendor_fuzzy_pairs": 0,
        "vendor_fuzzy_merges": 0,
    }

    # (a) cluster_id edges
    by_cluster: dict[int, list[int]] = defaultdict(list)
    for idx, rec in enumerate(doc_records):
        by_cluster[rec["cluster_id"]].append(idx)
    for idxs in by_cluster.values():
        for k in range(1, len(idxs)):
            if union(idxs[0], idxs[k]):
                edge_stats["cluster_edges"] += 1

    # (b) phash <= 8 edges
    hashes_u64 = np.array([rec["phash_u64"] for rec in doc_records], dtype=np.uint64)
    phash_pairs = find_phash_close_pairs(hashes_u64, threshold=PHASH_THRESHOLD)
    edge_stats["phash_pairs"] = len(phash_pairs)
    for i, j, _ in phash_pairs:
        if union(i, j):
            edge_stats["phash_merges"] += 1

    # (c) normalized vendor_name exact + Jaro-Winkler >= 0.92 (len >= 6)
    by_vnorm: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(doc_records):
        vn = rec["vendor_norm"]
        if vn and len(vn) >= 2:
            by_vnorm[vn].append(idx)

    for vn, idxs in by_vnorm.items():
        for k in range(1, len(idxs)):
            if union(idxs[0], idxs[k]):
                edge_stats["vendor_exact_merges"] += 1

    long_vns = sorted(vn for vn in by_vnorm.keys() if len(vn) >= VENDOR_MIN_FUZZY_LEN)
    for i in range(len(long_vns)):
        a = long_vns[i]
        idx_a = by_vnorm[a][0]
        for j in range(i + 1, len(long_vns)):
            b = long_vns[j]
            sim = JaroWinkler.normalized_similarity(a, b)
            if sim >= VENDOR_JW_THRESHOLD:
                edge_stats["vendor_fuzzy_pairs"] += 1
                if union(idx_a, by_vnorm[b][0]):
                    edge_stats["vendor_fuzzy_merges"] += 1

    # Canonical deterministic component_id numbering (largest first, then min doc_id)
    groups: dict[int, list[str]] = defaultdict(list)
    for idx, rec in enumerate(doc_records):
        groups[find(idx)].append(rec["doc_id"])

    sorted_groups = sorted(groups.values(), key=lambda ids: (-len(ids), min(ids)))
    doc_to_comp: dict[str, int] = {}
    for comp_id, ids in enumerate(sorted_groups):
        for did in ids:
            doc_to_comp[did] = comp_id

    return doc_to_comp, edge_stats


# ---------------------------------------------------------------------------
# Giant-Component Comparison & Stratified Disjoint Split Optimizer
# ---------------------------------------------------------------------------
def stratified_subsample_component(
    docs: list[dict[str, Any]], cap: int, seed: int, comp_id: int
) -> list[dict[str, Any]]:
    """Deterministically select up to `cap` docs from a component, stratified over
    (line_item_bucket, document_type, orientation).
    """
    if len(docs) <= cap:
        return list(docs)

    rng = random.Random(seed * 100003 + comp_id)
    by_stratum: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in sorted(docs, key=lambda x: x["doc_id"]):
        key = (d["line_item_bucket"], d["document_type"], d["orientation"])
        by_stratum[key].append(d)

    for grp in by_stratum.values():
        rng.shuffle(grp)

    # Round-robin across strata sorted by descending stratum size (with deterministic tie-break)
    strata_order = sorted(by_stratum.keys(), key=lambda k: (-len(by_stratum[k]), k))
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < cap:
        progressed = False
        for sk in strata_order:
            if len(selected) >= cap:
                break
            if by_stratum[sk]:
                selected.append(by_stratum[sk].pop())
                progressed = True
        if not progressed:
            break
        idx += 1
    return sorted(selected, key=lambda x: x["doc_id"])


def compare_giant_components(
    le15_by_comp: dict[int, list[dict[str, Any]]],
) -> tuple[bool, dict[str, Any]]:
    """Compare >20-doc components vs 1-20-doc components across source & document_type."""
    gt20_docs: list[dict[str, Any]] = []
    le20_docs: list[dict[str, Any]] = []
    n_gt20_comps = 0
    n_le20_comps = 0

    for cid, members in le15_by_comp.items():
        if len(members) > 20:
            n_gt20_comps += 1
            gt20_docs.extend(members)
        else:
            n_le20_comps += 1
            le20_docs.extend(members)

    src_gt20 = Counter(d["source"] for d in gt20_docs)
    src_le20 = Counter(d["source"] for d in le20_docs)
    dt_gt20 = Counter(d["document_type"] for d in gt20_docs)
    dt_le20 = Counter(d["document_type"] for d in le20_docs)

    all_sources = sorted(set(src_gt20.keys()) | set(src_le20.keys()))
    all_dtypes = sorted(
        set(dt_gt20.keys()) | set(dt_le20.keys()),
        key=lambda k: -(dt_gt20[k] + dt_le20[k]),
    )

    max_src_diff = 0.0
    for s in all_sources:
        p1 = 100.0 * src_gt20[s] / max(len(gt20_docs), 1)
        p2 = 100.0 * src_le20[s] / max(len(le20_docs), 1)
        max_src_diff = max(max_src_diff, abs(p1 - p2))

    max_dt_diff = 0.0
    for dt in all_dtypes:
        p1 = 100.0 * dt_gt20[dt] / max(len(gt20_docs), 1)
        p2 = 100.0 * dt_le20[dt] / max(len(le20_docs), 1)
        max_dt_diff = max(max_dt_diff, abs(p1 - p2))

    # Substantially different if > 10 percentage points gap on source or document_type
    substantially_different = (max_src_diff > 10.0) or (max_dt_diff > 10.0)

    info = {
        "n_gt20_comps": n_gt20_comps,
        "n_gt20_docs": len(gt20_docs),
        "n_le20_comps": n_le20_comps,
        "n_le20_docs": len(le20_docs),
        "all_sources": all_sources,
        "all_dtypes": all_dtypes,
        "src_gt20": src_gt20,
        "src_le20": src_le20,
        "dt_gt20": dt_gt20,
        "dt_le20": dt_le20,
        "max_src_diff_pp": max_src_diff,
        "max_dt_diff_pp": max_dt_diff,
        "substantially_different": substantially_different,
    }
    return substantially_different, info


def assign_stratified_splits(
    le15_by_comp: dict[int, list[dict[str, Any]]],
    gt15_by_comp: dict[int, list[dict[str, Any]]],
    include_giant_in_eval: bool,
    seed: int = SEED,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Deterministically assign components to train / val / test with stratification.

    - Strictly disjoint by `component_id`.
    - Caps `val` and `test` components at <= 5 docs (excess docs are NEVER recycled to train).
    - Optimizes balance across source, line_item_bucket, document_type, and orientation
      while meeting target sizes (~3300 train, ~350 val, ~400 test) and unique-component
      minimums (val >= 100, test >= 120).
    """
    rng = random.Random(seed)
    all_le15_docs = [d for docs in le15_by_comp.values() for d in docs]
    total_le15 = len(all_le15_docs)

    sources = sorted({d["source"] for d in all_le15_docs})
    buckets = ["0", "1-5", "6-15"]
    dtypes = sorted({d["document_type"] for d in all_le15_docs})
    orients = sorted({d["orientation"] for d in all_le15_docs})

    # Global target proportions across the 4 stratification axes
    def doc_feature_vec(docs: list[dict[str, Any]]) -> np.ndarray:
        n = len(docs)
        c_src = Counter(d["source"] for d in docs)
        c_bkt = Counter(d["line_item_bucket"] for d in docs)
        c_dt = Counter(d["document_type"] for d in docs)
        c_ori = Counter(d["orientation"] for d in docs)
        vec = (
            [c_src[k] for k in sources]
            + [c_bkt[k] for k in buckets]
            + [c_dt[k] for k in dtypes]
            + [c_ori[k] for k in orients]
        )
        return np.array(vec, dtype=np.float64)

    global_counts = doc_feature_vec(all_le15_docs)
    global_props = global_counts / max(total_le15, 1)

    # Weights per feature group: source (heaviest), bucket, dtype, orientation
    feat_weights = np.array(
        [3.5] * len(sources)
        + [2.5] * len(buckets)
        + [2.0] * len(dtypes)
        + [2.0] * len(orients),
        dtype=np.float64,
    )

    comp_ids = sorted(le15_by_comp.keys())
    comp_full_docs: dict[int, list[dict[str, Any]]] = {cid: le15_by_comp[cid] for cid in comp_ids}
    comp_eval_docs: dict[int, list[dict[str, Any]]] = {
        cid: stratified_subsample_component(le15_by_comp[cid], MAX_EVAL_DOCS_PER_COMPONENT, seed, cid)
        for cid in comp_ids
    }
    comp_full_vec: dict[int, np.ndarray] = {cid: doc_feature_vec(comp_full_docs[cid]) for cid in comp_ids}
    comp_eval_vec: dict[int, np.ndarray] = {cid: doc_feature_vec(comp_eval_docs[cid]) for cid in comp_ids}
    comp_full_n: dict[int, int] = {cid: len(comp_full_docs[cid]) for cid in comp_ids}
    comp_eval_n: dict[int, int] = {cid: len(comp_eval_docs[cid]) for cid in comp_ids}
    comp_dropped_if_eval: dict[int, int] = {
        cid: comp_full_n[cid] - comp_eval_n[cid] for cid in comp_ids
    }

    # Eligibility for eval splits:
    # If giant components are consistent -> only 1-20 components eligible for val/test.
    # If substantially different -> all components are eligible, with dropped-doc penalty
    # preventing catastrophic discarding of 100+ doc mega-components.
    eval_eligible = {
        cid for cid in comp_ids
        if include_giant_in_eval or comp_full_n[cid] <= 20
    }

    # Start with all components in train (0=train, 1=val, 2=test)
    assign: dict[int, int] = {cid: 0 for cid in comp_ids}

    split_n = [sum(comp_full_n[c] for c in comp_ids), 0, 0]
    split_comps = [len(comp_ids), 0, 0]
    split_vec = [global_counts.copy(), np.zeros_like(global_counts), np.zeros_like(global_counts)]
    total_dropped = 0

    def compute_objective(
        sn: list[int], sc: list[int], sv: list[np.ndarray], dropped: int
    ) -> float:
        # Size targets: val ~350, test ~400, train ~3300 (prefer keeping train >= 3150)
        size_pen = (
            ((sn[1] - TARGET_VAL_DOCS) / 8.0) ** 2
            + ((sn[2] - TARGET_TEST_DOCS) / 8.0) ** 2
        )
        # Keep dropped docs reasonable so train stays close to ~3,200-3,300
        # Soft quadratic penalty above 180 dropped docs; mild linear penalty always
        drop_pen = 0.004 * dropped + (max(0, dropped - 160) / 35.0) ** 2

        # Hard-ish penalty if unique components below 100 / 120
        comp_pen = (
            max(0, MIN_VAL_COMPONENTS - sc[1]) * 3.0
            + max(0, MIN_TEST_COMPONENTS - sc[2]) * 3.0
        )

        # Stratification divergence across val, test, and train vs global proportions
        strat_pen = 0.0
        for s_idx, mult in ((0, 15.0), (1, 55.0), (2, 55.0)):
            if sn[s_idx] > 0:
                props = sv[s_idx] / sn[s_idx]
                diff = np.abs(props - global_props)
                strat_pen += mult * float(np.sum(feat_weights * (diff ** 2)))
            else:
                strat_pen += 500.0

        # Encourage val and test to match each other closely too
        if sn[1] > 0 and sn[2] > 0:
            p1 = sv[1] / sn[1]
            p2 = sv[2] / sn[2]
            strat_pen += 30.0 * float(np.sum(feat_weights * ((p1 - p2) ** 2)))

        return size_pen + drop_pen + comp_pen + strat_pen

    def apply_move(cid: int, new_s: int) -> None:
        nonlocal total_dropped
        old_s = assign[cid]
        if old_s == new_s:
            return
        # Remove from old_s
        if old_s == 0:
            split_n[0] -= comp_full_n[cid]
            split_vec[0] -= comp_full_vec[cid]
        else:
            split_n[old_s] -= comp_eval_n[cid]
            split_vec[old_s] -= comp_eval_vec[cid]
            total_dropped -= comp_dropped_if_eval[cid]
        split_comps[old_s] -= 1

        # Add to new_s
        if new_s == 0:
            split_n[0] += comp_full_n[cid]
            split_vec[0] += comp_full_vec[cid]
        else:
            split_n[new_s] += comp_eval_n[cid]
            split_vec[new_s] += comp_eval_vec[cid]
            total_dropped += comp_dropped_if_eval[cid]
        split_comps[new_s] += 1
        assign[cid] = new_s

    def delta_objective(cid: int, new_s: int) -> float:
        old_s = assign[cid]
        if old_s == new_s:
            return 0.0
        sn = list(split_n)
        sc = list(split_comps)
        sv = [v.copy() for v in split_vec]
        dr = total_dropped

        if old_s == 0:
            sn[0] -= comp_full_n[cid]
            sv[0] -= comp_full_vec[cid]
        else:
            sn[old_s] -= comp_eval_n[cid]
            sv[old_s] -= comp_eval_vec[cid]
            dr -= comp_dropped_if_eval[cid]
        sc[old_s] -= 1

        if new_s == 0:
            sn[0] += comp_full_n[cid]
            sv[0] += comp_full_vec[cid]
        else:
            sn[new_s] += comp_eval_n[cid]
            sv[new_s] += comp_eval_vec[cid]
            dr += comp_dropped_if_eval[cid]
        sc[new_s] += 1

        return compute_objective(sn, sc, sv, dr)

    # Phase 1: Seed val and test with deterministic greedy construction over eligible components
    # Shuffle eligible components with fixed seed to break ties without bias
    elig_list = sorted(eval_eligible)
    rng.shuffle(elig_list)

    # Greedy fill until val and test reach targets
    for _step in range(len(elig_list)):
        if split_n[1] >= TARGET_VAL_DOCS and split_n[2] >= TARGET_TEST_DOCS:
            break
        cur_obj = compute_objective(split_n, split_comps, split_vec, total_dropped)
        best_obj = cur_obj
        best_move: tuple[int, int] | None = None

        # Evaluate target split that is further below target first, or both
        target_splits = []
        if split_n[1] < TARGET_VAL_DOCS + 3:
            target_splits.append(1)
        if split_n[2] < TARGET_TEST_DOCS + 3:
            target_splits.append(2)

        for cid in elig_list:
            if assign[cid] != 0:
                continue
            for ts in target_splits:
                obj = delta_objective(cid, ts)
                if obj < best_obj - 1e-9:
                    best_obj = obj
                    best_move = (cid, ts)
        if best_move is None:
            break
        apply_move(best_move[0], best_move[1])

    # Phase 2: Iterative coordinate descent (single-component moves + val<->test swaps + train<->eval swaps)
    for _pass in range(25):
        improved = False
        order = list(elig_list)
        rng.shuffle(order)

        # Single moves (train <-> val <-> test)
        for cid in order:
            cur_s = assign[cid]
            cur_obj = compute_objective(split_n, split_comps, split_vec, total_dropped)
            best_s = cur_s
            best_obj = cur_obj
            for cand_s in (0, 1, 2):
                if cand_s == cur_s:
                    continue
                obj = delta_objective(cid, cand_s)
                if obj < best_obj - 1e-9:
                    best_obj = obj
                    best_s = cand_s
            if best_s != cur_s:
                apply_move(cid, best_s)
                improved = True

        # Pairwise swaps between eval and train (or val <-> test) to refine stratification at fixed size
        val_cids = [c for c in elig_list if assign[c] == 1]
        test_cids = [c for c in elig_list if assign[c] == 2]
        train_elig = [c for c in elig_list if assign[c] == 0]

        # val <-> test swaps
        for vc in val_cids:
            if assign[vc] != 1:
                continue
            cur_obj = compute_objective(split_n, split_comps, split_vec, total_dropped)
            best_swap = None
            best_obj = cur_obj
            for tc in test_cids:
                if assign[tc] != 2:
                    continue
                if abs(comp_eval_n[vc] - comp_eval_n[tc]) > 2:
                    continue
                apply_move(vc, 2)
                apply_move(tc, 1)
                obj = compute_objective(split_n, split_comps, split_vec, total_dropped)
                apply_move(vc, 1)
                apply_move(tc, 2)
                if obj < best_obj - 1e-9:
                    best_obj = obj
                    best_swap = tc
            if best_swap is not None:
                apply_move(vc, 2)
                apply_move(best_swap, 1)
                improved = True

        # eval <-> train swaps (same or +/-1 eval doc size)
        for eval_s in (1, 2):
            ec_list = [c for c in elig_list if assign[c] == eval_s]
            for ec in ec_list:
                if assign[ec] != eval_s:
                    continue
                cur_obj = compute_objective(split_n, split_comps, split_vec, total_dropped)
                best_swap = None
                best_obj = cur_obj
                for trc in train_elig:
                    if assign[trc] != 0:
                        continue
                    if abs(comp_eval_n[ec] - comp_eval_n[trc]) > 1:
                        continue
                    # Don't consider absurdly huge train components in swap
                    if comp_full_n[trc] > 60:
                        continue
                    apply_move(ec, 0)
                    apply_move(trc, eval_s)
                    obj = compute_objective(split_n, split_comps, split_vec, total_dropped)
                    apply_move(trc, 0)
                    apply_move(ec, eval_s)
                    if obj < best_obj - 1e-9:
                        best_obj = obj
                        best_swap = trc
                if best_swap is not None:
                    apply_move(ec, 0)
                    apply_move(best_swap, eval_s)
                    train_elig.remove(best_swap)
                    train_elig.append(ec)
                    improved = True

        if not improved:
            break

    # Assemble final splits
    train_docs: list[dict[str, Any]] = []
    val_docs: list[dict[str, Any]] = []
    test_docs: list[dict[str, Any]] = []
    dropped_docs_count = 0

    for cid in comp_ids:
        s = assign[cid]
        if s == 0:
            train_docs.extend(comp_full_docs[cid])
        elif s == 1:
            val_docs.extend(comp_eval_docs[cid])
            dropped_docs_count += comp_dropped_if_eval[cid]
        else:
            test_docs.extend(comp_eval_docs[cid])
            dropped_docs_count += comp_dropped_if_eval[cid]

    # Rescue >15 line-item documents whose component_id is disjoint from train and val
    train_val_comp_ids = {cid for cid, s in assign.items() if s in (0, 1)}
    test_dense_ood_docs: list[dict[str, Any]] = []
    excluded_gt15_docs = 0
    for cid, docs in sorted(gt15_by_comp.items()):
        if cid not in train_val_comp_ids:
            test_dense_ood_docs.extend(sorted(docs, key=lambda d: d["doc_id"]))
        else:
            excluded_gt15_docs += len(docs)

    train_docs.sort(key=lambda d: d["doc_id"])
    val_docs.sort(key=lambda d: d["doc_id"])
    test_docs.sort(key=lambda d: d["doc_id"])
    test_dense_ood_docs.sort(key=lambda d: d["doc_id"])

    summary = {
        "dropped_by_eval_cap": dropped_docs_count,
        "excluded_gt15_in_train_or_val_comp": excluded_gt15_docs,
        "giant_comps_in_val": sum(1 for c, s in assign.items() if s == 1 and comp_full_n[c] > 20),
        "giant_comps_in_test": sum(1 for c, s in assign.items() if s == 2 and comp_full_n[c] > 20),
        "giant_comps_in_train": sum(1 for c, s in assign.items() if s == 0 and comp_full_n[c] > 20),
        "final_objective": round(
            compute_objective(split_n, split_comps, split_vec, total_dropped), 4
        ),
    }

    return (
        {
            "train": train_docs,
            "val": val_docs,
            "test": test_docs,
            "test_dense_ood": test_dense_ood_docs,
        },
        summary,
    )


# ---------------------------------------------------------------------------
# Serialization & Verification Gate
# ---------------------------------------------------------------------------
def format_split_record(rec: dict[str, Any], split_name: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "doc_id": rec["doc_id"],
        "split": split_name,
        "image_path": f"data/images/{rec['doc_id']}.png",
        "image_width": rec["image_width"],
        "image_height": rec["image_height"],
        "degraded_image_path": (
            f"data/images_degraded/{rec['doc_id']}.png" if split_name == "test" else None
        ),
        "metadata": {
            "source": rec["source"],
            "document_type": rec["document_type"],
            "cluster_id": rec["cluster_id"],
            "component_id": rec["component_id"],
            "official_split": rec["official_split"],
            "currency_meta": rec["currency_meta"],
            "orientation": rec["orientation"],
            "page_skew_deg": rec["page_skew_deg"],
            "raw_line_item_count": rec["raw_line_item_count"],
            "line_item_count": rec["line_item_count"],
            "line_item_bucket": rec["line_item_bucket"],
            "vendor_norm": rec["vendor_norm"],
            "phash_hex": f"{rec['phash_u64']:016x}",
        },
        "target_direct": rec["target_direct"],
        "target_direct_json": rec["target_direct_json"],
        "multi_box_candidates": rec["multi_box_candidates"],
    }
    if split_name == "train":
        out["target_grounded"] = rec["target_grounded"]
        out["target_grounded_json"] = rec["target_grounded_json"]
    return out


def verify_all_gates(
    splits_serialized: dict[str, list[dict[str, Any]]],
    all_single_page_ids: list[str],
    phash_by_doc: dict[str, int],
) -> dict[str, Any]:
    """Run all mandatory Stage 1 assertions."""
    train = splits_serialized["train"]
    val = splits_serialized["val"]
    test = splits_serialized["test"]
    ood = splits_serialized["test_dense_ood"]

    # 1. Zero overlap for doc_id, cluster_id, component_id across primary splits
    primary_pairs = [("train", train), ("val", val), ("test", test)]
    for i in range(len(primary_pairs)):
        n1, s1 = primary_pairs[i]
        d1 = {r["doc_id"] for r in s1}
        c1 = {r["metadata"]["cluster_id"] for r in s1}
        k1 = {r["metadata"]["component_id"] for r in s1}
        for j in range(i + 1, len(primary_pairs)):
            n2, s2 = primary_pairs[j]
            d2 = {r["doc_id"] for r in s2}
            c2 = {r["metadata"]["cluster_id"] for r in s2}
            k2 = {r["metadata"]["component_id"] for r in s2}
            assert len(d1 & d2) == 0, f"doc_id overlap between {n1} and {n2}: {len(d1 & d2)}"
            assert len(c1 & c2) == 0, f"cluster_id overlap between {n1} and {n2}: {len(c1 & c2)}"
            assert len(k1 & k2) == 0, f"component_id overlap between {n1} and {n2}: {len(k1 & k2)}"

    # 2. test_dense_ood disjoint from train & val (and doc_id disjoint from test)
    ood_docs = {r["doc_id"] for r in ood}
    ood_clusters = {r["metadata"]["cluster_id"] for r in ood}
    ood_comps = {r["metadata"]["component_id"] for r in ood}
    test_docs_set = {r["doc_id"] for r in test}
    assert len(ood_docs & test_docs_set) == 0, "doc_id overlap between test_dense_ood and test"

    for name, s in [("train", train), ("val", val)]:
        sd = {r["doc_id"] for r in s}
        sc = {r["metadata"]["cluster_id"] for r in s}
        sk = {r["metadata"]["component_id"] for r in s}
        assert len(ood_docs & sd) == 0, f"doc_id overlap between test_dense_ood and {name}"
        assert len(ood_clusters & sc) == 0, f"cluster_id overlap between test_dense_ood and {name}"
        assert len(ood_comps & sk) == 0, f"component_id overlap between test_dense_ood and {name}"

    # 3. Exhaustive cross-split phash <= 8 check
    def count_cross_phash_le(s1: list[dict[str, Any]], s2: list[dict[str, Any]]) -> int:
        if not s1 or not s2:
            return 0
        h1 = u64_array_to_bytes(np.array([phash_by_doc[r["doc_id"]] for r in s1], dtype=np.uint64))
        h2 = u64_array_to_bytes(np.array([phash_by_doc[r["doc_id"]] for r in s2], dtype=np.uint64))
        count = 0
        for i0 in range(0, len(h1), 512):
            blk = h1[i0 : i0 + 512]
            xor_arr = np.bitwise_xor(blk[:, None, :], h2[None, :, :])
            dists = POPCOUNT_LUT[xor_arr].sum(axis=2)
            count += int(np.sum(dists <= PHASH_THRESHOLD))
        return count

    cross_phash = {
        "train_vs_val": count_cross_phash_le(train, val),
        "train_vs_test": count_cross_phash_le(train, test),
        "val_vs_test": count_cross_phash_le(val, test),
        "train_vs_test_dense_ood": count_cross_phash_le(train, ood),
        "val_vs_test_dense_ood": count_cross_phash_le(val, ood),
    }
    for pair_name, cnt in cross_phash.items():
        assert cnt == 0, f"Cross-split phash <= {PHASH_THRESHOLD} leakage in {pair_name}: {cnt} pairs"

    # 4. Component caps & unique component minimums
    val_comp_counts = Counter(r["metadata"]["component_id"] for r in val)
    test_comp_counts = Counter(r["metadata"]["component_id"] for r in test)
    train_comp_counts = Counter(r["metadata"]["component_id"] for r in train)
    ood_comp_counts = Counter(r["metadata"]["component_id"] for r in ood)

    val_max_per_comp = max(val_comp_counts.values()) if val_comp_counts else 0
    test_max_per_comp = max(test_comp_counts.values()) if test_comp_counts else 0
    assert val_max_per_comp <= MAX_EVAL_DOCS_PER_COMPONENT, f"val max_docs_per_comp={val_max_per_comp} > 5"
    assert test_max_per_comp <= MAX_EVAL_DOCS_PER_COMPONENT, f"test max_docs_per_comp={test_max_per_comp} > 5"
    assert len(val_comp_counts) >= MIN_VAL_COMPONENTS, f"val unique comps={len(val_comp_counts)} < {MIN_VAL_COMPONENTS}"
    assert len(test_comp_counts) >= MIN_TEST_COMPONENTS, f"test unique comps={len(test_comp_counts)} < {MIN_TEST_COMPONENTS}"

    # 5. Schema, key order, line-item bounds, and grounded box validity
    for sname, sdocs in splits_serialized.items():
        for r in sdocs:
            td = r["target_direct"]
            td_json = r["target_direct_json"]
            assert list(td.keys()) == TOP_LEVEL_KEYS, f"Bad top-level keys in {r['doc_id']}"
            assert "\n" not in td_json and "\r" not in td_json, f"Multiline JSON in {r['doc_id']}"
            parsed = json.loads(td_json)
            assert list(parsed.keys()) == TOP_LEVEL_KEYS
            assert parsed == td

            n_li = len(td["line_items"])
            if sname in ("train", "val", "test"):
                assert 0 <= n_li <= MAX_PRIMARY_LINE_ITEMS, f"Line item count {n_li} out of [0,15] in {sname}/{r['doc_id']}"
            else:
                assert n_li > MAX_PRIMARY_LINE_ITEMS, f"Line item count {n_li} <= 15 in test_dense_ood/{r['doc_id']}"

            for row in td["line_items"]:
                assert list(row.keys()) == LINE_ITEM_KEYS
                assert any(row[k] is not None for k in LINE_ITEM_KEYS), f"All-null row in {r['doc_id']}"

            if sname == "train":
                tg = r["target_grounded"]
                tg_json = r["target_grounded_json"]
                assert list(tg.keys()) == TOP_LEVEL_KEYS
                assert "\n" not in tg_json and "\r" not in tg_json
                assert json.loads(tg_json) == tg
                for hk in HEADER_KEYS:
                    if td[hk] is None:
                        assert tg[hk] is None
                    else:
                        assert list(tg[hk].keys()) == ["box", "val"]
                        assert tg[hk]["val"] == td[hk]
                        bx = tg[hk]["box"]
                        assert len(bx) == 4 and all(isinstance(v, int) for v in bx)
                        assert 0 <= bx[0] <= bx[2] <= 1000 and 0 <= bx[1] <= bx[3] <= 1000
                assert len(tg["line_items"]) == len(td["line_items"])
                for grow, drow in zip(tg["line_items"], td["line_items"]):
                    assert list(grow.keys()) == GROUNDED_LINE_ITEM_KEYS
                    rb = grow["row_box"]
                    assert len(rb) == 4 and all(isinstance(v, int) for v in rb)
                    assert 0 <= rb[0] <= rb[2] <= 1000 and 0 <= rb[1] <= rb[3] <= 1000
                    for col in LINE_ITEM_KEYS:
                        if drow[col] is None:
                            assert grow[col] is None
                        else:
                            assert list(grow[col].keys()) == ["box", "val"]
                            assert grow[col]["val"] == drow[col]
                            bx = grow[col]["box"]
                            assert len(bx) == 4 and all(isinstance(v, int) for v in bx)
                            assert 0 <= bx[0] <= bx[2] <= 1000 and 0 <= bx[1] <= bx[3] <= 1000

    # 6. Verify 100% of PNGs in data/images/ and data/images_degraded/
    master_pngs = sorted(IMAGES_DIR.glob("*.png"))
    expected_master = {f"{did}.png" for did in all_single_page_ids}
    actual_master = {p.name for p in master_pngs}
    assert expected_master.issubset(actual_master), (
        f"Missing master PNGs: {len(expected_master - actual_master)}"
    )

    master_dims: dict[str, tuple[int, int]] = {}
    for p in tqdm(master_pngs, desc="Verifying data/images/ PNGs", unit="img"):
        with Image.open(p) as im:
            w, h = im.size
            assert w % PATCH_ALIGN == 0 and h % PATCH_ALIGN == 0, f"{p.name}: ({w},{h}) not multiple of 32"
            assert max(w, h) <= MAX_LONG_EDGE and min(w, h) <= MAX_SHORT_EDGE, f"{p.name}: ({w},{h}) exceeds 1792x1344"
            master_dims[p.stem] = (w, h)

    degraded_pngs = sorted(IMAGES_DEGRADED_DIR.glob("*.png"))
    expected_degraded = {f"{r['doc_id']}.png" for r in test}
    actual_degraded = {p.name for p in degraded_pngs}
    assert expected_degraded == actual_degraded, (
        f"Degraded PNG set mismatch: missing={len(expected_degraded - actual_degraded)}, extra={len(actual_degraded - expected_degraded)}"
    )

    for p in tqdm(degraded_pngs, desc="Verifying data/images_degraded/ PNGs", unit="img"):
        with Image.open(p) as im:
            w, h = im.size
            assert w % PATCH_ALIGN == 0 and h % PATCH_ALIGN == 0, f"degraded/{p.name}: ({w},{h}) not multiple of 32"
            assert max(w, h) <= MAX_LONG_EDGE and min(w, h) <= MAX_SHORT_EDGE, f"degraded/{p.name}: ({w},{h}) exceeds 1792x1344"
            assert (w, h) == master_dims[p.stem], (
                f"degraded/{p.name} dims {(w, h)} != master {master_dims[p.stem]}"
            )

    return {
        "cross_phash_le_8": cross_phash,
        "unique_components": {
            "train": len(train_comp_counts),
            "val": len(val_comp_counts),
            "test": len(test_comp_counts),
            "test_dense_ood": len(ood_comp_counts),
        },
        "max_docs_per_component": {
            "train": max(train_comp_counts.values()) if train_comp_counts else 0,
            "val": val_max_per_comp,
            "test": test_max_per_comp,
            "test_dense_ood": max(ood_comp_counts.values()) if ood_comp_counts else 0,
        },
        "verified_master_pngs": len(master_pngs),
        "verified_degraded_pngs": len(degraded_pngs),
    }


# ---------------------------------------------------------------------------
# Reporting Helpers
# ---------------------------------------------------------------------------
def fmt_pct(n: int, d: int) -> str:
    return f"{(100.0 * n / d):.1f}%" if d else "0.0%"


def print_verification_report(
    giant_info: dict[str, Any],
    edge_stats: dict[str, int],
    split_summary: dict[str, Any],
    splits_serialized: dict[str, list[dict[str, Any]]],
    gate_stats: dict[str, Any],
    total_single_page: int,
    total_dropped_empty_rows: int,
    docs_with_dropped_empty_rows: int,
    nonzero_skew_docs: int,
) -> None:
    print("\n" + "=" * 88)
    print("STAGE 1 VERIFICATION SUMMARY")
    print("=" * 88)

    # (a) Giant-component comparison table
    print("\n(a) GIANT-COMPONENT COMPARISON (>20 vs 1-20 <=15-row docs per component)")
    print("-" * 88)
    print(
        f"Components: >20 = {giant_info['n_gt20_comps']} comps ({giant_info['n_gt20_docs']} docs) | "
        f"1-20 = {giant_info['n_le20_comps']} comps ({giant_info['n_le20_docs']} docs)"
    )
    print(f"{'Dimension / Value':<26} | {'>20-doc Comps':>20} | {'1-20-doc Comps':>20} | {'Gap (pp)':>10}")
    print("-" * 88)
    for src in giant_info["all_sources"]:
        c1, c2 = giant_info["src_gt20"][src], giant_info["src_le20"][src]
        p1 = 100.0 * c1 / max(giant_info["n_gt20_docs"], 1)
        p2 = 100.0 * c2 / max(giant_info["n_le20_docs"], 1)
        print(
            f"{'source:' + src:<26} | {c1:>6} ({p1:>5.1f}%)      | {c2:>6} ({p2:>5.1f}%)      | {p1 - p2:>+9.1f}"
        )
    print("-" * 88)
    for dt in giant_info["all_dtypes"]:
        c1, c2 = giant_info["dt_gt20"][dt], giant_info["dt_le20"][dt]
        p1 = 100.0 * c1 / max(giant_info["n_gt20_docs"], 1)
        p2 = 100.0 * c2 / max(giant_info["n_le20_docs"], 1)
        print(
            f"{'type:' + dt:<26} | {c1:>6} ({p1:>5.1f}%)      | {c2:>6} ({p2:>5.1f}%)      | {p1 - p2:>+9.1f}"
        )
    decision_str = (
        "SUBSTANTIALLY DIFFERENT -> Include ALL components in disjoint split pool, cap val/test <= 5 docs/component, NEVER recycle dropped docs to train."
        if giant_info["substantially_different"]
        else "CONSISTENT -> Assign >20-doc components to train, sample val/test from 1-20-doc components (<= 5 docs/component)."
    )
    print(
        f"\nMax gap: source={giant_info['max_src_diff_pp']:.1f}pp, "
        f"document_type={giant_info['max_dt_diff_pp']:.1f}pp -> {decision_str}"
    )

    # (b) Split counts & stratification tables
    print("\n(b) SPLIT COUNTS & STRATIFICATION TABLES")
    print("-" * 88)
    print(
        f"Single-page docs: {total_single_page:,} | Non-zero skew (|theta|>=0.1 deg): {nonzero_skew_docs:,} "
        f"({fmt_pct(nonzero_skew_docs, total_single_page)})"
    )
    print(
        f"All-null mapped rows dropped: {total_dropped_empty_rows:,} across {docs_with_dropped_empty_rows:,} docs"
    )
    print(
        f"Docs excluded by val/test <=5 per-component cap (never recycled to train): "
        f"{split_summary['dropped_by_eval_cap']:,}"
    )
    print(
        f">15-row docs excluded (component in train or val): "
        f"{split_summary['excluded_gt15_in_train_or_val_comp']:,}"
    )
    print(
        f"Giant (>20) components placed: train={split_summary['giant_comps_in_train']}, "
        f"val={split_summary['giant_comps_in_val']}, test={split_summary['giant_comps_in_test']}"
    )

    split_order = ["train", "val", "test", "test_dense_ood"]
    print(f"\n{'Split':<16} | {'Docs':>6} | {'Unique Comps':>12} | {'Unique Clusters':>15} | {'Max/Comp':>8}")
    print("-" * 88)
    for sn in split_order:
        sdocs = splits_serialized[sn]
        n_cl = len({r["metadata"]["cluster_id"] for r in sdocs})
        print(
            f"{sn:<16} | {len(sdocs):>6} | {gate_stats['unique_components'][sn]:>12} | "
            f"{n_cl:>15} | {gate_stats['max_docs_per_component'][sn]:>8}"
        )

    def print_strat_axis(title: str, key_fn, ordered_keys: list[str]) -> None:
        print(f"\nStratification — {title}:")
        header = f"{'Category':<18} | " + " | ".join(f"{sn:>16}" for sn in split_order)
        print(header)
        print("-" * len(header))
        for k in ordered_keys:
            cells = []
            for sn in split_order:
                sdocs = splits_serialized[sn]
                cnt = sum(1 for r in sdocs if key_fn(r) == k)
                cells.append(f"{cnt:>5} ({fmt_pct(cnt, len(sdocs)):>5})")
            print(f"{k:<18} | " + " | ".join(f"{c:>16}" for c in cells))

    print_strat_axis("source", lambda r: r["metadata"]["source"], ["pif", "ucsf"])
    print_strat_axis(
        "line_item_bucket", lambda r: r["metadata"]["line_item_bucket"], ["0", "1-5", "6-15", ">15"]
    )
    all_dts = sorted(
        {r["metadata"]["document_type"] for s in splits_serialized.values() for r in s},
        key=lambda dt: -sum(
            1 for s in splits_serialized.values() for r in s if r["metadata"]["document_type"] == dt
        ),
    )
    print_strat_axis("document_type", lambda r: r["metadata"]["document_type"], all_dts)
    print_strat_axis("orientation", lambda r: r["metadata"]["orientation"], ["portrait", "landscape"])

    # (c) Component graph & leakage-check results
    print("\n(c) COMPONENT GRAPH & ZERO-LEAKAGE VERIFICATION GATE")
    print("-" * 88)
    print(f"Graph merges: {json.dumps(edge_stats)}")
    print(f"Cross-split phash <= {PHASH_THRESHOLD} pairs: {json.dumps(gate_stats['cross_phash_le_8'])}")
    print(
        f"Verified PNGs: data/images/ = {gate_stats['verified_master_pngs']:,} | "
        f"data/images_degraded/ = {gate_stats['verified_degraded_pngs']:,} "
        f"(100% RGB, 32px-aligned, <= 1792x1344, degraded dims exact-matched)"
    )
    print("ALL MANDATORY ASSERTIONS PASSED: ZERO LEAKAGE CONFIRMED.")

    # (d) 3 full sample records for manual review
    print("\n(d) 3 FULL SAMPLE RECORDS FOR MANUAL REVIEW")
    print("-" * 88)

    # Sample 1: zero-item doc (prefer val or test with clean header fields)
    zero_candidates = [
        r for r in splits_serialized["val"] + splits_serialized["test"]
        if r["metadata"]["line_item_count"] == 0
        and sum(1 for k in HEADER_KEYS if r["target_direct"][k] is not None) >= 6
    ]
    if not zero_candidates:
        zero_candidates = [r for r in splits_serialized["train"] if r["metadata"]["line_item_count"] == 0]
    sample_zero = zero_candidates[0]

    # Sample 2: multi-item doc (prefer val or test with 3-5 line items & non-trivial multi-box candidates)
    multi_candidates = [
        r for r in splits_serialized["test"] + splits_serialized["val"]
        if 3 <= r["metadata"]["line_item_count"] <= 5
        and sum(1 for k in HEADER_KEYS if r["target_direct"][k] is not None) >= 8
        and any(len(v) > 1 for v in r["multi_box_candidates"]["headers"].values())
    ]
    if not multi_candidates:
        multi_candidates = [
            r for r in splits_serialized["test"] if 3 <= r["metadata"]["line_item_count"] <= 5
        ]
    sample_multi = multi_candidates[0]

    # Sample 3: [MODE: GROUNDED] train target (2-4 line items, non-zero skew if available)
    grounded_candidates = [
        r for r in splits_serialized["train"]
        if 2 <= r["metadata"]["line_item_count"] <= 4
        and sum(1 for k in HEADER_KEYS if r["target_direct"][k] is not None) >= 8
        and abs(r["metadata"]["page_skew_deg"]) >= 0.1
    ]
    if not grounded_candidates:
        grounded_candidates = [
            r for r in splits_serialized["train"] if 2 <= r["metadata"]["line_item_count"] <= 4
        ]
    sample_grounded = grounded_candidates[0]

    print("\n--- SAMPLE 1: ZERO-ITEM DOCUMENT ---")
    print(json.dumps(sample_zero, indent=2, ensure_ascii=False))

    print("\n--- SAMPLE 2: MULTI-ITEM DOCUMENT (WITH MULTI-BOX CANDIDATES) ---")
    print(json.dumps(sample_multi, indent=2, ensure_ascii=False))

    print("\n--- SAMPLE 3: [MODE: GROUNDED] TRAIN TARGET ---")
    print(json.dumps(sample_grounded, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Multiprocessing Runner (ProcessPoolExecutor with subprocess-shard fallback)
# ---------------------------------------------------------------------------
def _run_worker_shard(mode: str, in_path: str, out_path: str) -> None:
    tasks = json.loads(pathlib.Path(in_path).read_text(encoding="utf-8"))
    fn = _render_one_pdf if mode == "render" else _degrade_one_image
    results = [fn(tuple(t)) for t in tasks]
    pathlib.Path(out_path).write_text(json.dumps(results), encoding="utf-8")


def run_parallel_tasks(
    mode: str,
    tasks: list[tuple[Any, ...]],
    workers: int,
    desc: str,
    unit: str,
    chunksize: int = 16,
) -> list[dict[str, Any]]:
    fn = _render_one_pdf if mode == "render" else _degrade_one_image
    if workers <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tqdm(tasks, desc=desc, unit=unit)]

    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            return list(
                tqdm(
                    pool.map(fn, tasks, chunksize=chunksize),
                    total=len(tasks),
                    desc=f"{desc} ({workers} workers)",
                    unit=unit,
                )
            )
    except PermissionError:
        # Sandboxed macOS environments block POSIX semaphore sysconf; fall back to
        # clean multi-process shard workers via subprocess.Popen (true multi-core, no semaphores).
        n_shards = min(workers, len(tasks))
        shards: list[list[list[Any]]] = [[] for _ in range(n_shards)]
        for i, t in enumerate(tasks):
            shards[i % n_shards].append(list(t))

        tmp_root = SPLITS_DIR / ".tmp_shards"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(tmp_root)) as tmpdir:
            tmp_p = pathlib.Path(tmpdir)
            procs: list[tuple[subprocess.Popen[str], pathlib.Path]] = []
            for idx, shard_tasks in enumerate(shards):
                in_f = tmp_p / f"in_{idx}.json"
                out_f = tmp_p / f"out_{idx}.json"
                in_f.write_text(json.dumps(shard_tasks), encoding="utf-8")
                cmd = [
                    sys.executable,
                    str(pathlib.Path(__file__).resolve()),
                    "--internal-worker",
                    mode,
                    str(in_f),
                    str(out_f),
                ]
                procs.append((subprocess.Popen(cmd), out_f))

            print(f"{desc} ({n_shards} subprocess workers)...", flush=True)
            all_results: list[dict[str, Any]] = []
            for proc, out_f in procs:
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"Worker shard failed with exit code {rc}")
                all_results.extend(json.loads(out_f.read_text(encoding="utf-8")))
            return all_results


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: DocILE image rendering & zero-leakage splits.")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 4) - 2)),
        help="Number of multiprocessing workers for PDF rendering and image degradation.",
    )
    parser.add_argument(
        "--internal-worker",
        nargs=3,
        metavar=("MODE", "IN_JSON", "OUT_JSON"),
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    if args.internal_worker is not None:
        _run_worker_shard(args.internal_worker[0], args.internal_worker[1], args.internal_worker[2])
        return

    t0 = time.time()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DEGRADED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load official train/val split lists and filter to real human-annotated single-page docs
    official_train = set(json.loads((DATA_DOCILE_DIR / "train.json").read_text(encoding="utf-8")))
    official_val = set(json.loads((DATA_DOCILE_DIR / "val.json").read_text(encoding="utf-8")))
    trainval_ids = json.loads((DATA_DOCILE_DIR / "trainval.json").read_text(encoding="utf-8"))

    ann_dir = DATA_DOCILE_DIR / "annotations"
    ocr_dir = DATA_DOCILE_DIR / "ocr"
    pdf_dir = DATA_DOCILE_DIR / "pdfs"

    single_page_raw: dict[str, dict[str, Any]] = {}
    for did in tqdm(trainval_ids, desc="Filtering single-page annotations", unit="doc"):
        doc = json.loads((ann_dir / f"{did}.json").read_text(encoding="utf-8"))
        if int(doc["metadata"]["page_count"]) == 1:
            single_page_raw[did] = doc

    single_page_ids = sorted(single_page_raw.keys())
    print(f"Eligible single-page human-annotated DocILE docs: {len(single_page_ids):,} / {len(trainval_ids):,}")

    # 2. Render 300 DPI -> 32px-aligned <= 1792x1344 PNGs (multiprocessing + skip-if-exists)
    render_tasks = [
        (did, str(pdf_dir / f"{did}.pdf"), str(IMAGES_DIR / f"{did}.png"))
        for did in single_page_ids
    ]
    render_list = run_parallel_tasks(
        mode="render",
        tasks=render_tasks,
        workers=args.workers,
        desc="Rendering 300 DPI PNGs",
        unit="pdf",
        chunksize=16,
    )
    render_results: dict[str, dict[str, Any]] = {}
    skipped_cnt = 0
    for res in render_list:
        render_results[res["doc_id"]] = res
        if res["skipped"]:
            skipped_cnt += 1

    print(
        f"Image rendering complete: {len(render_results):,} total "
        f"({len(render_results) - skipped_cnt:,} rendered, {skipped_cnt:,} skipped-existing) "
        f"in {time.time() - t0:.1f}s"
    )

    # 3. Build [MODE: DIRECT], [MODE: GROUNDED], and multi-box candidates for all single-page docs
    doc_records: list[dict[str, Any]] = []
    total_dropped_empty_rows = 0
    docs_with_dropped_empty_rows = 0
    nonzero_skew_docs = 0

    for did in tqdm(single_page_ids, desc="Building deskewed JSON targets", unit="doc"):
        doc = single_page_raw[did]
        ocr_doc = json.loads((ocr_dir / f"{did}.json").read_text(encoding="utf-8"))
        rr = render_results[did]
        w, h = rr["width"], rr["height"]

        built = build_doc_targets(doc, ocr_doc, w, h)
        if built["dropped_empty_mapped_rows"] > 0:
            total_dropped_empty_rows += built["dropped_empty_mapped_rows"]
            docs_with_dropped_empty_rows += 1
        if built["page_skew_deg"] != 0.0:
            nonzero_skew_docs += 1

        meta = doc["metadata"]
        orientation = "portrait" if h >= w else "landscape"
        vnorm = normalize_vendor_entity(built["target_direct"]["vendor_name"])
        n_li = built["line_item_count"]

        doc_records.append(
            {
                "doc_id": did,
                "image_width": w,
                "image_height": h,
                "phash_u64": rr["phash_u64"],
                "source": str(meta.get("source", "unknown")),
                "document_type": str(meta.get("document_type", "unknown")),
                "cluster_id": int(meta["cluster_id"]),
                "official_split": "train" if did in official_train else ("val" if did in official_val else "unknown"),
                "currency_meta": str(meta.get("currency", "unknown")),
                "orientation": orientation,
                "vendor_norm": vnorm,
                "page_skew_deg": built["page_skew_deg"],
                "raw_line_item_count": built["raw_line_item_count"],
                "line_item_count": n_li,
                "line_item_bucket": line_item_bucket(n_li),
                "target_direct": built["target_direct"],
                "target_direct_json": built["target_direct_json"],
                "target_grounded": built["target_grounded"],
                "target_grounded_json": built["target_grounded_json"],
                "multi_box_candidates": built["multi_box_candidates"],
            }
        )

    # 4. Connected-component leakage graph over ALL single-page docs (<=15 and >15)
    print("Building connected-component leakage graph (cluster_id + phash<=8 + fuzzy vendor_name)...")
    doc_to_comp, edge_stats = build_connected_components(doc_records)
    for rec in doc_records:
        rec["component_id"] = doc_to_comp[rec["doc_id"]]

    le15_by_comp: dict[int, list[dict[str, Any]]] = defaultdict(list)
    gt15_by_comp: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in doc_records:
        if rec["line_item_count"] <= MAX_PRIMARY_LINE_ITEMS:
            le15_by_comp[rec["component_id"]].append(rec)
        else:
            gt15_by_comp[rec["component_id"]].append(rec)

    substantially_different, giant_info = compare_giant_components(le15_by_comp)

    print("Running stratified disjoint component split optimizer (seed=42)...")
    raw_splits, split_summary = assign_stratified_splits(
        le15_by_comp=le15_by_comp,
        gt15_by_comp=gt15_by_comp,
        include_giant_in_eval=substantially_different,
        seed=SEED,
    )

    # 5. Generate deterministic degraded PNGs for the `test` split (seed=42)
    # Clean any stale degraded PNGs from prior runs so test_degraded matches test 1:1
    test_doc_id_set = {r["doc_id"] for r in raw_splits["test"]}
    for old_png in IMAGES_DEGRADED_DIR.glob("*.png"):
        if old_png.stem not in test_doc_id_set:
            old_png.unlink()

    degrade_tasks = [
        (
            r["doc_id"],
            str(IMAGES_DIR / f"{r['doc_id']}.png"),
            str(IMAGES_DEGRADED_DIR / f"{r['doc_id']}.png"),
            SEED,
        )
        for r in raw_splits["test"]
    ]
    degrade_logs = run_parallel_tasks(
        mode="degrade",
        tasks=degrade_tasks,
        workers=args.workers,
        desc="Generating degraded test PNGs",
        unit="img",
        chunksize=8,
    )

    # 6. Serialize and write split JSONs
    splits_serialized: dict[str, list[dict[str, Any]]] = {}
    for sname in ("train", "val", "test", "test_dense_ood"):
        serialized = [format_split_record(r, sname) for r in raw_splits[sname]]
        splits_serialized[sname] = serialized
        out_path = SPLITS_DIR / f"{sname}.json"
        out_path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {out_path} ({len(serialized):,} docs, {out_path.stat().st_size / 1e6:.2f} MB)")

    # 7. Mandatory Verification Gate Assertions
    phash_by_doc = {r["doc_id"]: r["phash_u64"] for r in doc_records}
    gate_stats = verify_all_gates(
        splits_serialized=splits_serialized,
        all_single_page_ids=single_page_ids,
        phash_by_doc=phash_by_doc,
    )

    # Save concise summary metadata alongside splits for reproducibility
    meta_summary = {
        "seed": SEED,
        "total_single_page_docs": len(single_page_ids),
        "nonzero_skew_docs": nonzero_skew_docs,
        "dropped_empty_mapped_rows": total_dropped_empty_rows,
        "docs_with_dropped_empty_rows": docs_with_dropped_empty_rows,
        "edge_stats": edge_stats,
        "giant_component_substantially_different": substantially_different,
        "split_counts": {k: len(v) for k, v in splits_serialized.items()},
        "split_summary": split_summary,
        "gate_stats": gate_stats,
        "degraded_test_count": len(degrade_logs),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (SPLITS_DIR / "split_summary.json").write_text(
        json.dumps(meta_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 8. Print full review report
    print_verification_report(
        giant_info=giant_info,
        edge_stats=edge_stats,
        split_summary=split_summary,
        splits_serialized=splits_serialized,
        gate_stats=gate_stats,
        total_single_page=len(single_page_ids),
        total_dropped_empty_rows=total_dropped_empty_rows,
        docs_with_dropped_empty_rows=docs_with_dropped_empty_rows,
        nonzero_skew_docs=nonzero_skew_docs,
    )
    print(f"\nTotal Stage 1 runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
