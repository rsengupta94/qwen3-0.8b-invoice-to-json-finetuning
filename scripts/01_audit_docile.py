#!/usr/bin/env python3
"""Read-only audit of the locally downloaded DocILE annotated-trainval dataset.

Inspects `data/docile` without modifying or deleting any dataset files and writes
a Markdown audit report to `docs/docile_audit_report.md`.
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import re
import subprocess
from collections import Counter, defaultdict
from importlib import metadata as importlib_metadata
from typing import Any

import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

DATA_DIR = pathlib.Path("data/docile")
REPORT_PATH = pathlib.Path("docs/docile_audit_report.md")
TOKENIZER_ID = "Qwen/Qwen3.5-0.8B"
PDF_SAMPLE_SIZE = 50
PDF_SAMPLE_SEED = 42


def pct(num: int | float, denom: int | float) -> float:
    return (100.0 * num / denom) if denom else 0.0


def fmt_pct(num: int | float, denom: int | float, digits: int = 1) -> str:
    return f"{pct(num, denom):.{digits}f}%"


def percentiles(values: list[int | float], qs: list[float]) -> dict[float, float]:
    if not values:
        return {q: 0.0 for q in qs}
    arr = np.asarray(values, dtype=float)
    res = np.percentile(arr, qs)
    return {q: float(v) for q, v in zip(qs, res)}


def normalize_text(text: str) -> str:
    return text.strip().lower()


def resolve_boxes_value(boxes: list[dict[str, Any]]) -> str | None:
    """Deterministically resolve 1+ annotation boxes for a single field into a string.

    Boxes are sorted in top-to-bottom, left-to-right reading order using their
    normalized bounding box `(y0, x0)`. The first non-empty stripped text is
    returned. This keeps prototype JSON targets compact and deterministic while
    preserving exact surface formatting from the dataset.
    """
    if not boxes:
        return None
    ordered = sorted(
        boxes,
        key=lambda b: (
            round(float(b["bbox"][1]), 4),
            round(float(b["bbox"][0]), 4),
        ),
    )
    for b in ordered:
        txt = (b.get("text") or "").strip()
        if txt:
            return txt
    return None


def inspect_pdf_geometry(pdf_path: pathlib.Path) -> dict[str, Any]:
    """Run `pdfinfo` on a PDF and return oriented page dimensions in points."""
    proc = subprocess.run(
        ["pdfinfo", str(pdf_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    width_pt = None
    height_pt = None
    rot = 0
    for line in proc.stdout.splitlines():
        if line.startswith("Page size:"):
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*x\s*([0-9]+(?:\.[0-9]+)?)\s*pts", line)
            if m:
                width_pt = float(m.group(1))
                height_pt = float(m.group(2))
        elif line.startswith("Page rot:"):
            m = re.search(r"(-?\d+)", line)
            if m:
                rot = int(m.group(1)) % 360

    if width_pt is None or height_pt is None:
        raise RuntimeError(f"Could not parse pdfinfo Page size for {pdf_path}")

    if rot in (90, 270):
        width_pt, height_pt = height_pt, width_pt

    aspect = width_pt / height_pt
    if abs(width_pt - height_pt) <= 1.0:
        orientation = "square"
    elif height_pt > width_pt:
        orientation = "portrait"
    else:
        orientation = "landscape"

    return {
        "width_pt": width_pt,
        "height_pt": height_pt,
        "rot": rot,
        "aspect_ratio": aspect,
        "orientation": orientation,
        "width_in": width_pt / 72.0,
        "height_in": height_pt / 72.0,
    }


def load_all_annotations(data_dir: pathlib.Path) -> tuple[dict[str, list[str]], dict[str, dict[str, Any]]]:
    splits: dict[str, list[str]] = {}
    for split_name in ("train", "val", "trainval", "test"):
        split_file = data_dir / f"{split_name}.json"
        if split_file.exists():
            splits[split_name] = json.loads(split_file.read_text(encoding="utf-8"))

    ann_dir = data_dir / "annotations"
    docs: dict[str, dict[str, Any]] = {}
    ann_files = sorted(ann_dir.glob("*.json"))
    for p in tqdm(ann_files, desc="Reading annotations", unit="doc"):
        docid = p.stem
        docs[docid] = json.loads(p.read_text(encoding="utf-8"))

    return splits, docs


def page_bucket(page_count: int) -> str:
    if page_count == 1:
        return "1 page"
    if page_count == 2:
        return "2 pages"
    if page_count == 3:
        return "3 pages"
    return ">3 pages"


def build_prototype_a(doc: dict[str, Any], top_kile_fields: list[str]) -> dict[str, str | None]:
    by_ft: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fe in doc.get("field_extractions", []):
        by_ft[fe["fieldtype"]].append(fe)
    return {ft: resolve_boxes_value(by_ft.get(ft, [])) for ft in top_kile_fields}


def build_prototype_b(
    doc: dict[str, Any],
    top_kile_fields: list[str],
    top_lir_fields: list[str],
    max_line_items: int | None = None,
) -> dict[str, Any]:
    by_ft: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fe in doc.get("field_extractions", []):
        by_ft[fe["fieldtype"]].append(fe)

    result: dict[str, Any] = {ft: resolve_boxes_value(by_ft.get(ft, [])) for ft in top_kile_fields}

    by_li: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for li in doc.get("line_item_extractions", []):
        by_li[int(li["line_item_id"])][li["fieldtype"]].append(li)

    line_items = []
    sorted_li_ids = sorted(by_li.keys())
    if max_line_items is not None:
        sorted_li_ids = sorted_li_ids[:max_line_items]

    for lid in sorted_li_ids:
        row_boxes = by_li[lid]
        row_obj = {ft: resolve_boxes_value(row_boxes.get(ft, [])) for ft in top_lir_fields}
        line_items.append(row_obj)

    result["line_items"] = line_items
    return result


def compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def format_raw_annotations_for_sample(doc: dict[str, Any]) -> str:
    lines: list[str] = []
    kile = sorted(
        doc.get("field_extractions", []),
        key=lambda x: (x["fieldtype"], round(x["bbox"][1], 3), round(x["bbox"][0], 3)),
    )
    lines.append(f"KILE field_extractions ({len(kile)} boxes):")
    for fe in kile:
        bbox = [round(v, 3) for v in fe["bbox"]]
        text_repr = repr(fe["text"])
        lines.append(f"  - {fe['fieldtype']}: {text_repr}  (page={fe['page']}, bbox={bbox})")

    lir = sorted(
        doc.get("line_item_extractions", []),
        key=lambda x: (int(x["line_item_id"]), x["fieldtype"], round(x["bbox"][1], 3), round(x["bbox"][0], 3)),
    )
    lines.append(f"\nLIR line_item_extractions ({len(lir)} boxes):")
    if not lir:
        lines.append("  (none)")
    else:
        current_lid = None
        for li in lir:
            lid = int(li["line_item_id"])
            if lid != current_lid:
                lines.append(f"  [line_item_id={lid}]")
                current_lid = lid
            bbox = [round(v, 3) for v in li["bbox"]]
            lines.append(f"    - {li['fieldtype']}: {repr(li['text'])}  (bbox={bbox})")

    return "\n".join(lines)


def select_sample_documents(
    single_page_ids: list[str],
    docs: dict[str, dict[str, Any]],
    top12_kile: list[str],
    top5_lir: list[str],
) -> list[tuple[str, str]]:
    """Deterministically pick 3 representative single-page sample documents."""
    ucsf_candidates = []
    pif_candidates = []
    sparse_candidates = []

    for docid in sorted(single_page_ids):
        doc = docs[docid]
        meta = doc["metadata"]
        src = meta.get("source")
        dtype = meta.get("document_type")
        li_ids = {int(x["line_item_id"]) for x in doc.get("line_item_extractions", [])}
        n_li = len(li_ids)

        proto_b = build_prototype_b(doc, top12_kile, top5_lir)
        n_null_kile = sum(1 for ft in top12_kile if proto_b[ft] is None)
        n_present_kile = len(top12_kile) - n_null_kile

        # Distinct LIR columns populated among top5
        li_cols_used = sum(
            1 for col in top5_lir if any(row[col] is not None for row in proto_b["line_items"])
        )

        if src == "ucsf" and dtype == "tax_invoice" and 3 <= n_li <= 5 and n_present_kile >= 7 and li_cols_used >= 4:
            ucsf_candidates.append((abs(n_li - 4), -n_present_kile, len(doc["field_extractions"]), docid))

        if src == "pif" and 3 <= n_li <= 5 and n_present_kile >= 7 and li_cols_used >= 3:
            pif_candidates.append((0 if dtype == "tax_invoice" else 1, abs(n_li - 4), -n_present_kile, docid))

        if dtype in ("tax_invoice", "receipt", "credit_note", "proforma") and n_null_kile >= 8 and n_li <= 3:
            sparse_candidates.append((-n_null_kile, n_li, docid))

    ucsf_candidates.sort()
    pif_candidates.sort()
    sparse_candidates.sort()

    chosen: list[tuple[str, str]] = []
    used: set[str] = set()

    if ucsf_candidates:
        docid = ucsf_candidates[0][-1]
        chosen.append(("Sample 1 — UCSF Corporate Invoice with Line Items", docid))
        used.add(docid)

    for cand in pif_candidates:
        docid = cand[-1]
        if docid not in used:
            chosen.append(("Sample 2 — PIF Broadcast Invoice with Line Items", docid))
            used.add(docid)
            break

    for cand in sparse_candidates:
        docid = cand[-1]
        if docid not in used:
            chosen.append(("Sample 3 — Sparse Invoice with Many `null` Header Fields", docid))
            used.add(docid)
            break

    return chosen


def main() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    # ------------------------------------------------------------------
    # 1. License & Files Check
    # ------------------------------------------------------------------
    license_candidates = sorted(
        p
        for p in DATA_DIR.rglob("*")
        if p.is_file()
        and any(k in p.name.lower() for k in ("license", "term", "readme", "copying", "notice"))
    )

    top_entries = sorted(DATA_DIR.iterdir(), key=lambda p: p.name)
    dir_counts = {
        p.name: sum(1 for _ in p.iterdir())
        for p in top_entries
        if p.is_dir()
    }
    top_files = [(p.name, p.stat().st_size) for p in top_entries if p.is_file()]

    pkg_version = importlib_metadata.version("docile-benchmark")
    pkg_meta = importlib_metadata.metadata("docile-benchmark")
    pkg_license_summary = pkg_meta.get("License") or "MIT (per package LICENSE file)"

    splits, docs = load_all_annotations(DATA_DIR)
    doc_to_split: dict[str, str] = {}
    for sname in ("train", "val"):
        for did in splits.get(sname, []):
            doc_to_split[did] = sname

    # Verify PDF/OCR/annotation completeness per split
    pdf_dir = DATA_DIR / "pdfs"
    ocr_dir = DATA_DIR / "ocr"
    split_verification: list[dict[str, Any]] = []
    for sname, ids in splits.items():
        has_ann = sum(1 for d in ids if d in docs)
        has_kile_or_lir = sum(
            1
            for d in ids
            if d in docs and (len(docs[d].get("field_extractions", [])) > 0 or len(docs[d].get("line_item_extractions", [])) > 0)
        )
        has_pdf = sum(1 for d in ids if (pdf_dir / f"{d}.pdf").exists())
        has_ocr = sum(1 for d in ids if (ocr_dir / f"{d}.json").exists())
        split_verification.append(
            {
                "split": sname,
                "doc_count": len(ids),
                "has_ann_file": has_ann,
                "has_gt_labels": has_kile_or_lir,
                "has_pdf": has_pdf,
                "has_ocr": has_ocr,
            }
        )

    train_set = set(splits.get("train", []))
    val_set = set(splits.get("val", []))
    trainval_set = set(splits.get("trainval", []))
    all_ids = splits.get("trainval") or sorted(docs.keys())

    # ------------------------------------------------------------------
    # 2. Corpus Overview
    # ------------------------------------------------------------------
    split_groups = [
        ("train", splits.get("train", [])),
        ("val", splits.get("val", [])),
        ("combined (trainval)", all_ids),
    ]

    page_buckets_order = ["1 page", "2 pages", "3 pages", ">3 pages"]
    page_counts_by_split: dict[str, Counter[str]] = {}
    source_by_split: dict[str, Counter[str]] = {}
    doctype_by_split: dict[str, Counter[str]] = {}
    language_all: Counter[str] = Counter()
    currency_all: Counter[str] = Counter()

    for label, ids in split_groups:
        pc = Counter()
        sc = Counter()
        dc = Counter()
        for did in ids:
            m = docs[did]["metadata"]
            pc[page_bucket(int(m["page_count"]))] += 1
            sc[str(m.get("source", "unknown"))] += 1
            dc[str(m.get("document_type", "unknown"))] += 1
            if label == "combined (trainval)":
                language_all[str(m.get("language", "unknown"))] += 1
                currency_all[str(m.get("currency", "unknown"))] += 1
        page_counts_by_split[label] = pc
        source_by_split[label] = sc
        doctype_by_split[label] = dc

    # ------------------------------------------------------------------
    # 3. Single-Page Subset Deep Dive
    # ------------------------------------------------------------------
    single_page_ids = [did for did in all_ids if int(docs[did]["metadata"]["page_count"]) == 1]
    sp_train_ids = [did for did in splits.get("train", []) if int(docs[did]["metadata"]["page_count"]) == 1]
    sp_val_ids = [did for did in splits.get("val", []) if int(docs[did]["metadata"]["page_count"]) == 1]

    cluster_counts: Counter[int] = Counter()
    train_clusters_1p: set[int] = set()
    val_clusters_1p: set[int] = set()
    for did in single_page_ids:
        cid = int(docs[did]["metadata"]["cluster_id"])
        cluster_counts[cid] += 1
        if doc_to_split.get(did) == "train":
            train_clusters_1p.add(cid)
        elif doc_to_split.get(did) == "val":
            val_clusters_1p.add(cid)

    cluster_sizes = list(cluster_counts.values())
    cluster_pcts = percentiles(cluster_sizes, [0, 50, 90, 100])
    cluster_mean = float(np.mean(cluster_sizes)) if cluster_sizes else 0.0

    cluster_buckets = [
        ("1 doc", lambda n: n == 1),
        ("2–5 docs", lambda n: 2 <= n <= 5),
        ("6–20 docs", lambda n: 6 <= n <= 20),
        (">20 docs", lambda n: n > 20),
    ]
    cluster_bucket_stats = []
    for bname, pred in cluster_buckets:
        c_cnt = sum(1 for sz in cluster_sizes if pred(sz))
        d_cnt = sum(sz for sz in cluster_sizes if pred(sz))
        cluster_bucket_stats.append((bname, c_cnt, d_cnt))

    # Page aspect ratio / orientation check on deterministic sample of 50 PDFs via pdfinfo
    rng = random.Random(PDF_SAMPLE_SEED)
    sample_50_ids = rng.sample(sorted(single_page_ids), min(PDF_SAMPLE_SIZE, len(single_page_ids)))
    pdf_geoms = [inspect_pdf_geometry(pdf_dir / f"{did}.pdf") for did in tqdm(sample_50_ids, desc="pdfinfo sample", unit="pdf")]
    orient_counts_50 = Counter(g["orientation"] for g in pdf_geoms)
    dim_counts_50 = Counter((round(g["width_pt"]), round(g["height_pt"])) for g in pdf_geoms)
    aspect_50 = [g["aspect_ratio"] for g in pdf_geoms]
    aspect_50_pcts = percentiles(aspect_50, [0, 10, 50, 90, 100])

    # Cross-check metadata page_sizes_at_200dpi across ALL single-page docs
    orient_all_200dpi = Counter()
    aspect_all_200dpi = []
    for did in single_page_ids:
        sizes = docs[did]["metadata"].get("page_sizes_at_200dpi", [])
        if sizes:
            w, h = sizes[0]
            aspect_all_200dpi.append(w / h)
            if abs(w - h) <= 2:
                orient_all_200dpi["square"] += 1
            elif h > w:
                orient_all_200dpi["portrait"] += 1
            else:
                orient_all_200dpi["landscape"] += 1

    # ------------------------------------------------------------------
    # 4. Header Fields (KILE) Audit on Single-Page Documents
    # ------------------------------------------------------------------
    kile_docs_present: Counter[str] = Counter()
    kile_multi_same: Counter[str] = Counter()
    kile_multi_conflict: Counter[str] = Counter()
    kile_char_lens: dict[str, list[int]] = defaultdict(list)

    for did in single_page_ids:
        by_ft: dict[str, list[str]] = defaultdict(list)
        for fe in docs[did].get("field_extractions", []):
            ft = fe["fieldtype"]
            txt = (fe.get("text") or "").strip()
            by_ft[ft].append(txt)
            kile_char_lens[ft].append(len(txt))

        for ft, texts in by_ft.items():
            kile_docs_present[ft] += 1
            if len(texts) > 1:
                norms = {normalize_text(t) for t in texts}
                if len(norms) == 1:
                    kile_multi_same[ft] += 1
                else:
                    kile_multi_conflict[ft] += 1

    n_1p = len(single_page_ids)
    kile_rows = []
    for ft, d_pres in sorted(kile_docs_present.items(), key=lambda kv: (-kv[1], kv[0])):
        pres_p = pct(d_pres, n_1p)
        miss_p = 100.0 - pres_p
        same_p = pct(kile_multi_same[ft], d_pres)
        conf_p = pct(kile_multi_conflict[ft], d_pres)
        lens = kile_char_lens[ft]
        lp = percentiles(lens, [50, 95])
        kile_rows.append(
            {
                "fieldtype": ft,
                "docs_present": d_pres,
                "presence_pct": pres_p,
                "missing_pct": miss_p,
                "multi_box_same_pct": same_p,
                "multi_box_conflict_pct": conf_p,
                "median_char_len": lp[50],
                "p95_char_len": lp[95],
            }
        )

    # ------------------------------------------------------------------
    # 5. Line-Item (LIR) Audit on Single-Page Documents
    # ------------------------------------------------------------------
    li_row_counts_all: list[int] = []
    li_row_counts_nonzero: list[int] = []
    total_li_rows = 0
    lir_rows_present: Counter[str] = Counter()
    lir_docs_present: Counter[str] = Counter()
    lir_row_same: Counter[str] = Counter()
    lir_row_conflict: Counter[str] = Counter()

    for did in single_page_ids:
        by_li: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for li in docs[did].get("line_item_extractions", []):
            lid = int(li["line_item_id"])
            ft = li["fieldtype"]
            txt = (li.get("text") or "").strip()
            by_li[lid][ft].append(txt)

        n_rows = len(by_li)
        li_row_counts_all.append(n_rows)
        if n_rows > 0:
            li_row_counts_nonzero.append(n_rows)
        total_li_rows += n_rows

        doc_fts: set[str] = set()
        for lid, ft_map in by_li.items():
            for ft, texts in ft_map.items():
                lir_rows_present[ft] += 1
                doc_fts.add(ft)
                if len(texts) > 1:
                    norms = {normalize_text(t) for t in texts}
                    if len(norms) == 1:
                        lir_row_same[ft] += 1
                    else:
                        lir_row_conflict[ft] += 1
        for ft in doc_fts:
            lir_docs_present[ft] += 1

    n_1p_zero_li = sum(1 for c in li_row_counts_all if c == 0)
    n_1p_has_li = n_1p - n_1p_zero_li
    li_dist_pcts = percentiles(li_row_counts_nonzero, [0, 25, 50, 75, 90, 95, 99, 100])
    li_dist_mean = float(np.mean(li_row_counts_nonzero)) if li_row_counts_nonzero else 0.0

    lir_table = []
    for ft, r_pres in sorted(lir_rows_present.items(), key=lambda kv: (-kv[1], kv[0])):
        lir_table.append(
            {
                "fieldtype": ft,
                "rows_present": r_pres,
                "row_presence_pct": pct(r_pres, total_li_rows),
                "docs_present": lir_docs_present[ft],
                "doc_pct_all_1p": pct(lir_docs_present[ft], n_1p),
                "doc_pct_with_li": pct(lir_docs_present[ft], n_1p_has_li),
                "row_same_pct": pct(lir_row_same[ft], r_pres),
                "row_conflict_pct": pct(lir_row_conflict[ft], r_pres),
            }
        )

    # ------------------------------------------------------------------
    # 6. Output Token Budget Estimate (Qwen/Qwen3.5-0.8B)
    # ------------------------------------------------------------------
    top15_kile = [r["fieldtype"] for r in kile_rows[:15]]
    top12_kile = [r["fieldtype"] for r in kile_rows[:12]]
    top5_lir = [r["fieldtype"] for r in lir_table[:5]]

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)

    tok_a: list[int] = []
    tok_b_all: list[int] = []
    tok_b_filter_15: list[int] = []
    tok_b_filter_20: list[int] = []
    tok_b_trunc_15: list[int] = []
    tok_b_trunc_20: list[int] = []

    for did in tqdm(single_page_ids, desc="Tokenizing prototypes", unit="doc"):
        doc = docs[did]
        json_a = compact_json(build_prototype_a(doc, top15_kile))
        len_a = len(tokenizer.encode(json_a, add_special_tokens=False))
        tok_a.append(len_a)

        proto_b = build_prototype_b(doc, top12_kile, top5_lir, max_line_items=None)
        n_li = len(proto_b["line_items"])
        json_b = compact_json(proto_b)
        len_b = len(tokenizer.encode(json_b, add_special_tokens=False))
        tok_b_all.append(len_b)

        if n_li <= 15:
            tok_b_filter_15.append(len_b)
            tok_b_trunc_15.append(len_b)
        else:
            proto_b15 = dict(proto_b, line_items=proto_b["line_items"][:15])
            tok_b_trunc_15.append(len(tokenizer.encode(compact_json(proto_b15), add_special_tokens=False)))

        if n_li <= 20:
            tok_b_filter_20.append(len_b)
            tok_b_trunc_20.append(len_b)
        else:
            proto_b20 = dict(proto_b, line_items=proto_b["line_items"][:20])
            tok_b_trunc_20.append(len(tokenizer.encode(compact_json(proto_b20), add_special_tokens=False)))

    budget_specs = [
        ("Prototype A (Top 15 KILE, all 1-page docs)", tok_a, n_1p),
        ("Prototype B (Top 12 KILE + Top 5 LIR, all 1-page docs)", tok_b_all, n_1p),
        ("Prototype B — docs with <= 15 line items (filtered)", tok_b_filter_15, len(tok_b_filter_15)),
        ("Prototype B — all 1-page docs, line items truncated at 15", tok_b_trunc_15, n_1p),
        ("Prototype B — docs with <= 20 line items (filtered)", tok_b_filter_20, len(tok_b_filter_20)),
        ("Prototype B — all 1-page docs, line items truncated at 20", tok_b_trunc_20, n_1p),
    ]

    # ------------------------------------------------------------------
    # 7. 3 Concrete Sample Documents
    # ------------------------------------------------------------------
    samples = select_sample_documents(single_page_ids, docs, top12_kile, top5_lir)

    # ------------------------------------------------------------------
    # Build Markdown Report
    # ------------------------------------------------------------------
    md: list[str] = []
    md.append("# DocILE Annotated Train+Val Dataset Audit Report\n")
    md.append(
        "Generated read-only by `scripts/01_audit_docile.py` against `data/docile` "
        f"(tokenizer: `{TOKENIZER_ID}`, vocab size: {len(tokenizer):,}).\n"
    )

    # Section 1
    md.append("## 1. License & Files Check\n")
    md.append("### Bundled License / Terms / README Files in `data/docile`\n")
    if license_candidates:
        for p in license_candidates:
            md.append(f"- Found: `{p}`\n")
            snippet = p.read_text(encoding="utf-8", errors="replace")[:2000]
            md.append("```text\n" + snippet + "\n```\n")
    else:
        md.append(
            "- **No `LICENSE`, `TERMS`, `README`, `COPYING`, or `NOTICE` files are bundled inside `data/docile`** "
            "(the `annotated-trainval.zip` archive contains only `annotations/`, `ocr/`, `pdfs/`, `train.json`, `val.json`, and `trainval.json`).\n"
            f"- **Code library license (`docile-benchmark` v{pkg_version}):** `{pkg_license_summary}` — applies to the Python tooling in `rossumai/docile`, **not** the underlying document PDFs/annotations.\n"
            "- **Dataset usage & redistribution rules (from the official portal `https://docile.rossum.ai/`):** "
            "Access to the DocILE dataset is gated by Rossum's Dataset Access Request form specifically *\"for research purposes\"* "
            "(the corpus combines public UCSF Industry Documents Library scans and FCC Public Inspection Files annotated by Rossum). "
            "**Action item:** Keep `data/docile/` gitignored, do **not** redistribute raw PDFs or annotation JSONs, and verify the signed Rossum access terms before publishing trained model weights or document excerpts publicly on Hugging Face or in a portfolio article.\n"
        )

    md.append("### Local Directory Contents & Splits Verification\n")
    md.append(
        "- Directories in `data/docile`: "
        + ", ".join(f"`{k}/` ({v:,} files)" for k, v in sorted(dir_counts.items()))
        + "\n"
    )
    md.append(
        "- Top-level split files in `data/docile`: "
        + ", ".join(f"`{name}` ({sz:,} bytes)" for name, sz in top_files)
        + "\n"
    )
    md.append(
        f"- Split integrity: `train` ({len(train_set):,}) and `val` ({len(val_set):,}) are "
        f"{'disjoint' if len(train_set & val_set) == 0 else f'OVERLAPPING ({len(train_set & val_set)})'}, "
        f"and `train ∪ val == trainval` is `{train_set | val_set == trainval_set}`. "
        "The official `test` split is **not** downloaded locally (and its ground-truth labels are held out on the Robust Reading Competition server).\n"
    )
    md.append("| Split | Docs in split JSON | Annotation JSONs | Docs with >=1 GT label | Matching PDFs | Matching OCR JSONs |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for row in split_verification:
        md.append(
            f"| `{row['split']}` | {row['doc_count']:,} | {row['has_ann_file']:,} | "
            f"{row['has_gt_labels']:,} | {row['has_pdf']:,} | {row['has_ocr']:,} |"
        )
    md.append("")

    # Section 2
    md.append("## 2. Corpus Overview (Combined & by Official Split)\n")
    md.append(
        f"- **Total labeled documents:** **{len(all_ids):,}** "
        f"(`train`: {len(train_set):,}, `val`: {len(val_set):,}).\n"
    )

    md.append("### Page Count Breakdown\n")
    md.append("| Page Count | `train` (n=5,180) | `val` (n=500) | Combined `trainval` (n=5,680) |")
    md.append("|---|---:|---:|---:|")
    for b in page_buckets_order:
        tr = page_counts_by_split["train"][b]
        va = page_counts_by_split["val"][b]
        cb = page_counts_by_split["combined (trainval)"][b]
        md.append(
            f"| {b} | {tr:,} ({fmt_pct(tr, len(train_set))}) | "
            f"{va:,} ({fmt_pct(va, len(val_set))}) | "
            f"{cb:,} ({fmt_pct(cb, len(all_ids))}) |"
        )
    md.append("")

    md.append("### Breakdown by Document Source (`metadata.source`)\n")
    md.append("| Source | `train` | `val` | Combined `trainval` |")
    md.append("|---|---:|---:|---:|")
    for src, _ in source_by_split["combined (trainval)"].most_common():
        tr = source_by_split["train"][src]
        va = source_by_split["val"][src]
        cb = source_by_split["combined (trainval)"][src]
        md.append(
            f"| `{src}` | {tr:,} ({fmt_pct(tr, len(train_set))}) | "
            f"{va:,} ({fmt_pct(va, len(val_set))}) | "
            f"{cb:,} ({fmt_pct(cb, len(all_ids))}) |"
        )
    md.append("")

    md.append("### Breakdown by Document Type (`metadata.document_type`)\n")
    md.append("| Document Type | `train` | `val` | Combined `trainval` |")
    md.append("|---|---:|---:|---:|")
    for dt, _ in doctype_by_split["combined (trainval)"].most_common():
        tr = doctype_by_split["train"][dt]
        va = doctype_by_split["val"][dt]
        cb = doctype_by_split["combined (trainval)"][dt]
        md.append(
            f"| `{dt}` | {tr:,} ({fmt_pct(tr, len(train_set))}) | "
            f"{va:,} ({fmt_pct(va, len(val_set))}) | "
            f"{cb:,} ({fmt_pct(cb, len(all_ids))}) |"
        )
    md.append("")
    md.append(
        "- **Languages (`combined`):** "
        + ", ".join(f"`{k}`: {v:,} ({fmt_pct(v, len(all_ids))})" for k, v in language_all.most_common())
        + "\n"
    )
    md.append(
        "- **Currencies (`combined`, top 6):** "
        + ", ".join(f"`{k}`: {v:,} ({fmt_pct(v, len(all_ids))})" for k, v in currency_all.most_common(6))
        + (f" (+ {len(currency_all) - 6} rarer values)" if len(currency_all) > 6 else "")
        + "\n"
    )

    # Section 3
    md.append("## 3. Single-Page Subset Deep Dive (`page_count == 1`)\n")
    overlap_1p_clusters = train_clusters_1p & val_clusters_1p
    md.append(
        f"- **Total single-page labeled documents:** **{n_1p:,}** ({fmt_pct(n_1p, len(all_ids))} of corpus) — "
        f"`train`: {len(sp_train_ids):,}, `val`: {len(sp_val_ids):,}.\n"
        f"- **Unique `layout_cluster_id` (`metadata.cluster_id`):** **{len(cluster_counts):,}** "
        f"(`train` clusters: {len(train_clusters_1p):,}, `val` clusters: {len(val_clusters_1p):,}, "
        f"overlap between official `train` and `val`: **{len(overlap_1p_clusters):,}** clusters — "
        "confirming why we must build our own strictly cluster-disjoint split for zero-shot unseen-layout evaluation).\n"
    )

    md.append("### Layout Cluster Size Statistics (Single-Page Subset)\n")
    md.append("| Metric | Docs per Cluster |")
    md.append("|---|---:|")
    md.append(f"| Min | {int(cluster_pcts[0])} |")
    md.append(f"| Median | {cluster_pcts[50]:.1f} |")
    md.append(f"| Mean | {cluster_mean:.2f} |")
    md.append(f"| P90 | {cluster_pcts[90]:.1f} |")
    md.append(f"| Max | {int(cluster_pcts[100])} |")
    md.append("")

    md.append("### Cluster Size Buckets\n")
    md.append("| Bucket | Clusters | % of Clusters | Single-Page Docs | % of 1-Page Docs |")
    md.append("|---|---:|---:|---:|---:|")
    for bname, c_cnt, d_cnt in cluster_bucket_stats:
        md.append(
            f"| {bname} | {c_cnt:,} | {fmt_pct(c_cnt, len(cluster_counts))} | "
            f"{d_cnt:,} | {fmt_pct(d_cnt, n_1p)} |"
        )
    md.append("")

    md.append(f"### Page Aspect Ratio & Orientation Check (Sample of {len(pdf_geoms)} PDFs via `pdfinfo`, seed={PDF_SAMPLE_SEED})\n")
    md.append(
        f"- **Orientation (50-PDF sample):** "
        f"Portrait = **{orient_counts_50['portrait']}** ({fmt_pct(orient_counts_50['portrait'], len(pdf_geoms))}), "
        f"Landscape = **{orient_counts_50['landscape']}** ({fmt_pct(orient_counts_50['landscape'], len(pdf_geoms))}), "
        f"Square = **{orient_counts_50['square']}** ({fmt_pct(orient_counts_50['square'], len(pdf_geoms))}).\n"
        f"- **Aspect ratio (`width / height`, 50-PDF sample):** "
        f"min = `{aspect_50_pcts[0]:.3f}`, p10 = `{aspect_50_pcts[10]:.3f}`, "
        f"median = `{aspect_50_pcts[50]:.3f}`, p90 = `{aspect_50_pcts[90]:.3f}`, max = `{aspect_50_pcts[100]:.3f}` "
        "(standard US Letter 8.5×11 in = `0.773`; A4 = `0.707`).\n"
        "- **Most common page dimensions in sample (`width × height` pts):** "
        + ", ".join(
            f"`{w}×{h} pts` ({w/72:.2f}×{h/72:.2f} in, n={c})"
            for (w, h), c in dim_counts_50.most_common(6)
        )
        + ".\n"
        f"- **Full-subset sanity check (`metadata.page_sizes_at_200dpi` across all {n_1p:,} single-page docs):** "
        f"Portrait = {orient_all_200dpi['portrait']:,} ({fmt_pct(orient_all_200dpi['portrait'], n_1p)}), "
        f"Landscape = {orient_all_200dpi['landscape']:,} ({fmt_pct(orient_all_200dpi['landscape'], n_1p)}), "
        f"Square = {orient_all_200dpi['square']:,} ({fmt_pct(orient_all_200dpi['square'], n_1p)}).\n"
    )

    # Section 4
    md.append("## 4. Header Fields (KILE) Audit on Single-Page Documents\n")
    md.append(
        f"Found **{len(kile_rows)}** distinct KILE `fieldtype`s across the {n_1p:,} single-page documents, sorted by `presence_pct` descending.\n"
    )
    md.append(
        "| `fieldtype` | `docs_present` | `presence_pct` | `missing_pct` | `multi_box_same_pct` | `multi_box_conflict_pct` | `median_char_len` | `p95_char_len` |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in kile_rows:
        md.append(
            f"| `{r['fieldtype']}` | {r['docs_present']:,} | {r['presence_pct']:.1f}% | "
            f"{r['missing_pct']:.1f}% | {r['multi_box_same_pct']:.1f}% | "
            f"{r['multi_box_conflict_pct']:.1f}% | {r['median_char_len']:.1f} | {r['p95_char_len']:.1f} |"
        )
    md.append(
        "\n*Notes:* `multi_box_same_pct` and `multi_box_conflict_pct` are percentages of `docs_present` for each fieldtype "
        "(where >1 box exists on the page with identical vs. genuinely differing stripped/lowercased text). "
        "`median_char_len` and `p95_char_len` are measured across all extracted boxes for that fieldtype.\n"
    )

    # Section 5
    md.append("## 5. Line-Item (LIR) Audit on Single-Page Documents\n")
    md.append(
        f"- **Single-page docs with `0` line items:** **{n_1p_zero_li:,}** ({fmt_pct(n_1p_zero_li, n_1p)})\n"
        f"- **Single-page docs with `>= 1` line item:** **{n_1p_has_li:,}** ({fmt_pct(n_1p_has_li, n_1p)}), "
        f"containing **{total_li_rows:,}** total line-item rows.\n"
    )

    md.append("### Line-Item Row Count Distribution (Single-Page Docs with `>= 1` Row)\n")
    md.append("| min | p25 | median | mean | p75 | p90 | p95 | p99 | max |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    md.append(
        f"| {int(li_dist_pcts[0])} | {li_dist_pcts[25]:.1f} | {li_dist_pcts[50]:.1f} | "
        f"{li_dist_mean:.2f} | {li_dist_pcts[75]:.1f} | {li_dist_pcts[90]:.1f} | "
        f"{li_dist_pcts[95]:.1f} | {li_dist_pcts[99]:.1f} | {int(li_dist_pcts[100])} |"
    )
    md.append("")

    md.append(f"### All LIR Field Types (n={len(lir_table)}, sorted by % of line-item rows)\n")
    md.append(
        "| `fieldtype` | `rows_present` | `row_presence_pct` | `docs_present` | `doc_pct (all 1p)` | `doc_pct (1p w/ LIR)` | `same_li_conflict_pct` |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in lir_table:
        md.append(
            f"| `{r['fieldtype']}` | {r['rows_present']:,} | {r['row_presence_pct']:.1f}% | "
            f"{r['docs_present']:,} | {r['doc_pct_all_1p']:.1f}% | "
            f"{r['doc_pct_with_li']:.1f}% | {r['row_conflict_pct']:.2f}% |"
        )
    md.append(
        "\n*Note:* `same_li_conflict_pct` is the percentage of `rows_present` where >1 box for that fieldtype exists "
        "within the same `line_item_id` with genuinely different stripped/lowercased text.\n"
    )

    # Section 6
    md.append("## 6. Output Token Budget Estimate (`Qwen/Qwen3.5-0.8B` Tokenizer)\n")
    md.append(
        "Compact JSON targets (`json.dumps(..., ensure_ascii=False, separators=(',', ':'))`) were constructed across all "
        f"{n_1p:,} single-page documents and tokenized with `{TOKENIZER_ID}` (`add_special_tokens=False`). "
        "When multiple boxes share a fieldtype on a page or line item, the first non-empty stripped value in `(y0, x0)` reading order is selected; missing fields are `null`.\n"
    )
    md.append("- **Prototype A (Top 15 KILE):** " + ", ".join(f"`{f}`" for f in top15_kile))
    md.append("- **Prototype B (Top 12 KILE):** " + ", ".join(f"`{f}`" for f in top12_kile))
    md.append("- **Prototype B (`line_items` Top 5 LIR):** " + ", ".join(f"`{f}`" for f in top5_lir) + "\n")

    md.append("| Target Configuration | Docs | % of 1-Page | median | mean | p90 | p95 | p99 | max |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    budget_summary_map: dict[str, dict[float, float]] = {}
    for label, vals, cnt in budget_specs:
        ps = percentiles(vals, [50, 90, 95, 99, 100])
        budget_summary_map[label] = ps
        mean_v = float(np.mean(vals)) if vals else 0.0
        md.append(
            f"| {label} | {cnt:,} | {fmt_pct(cnt, n_1p)} | "
            f"{ps[50]:.0f} | {mean_v:.1f} | {ps[90]:.0f} | {ps[95]:.0f} | {ps[99]:.0f} | {ps[100]:.0f} |"
        )
    md.append("")

    # Section 7
    md.append("## 7. 3 Concrete Sample Documents (Raw Annotations vs. Prototype B JSON)\n")
    for title, did in samples:
        doc = docs[did]
        meta = doc["metadata"]
        proto_b = build_prototype_b(doc, top12_kile, top5_lir)
        tok_len = len(tokenizer.encode(compact_json(proto_b), add_special_tokens=False))
        n_nulls = sum(1 for ft in top12_kile if proto_b[ft] is None)
        md.append(f"### {title}\n")
        md.append(
            f"- **docid:** `{did}` | **split:** `{doc_to_split.get(did, 'unknown')}` | "
            f"**source:** `{meta.get('source')}` | **document_type:** `{meta.get('document_type')}` | "
            f"**cluster_id:** `{meta.get('cluster_id')}` | **currency:** `{meta.get('currency')}` | "
            f"**size@200dpi:** `{meta.get('page_sizes_at_200dpi', [[]])[0]}`\n"
            f"- **Prototype B stats:** {len(top12_kile) - n_nulls}/12 KILE populated ({n_nulls} `null`), "
            f"{len(proto_b['line_items'])} line items, **{tok_len} compact Qwen3.5 tokens**.\n"
        )
        md.append("**Raw KILE & LIR Annotations:**\n")
        md.append("```text\n" + format_raw_annotations_for_sample(doc) + "\n```\n")
        md.append("**Resulting Prototype B JSON:**\n")
        md.append("```json\n" + json.dumps(proto_b, indent=2, ensure_ascii=False) + "\n```\n")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")

    # Print concise confirmation & headline stats
    p_a = budget_summary_map["Prototype A (Top 15 KILE, all 1-page docs)"]
    p_b = budget_summary_map["Prototype B (Top 12 KILE + Top 5 LIR, all 1-page docs)"]
    p_b15 = budget_summary_map["Prototype B — docs with <= 15 line items (filtered)"]
    p_b20 = budget_summary_map["Prototype B — docs with <= 20 line items (filtered)"]
    print(f"Report written to: {REPORT_PATH.resolve()}")
    print(f"Total labeled docs: {len(all_ids):,} (train={len(train_set):,}, val={len(val_set):,}); 1-page docs: {n_1p:,} ({fmt_pct(n_1p, len(all_ids))}) across {len(cluster_counts):,} clusters")
    print(f"Sources (all): pif={source_by_split['combined (trainval)']['pif']:,}, ucsf={source_by_split['combined (trainval)']['ucsf']:,}; 1-page w/ LIR: {n_1p_has_li:,} ({fmt_pct(n_1p_has_li, n_1p)}), median rows={li_dist_pcts[50]:.0f}, p95={li_dist_pcts[95]:.0f}, max={li_dist_pcts[100]:.0f}")
    print(f"KILE fieldtypes: {len(kile_rows)}, LIR fieldtypes: {len(lir_table)}; top-3 KILE: {', '.join(top15_kile[:3])}")
    print(f"Qwen3.5 tokens (med/p95/max) — Proto A: {p_a[50]:.0f}/{p_a[95]:.0f}/{p_a[100]:.0f}; Proto B (all): {p_b[50]:.0f}/{p_b[95]:.0f}/{p_b[100]:.0f}; Proto B (<=15 LI, {fmt_pct(len(tok_b_filter_15), n_1p)}): {p_b15[50]:.0f}/{p_b15[95]:.0f}/{p_b15[100]:.0f}; Proto B (<=20 LI, {fmt_pct(len(tok_b_filter_20), n_1p)}): {p_b20[50]:.0f}/{p_b20[95]:.0f}/{p_b20[100]:.0f}")


if __name__ == "__main__":
    main()
