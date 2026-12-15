# DocILE Annotated Train+Val Dataset Audit Report

Generated read-only by `scripts/01_audit_docile.py` against `data/docile` (tokenizer: `Qwen/Qwen3.5-0.8B`, vocab size: 248,077).

## 1. License & Files Check

### Bundled License / Terms / README Files in `data/docile`

- **No `LICENSE`, `TERMS`, `README`, `COPYING`, or `NOTICE` files are bundled inside `data/docile`** (the `annotated-trainval.zip` archive contains only `annotations/`, `ocr/`, `pdfs/`, `train.json`, `val.json`, and `trainval.json`).
- **Code library license (`docile-benchmark` v0.3.5):** `MIT (per package LICENSE file)` — applies to the Python tooling in `rossumai/docile`, **not** the underlying document PDFs/annotations.
- **Dataset usage & redistribution rules (from the official portal `https://docile.rossum.ai/`):** Access to the DocILE dataset is gated by Rossum's Dataset Access Request form specifically *"for research purposes"* (the corpus combines public UCSF Industry Documents Library scans and FCC Public Inspection Files annotated by Rossum). **Action item:** Keep `data/docile/` gitignored, do **not** redistribute raw PDFs or annotation JSONs, and verify the signed Rossum access terms before publishing trained model weights or document excerpts publicly on Hugging Face or in a portfolio article.

### Local Directory Contents & Splits Verification

- Directories in `data/docile`: `annotations/` (5,680 files), `ocr/` (5,680 files), `pdfs/` (5,680 files)

- Top-level split files in `data/docile`: `train.json` (155,402 bytes), `trainval.json` (170,402 bytes), `val.json` (15,002 bytes)

- Split integrity: `train` (5,180) and `val` (500) are disjoint, and `train ∪ val == trainval` is `True`. The official `test` split is **not** downloaded locally (and its ground-truth labels are held out on the Robust Reading Competition server).

| Split | Docs in split JSON | Annotation JSONs | Docs with >=1 GT label | Matching PDFs | Matching OCR JSONs |
|---|---:|---:|---:|---:|---:|
| `train` | 5,180 | 5,180 | 5,180 | 5,180 | 5,180 |
| `val` | 500 | 500 | 500 | 500 | 500 |
| `trainval` | 5,680 | 5,680 | 5,680 | 5,680 | 5,680 |

## 2. Corpus Overview (Combined & by Official Split)

- **Total labeled documents:** **5,680** (`train`: 5,180, `val`: 500).

### Page Count Breakdown

| Page Count | `train` (n=5,180) | `val` (n=500) | Combined `trainval` (n=5,680) |
|---|---:|---:|---:|
| 1 page | 3,866 (74.6%) | 395 (79.0%) | 4,261 (75.0%) |
| 2 pages | 1,049 (20.3%) | 75 (15.0%) | 1,124 (19.8%) |
| 3 pages | 265 (5.1%) | 30 (6.0%) | 295 (5.2%) |
| >3 pages | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |

### Breakdown by Document Source (`metadata.source`)

| Source | `train` | `val` | Combined `trainval` |
|---|---:|---:|---:|
| `pif` | 2,760 (53.3%) | 275 (55.0%) | 3,035 (53.4%) |
| `ucsf` | 2,420 (46.7%) | 225 (45.0%) | 2,645 (46.6%) |

### Breakdown by Document Type (`metadata.document_type`)

| Document Type | `train` | `val` | Combined `trainval` |
|---|---:|---:|---:|
| `tax_invoice` | 3,512 (67.8%) | 338 (67.6%) | 3,850 (67.8%) |
| `order` | 1,333 (25.7%) | 107 (21.4%) | 1,440 (25.4%) |
| `purchase_order` | 117 (2.3%) | 11 (2.2%) | 128 (2.3%) |
| `receipt` | 95 (1.8%) | 21 (4.2%) | 116 (2.0%) |
| `sales_order` | 54 (1.0%) | 21 (4.2%) | 75 (1.3%) |
| `proforma` | 28 (0.5%) | 1 (0.2%) | 29 (0.5%) |
| `credit_note` | 23 (0.4%) | 1 (0.2%) | 24 (0.4%) |
| `utility_bill` | 12 (0.2%) | 0 (0.0%) | 12 (0.2%) |
| `debit_note` | 6 (0.1%) | 0 (0.0%) | 6 (0.1%) |

- **Languages (`combined`):** `eng`: 5,680 (100.0%)

- **Currencies (`combined`, top 6):** `usd`: 4,453 (78.4%), `other`: 1,191 (21.0%), `gbp`: 14 (0.2%), `eur`: 8 (0.1%), `jpy`: 7 (0.1%), `chf`: 3 (0.1%) (+ 3 rarer values)

## 3. Single-Page Subset Deep Dive (`page_count == 1`)

- **Total single-page labeled documents:** **4,261** (75.0% of corpus) — `train`: 3,866, `val`: 395.
- **Unique `layout_cluster_id` (`metadata.cluster_id`):** **946** (`train` clusters: 891, `val` clusters: 171, overlap between official `train` and `val`: **116** clusters — confirming why we must build our own strictly cluster-disjoint split for zero-shot unseen-layout evaluation).

### Layout Cluster Size Statistics (Single-Page Subset)

| Metric | Docs per Cluster |
|---|---:|
| Min | 1 |
| Median | 1.0 |
| Mean | 4.50 |
| P90 | 10.0 |
| Max | 90 |

### Cluster Size Buckets

| Bucket | Clusters | % of Clusters | Single-Page Docs | % of 1-Page Docs |
|---|---:|---:|---:|---:|
| 1 doc | 520 | 55.0% | 520 | 12.2% |
| 2–5 docs | 271 | 28.6% | 726 | 17.0% |
| 6–20 docs | 98 | 10.4% | 1,005 | 23.6% |
| >20 docs | 57 | 6.0% | 2,010 | 47.2% |

### Page Aspect Ratio & Orientation Check (Sample of 50 PDFs via `pdfinfo`, seed=42)

- **Orientation (50-PDF sample):** Portrait = **45** (90.0%), Landscape = **5** (10.0%), Square = **0** (0.0%).
- **Aspect ratio (`width / height`, 50-PDF sample):** min = `0.607`, p10 = `0.754`, median = `0.773`, p90 = `0.851`, max = `1.294` (standard US Letter 8.5×11 in = `0.773`; A4 = `0.707`).
- **Most common page dimensions in sample (`width × height` pts):** `612×792 pts` (8.50×11.00 in, n=14), `609×808 pts` (8.46×11.22 in, n=9), `792×612 pts` (11.00×8.50 in, n=5), `609×760 pts` (8.46×10.56 in, n=4), `651×842 pts` (9.04×11.69 in, n=4), `635×842 pts` (8.82×11.69 in, n=3).
- **Full-subset sanity check (`metadata.page_sizes_at_200dpi` across all 4,261 single-page docs):** Portrait = 3,765 (88.4%), Landscape = 496 (11.6%), Square = 0 (0.0%).

## 4. Header Fields (KILE) Audit on Single-Page Documents

Found **36** distinct KILE `fieldtype`s across the 4,261 single-page documents, sorted by `presence_pct` descending.

| `fieldtype` | `docs_present` | `presence_pct` | `missing_pct` | `multi_box_same_pct` | `multi_box_conflict_pct` | `median_char_len` | `p95_char_len` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `customer_billing_name` | 4,129 | 96.9% | 3.1% | 0.4% | 0.1% | 24.0 | 57.0 |
| `amount_total_gross` | 3,981 | 93.4% | 6.6% | 5.8% | 0.8% | 8.0 | 11.0 |
| `amount_due` | 3,954 | 92.8% | 7.2% | 6.9% | 1.4% | 8.0 | 11.0 |
| `date_issue` | 3,761 | 88.3% | 11.7% | 3.5% | 0.3% | 9.0 | 16.0 |
| `vendor_name` | 3,716 | 87.2% | 12.8% | 9.9% | 13.7% | 22.0 | 45.0 |
| `customer_billing_address` | 3,596 | 84.4% | 15.6% | 0.1% | 0.2% | 75.0 | 118.0 |
| `vendor_address` | 3,543 | 83.1% | 16.9% | 1.2% | 22.7% | 60.0 | 104.1 |
| `document_id` | 3,457 | 81.1% | 18.9% | 6.8% | 0.6% | 7.0 | 14.0 |
| `currency_code_amount_due` | 2,959 | 69.4% | 30.6% | 0.0% | 0.0% | 1.0 | 1.0 |
| `payment_terms` | 1,550 | 36.4% | 63.6% | 2.0% | 1.0% | 11.0 | 29.0 |
| `order_id` | 1,516 | 35.6% | 64.4% | 2.2% | 13.1% | 7.0 | 13.0 |
| `customer_id` | 1,295 | 30.4% | 69.6% | 4.4% | 3.7% | 5.0 | 11.0 |
| `customer_other_name` | 726 | 17.0% | 83.0% | 7.9% | 2.6% | 22.0 | 38.0 |
| `amount_total_net` | 618 | 14.5% | 85.5% | 2.1% | 0.6% | 7.0 | 11.0 |
| `vendor_tax_id` | 573 | 13.4% | 86.6% | 1.2% | 1.0% | 10.0 | 12.0 |
| `date_due` | 540 | 12.7% | 87.3% | 5.6% | 0.2% | 9.0 | 15.0 |
| `amount_total_tax` | 490 | 11.5% | 88.5% | 1.8% | 1.2% | 5.0 | 9.0 |
| `tax_detail_tax` | 448 | 10.5% | 89.5% | 2.7% | 4.5% | 5.0 | 9.0 |
| `customer_order_id` | 436 | 10.2% | 89.8% | 1.6% | 3.7% | 6.0 | 14.0 |
| `tax_detail_gross` | 435 | 10.2% | 89.8% | 0.5% | 0.0% | 7.0 | 11.0 |
| `vendor_email` | 395 | 9.3% | 90.7% | 12.7% | 2.3% | 19.0 | 29.0 |
| `tax_detail_net` | 368 | 8.6% | 91.4% | 6.0% | 6.0% | 7.0 | 11.0 |
| `amount_paid` | 314 | 7.4% | 92.6% | 1.0% | 1.9% | 7.0 | 11.0 |
| `customer_delivery_name` | 305 | 7.2% | 92.8% | 0.3% | 0.0% | 22.5 | 45.0 |
| `customer_delivery_address` | 287 | 6.7% | 93.3% | 0.3% | 0.0% | 64.0 | 100.2 |
| `customer_other_address` | 197 | 4.6% | 95.4% | 0.5% | 2.0% | 67.0 | 108.9 |
| `payment_reference` | 177 | 4.2% | 95.8% | 0.0% | 0.0% | 9.0 | 17.0 |
| `vendor_order_id` | 170 | 4.0% | 96.0% | 1.2% | 0.6% | 6.0 | 14.0 |
| `account_num` | 95 | 2.2% | 97.8% | 12.6% | 4.2% | 10.0 | 14.0 |
| `bank_num` | 78 | 1.8% | 98.2% | 0.0% | 3.8% | 9.0 | 11.0 |
| `tax_detail_rate` | 59 | 1.4% | 98.6% | 1.7% | 6.8% | 5.0 | 6.8 |
| `vendor_registration_id` | 43 | 1.0% | 99.0% | 0.0% | 4.7% | 10.0 | 11.6 |
| `customer_tax_id` | 33 | 0.8% | 99.2% | 0.0% | 0.0% | 10.0 | 14.0 |
| `bic` | 26 | 0.6% | 99.4% | 0.0% | 7.7% | 8.0 | 11.0 |
| `customer_registration_id` | 6 | 0.1% | 99.9% | 0.0% | 0.0% | 9.0 | 10.0 |
| `iban` | 2 | 0.0% | 100.0% | 0.0% | 0.0% | 23.0 | 23.0 |

*Notes:* `multi_box_same_pct` and `multi_box_conflict_pct` are percentages of `docs_present` for each fieldtype (where >1 box exists on the page with identical vs. genuinely differing stripped/lowercased text). `median_char_len` and `p95_char_len` are measured across all extracted boxes for that fieldtype.

## 5. Line-Item (LIR) Audit on Single-Page Documents

- **Single-page docs with `0` line items:** **329** (7.7%)
- **Single-page docs with `>= 1` line item:** **3,932** (92.3%), containing **18,436** total line-item rows.

### Line-Item Row Count Distribution (Single-Page Docs with `>= 1` Row)

| min | p25 | median | mean | p75 | p90 | p95 | p99 | max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0 | 3.0 | 4.69 | 6.0 | 11.0 | 15.0 | 30.0 | 48 |

### All LIR Field Types (n=19, sorted by % of line-item rows)

| `fieldtype` | `rows_present` | `row_presence_pct` | `docs_present` | `doc_pct (all 1p)` | `doc_pct (1p w/ LIR)` | `same_li_conflict_pct` |
|---|---:|---:|---:|---:|---:|---:|
| `line_item_description` | 11,810 | 64.1% | 2,937 | 68.9% | 74.7% | 0.00% |
| `line_item_amount_gross` | 11,600 | 62.9% | 2,729 | 64.0% | 69.4% | 0.00% |
| `line_item_date` | 9,805 | 53.2% | 1,678 | 39.4% | 42.7% | 27.68% |
| `line_item_quantity` | 8,886 | 48.2% | 2,207 | 51.8% | 56.1% | 8.55% |
| `line_item_unit_price_gross` | 8,262 | 44.8% | 1,813 | 42.5% | 46.1% | 0.00% |
| `line_item_position` | 3,804 | 20.6% | 802 | 18.8% | 20.4% | 0.00% |
| `line_item_code` | 3,796 | 20.6% | 759 | 17.8% | 19.3% | 4.93% |
| `line_item_amount_net` | 2,490 | 13.5% | 618 | 14.5% | 15.7% | 0.00% |
| `line_item_unit_price_net` | 1,652 | 9.0% | 463 | 10.9% | 11.8% | 0.00% |
| `line_item_currency` | 747 | 4.1% | 228 | 5.4% | 5.8% | 0.00% |
| `line_item_units_of_measure` | 732 | 4.0% | 258 | 6.1% | 6.6% | 0.68% |
| `line_item_person_name` | 301 | 1.6% | 61 | 1.4% | 1.6% | 0.00% |
| `line_item_order_id` | 102 | 0.6% | 53 | 1.2% | 1.3% | 0.00% |
| `line_item_weight` | 67 | 0.4% | 29 | 0.7% | 0.7% | 17.91% |
| `line_item_tax` | 64 | 0.3% | 20 | 0.5% | 0.5% | 0.00% |
| `line_item_discount_amount` | 50 | 0.3% | 29 | 0.7% | 0.7% | 0.00% |
| `line_item_hts_number` | 36 | 0.2% | 35 | 0.8% | 0.9% | 0.00% |
| `line_item_tax_rate` | 16 | 0.1% | 5 | 0.1% | 0.1% | 0.00% |
| `line_item_discount_rate` | 13 | 0.1% | 9 | 0.2% | 0.2% | 0.00% |

*Note:* `same_li_conflict_pct` is the percentage of `rows_present` where >1 box for that fieldtype exists within the same `line_item_id` with genuinely different stripped/lowercased text.

## 6. Output Token Budget Estimate (`Qwen/Qwen3.5-0.8B` Tokenizer)

Compact JSON targets (`json.dumps(..., ensure_ascii=False, separators=(',', ':'))`) were constructed across all 4,261 single-page documents and tokenized with `Qwen/Qwen3.5-0.8B` (`add_special_tokens=False`). When multiple boxes share a fieldtype on a page or line item, the first non-empty stripped value in `(y0, x0)` reading order is selected; missing fields are `null`.

- **Prototype A (Top 15 KILE):** `customer_billing_name`, `amount_total_gross`, `amount_due`, `date_issue`, `vendor_name`, `customer_billing_address`, `vendor_address`, `document_id`, `currency_code_amount_due`, `payment_terms`, `order_id`, `customer_id`, `customer_other_name`, `amount_total_net`, `vendor_tax_id`
- **Prototype B (Top 12 KILE):** `customer_billing_name`, `amount_total_gross`, `amount_due`, `date_issue`, `vendor_name`, `customer_billing_address`, `vendor_address`, `document_id`, `currency_code_amount_due`, `payment_terms`, `order_id`, `customer_id`
- **Prototype B (`line_items` Top 5 LIR):** `line_item_description`, `line_item_amount_gross`, `line_item_date`, `line_item_quantity`, `line_item_unit_price_gross`

| Target Configuration | Docs | % of 1-Page | median | mean | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prototype A (Top 15 KILE, all 1-page docs) | 4,261 | 100.0% | 182 | 179.4 | 216 | 224 | 244 | 296 |
| Prototype B (Top 12 KILE + Top 5 LIR, all 1-page docs) | 4,261 | 100.0% | 283 | 372.4 | 651 | 881 | 1486 | 2646 |
| Prototype B — docs with <= 15 line items (filtered) | 4,067 | 95.4% | 276 | 329.9 | 560 | 683 | 888 | 1479 |
| Prototype B — all 1-page docs, line items truncated at 15 | 4,261 | 100.0% | 283 | 354.3 | 648 | 802 | 971 | 1479 |
| Prototype B — docs with <= 20 line items (filtered) | 4,145 | 97.3% | 279 | 342.7 | 588 | 726 | 1017 | 1581 |
| Prototype B — all 1-page docs, line items truncated at 20 | 4,261 | 100.0% | 283 | 362.9 | 651 | 878 | 1191 | 1684 |

## 7. 3 Concrete Sample Documents (Raw Annotations vs. Prototype B JSON)

### Sample 1 — UCSF Corporate Invoice with Line Items

- **docid:** `1620cf391c344192a53bbb00` | **split:** `train` | **source:** `ucsf` | **document_type:** `tax_invoice` | **cluster_id:** `1006` | **currency:** `usd` | **size@200dpi:** `[1764, 2339]`
- **Prototype B stats:** 12/12 KILE populated (0 `null`), 4 line items, **380 compact Qwen3.5 tokens**.

**Raw KILE & LIR Annotations:**

```text
KILE field_extractions (12 boxes):
  - amount_due: '$2,652.50'  (page=0, bbox=[0.728, 0.584, 0.833, 0.599])
  - amount_total_gross: '$2,652.50'  (page=0, bbox=[0.73, 0.558, 0.831, 0.573])
  - currency_code_amount_due: '$'  (page=0, bbox=[0.729, 0.585, 0.741, 0.597])
  - customer_billing_address: 'MR. SCOTT BENSON\nLORILLARD TOBACCO COMPANY\nP.O. BOX 10529\nGREENSBORO, NC 27408'  (page=0, bbox=[0.123, 0.213, 0.414, 0.266])
  - customer_billing_name: 'MR. SCOTT BENSON\nLORILLARD TOBACCO COMPANY'  (page=0, bbox=[0.123, 0.213, 0.412, 0.241])
  - customer_id: '2151'  (page=0, bbox=[0.251, 0.188, 0.296, 0.202])
  - date_issue: '10-08-99'  (page=0, bbox=[0.718, 0.099, 0.813, 0.112])
  - document_id: '0-013718-0'  (page=0, bbox=[0.718, 0.085, 0.834, 0.099])
  - order_id: '013718'  (page=0, bbox=[0.716, 0.189, 0.789, 0.202])
  - payment_terms: 'ON RECEIPT'  (page=0, bbox=[0.715, 0.239, 0.837, 0.255])
  - vendor_address: '1626 Route 130 North, Suite J\nNorth Brunswick, NJ 08902'  (page=0, bbox=[0.14, 0.113, 0.353, 0.141])
  - vendor_name: 'Direct Network, Inc.'  (page=0, bbox=[0.092, 0.092, 0.461, 0.11])

LIR line_item_extractions (11 boxes):
  [line_item_id=1]
    - line_item_description: 'SHAREFORCE LIFESTYLE DATABASE'  (bbox=[0.169, 0.433, 0.503, 0.448])
    - line_item_quantity: '5,223'  (bbox=[0.069, 0.433, 0.127, 0.448])
  [line_item_id=2]
    - line_item_amount_gross: '$2,611.50'  (bbox=[0.731, 0.457, 0.841, 0.469])
    - line_item_description: 'RENTAL'  (bbox=[0.169, 0.457, 0.503, 0.469])
    - line_item_quantity: '5,223'  (bbox=[0.069, 0.457, 0.127, 0.469])
    - line_item_unit_price_gross: '$500.00/M'  (bbox=[0.503, 0.457, 0.606, 0.469])
  [line_item_id=3]
    - line_item_amount_gross: '25.00'  (bbox=[0.731, 0.507, 0.841, 0.52])
    - line_item_description: 'DISKETTE'  (bbox=[0.169, 0.507, 0.503, 0.52])
    - line_item_unit_price_gross: '25.00'  (bbox=[0.503, 0.507, 0.606, 0.52])
  [line_item_id=4]
    - line_item_amount_gross: '16.00'  (bbox=[0.731, 0.533, 0.841, 0.547])
    - line_item_description: 'SHIPPING & HANDLING'  (bbox=[0.169, 0.533, 0.503, 0.547])
```

**Resulting Prototype B JSON:**

```json
{
  "customer_billing_name": "MR. SCOTT BENSON\nLORILLARD TOBACCO COMPANY",
  "amount_total_gross": "$2,652.50",
  "amount_due": "$2,652.50",
  "date_issue": "10-08-99",
  "vendor_name": "Direct Network, Inc.",
  "customer_billing_address": "MR. SCOTT BENSON\nLORILLARD TOBACCO COMPANY\nP.O. BOX 10529\nGREENSBORO, NC 27408",
  "vendor_address": "1626 Route 130 North, Suite J\nNorth Brunswick, NJ 08902",
  "document_id": "0-013718-0",
  "currency_code_amount_due": "$",
  "payment_terms": "ON RECEIPT",
  "order_id": "013718",
  "customer_id": "2151",
  "line_items": [
    {
      "line_item_description": "SHAREFORCE LIFESTYLE DATABASE",
      "line_item_amount_gross": null,
      "line_item_date": null,
      "line_item_quantity": "5,223",
      "line_item_unit_price_gross": null
    },
    {
      "line_item_description": "RENTAL",
      "line_item_amount_gross": "$2,611.50",
      "line_item_date": null,
      "line_item_quantity": "5,223",
      "line_item_unit_price_gross": "$500.00/M"
    },
    {
      "line_item_description": "DISKETTE",
      "line_item_amount_gross": "25.00",
      "line_item_date": null,
      "line_item_quantity": null,
      "line_item_unit_price_gross": "25.00"
    },
    {
      "line_item_description": "SHIPPING & HANDLING",
      "line_item_amount_gross": "16.00",
      "line_item_date": null,
      "line_item_quantity": null,
      "line_item_unit_price_gross": null
    }
  ]
}
```

### Sample 2 — PIF Broadcast Invoice with Line Items

- **docid:** `08419162ed724111854dd24e` | **split:** `train` | **source:** `pif` | **document_type:** `tax_invoice` | **cluster_id:** `430` | **currency:** `usd` | **size@200dpi:** `[1700, 2200]`
- **Prototype B stats:** 12/12 KILE populated (0 `null`), 4 line items, **389 compact Qwen3.5 tokens**.

**Raw KILE & LIR Annotations:**

```text
KILE field_extractions (15 boxes):
  - amount_due: '$31,025.00'  (page=0, bbox=[0.904, 0.798, 0.973, 0.812])
  - amount_total_gross: '$36,500.00'  (page=0, bbox=[0.903, 0.761, 0.974, 0.775])
  - currency_code_amount_due: '$'  (page=0, bbox=[0.904, 0.798, 0.913, 0.812])
  - customer_billing_address: 'Target Enterprises/ POL\nAttention: Accounts Payable\n15260 Ventura Blvd; Ste 1240\nSherman Oaks CA 91403'  (page=0, bbox=[0.086, 0.19, 0.278, 0.249])
  - customer_billing_name: 'Target Enterprises/ POL'  (page=0, bbox=[0.09, 0.192, 0.247, 0.206])
  - customer_id: '000578'  (page=0, bbox=[0.282, 0.18, 0.314, 0.189])
  - date_due: '02/09/2020'  (page=0, bbox=[0.129, 0.78, 0.215, 0.792])
  - date_issue: '02/09/20'  (page=0, bbox=[0.61, 0.054, 0.655, 0.066])
  - document_id: '1931825-1'  (page=0, bbox=[0.493, 0.054, 0.546, 0.066])
  - order_id: '1931825'  (page=0, bbox=[0.768, 0.136, 0.814, 0.15])
  - payment_terms: 'Cash in Advance'  (page=0, bbox=[0.186, 0.764, 0.321, 0.778])
  - vendor_address: 'WXIA\nOne Monroe Place\nAtlanta GA 30324'  (page=0, bbox=[0.2, 0.029, 0.306, 0.068])
  - vendor_address: 'WXIA\nWXIA\nPO BOX: 637386\nCincinnati OH 45263-7386'  (page=0, bbox=[0.46, 0.205, 0.609, 0.255])
  - vendor_name: 'WXIA'  (page=0, bbox=[0.2, 0.029, 0.237, 0.041])
  - vendor_name: 'WXIA\nWXIA'  (page=0, bbox=[0.461, 0.205, 0.494, 0.228])

LIR line_item_extractions (24 boxes):
  [line_item_id=1]
    - line_item_date: '02/03/20'  (bbox=[0.07, 0.314, 0.117, 0.326])
    - line_item_date: '02/07/20'  (bbox=[0.152, 0.314, 0.198, 0.326])
    - line_item_description: 'Local News @ 6p M-F'  (bbox=[0.219, 0.314, 0.342, 0.326])
    - line_item_position: '1'  (bbox=[0.06, 0.314, 0.07, 0.326])
    - line_item_quantity: '5'  (bbox=[0.756, 0.314, 0.769, 0.326])
    - line_item_unit_price_gross: '$1,000.00'  (bbox=[0.818, 0.314, 0.872, 0.326])
  [line_item_id=2]
    - line_item_date: '02/03/20'  (bbox=[0.07, 0.427, 0.117, 0.44])
    - line_item_date: '02/07/20'  (bbox=[0.152, 0.427, 0.198, 0.44])
    - line_item_description: 'Jeopardy'  (bbox=[0.219, 0.427, 0.342, 0.44])
    - line_item_position: '2'  (bbox=[0.06, 0.427, 0.07, 0.44])
    - line_item_quantity: '5'  (bbox=[0.756, 0.427, 0.769, 0.44])
    - line_item_unit_price_gross: '$5,200.00'  (bbox=[0.818, 0.427, 0.872, 0.44])
  [line_item_id=3]
    - line_item_date: '02/03/20'  (bbox=[0.07, 0.541, 0.117, 0.554])
    - line_item_date: '02/07/20'  (bbox=[0.152, 0.541, 0.198, 0.554])
    - line_item_description: 'Local News @ 530p M-F'  (bbox=[0.219, 0.541, 0.342, 0.554])
    - line_item_position: '3'  (bbox=[0.06, 0.541, 0.07, 0.554])
    - line_item_quantity: '5'  (bbox=[0.756, 0.541, 0.769, 0.554])
    - line_item_unit_price_gross: '$600.00'  (bbox=[0.818, 0.541, 0.872, 0.554])
  [line_item_id=4]
    - line_item_date: '02/03/20'  (bbox=[0.07, 0.655, 0.117, 0.668])
    - line_item_date: '02/07/20'  (bbox=[0.152, 0.655, 0.198, 0.668])
    - line_item_description: 'Today Show 3rd Hour'  (bbox=[0.219, 0.655, 0.342, 0.668])
    - line_item_position: '4'  (bbox=[0.06, 0.655, 0.07, 0.668])
    - line_item_quantity: '5'  (bbox=[0.756, 0.655, 0.769, 0.668])
    - line_item_unit_price_gross: '$625.00'  (bbox=[0.818, 0.655, 0.872, 0.668])
```

**Resulting Prototype B JSON:**

```json
{
  "customer_billing_name": "Target Enterprises/ POL",
  "amount_total_gross": "$36,500.00",
  "amount_due": "$31,025.00",
  "date_issue": "02/09/20",
  "vendor_name": "WXIA",
  "customer_billing_address": "Target Enterprises/ POL\nAttention: Accounts Payable\n15260 Ventura Blvd; Ste 1240\nSherman Oaks CA 91403",
  "vendor_address": "WXIA\nOne Monroe Place\nAtlanta GA 30324",
  "document_id": "1931825-1",
  "currency_code_amount_due": "$",
  "payment_terms": "Cash in Advance",
  "order_id": "1931825",
  "customer_id": "000578",
  "line_items": [
    {
      "line_item_description": "Local News @ 6p M-F",
      "line_item_amount_gross": null,
      "line_item_date": "02/03/20",
      "line_item_quantity": "5",
      "line_item_unit_price_gross": "$1,000.00"
    },
    {
      "line_item_description": "Jeopardy",
      "line_item_amount_gross": null,
      "line_item_date": "02/03/20",
      "line_item_quantity": "5",
      "line_item_unit_price_gross": "$5,200.00"
    },
    {
      "line_item_description": "Local News @ 530p M-F",
      "line_item_amount_gross": null,
      "line_item_date": "02/03/20",
      "line_item_quantity": "5",
      "line_item_unit_price_gross": "$600.00"
    },
    {
      "line_item_description": "Today Show 3rd Hour",
      "line_item_amount_gross": null,
      "line_item_date": "02/03/20",
      "line_item_quantity": "5",
      "line_item_unit_price_gross": "$625.00"
    }
  ]
}
```

### Sample 3 — Sparse Invoice with Many `null` Header Fields

- **docid:** `1291dbed7f41401f8b7e11ce` | **split:** `train` | **source:** `ucsf` | **document_type:** `tax_invoice` | **cluster_id:** `494` | **currency:** `usd` | **size@200dpi:** `[1701, 2201]`
- **Prototype B stats:** 2/12 KILE populated (10 `null`), 1 line items, **144 compact Qwen3.5 tokens**.

**Raw KILE & LIR Annotations:**

```text
KILE field_extractions (2 boxes):
  - date_issue: 'January 28, 1999'  (page=0, bbox=[0.214, 0.255, 0.325, 0.27])
  - vendor_address: '98 San Jacinto Boulevard • Suite 900 • Austin TX 78701'  (page=0, bbox=[0.284, 0.882, 0.539, 0.891])

LIR line_item_extractions (2 boxes):
  [line_item_id=0]
    - line_item_amount_gross: '$6666.00'  (bbox=[0.595, 0.401, 0.658, 0.417])
    - line_item_description: 'January Consulting Fee'  (bbox=[0.217, 0.401, 0.367, 0.417])
```

**Resulting Prototype B JSON:**

```json
{
  "customer_billing_name": null,
  "amount_total_gross": null,
  "amount_due": null,
  "date_issue": "January 28, 1999",
  "vendor_name": null,
  "customer_billing_address": null,
  "vendor_address": "98 San Jacinto Boulevard • Suite 900 • Austin TX 78701",
  "document_id": null,
  "currency_code_amount_due": null,
  "payment_terms": null,
  "order_id": null,
  "customer_id": null,
  "line_items": [
    {
      "line_item_description": "January Consulting Fee",
      "line_item_amount_gross": "$6666.00",
      "line_item_date": null,
      "line_item_quantity": null,
      "line_item_unit_price_gross": null
    }
  ]
}
```
