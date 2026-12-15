# Implementation Design Specification (v2.2): Local Invoice-to-JSON Extraction with `Qwen/Qwen3.5-0.8B`

**Audience:** Coding agent implementing this repository locally on macOS (Apple Silicon M3 Pro, 36 GB unified memory).

**Purpose:** Standalone SFT-focused implementation blueprint engineered for SOTA sub-1B performance and academic publication rigor. Covers task scope, schema rules, zero-leakage connected-component dataset splits, stress-test benchmarks, auxiliary spatial-grounding SFT, high-resolution `32x32`-aligned perceptual configuration, deterministic evaluation metrics, Tier-1 adaptation & quantization baselines, and Mac execution workflows. Follow these specifications directly and confirm with the user before making unrequested changes or altering locked choices.

## Environment, Hardware, and Repository Guardrails

* **Hardware:** Single MacBook Pro with Apple Silicon M3 Pro and **36 GB unified memory**.

* **Starting Model:** `Qwen/Qwen3.5-0.8B` (Apache 2.0 license, hybrid Gated-DeltaNet + Attention instruction/chat VLM with 87.4M ViT, built-in OCR support, and Multi-Token Prediction heads; do **not** use `Qwen3.5-0.8B-Base`).

* **Training Paradigm (Strictly SFT — No RL/GRPO):** Pure Supervised Fine-Tuning (SFT) via Apple `mlx-vlm`. Do **not** add reinforcement learning (GRPO/PPO), logprob calibration layers, external OCR pipelines, or multi-billion-parameter local model runs.

  * **Primary Mainline Configuration:** Full fine-tuning of the **language decoder and vision-language bridge/projector** with the **vision encoder ("eyes") frozen** (`--train-type full` or verified `mlx_vlm.train` equivalent).

  * **Locked SFT & Compression Ablations (Mandatory):**

    1. *Perceptual ViT Ablation (Locked Decision 1):* Keep Frozen-ViT Full SFT as the rock-solid primary configuration first. Once the primary pipeline is validated, run one controlled **Differential-LR Unfrozen-ViT Full-SFT ablation** ($\eta_{\text{ViT}} = 2\times 10^{-6}$, $\eta_{\text{decoder}} = 2\times 10^{-5}$, $\eta_{\text{projector}} = 5\times 10^{-5}$) via custom parameter-group optimizer configuration in `scripts/03_train_mlx.py`, compare strictly on `val` All-Slot Micro F1, and promote to the winning checkpoint only if it outperforms Frozen-ViT on `val`.

    2. *Tier-1 Adaptation & Compression Baselines (Locked Decision 2):* Run one matched **LoRA (`r=32, alpha=64`)** SFT run on `Qwen/Qwen3.5-0.8B` using identical data/resolution to quantify the gain of Full Fine-Tuning over LoRA, plus **`8-bit` and `4-bit` quantized MLX exports** (`mlx_vlm.convert -q`) of the winning `Qwen3.5-0.8B` checkpoint.

* **Dataset:** Real human-annotated documents from **DocILE** (`data/docile/`, downloaded using the user's official token). Do **not** use DocILE's synthetic invoices or unlabeled documents.

* **Privacy and Git Hygiene:** Keep `data/docile/`, `outputs/`, `.env`, and `.venv/` strictly local and gitignored. Never commit raw DocILE PDFs, raw annotation JSON files, or secret tokens to version control.

## Task Scope, Target Schema, and Formatting Rules

### Document Eligibility & Bonus Stress-Test Pools

* **Single-page documents only:** Keep strictly single-page annotated documents (`page_count == 1`). Multi-page documents are excluded to avoid visual-token memory spikes on 36 GB unified memory and to keep page text sharp without aggressive downscaling.

* **Primary line-item row cap (`0 to 15` rows):** Keep documents with **0 to 15 line items** (\~4,067 of 4,261 single-page documents, 95.4%) for `train`, `val`, and primary `test`. Never truncate a table mid-document.

* **Rescued Dense-Table OOD Stress Split (`> 15` rows — `test_dense_ood`):** Do **not** discard the \~194 single-page documents with **more than 15 line items**. Any `> 15`-row single-page document whose connected vendor/layout component is disjoint from `train` and `val` must be saved into `data/splits/test_dense_ood.json` to evaluate out-of-distribution length extrapolation at the end of the project (`max_new_tokens = 4096`).

* **Document types:** Keep all business document types present in the single-page pool (`tax_invoice`, `order`, `purchase_order`, `receipt`, `sales_order`, `proforma`, `credit_note`, `utility_bill`, `debit_note`).

### Target JSON Schema and Fixed Key Order (`[MODE: DIRECT]`)

Every standard ground-truth evaluation target and test-time model prediction must be a **compact single-line JSON object** (no pretty-printing indentation and no markdown ```` ```json ```` code fences) using the **exact fixed key order** below. Missing fields must always be explicit `null`.

**Top-level keys (in exact order):**

 1. `vendor_name` (string | null) — DocILE KILE `vendor_name`

 2. `customer_name` (string | null) — DocILE KILE `customer_billing_name`

 3. `invoice_number` (string | null) — DocILE KILE `document_id`

 4. `date_issue` (string | null) — DocILE KILE `date_issue`

 5. `date_due` (string | null) — DocILE KILE `date_due`

 6. `payment_terms` (string | null) — DocILE KILE `payment_terms`

 7. `customer_id` (string | null) — DocILE KILE `customer_id`

 8. `currency` (string | null) — DocILE KILE `currency_code_amount_due`

 9. `amount_total_net` (string | null) — DocILE KILE `amount_total_net`

10. `amount_total_tax` (string | null) — DocILE KILE `amount_total_tax`

11. `amount_total_gross` (string | null) — DocILE KILE `amount_total_gross`

12. `amount_due` (string | null) — DocILE KILE `amount_due`

13. `line_items` (list of objects; `[]` when no line items are present)

Each item inside `line_items` must be an object with **exact key order**:

1. `description` (string | null) — `line_item_description`

2. `quantity` (string | null) — `line_item_quantity`

3. `unit_price` (string | null) — `line_item_unit_price_gross` if present, otherwise `line_item_unit_price_net` (prefer `line_item_unit_price_gross` if both appear on the same row)

4. `amount` (string | null) — `line_item_amount_gross` if present, otherwise `line_item_amount_net` (prefer `line_item_amount_gross` if both appear on the same row)

### Auxiliary Spatial-Grounding Training Format (`[MODE: GROUNDED]` — SFT Co-Training Only)

To exploit DocILE's human bounding-box supervision without adding any test-time token latency, `scripts/02_prepare_splits_and_images.py` must construct **two SFT training examples per `train` document** differentiated by an explicit prompt mode tag:

1. **`[MODE: DIRECT]` (Inference & Standard Mode):** Outputs the exact compact value-only JSON schema above. **All `val` and `test` inference uses `[MODE: DIRECT]` exclusively (0 extra output tokens).**

2. **`[MODE: GROUNDED]` (Auxiliary Co-Training Mode):** Uses the identical key order, except every non-null field value is emitted as `{"box":[x0,y0,x1,y1],"val":"<verbatim_text>"}` using integer coordinates normalized to `[0, 1000]` relative to rendered page width and height (`null` fields remain `null`, and each line-item object includes `"row_box":[x0,y0,x1,y1]` spanning the union of its active cells).

* Run a clean `val` ablation comparing **Value-Only SFT (`[MODE: DIRECT]` only)** against **Multi-Task Grounded SFT (`[MODE: DIRECT]` + `[MODE: GROUNDED]` co-training, evaluated in `[MODE: DIRECT]`)** and lock the winner prior to running the differential-LR ViT ablation.

### Verbatim Text, Deskewed Row Ordering, and Consensus Multi-Box Rules

* **Verbatim values:** Copy extracted text **as printed** on the page (do not reformat dates or strip currency symbols/commas when constructing target strings).

* **Internal newlines:** Replace internal line breaks (`\r`, `\n`) inside extracted string values with a single space (`" "`), and trim leading and trailing whitespace.

* **Deskewed line-item row order:** Do **not** sort individual cells or rows by raw unadjusted `min(y0)` (which swaps rows on slightly tilted scans). Instead:

  1. Group line-item cells strictly by DocILE's human `line_item_id`.

  2. Estimate page skew angle $\theta$ from horizontal text-box baselines across the page (defaulting to $\theta = 0$ when fewer than 5 aligned boxes exist or $|\theta| < 0.1^\circ$).

  3. Compute each grouped row's deskewed median vertical cell center $\tilde{y}_{\text{row}}$ (and deskewed leftmost $\tilde{x}_{\text{row}}$ for ties) and sort rows ascending by $(\tilde{y}_{\text{row}}, \tilde{x}_{\text{row}})$. Output `"line_items": []` when zero line items exist.

* **Consensus-first multi-box training targets:** When multiple boxes exist for a field on a page (or within a row) in training data:

  1. Normalize candidate non-empty strings using the canonical field normalizer and prefer the candidate belonging to the **majority canonical value** (avoiding OCR-corrupted stylized logo banners when two clean header boxes agree).

  2. Break ties by highest ratio of clean printable alphanumeric characters, and finally by deskewed reading order $(\tilde{y}_0, \tilde{x}_0)$.

* **Multi-box evaluation fairness:** During evaluation, when raw DocILE annotations contain multiple distinct valid boxes for a field on a page or within a matched row, gather **all** valid normalized ground-truth candidates for that slot and mark a prediction correct if it matches **any** valid candidate.

## Dataset Splits, Connected-Component Leakage Prevention, and Stress Sets

### Connected-Component Entity + Layout Splitting

* Do **not** split solely on raw `cluster_id` (a single corporate vendor in DocILE can span multiple visual layout `cluster_id`s across invoices, credit notes, or template redesigns).

* Build an **undirected leakage-prevention graph** over all single-page documents (`<= 15` rows plus `> 15` rows) where an edge connects document $A$ and document $B$ if **any** of the following hold:

  1. Same DocILE `cluster_id`.

  2. High visual similarity: perceptual hash (`phash`) Hamming distance $\le 8$ on rendered page images.

  3. Same normalized corporate vendor entity: non-null normalized `vendor_name` (after stripping legal suffixes like `inc`, `llc`, `ltd`, `corp`, `gmbh`, `co`) has Jaro-Winkler similarity $\ge 0.92$ (for names $\ge 6$ chars) or exact normalized string match.

* Extract **connected components** (`component_id`) of this graph and split **strictly by `component_id`** using fixed random seed `42` so zero layouts, zero near-duplicate scans, and zero vendor entities overlap across `train`, `val`, and `test`.

* **Giant-component handling (`> 20` `<=15`-row documents per component):** Compare `> 20`-doc components against `1–20`-doc components across `source` (`pif` vs. `ucsf`) and `document_type`.

  * If consistent, assign `> 20`-doc components to `train` and sample `val` and `test` from `1–20`-doc components, capping any `val` or `test` component at **at most 5 documents**.

  * If substantially different, include all components in the disjoint split and cap any single component in `val` or `test` at **at most 5 documents**.

  * Never recycle documents excluded by the `<= 5` per-component cap in `val` or `test` into `train`.

### Target Split Sizes, Stratification, and Stress Splits

* **Primary splits (from \~4,067 eligible `<= 15`-row documents):**

  * `train`: **\~3,300 documents** (\~81%) — used for SFT (and light photometric scan augmentation if validated on `val`) plus few-shot prompts.

  * `val`: **\~350 documents** (\~9%, max 5 docs per `component_id`, 100+ unique components) — used for prompt checks, ablations (Grounded vs. Direct SFT, Frozen-ViT vs. Differential-LR Unfrozen-ViT, Full SFT vs. LoRA), learning rate/epoch choices, and checkpoint selection.

  * `test`: **\~400 documents** (\~10%, max 5 docs per `component_id`, 120+ unique components) — locked held-out set, evaluated **once at the very end**.

* **Bonus OOD & Robustness Evaluation Splits (zero extra labeling cost):**

  * `test_dense_ood`: All single-page documents with **`> 15` line items** whose `component_id` does not appear in `train` or `val` (evaluated once at the end with `max_new_tokens = 4096`).

  * `test_degraded`: A deterministic perturbed copy of `test` (`data/images_degraded/`, seed `42`) applying realistic document recapture noise: random rotation $\in [-1.5^\circ, +1.5^\circ]$, mild Gaussian defocus blur ($\sigma \in [0.5, 1.0]$), subtle uneven illumination gradient, and JPEG quality `45` recompression. Ground-truth JSON targets remain identical to `test`.

* **Stratification balance:** Balance `train`, `val`, and `test` across: (1) `source` (`pif` vs. `ucsf`), (2) line-item count bucket (`0`, `1–5`, `6–15`), (3) `document_type`, and (4) page orientation (`portrait` vs. `landscape`).

* **Saved outputs and assertions:** Write `train.json`, `val.json`, `test.json`, and `test_dense_ood.json` under `data/splits/`, asserting zero overlapping `doc_id`s, zero overlapping `cluster_id`s, zero overlapping `component_id`s, zero cross-split `phash <= 8` pairs, and `max_docs_per_component <= 5` in `val` and `test`.

## Automated Scorecard, Thresholded Row Matching, and Benchmark Rules

All evaluation must use **100% deterministic Python** with no LLM judge. Freeze normalization and scoring rules before evaluating `test`.

### Canonical Normalization

Apply identical normalization to ground-truth values and predictions prior to comparison:

* `null` remains `None` (`null`).

* **Money fields** (`amount_total_net`, `amount_total_tax`, `amount_total_gross`, `amount_due`, `unit_price`, `amount`): remove currency symbols, standalone currency labels, and commas; handle trailing minus signs / accounting parentheses `(125.00)` $\rightarrow$ `-125.00`; normalize numeric values so equivalent representations (`"$2,652.50"`, `"2,652.50"`, `"2652.5"`) compare equal.

* **Quantity** (`quantity`): remove commas and whitespace; normalize numeric values so equivalent forms (`"5,223"`, `"5223"`, `"5223.0"`) compare equal when numeric.

* **Currency** (`currency`): map standard currency symbols and variants to canonical ISO codes (`$` -> `USD`, `€` -> `EUR`, `£` -> `GBP`, trimmed and uppercase-normalized).

* **Dates** (`date_issue`, `date_due`): parse unambiguous dates (including 2-digit and 4-digit years and month names) into `YYYY-MM-DD`; fall back to normalized lowercase text if ambiguous (e.g., `03/04/2021` when locale is undetermined, matching either valid `MM/DD` or `DD/MM` interpretation only if consistent with ground truth raw string).

* **Identifiers** (`invoice_number`, `customer_id`): lowercase and strip outer whitespace and leading `#` while **preserving internal hyphens, slashes, and leading zeros** (`"000578"` remains `"000578"`).

* **Free-text fields** (`vendor_name`, `customer_name`, `payment_terms`, `description`): lowercase, collapse internal whitespace runs to a single space, and trim outer whitespace/punctuation.

### Metrics, Compatibility-Gated Hungarian Matching, and Official DocILE Anchor

* **JSON and Schema Validity (%):** Percentage of documents producing valid JSON containing all 12 required header keys and a valid `line_items` list of objects with keys `["description", "quantity", "unit_price", "amount"]`. Invalid JSON or schema failure scores `0` on all fields for that document.

* **Header Field F1:** Micro-averaged Precision, Recall, and F1 across the 12 non-null header predictions/targets (respecting multi-box ground-truth candidates), alongside per-field F1.

* **Compatibility-Gated Line-Item Cell F1 (Thresholded Hungarian Matching):**

  1. Compute pairwise cell-match scores between predicted rows and ground-truth rows and solve 1-to-1 optimal assignment via `scipy.optimize.linear_sum_assignment`.

  2. **Spurious-Match Gate:** Accept an assigned row pair $(i, j)$ as a valid aligned row **only if** (a) `>= 2` non-null cells match exactly, **or** (b) `description` character-level ANLS $\ge 0.50$, **or** (c) the ground-truth row has only 1 non-null cell and that exact cell matches. Reject any pair failing this gate (treating the predicted row as unmatched FP cells and the ground-truth row as unmatched FN cells) so hallucinated rows sharing only `"quantity": "1"` cannot earn false partial credit.

* **Order-Preserving Line-Item F1 & Row Kendall's** $\tau$**:** Also compute monotonic (order-preserving dynamic programming) row alignment F1 and Kendall's $\tau$ across matched row indices to verify that top-to-bottom table order is preserved.

* **Official DocILE KILE & LIR Alignment Metrics:** Dual-report DocILE-compatible end-to-end field extraction F1 across the mapped KILE and LIR classes so results are directly comparable to published DocILE literature (Šimša et al., ICDAR 2023).

* **Primary Headline Scores (Pre-Locked, No Arbitrary Weights):**

  1. **All-Slot Micro F1 (Primary Checkpoint & Benchmark Selector):** Uniform micro-averaged Precision/Recall/F1 pooling every header field evaluation event and every line-item cell evaluation event across the dataset.

  2. **Balanced Macro Field F1:** Exact `0.5 * Header_Field_F1 + 0.5 * Line_Item_Cell_F1`.

* **Null Safety / Hallucination Rate (%) & Empty-Table Accuracy:** Percentage of ground-truth `null` header slots (and empty `line_items: []` tables) where a model outputs a non-null or non-empty value, plus exact Empty-Table Accuracy on 0-item documents.

* **Document-Level Exact Match:** Percentage of documents with **zero errors** across every header field and every line-item cell (plus Header-Only Exact Match).

* **Three-Way Error Breakdown & Restricted ANLS:** Report **Omission**, **Hallucination**, and **Wrong Value** counts/rates, plus secondary character-level ANLS **strictly on the 4 free-text fields** (`vendor_name`, `customer_name`, `payment_terms`, `description`).

### Locked Benchmark Matrix (Tier 1 Included, Tier 2 & 3 Excluded) and Phase-2 Verification Note

* **Identical image inputs:** Pass the exact same master high-resolution PNG files (`data/images/`) to all evaluated models (do not pass raw PDFs or embedded PDF text layers).

* **No silent retries on broken outputs:** Do not retry malformed JSON, schema errors, empty responses, or refusals. Only transient network/rate-limit transport errors may be retried, and all failures must be logged. Set `max_new_tokens = 2048` on primary splits (`4096` on `test_dense_ood`).

* **Locked Benchmark Rows (evaluated on the same held-out `test` set):**

  1. **Untrained `Qwen/Qwen3.5-0.8B` — Zero-Shot:** Vision-to-JSON baseline (`[MODE: DIRECT]` schema prompt).

  2. **Untrained `Qwen/Qwen3.5-0.8B` — Few-Shot (2 examples):** Vision-to-JSON baseline (`[MODE: DIRECT]`, 2 examples drawn strictly from `train`).

  3. **Tier-1 SFT Adaptation Baseline (`Qwen/Qwen3.5-0.8B` LoRA `r=32, alpha=64`):** Trained on the exact same VLM splits, prompts, and `1792x1344` resolution to empirically demonstrate the gain of Full Fine-Tuning over LoRA.

  4. **Hosted Frontier Rival(s):** **Enterprise Claude Code** (and **Enterprise Cursor / Gemini 4 Neon** if its non-interactive CLI passes the 1-image PNG vision check), run in **strict single-pass, tool-locked mode** (all file/bash/search/OCR tools disallowed, isolated temp directory containing only the single PNG, no session memory) with a clear task prompt + 1–2 short text JSON examples (checking on `val` whether 2 image examples help).

  5. **Winning Fully Fine-Tuned `Qwen/Qwen3.5-0.8B` (`bf16`):** Selected strictly on `val` across the `Direct vs. Grounded SFT` and `Frozen-ViT vs. Differential-LR Unfrozen-ViT` ablations — evaluated in **raw unconstrained output** AND **local grammar/schema-constrained decoding** (`XGrammar` / `Outlines`).

  6. **Tier-1 Quantized Local Deployment Exports (`8-bit` & `4-bit`):** MLX-quantized conversions (`mlx_vlm.convert -q --q-bits 8` and `--q-bits 4`) of the winning fine-tuned `Qwen/Qwen3.5-0.8B` checkpoint, reporting accuracy retention alongside RAM footprint (`MB`) and latency (`ms/page`).

* **Phase 2 Future Verification Note (Direct Multimodal APIs):** For Phase 1 execution, frontier comparison uses the locked single-pass tool-disabled CLI protocol above. Document cleanly in `docs/` and the paper methodology that **Phase 2 camera-ready verification** will replicate the frontier evaluation via **direct, pinned Anthropic and Google GenAI multimodal REST APIs** (`temperature=0.0`, both unconstrained and native `json_schema` structured outputs) to eliminate any residual CLI wrapper system-prompt overhead and record exact API token billing.

* **Statistical win rule and 4-axis reporting:** Run a **10,000-resample Paired Cluster Bootstrap** over `component_id`. Count an accuracy improvement over the frontier baseline as a statistical win only if the **95% confidence interval is strictly > 0** and the gap is **>= +2.0 percentage points** on All-Slot Micro F1. Report all **4 axes**: (1) Accuracy, (2) Reliability & Null Safety, (3) Speed, Memory & Cost (`$0` local vs. API), and (4) 100% Local Privacy.

## Perceptual Resolution, Sampling Overrides, and 36 GB Mac Configuration

* **300 DPI Archival Render + `32x32`-Aligned High-Resolution Cap (`1792 x 1344`):**

  * Render master PNGs once from DocILE PDFs at **300 DPI** (`data/images/`).

  * Because `Qwen/Qwen3.5-0.8B` uses `patch_size (16) * merge_size (2) = 32` (1 visual token per $32\times 32$ pixel patch), resize each page once while preserving aspect ratio so its longest edge is **at most `1792` pixels** and its shortest edge is **at most `1344` pixels**, snapping both height and width to **exact multiples of `32` pixels** (producing $\le 2,352$ visual tokens per page, \~165 effective DPI on US Letter/A4).

  * Verify during the smoke test that the processor does not trigger redundant internal downsampling/interpolation (`max_pixels >= 1792 * 1344`), and keep peak unified memory **<= 28 GB** (stepping down to `1536 x 1152` only if unified memory exceeds 28 GB during the smoke test). Use the **exact same pre-snapped dimensions** across training and evaluation.

* **Thinking Mode OFF (`enable_thinking=False`):** Explicitly disable thinking mode when formatting prompts/chats; do not train on verbal `<think>` traces. Verify during the smoke test that MLX does not inject empty `<think></think>` blocks into loss-masked targets.

* **Critical Non-Thinking Sampling Trap Override (`presence_penalty = 0.0`):**

  * Official `Qwen3.5-0.8B` non-thinking chat defaults specify `temperature=0.7, presence_penalty=1.5`. **Never allow `presence_penalty > 0` or `repetition_penalty > 1.0` during JSON evaluation!** Penalizing repeated tokens actively corrupts repeated `"description"`, `"quantity"`, `"unit_price"`, `"amount"`, and `null` tokens across multi-row invoices.

  * Hardcode deterministic greedy decoding (`temperature = 0.0`, `presence_penalty = 0.0`, `repetition_penalty = 1.0`) for all local `val` and `test` evaluations.

* **Architectural Telemetry (Hybrid Gated-DeltaNet + MTP Speed Profiling):** Log prefill tokens/sec, decode tokens/sec, wall-clock `ms/page`, and peak MLX Metal memory (`MB`) across `bf16`, `8-bit`, and `4-bit` variants, and benchmark MLX speculative/Multi-Token Prediction (MTP) decoding throughput if supported by the installed `mlx-vlm` build (verifying exact output parity with standard greedy decoding).

* **Prompts:**

  * **Fine-tuned `Qwen/Qwen3.5-0.8B`:** Use a concise, deterministic schema prompt (\~160–210 tokens) prefixed with `[MODE: DIRECT]` (or `[MODE: GROUNDED]` on auxiliary co-training examples) specifying the exact 12 header keys + 4 `line_items` keys in order, verbatim extraction, explicit `null` for missing values (never guessing or computing), `"line_items": []` when empty, and compact single-line JSON with no code fences. Keep `[MODE: DIRECT]` **identical** between training and evaluation.

  * **Hosted frontier model(s):** Use a clear, normal task prompt stating the exact same schema and `null`/JSON rules without artificial handicaps.

## Training Settings, Ablation Order, Run Ledger, and Hugging Face Packaging

### Controlled `val` Ablation Ladder & Hyperparameters

Execute local training and `val` selection in this strict, clean sequence on `Qwen/Qwen3.5-0.8B` so every scientific claim is isolated:

1. **Step A — Mainline Frozen-ViT Full SFT (`[MODE: DIRECT]` vs. `[MODE: DIRECT + GROUNDED]`):** Train `Qwen/Qwen3.5-0.8B` with vision encoder frozen, `lr = 2e-5`, linear warm-up (\~3–5% steps), cosine decay, `bf16` mixed precision, micro-batch `1` + gradient accumulation (effective batch `8` or `16`) for **3 visual epochs** (matching total optimizer steps fairly between Direct-only and Direct+Grounded). Lock the winning supervision format on `val`.

2. **Step B — Differential-LR Unfrozen-ViT Full-SFT Ablation:** Using the winning supervision format from Step A, run one controlled full-SFT training pass unfreezing the 87.4M ViT with parameter-group learning rates ($\eta_{\text{ViT}} = 2\times 10^{-6}$, $\eta_{\text{decoder}} = 2\times 10^{-5}$, $\eta_{\text{projector}} = 5\times 10^{-5}$). Compare against Step A on `val` All-Slot Micro F1 (and inspect degraded-scan `val` slice performance) to lock the winning `Qwen3.5-0.8B` full-SFT checkpoint.

3. **Step C — Tier-1 Adaptation & Compression Baselines:**

   * Train `Qwen/Qwen3.5-0.8B` **LoRA (`r=32, alpha=64`, `lr = 1e-4`)** for 3 epochs on the exact same winning supervision setup from Step A.

   * Export the winning `Qwen3.5-0.8B` full-SFT checkpoint to **`8-bit` and `4-bit` MLX weights** (`mlx_vlm.convert -q`).

* **Loss masking:** Mask out system/user prompt and image visual tokens (`-100`) so cross-entropy loss applies **only to the assistant's JSON answer tokens and end-of-turn/EOS token**.

* **Checkpoint retention:** Save per-epoch checkpoints, retain only the top 2–3 checkpoints per active run to conserve SSD space, and select checkpoints strictly by **highest `val` All-Slot Micro F1** (`[MODE: DIRECT]`).

### Tracking Ledger and Hugging Face Model Card

* **Automated run tracking:** Every training and evaluation run must write:

  * `outputs/<run_id>/manifest.json` (timestamp, git commit, model ID, split/prompt hashes, exact `32px`-snapped resolution cap, training mode `[DIRECT vs. DIRECT+GROUNDED]`, train type `[full_frozen_vit | full_difflr_vit | lora_r32]`, quantization bits `[16 | 8 | 4]`, sampling params confirming `presence_penalty=0.0`, peak Metal memory MB, runtime)

  * `outputs/<run_id>/metrics.json` and `predictions.jsonl` (all metrics, gated vs. ungated Hungarian F1, order-aware row F1, official DocILE F1, 3-way error counts, per-field/per-slice breakdowns, `ms/page`, and 10,000-resample Paired Component Bootstrap intervals)

  * `docs/decision_outcome_log.md` (append-only record of every design ablation, hypothesis, `val` result, and kept/reverted status)

* **Hugging Face model card (`README.md`):** Include all **7 core sections**:

  1. YAML frontmatter (`license: apache-2.0`, `base_model: Qwen/Qwen3.5-0.8B`, `pipeline_tag: image-text-to-text`, `language: en`, relevant tags)

  2. Concise overview & architecture lineage (hybrid Gated-DeltaNet `Qwen3.5-0.8B`, full SFT with auxiliary spatial grounding via `mlx-vlm`, `1792x1344` `32px`-aligned vision input, Frozen vs. Diff-LR ViT outcome, thinking OFF, `bf16` + `8-bit`/`4-bit` MLX weights)

  3. Copy-paste quickstart inference snippet (explicitly setting `enable_thinking=False`, `temperature=0.0`, `presence_penalty=0.0`)

  4. Exact 12+4 JSON schema, `null` and `[]` rules, and sample output

  5. Intended use vs. out-of-scope / limitations (specialized single-page business document extractor, not a general chat assistant; include dense-table OOD and degraded-scan stress findings)

  6. Data provenance and license notice (trained on a vendor- and layout-disjoint subset of real human-annotated DocILE documents; no raw DocILE files included; Apache 2.0 base attribution + DocILE notice)

  7. Complete held-out `test` benchmark summary (comparing Full-SFT `Qwen3.5-0.8B` \[`bf16`/`8-bit`/`4-bit`\] against Untrained `0.8B` \[0-shot/2-shot\], `0.8B` LoRA, and Frontier baseline across accuracy, `null` safety, speed/RAM/cost, and privacy, plus Phase-2 direct-API verification note)

## Pipeline Stages, Smoke Test, and Overnight Mac Execution

### Pipeline Scripts

1. `scripts/01_audit_docile.py` — completed; generates `docs/docile_audit_report.md`.

2. `scripts/02_prepare_splits_and_images.py` — renders 300 DPI master images and `32px`-aligned (`<= 1792x1344`) PNGs to `data/images/`, builds deskewed `line_item_id`-grouped 12+4 JSON targets (both `[MODE: DIRECT]` and `[MODE: GROUNDED]` `[0,1000]` box targets) with consensus multi-box selection, constructs the `(cluster_id + phash<=8 + fuzzy vendor_name)` connected-component graph, creates stratified disjoint splits (`train` \~3300, `val` \~350, `test` \~400, plus `test_dense_ood` for `>15` rows and `test_degraded` perturbed test PNGs), and runs all zero-leakage assertions.

3. `scripts/03_train_mlx.py` — verifies `python -m mlx_vlm.train --help`, configures MLX Metal memory cache limits, supports `--train-type full` (Frozen-ViT mainline), `--train-type full-difflr-vit` ($\eta_{\text{ViT}}=2\text{e-}6, \eta_{\text{dec}}=2\text{e-}5, \eta_{\text{proj}}=5\text{e-}5$ custom MLX optimizer parameter groups), and `--train-type lora` (`r=32, alpha=64` on `Qwen3.5-0.8B`), enforces answer-only token loss masking with thinking OFF, saves per-epoch checkpoints, and logs `manifest.json` + `docs/decision_outcome_log.md`.

4. `scripts/04_eval_local.py` — enforces `temperature=0.0, presence_penalty=0.0, repetition_penalty=1.0`, evaluates untrained `Qwen3.5-0.8B` (0-shot and 2-shot), scores per-epoch `val` checkpoints (`[MODE: DIRECT]`) across all `0.8B` ablations, converts the winning `0.8B` checkpoint to `8-bit` and `4-bit` via `mlx_vlm.convert`, benchmarks MTP/greedy latency & peak Metal RAM, and runs final one-time `test`, `test_dense_ood`, and `test_degraded` evaluations (raw unconstrained + local schema-constrained decoding).

5. `scripts/05_eval_frontier.py` — runs the 1-image tool-locked smoke test for Enterprise Claude Code (and Enterprise Cursor / Gemini 4 Neon if CLI vision passes), enforces single-pass execution with zero silent retries on broken JSON/refusals, runs `val`/`test` evaluation, and includes a clean modular adapter stub documented for **Phase 2 Direct REST API (`anthropic` / `google-genai`) verification**.

6. `scripts/06_scorecard.py` — computes canonicalized metrics, compatibility-gated Hungarian line-item F1, order-preserving row F1 & Kendall's $\tau$, official DocILE KILE/LIR F1, All-Slot Micro F1 & Balanced Macro F1, `null` hallucination rate, empty-table accuracy, Document-Level Exact Match, 3-way error breakdown, restricted free-text ANLS, slice breakdowns, and 10,000-resample Paired Component Bootstrap intervals.

7. `scripts/07_export_hf_card.py` — generates the 7-section Hugging Face `README.md` model card from locked specifications and final benchmark metrics.

### Mandatory 15-Minute Smoke Test

Before launching any full training or benchmark run, execute a \~15-minute smoke test and verify:

1. Print one `[MODE: DIRECT]` and one `[MODE: GROUNDED]` formatted training sample and confirm prompt + image tokens are masked (`-100`), only JSON answer + EOS tokens carry active loss, image tensor dimensions are exact multiples of `32` (`<= 1792x1344`) without double-resizing, and no `<think>` tokens appear.

2. Run a 20-document / 1-epoch training pass at `1792x1344` cap for `Qwen3.5-0.8B` Full-SFT (both Frozen-ViT and Diff-LR ViT modes), logging **peak unified memory (`GB`)** and verifying peak memory stays **<= 28 GB**.

3. Verify `scripts/04_eval_local.py` runs 5 sample inferences with `presence_penalty=0.0, temperature=0.0` without JSON key degradation, and run the 1-image tool-locked smoke test on Enterprise Claude Code.

### Overnight Mac Execution and One-Time Test Evaluation

* Wrap long training and batch-evaluation commands in `caffeinate -dims` on AC power with heavy background applications closed.

* Tune prompts, Grounded-vs-Direct SFT, Frozen-vs-Unfrozen ViT, LoRA-vs-Full comparisons, learning rate, and checkpoint selection **strictly on `val`**. Evaluate `test` (along with `test_dense_ood` and `test_degraded`) **once at the very end** and never re-tune against held-out test results.