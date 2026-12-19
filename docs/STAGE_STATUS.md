# Stage Status & Verification Gates

Project: Local Invoice-to-JSON Extraction with `Qwen/Qwen3.5-0.8B` (MLX SFT on DocILE)  
Spec: `Implementation_plan.md` (v2.2)

---

## Stage 0: Repository & Environment Audit
- [x] Audit directory structure, `scripts/01_audit_docile.py`, `docs/docile_audit_report.md`, and `.gitignore`
- [x] Initialize git repo (`git init`) and verify `.gitignore` ignores `data/docile/`, `outputs/`, `.env`, `.venv/` with zero raw DocILE files or secrets tracked
- [x] Verify free disk space (`349 GiB` available), Apple M3 Pro (`36 GB` unified memory, Metal GPU active), and `.venv` Python (`3.12.14` via `uv`)
- [x] **Gate 0.1:** Install missing core packages (`mlx==0.32.5`, `mlx-vlm==0.8.4`, `llguidance==1.9.1`, `jinja2==3.1.6`, `imagehash==5.0.3`, `rapidfuzz==3.14.7`, `pytest==9.2.0`, `pypdfium2==5.15.2`, `torch==2.15.0`, `torchvision==0.29.2`)
- [x] **Gate 0.2:** Verify `mlx_vlm.train --help`, `mlx_vlm.convert --help`, `mlx_vlm.generate --help`, native `qwen3_5` + MTP support, `AutoProcessor.from_pretrained("Qwen/Qwen3.5-0.8B")` (`Qwen3VLProcessor` + `Qwen2VLImageProcessor`, `patch_size=16, merge_size=2`, weights not yet downloaded), and `llguidance` JSON-schema constrained decoding on `Qwen/Qwen3.5-0.8B` tokenizer

## Stage 1: Data Preparation, Image Rendering & Zero-Leakage Splits (`scripts/02_prepare_splits_and_images.py`)
- [x] Render 300 DPI master PNGs and `32x32`-aligned (`<= 1792x1344`) PNGs to `data/images/` (`4,261` eligible single-page human-annotated DocILE docs, 100% RGB, exact `32px`-multiple dims)
- [x] Build deskewed `line_item_id`-grouped 12+4 JSON targets (`[MODE: DIRECT]` and `[MODE: GROUNDED]` `[0, 1000]` boxes) with consensus multi-box resolution and full `multi_box_candidates` metadata (`1,425` docs with `|skew| >= 0.1°`; `1,101` all-null mapped rows across `78` docs dropped so every target row has >=1 active cell and valid `row_box`)
- [x] Build connected-component leakage graph (`cluster_id` + `phash <= 8` + fuzzy normalized `vendor_name` JW >= 0.92 -> `655` `<=15`-row components; `>20` vs `1–20` components differed by `49.7pp` on `source` and `25.3pp` on `document_type`, so all components entered the disjoint split pool with `<=5` eval cap and zero recycling to `train`) and stratified disjoint splits (`train`: `3,134` docs / `365` comps; `val`: `346` docs / `145` comps; `test`: `396` docs / `145` comps; `test_dense_ood`: `29` docs / `14` comps; `229` eval-cap excess docs excluded, never recycled)
- [x] Generate deterministic `test_degraded` PNGs (`data/images_degraded/`, `396` PNGs, seed `42`, rotation `[-1.5°, +1.5°]`, Gaussian blur `sigma in [0.5, 1.0]`, uneven illumination gradient, JPEG Q45 recompression, exact-matched `32px`-aligned dims)
- [x] **Gate 1.1:** All assertions pass — zero overlapping `doc_id`, `cluster_id`, `component_id`; `0` cross-split `phash <= 8` pairs across all split pairs (including `test_dense_ood` vs `train`/`val`); `max_docs_per_component == 5` in `val`/`test`; 100% of `4,261` master PNGs and `396` degraded PNGs verified `32px`-aligned within `1792x1344`

## Stage 2: Deterministic Scorecard & Unit Tests (`scripts/06_scorecard.py` + `tests/`)
- [x] Implement canonical field normalizers (`null` -> `None`, money with currency stripping / accounting parens / trailing minus, numeric quantity with string fallback, ISO currency symbol mapping, unambiguous `YYYY-MM-DD` & safe ambiguous date matching, leading-zero-preserving identifiers, free-text) and `multi_box_candidates` fairness in `scripts/06_scorecard.py` (clean importable module + CLI)
- [x] Implement JSON/schema validity (12+4 strict check, invalid scores 0), Header Field F1, Compatibility-Gated & Ungated Hungarian Line-Item Cell F1 (`scipy.optimize.linear_sum_assignment` + 3-condition Spurious-Match Gate), Order-Preserving DP Row F1 & Row Kendall's $\tau$, official DocILE KILE/LIR F1, All-Slot Micro F1, Balanced Macro F1, Null Safety / Hallucination Rate & Empty-Table Accuracy, Document/Header Exact Match, 3-way error breakdown (Omission/Hallucination/Wrong Value), Restricted ANLS (4 free-text fields), 4-axis slice breakdowns (`source`, `document_type`, `line_item_bucket`, `orientation`), and 10,000-resample Paired Cluster Bootstrap over `component_id` (`seed=42`, locked win rule `CI_low > 0` & `diff >= +2.0pp`)
- [x] **Gate 2.1:** `pytest -v` (`tests/test_scorecard.py`) passes `111/111` tests in `1.54s`; `val.json` (`346` docs / `145` comps / `1,188` rows / `5,492` non-null slots) CLI dry-runs confirm Oracle = `100.00%` across all F1/EM/ANLS metrics (`tau = 1.0000`, `0.00%` hallucination, `100.00%` Empty-Table Acc `38/38`) and All-Null = `0.00%` F1/EM/ANLS, `100.00%` Empty-Table Acc (`38/38`), `0.00%` hallucination (`5,492` omissions)

## Stage 3: Training & Local Eval Harnesses + 15-Min Smoke Test (`scripts/03_train_mlx.py`, `scripts/04_eval_local.py`)
- [ ] Implement `scripts/03_train_mlx.py` (Frozen-ViT mainline, Diff-LR Unfrozen-ViT parameter groups, LoRA `r=32, alpha=64`, answer-only `-100` loss masking excluding `<think>\n\n</think>\n\n`, per-epoch checkpointing, `manifest.json` + `docs/decision_outcome_log.md`)
- [ ] Implement `scripts/04_eval_local.py` (`enable_thinking=False`, `temperature=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`, 0-shot/2-shot/checkpoint eval, raw + grammar-constrained decoding, `mlx_vlm.convert` 8-bit/4-bit export, latency & peak Metal RAM telemetry)
- [ ] **Gate 3.1 (Smoke Test — Formatting & Masking):** Print 1 `[MODE: DIRECT]` and 1 `[MODE: GROUNDED]` sample; verify prompt + image + empty `<think>\n\n</think>\n\n` tokens are masked `-100`, only JSON + EOS carry loss, and image tensors are exact `32px` multiples without double-resizing
- [ ] **Gate 3.2 (Smoke Test — Memory & Parity):** 20-doc / 1-epoch pass for Frozen-ViT & Diff-LR ViT with peak unified memory `<= 28 GB`; 5 local eval inferences run cleanly with `presence_penalty=0.0`

## Stage 4: Untrained Baselines & Controlled `val` SFT Ablation Ladder
- [ ] Evaluate untrained `Qwen/Qwen3.5-0.8B` (0-shot and 2-shot) on `val`
- [ ] **Step A:** Frozen-ViT Full SFT (`[MODE: DIRECT]` vs. `[MODE: DIRECT + GROUNDED]`, matched optimizer steps) — lock winning supervision mode on `val`
- [ ] **Step B:** Differential-LR Unfrozen-ViT Full SFT ($\eta_{\text{ViT}}=2\times 10^{-6}, \eta_{\text{dec}}=2\times 10^{-5}, \eta_{\text{proj}}=5\times 10^{-5}$) — compare on `val` All-Slot Micro F1 & degraded slice to lock winning Full-SFT checkpoint
- [ ] **Step C:** Matched LoRA (`r=32, alpha=64`, `lr=1e-4`) SFT baseline on `val` + `8-bit` and `4-bit` MLX exports of winning checkpoint verified on `val`
- [ ] **Gate 4.1:** Every run has `manifest.json`, `metrics.json`, `predictions.jsonl`, and an entry in `docs/decision_outcome_log.md`; final winning checkpoint locked strictly on `val`

## Stage 5: Frontier Evaluation Harness (`scripts/05_eval_frontier.py`)
- [ ] Implement single-pass, tool-locked CLI wrapper for Enterprise Claude Code (and Enterprise Cursor / Gemini 4 Neon if CLI vision passes) with zero silent retries on broken JSON/refusals, plus modular Phase-2 Direct REST API (`anthropic` / `google-genai`) adapter stub
- [ ] **Gate 5.1:** 1-image tool-locked PNG vision smoke test passes cleanly; prompt format checked on `val`

## Stage 6: Locked One-Time Final Evaluation (`test`, `test_dense_ood`, `test_degraded`)
- [ ] Run one-time held-out `test` evaluation for all locked benchmark rows (Untrained 0-shot/2-shot, LoRA `r=32`, Frontier Rival(s), Winning Full-SFT `bf16` [raw + schema-constrained], `8-bit` & `4-bit` exports)
- [ ] Run one-time stress evaluations on `test_dense_ood` (`max_new_tokens=4096`) and `test_degraded`
- [ ] Run 10,000-resample Paired Cluster Bootstrap (`component_id`) and compile 4-axis report (Accuracy, Reliability & Null Safety, Speed/RAM/Cost, Privacy)
- [ ] **Gate 6.1:** All benchmark rows archived under `outputs/` with zero post-hoc tuning on `test`

## Stage 7: Packaging & Hugging Face Model Card (`scripts/07_export_hf_card.py`)
- [ ] Generate 7-section Hugging Face `README.md` model card from locked specs and final `test` metrics (including Phase-2 direct-API verification note and DocILE license/provenance notice)
- [ ] **Gate 7.1:** All 7 sections verified against `metrics.json`, quickstart inference snippet tested locally, and git audit confirms zero raw DocILE files or secrets tracked
