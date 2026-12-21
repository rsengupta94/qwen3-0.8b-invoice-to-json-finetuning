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

## Stage 3: Training & Local Eval Harnesses + 15-Min Smoke Test (`scripts/prompts.py`, `scripts/03_train_mlx.py`, `scripts/04_eval_local.py`)
- [x] Implement shared `scripts/prompts.py` (`PROMPT_DIRECT` = `185` tokens, `PROMPT_GROUNDED` = `236` tokens, byte-identical `[MODE: DIRECT]` between train & eval, strict 12+4 `STRICT_DIRECT_JSON_SCHEMA` + `compile_compact_direct_grammar()` with `llg.JsonCompiler(separators=(",", ":"), whitespace_pattern="")` verified on `346/346` `val.json` and `50/50` `train.json` targets)
- [x] Implement `scripts/03_train_mlx.py` (Frozen-ViT mainline `full`, 3-group `MultiOptimizer` `full-difflr-vit` [`2e-6` / `2e-5` / `5e-5`], LoRA `r=32, alpha=64` [`1e-4`], `--mode direct|grounded` with matched optimizer steps, exact `-100` loss masking excluding prompt + image + `<|im_start|>assistant\n<think>\n\n</think>\n\n`, `logits_to_keep=active_len`, decoder-layer gradient checkpointing, `AdamW(bias_correction=True)`, per-epoch checkpointing & top-K retention, `manifest.json` + append-only `decision_outcome_log.md`)
- [x] Implement `scripts/04_eval_local.py` (hardcoded `enable_thinking=False`, `temperature=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0` with pre-generation assertions, 0-shot/2-shot eval, raw + compact-JSON `llguidance` constrained decoding, `mlx_vlm convert -q --q-bits {8,4}` export wrapper, MTP speculative decoding parity & speedup benchmark, automatic `scripts/06_scorecard.py` scoring, telemetry & `manifest.json`/`metrics.json`/`predictions.jsonl`)
- [x] **Gate 3.1 (Smoke Test — Check A Formatting, Masking & Param Partitions):** Verified on `doc_id=00134dd365a24343b35b78c6` (`1344x1792`, `image_grid_thw=[[1,112,84]]`, `2,352` visual tokens, zero double-resizing): `[MODE: DIRECT]` flips `-100 -> active` at `pos=2550 ('\n\n' after '</think>') -> pos=2551 ('{"')` (`171` active JSON+EOS tokens, `0` active image tokens); `[MODE: GROUNDED]` flips at `pos=2601 -> pos=2602 ('{"')` (`448` active tokens, `0` active image tokens); exact param splits confirmed (`full`: `764,981,568` trainable / `88,004,352` frozen ViT; `full-difflr-vit`: `852,985,920` trainable across `88.0M` ViT / `12.6M` proj / `752.4M` dec; `lora`: `21,645,312` trainable / `852,985,920` frozen)
- [x] **Gate 3.2 (Smoke Test — Checks B, C, D Memory, Eval & MTP Parity):** All runs well under `<= 28 GB` unified memory cap (`outputs/smoke_stage3/`):
  - **Check B:** 20-doc / 1-epoch (`grad_accum=4`, 5 steps) `full` (Frozen-ViT) peak **`10.00 GB`** (`loss 0.2080 -> 0.1999`, `44.5s/step`, full checkpoint reload verified); `full-difflr-vit` peak **`17.08 GB`** (`loss 0.2080 -> 0.2173`, `62.7s/step`); 2-step `lora` (`r=32, alpha=64`) peak **`4.48 GB`** (`46.2s/step`, adapter reload verified). *(Smoke test caught & fixed 3 real MLX issues: `logits_to_keep=active_len` + decoder-only grad checkpointing reduced peak RAM from `32.53 GB` -> `10.00 GB` and avoided ViT `@mx.compile`/`.tolist()` checkpoint SIGKILL; `AdamW(bias_correction=True)` fixed MLX's default `bias_correction=False` step-1 overshoot.)*
  - **Check C:** 5-sample `val` eval (`Qwen/Qwen3.5-0.8B`, `temp=0.0, presence_penalty=0.0`): `raw` mean `8,285 ms/page`, `1,255 tok/s` prefill, `62.3 tok/s` decode, `2,972 MB` peak RAM (`0%` strict JSON validity due to untrained Markdown code fences, zero JSON key degradation); `llguidance` compact-JSON `100.00%` JSON/Schema/ExactKeyOrder validity, `50.89%` All-Slot Micro F1 (`Kendall's tau=1.0000`), mean `5,892 ms/page`, `57.3 tok/s` decode, `2,972 MB` peak RAM.
  - **Check D:** Native `Qwen3.5-0.8B` MTP drafter (`15` `mtp.*` tensors extracted via `mlx_vlm.split_mtp`, `draft_kind='mtp'`) achieved **`1.452x` decode tok/s speedup** (`62 -> 90 tok/s`, `1.373x` wall-clock) on 2 samples: `1/2` byte-for-byte identical (`1,690/1,690` chars on `0091f649d0`), `1/2` differed by a single `bf16` verify tie-break (`5.5` vs `5.50` on `01cfcdac81`). Standard greedy decoding remains the canonical eval path.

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
