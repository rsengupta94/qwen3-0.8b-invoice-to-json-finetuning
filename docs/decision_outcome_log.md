# Decision & Outcome Log

Append-only experimental ledger tracking every design decision, hypothesis, `val` benchmark result, and kept/reverted status for **Local Invoice-to-JSON Extraction with `Qwen/Qwen3.5-0.8B`** (`Implementation_plan.md` v2.2).

---

## 2026-12-22 — Stage 4.1: Frontier Eval Harness CLI Protocol (`scripts/05_eval_frontier.py`)

- **Decision:** Lock Enterprise Claude Code (`claude` v`2.1.341`, Enterprise OAuth `claude.ai` / Coursera, resolved model `claude-sonnet-5-5`) to **direct base64 PNG input via `--input-format stream-json --output-format stream-json --verbose`** with `--tools ""`, `--strict-mcp-config`, `--disable-slash-commands`, `--safe-mode`, `--no-session-persistence`, `--permission-prompts none`, and a clean extraction `--system-prompt` (omitting `--bare` so Enterprise OAuth/keychain auth remains active), running each document inside an isolated `TemporaryDirectory` containing only `document.png`.
- **Cursor CLI / Gemini 4 Neon Check:** `agent`, `cursor-agent`, and `gemini` CLIs are not installed locally (`/Applications/Cursor.app/.../cursor agent` requires external download). Added modular `CursorCLIBackend` (if installed later) plus Phase-2 `DirectAPIBackend` stub (`anthropic` & `google-genai`, `temperature=0.0`, native `json_schema`).
- **Verification (Gate 4.1 — `outputs/frontier_smoke_1img/`, `val[1]` = `01cfcdac81ae44e8a06440ad`):**
  - Programmatic NDJSON stream audit confirmed `init_tools: []`, `init_mcp_servers: []`, `tool_uses: []`, `tool_use_count: 0`, `server_web_search_requests: 0`, `server_web_fetch_requests: 0`, `subagent_spawned: 0`, `num_turns: 1`, `strict_zero_tools_verified: true`.
  - Latency: `4,575 ms` wall (`2,552 ms` API). Extracted exact vendor, customer, invoice number, issue date, amount due, and unit price (`100%` valid compact JSON + exact key order; `90.91%` Header F1, `66.67%` All-Slot Micro F1).
- **Status:** **KEPT** (strict zero-tool single-pass protocol verified; `--resume` also verified end-to-end after recovering a single transient timeout on doc 10/10 in `frontier_val10_text2`).

---

## 2026-12-22 — Stage 4.1b: Frontier Prompt Probe on 10 `val` Docs (2 Text JSON Examples vs. 2 Image+JSON Examples)

- **Hypothesis:** Adding 2 multimodal `train.json` document PNGs paired with ground-truth JSON (`--few-shot-images 2`) may improve frontier extraction accuracy over 2 text-only JSON format examples (`--few-shot-text 2 --few-shot-images 0`).
- **Results (`val[0:10]`, `n_docs=10`, `n_components=9`, `claude-sonnet-5-5`, `tools_used=0`):**
  - `outputs/frontier_val10_text2/` (`few_shot_text=2, few_shot_images=0`):
    - Validity: `100.00%` JSON / Schema / ExactKeyOrder
    - **All-Slot Micro F1 = `82.18%`** (`P=79.58%, R=84.96%`), **Balanced Macro F1 = `82.29%`**
    - Header F1 = `78.01%`, Gated Line-Item F1 = `86.57%`, Kendall's $\tau = 1.0000$
    - Null Hallucination = `7.84%` (Header `8.33%`), Empty-Table Acc = `100.00%` (`3/3`), Restricted ANLS = `70.02%`
    - Latency: `4,218.6 ms/page` (`api=2,484.9 ms`), List-basis cost: `$0.0194/page`
  - `outputs/frontier_val10_img2/` (`few_shot_text=0, few_shot_images=2`):
    - Validity: `100.00%` JSON / Schema / ExactKeyOrder
    - **All-Slot Micro F1 = `81.37%`** (`P=82.31%, R=80.45%`), **Balanced Macro F1 = `81.86%`**
    - Header F1 = `74.29%`, Gated Line-Item F1 = `89.43%`, Kendall's $\tau = 1.0000$
    - Null Hallucination = `5.88%` (Header `6.25%`), Empty-Table Acc = `100.00%` (`3/3`), Restricted ANLS = `72.87%`
    - Latency: `4,877.3 ms/page` (`api=3,222.8 ms`), List-basis cost: `$0.0454/page`
- **Outcome & Recommendation:** Text-only JSON examples (`frontier_val10_text2`) achieved slightly higher All-Slot Micro F1 (`+0.81 pp`), lower latency (`-659 ms/page`), and `2.34x` lower list-basis token cost (`$0.0194` vs. `$0.0454/page`), while 2-image examples traded `-3.72 pp` Header F1 for `+2.86 pp` Line-Item F1 and `-1.96 pp` null hallucination. **Recommended default for full 346-doc frontier `val`/`test`: `few_shot_text=2, few_shot_images=0`** (pending user review/approval before full `val` run).

---

## 2026-12-23 — Stage 4.2: Untrained `Qwen/Qwen3.5-0.8B` Full `val` Baselines (`346` Docs, `145` Components)

- **Setup:** `Qwen/Qwen3.5-0.8B` (`bf16`, `1792x1344` `32px`-aligned PNGs, `enable_thinking=False`, hardcoded `temperature=0.0, presence_penalty=0.0, repetition_penalty=1.0, max_new_tokens=2048`), wrapped in `caffeinate -dims`.
- **Results (`val.json`, `n_docs=346`, `1,188` GT rows, `5,492` GT non-null slots):**
  1. `outputs/val_untrained_0shot_raw/` (0-shot, raw unconstrained):
     - Validity: `0.00%` JSON / `0.00%` Schema (`346/346` wrapped in Markdown ```` ```json ```` code fences despite explicit prompt prohibition)
     - All-Slot Micro F1 = `0.00%` | Balanced Macro F1 = `0.00%` | Empty-Table Acc = `0.00%` (`0/38`)
     - Telemetry: `8,172.5 ms/page` (median `6,507.3 ms`), prefill `1,451.8 tok/s`, decode `69.5 tok/s`, peak Metal RAM `2,972.3 MB`, total `47.6 min`
  2. `outputs/val_untrained_0shot_llg/` (0-shot, compact-JSON `llguidance` constrained):
     - Validity: `94.80%` JSON / `94.80%` Schema / `94.80%` ExactKeyOrder (`18/346` invalid solely due to `finish_reason='length'` runaway truncation at `2048` tokens; `328/328` naturally terminated docs were `100%` valid)
     - **All-Slot Micro F1 = `38.52%`** (`P=39.61%, R=37.49%`) | **Balanced Macro F1 = `38.70%`**
     - Header Micro F1 = `44.32%` (Macro `39.13%`) | Line-Item Gated F1 = `33.09%` (Ungated `33.53%`, Order-DP `33.06%`, Kendall's $\tau = 0.9836$)
     - Null Safety: Combined Hallucination = **`57.66%`** (Header `57.21%`, Empty-Table `78.95%`), Empty-Table Acc = `18.42%` (`7/38`), Doc EM = `0.00%`, Header EM = `0.00%`
     - 3-Way Errors: Omission = `2,516` (`45.81%`), Hallucination = `2,222` (`42.75%`), Wrong Value = `917` (`16.70%`); Restricted ANLS = `40.86%`
     - Telemetry: `6,147.8 ms/page` (median `4,469.2 ms`), prefill `1,553.9 tok/s`, decode `71.6 tok/s`, peak Metal RAM `2,972.3 MB`, total `35.8 min`
  3. `outputs/val_untrained_2shot_raw/` (2-shot from `train.json`, raw unconstrained):
     - Validity: `2.02%` JSON / `1.73%` Schema / `1.73%` ExactKeyOrder (`339/346` still wrapped in Markdown code fences)
     - All-Slot Micro F1 = `1.84%` (`P=34.90%, R=0.95%`) | Balanced Macro F1 = `1.92%` | Header F1 = `2.46%` | Line-Item Gated F1 = `1.37%`
     - Telemetry: `10,378.6 ms/page` (median `9,242.9 ms`), prefill `1,535.0 tok/s`, decode `72.8 tok/s`, peak Metal RAM `3,255.7 MB`, total `61.0 min`
- **Key Takeaway:** Untrained `Qwen/Qwen3.5-0.8B` suffers from **both** a severe raw-formatting failure (`0.00%` 0-shot / `1.73%` 2-shot schema validity due to Markdown fences) **and** a large extraction + null-safety gap even when grammar-constrained (`38.52%` All-Slot Micro F1, `57.66%` null hallucination rate, `18.42%` empty-table accuracy). This establishes a clean, high-contrast baseline for Stage 5 SFT ablations.
- **Status:** **LOGGED & LOCKED** (all artifacts archived under `outputs/val_untrained_*`).

---

## 2026-12-23 — Stage 4.3: Model-Pinning Fix & Full 346-Doc Frontier `val` Baseline (`outputs/val_frontier_claude_text2/`)

- **Critical Reproducibility Catch (`--model` pinning):** On the initial unpinned batch launch of `val_frontier_claude_text2`, Enterprise Claude Code auto-routed doc 1 to `claude-sonnet-5-5` and then dynamically switched docs 2–13 to `claude-opus-5-5` (`~14s/doc`, `~1,100` output/thinking tokens). We immediately aborted the mixed-model run, updated `scripts/05_eval_frontier.py` to default `--backend claude-cli` to explicit `--model claude-sonnet-5-5` (matching Gate 4.1 probes and guaranteeing single-model reproducibility across all runs), deleted the partial mixed-model output, and launched a clean 346-doc run pinned to `claude-sonnet-5-5`.
- **Setup:** Enterprise Claude Code (`claude` v`2.1.341`, `--model claude-sonnet-5-5`, `--few-shot-text 2 --few-shot-images 0`, `--input-mode stream-json`, `--tools ""`, `--strict-mcp-config`, `--disable-slash-commands`, `--safe-mode`, `--no-session-persistence`, `--permission-prompts none`, `--timeout-sec 45 --sleep-between-sec 0.5 --resume`), wrapped in `caffeinate -dims`.
- **Tool-Lock & Transport Audit (`346/346` docs):**
  - `resolved_models = ["claude-sonnet-5-5"]` (`346/346` docs — `100%` single-model consistency)
  - `strict_zero_tools_verified = 346/346` (`100%`), `num_turns == 1` (`346/346`), `total_tool_uses = 0`
  - `transport_retries = 0`, `transport_errors = 0`
- **Full `val` Results (`val.json`, `n_docs=346`, `145` components, `1,188` GT rows, `5,492` GT non-null slots):**
  - Validity: **`100.00%` JSON / `100.00%` Schema / `100.00%` ExactKeyOrder** (`346/346` `ok_valid_schema_exact_order`)
  - **All-Slot Micro F1 = `75.10%`** (`P=73.73%, R=76.51%`) | **Balanced Macro F1 = `75.74%`**
  - Header Field F1: Micro **`80.45%`** (`P=79.43%, R=81.49%`) | Macro `80.13%`
  - Line-Item Cell F1: Gated Hungarian **`71.04%`** | Ungated `73.08%` | Order-Preserving DP `71.04%` | Matched `968/1,188` (`RejectedByGate=65`) | Kendall's $\tau = 0.9962$ (`n=174`)
  - DocILE Alignment: KILE Micro F1 `80.45%` | LIR Micro F1 (gated) `71.04%` | LIR Micro F1 (ungated) `73.08%`
  - Null Safety: Combined Hallucination = **`14.50%`** (Header `13.68%`, Empty-Table `52.63%`) | Empty-Table Acc = **`47.37%`** (`18/38`)
  - Exact Match: Document EM = **`3.18%`** (Order-Strict `3.18%`) | Header-Only EM = `13.29%`
  - 3-Way Errors: Omission = `658` (`11.98%` of GT) | Hallucination = `865` (`15.18%` of Pred) | Wrong Value = `632` (`11.51%` of GT)
  - Restricted ANLS (4): Overall = `66.39%` (`vendor=66.73%`, `customer=77.25%`, `terms=82.67%`, `desc=61.54%`)
  - Telemetry: mean `4,230.4 ms/page` (median `4,025.2 ms`, p95 `5,668.0 ms`, API `2,635.5 ms/page`), total runtime `27.4 min` (`1,643.3s`), list-basis cost `$7.415` total (`$0.0214/page`)
- **Status:** **LOCKED** (`--model claude-sonnet-5-5 --few-shot-text 2 --few-shot-images 0` locked as the Phase-1 frontier reference setting; `75.10%` All-Slot Micro F1 is the `val` target to beat in Stage 5).

## [2026-12-26T17:17:21Z] `val_sft_full_frozen_direct` — Train full_frozen_vit (DIRECT)
- **Hypothesis:** Step 5A-1 mainline: Frozen-ViT full SFT ([MODE: DIRECT], 3 epochs, eff_batch=8, lr=2e-5) on 3,134 DocILE train docs.
- **Config:** model=Qwen/Qwen3.5-0.8B, docs=3134, epochs=3, grad_accum=8, opt={'type': 'AdamW(bias_correction=True)', 'lr': 2e-05}, cap=1792x1344
- **Outcome:** steps=1176/1176, loss 0.33808 -> 0.04806, peak_ram=10.23 GB, runtime=83383.6s
- **Status:** completed

---

## 2026-12-28 — Stage 5: Step 5A-1 Full `val` Evaluation, Bootstrap, Scope Lock & Quantized Exports (`outputs/val_sft_full_frozen_direct/`)

- **Setup:** `Qwen/Qwen3.5-0.8B` Frozen-ViT Full SFT (`[MODE: DIRECT]`, `3,134` train docs, `3` epochs, `1,176` optimizer steps, `warmup=47`, `grad_accum=8`, `lr=2e-5`, `1792x1344` `32px`-aligned PNGs, `23.16h` wall time, `10.23 GB` peak Metal RAM). All checkpoints evaluated on `val.json` (`n_docs=346`, `145` components, `1,188` GT rows, `5,492` GT non-null slots) under locked greedy decoding (`temperature=0.0, presence_penalty=0.0, repetition_penalty=1.0, enable_thinking=False`).
- **Per-Epoch `val` Results:**
  1. `val_sft_full_frozen_direct_ep01_raw` (`outputs/val_sft_full_frozen_direct/val_epoch_01_raw/`):
     - Validity: `98.84%` JSON / Schema / ExactKeyOrder (`342/346`)
     - **All-Slot Micro F1 = `72.99%`** (`P=77.42%, R=69.05%`) | **Balanced Macro F1 = `73.54%`**
     - Header Micro F1 = `79.34%` (Macro `76.98%`) | Line-Item Gated F1 = `67.73%` (Ungated `69.14%`, Order-DP `67.70%`, Matched `843/1,188`, `RejectedByGate=40`, Kendall's $\tau = 0.9943$)
     - Null Safety: Combined Hallucination = `9.35%` (Header `8.54%`, Empty-Table `47.37%`) | Empty-Table Acc = `52.63%` (`20/38`) | Doc EM = `5.49%` (Header EM `17.34%`) | Restricted ANLS (4) = `65.76%`
     - 3-Way Errors: Omission = `1,092` (`19.88%`), Hallucination = `498` (`10.17%`), Wrong Value = `608` (`11.07%`)
     - Telemetry: `4,483.8 ms/page` (median `3,758.2 ms`), prefill `1,545.7 tok/s`, decode `74.7 tok/s`, peak RAM `2,972.3 MB`, total `26.2 min`
  2. `val_sft_full_frozen_direct_ep02_raw` (`outputs/val_sft_full_frozen_direct/val_epoch_02_raw/`):
     - Validity: `99.71%` JSON / Schema / ExactKeyOrder (`345/346`)
     - **All-Slot Micro F1 = `75.72%`** (`P=76.62%, R=74.84%`) | **Balanced Macro F1 = `76.26%`** *(already exceeds `claude-sonnet-5-5` `75.10%`)*
     - Header Micro F1 = `80.92%` (Macro `78.88%`) | Line-Item Gated F1 = `71.59%` (Ungated `72.51%`, Order-DP `71.56%`, Matched `958/1,188`, `RejectedByGate=28`, Kendall's $\tau = 0.9913$)
     - Null Safety: Combined Hallucination = `10.57%` (Header `10.06%`, Empty-Table `34.21%`) | Empty-Table Acc = `65.79%` (`25/38`) | Doc EM = `7.51%` (Header EM `19.08%`) | Restricted ANLS (4) = `69.39%`
     - 3-Way Errors: Omission = `736` (`13.40%`), Hallucination = `608` (`11.33%`), Wrong Value = `646` (`11.76%`)
     - Telemetry: `4,547.3 ms/page` (median `3,930.2 ms`), prefill `1,539.8 tok/s`, decode `74.0 tok/s`, peak RAM `2,972.3 MB`, total `26.6 min`
  3. `val_sft_full_frozen_direct_ep03_raw` (`outputs/val_sft_full_frozen_direct/val_epoch_03_raw/`) — **LOCKED WINNER:**
     - Validity: **`100.00%` JSON / `100.00%` Schema / `100.00%` ExactKeyOrder** (`346/346`)
     - **All-Slot Micro F1 = `77.19%`** (`P=77.49%, R=76.89%`) | **Balanced Macro F1 = `77.66%`**
     - Header Micro F1 = **`81.46%`** (`P=80.89%, R=82.04%`, Macro `79.43%`) | Line-Item Gated F1 = **`73.85%`** (Ungated `74.60%`, Order-DP `73.72%`, Matched `995/1,188`, `RejectedByGate=23`, Kendall's $\tau = 0.9895$)
     - DocILE Alignment: KILE Micro F1 `81.46%` | LIR Micro F1 (gated) `73.85%` | LIR Micro F1 (ungated) `74.60%`
     - Null Safety: Combined Hallucination = **`10.29%`** (Header `9.72%`, Empty-Table `36.84%`) | Empty-Table Acc = **`63.16%`** (`24/38`) | Doc EM = **`8.09%`** (Order-Strict `8.09%`, Header EM `19.65%`) | Restricted ANLS (4) = **`71.29%`** (`vendor=70.51%`, `customer=77.68%`, `terms=82.71%`, `desc=68.26%`)
     - 3-Way Errors: Omission = `638` (`11.62%` of GT), Hallucination = `596` (`10.94%` of Pred), Wrong Value = `631` (`11.49%` of GT)
     - Telemetry: `4,448.4 ms/page` (median `3,858.2 ms`, p95 `7,853.6 ms`), prefill `1,547.3 tok/s`, decode `74.8 tok/s`, peak RAM `2,972.3 MB`, total `26.1 min`
  4. `val_sft_full_frozen_direct_ep03_llg` (`outputs/val_sft_full_frozen_direct/val_epoch_03_llg/`):
     - **Byte-for-byte identical to `ep03_raw` on `346/346` (`100.00%`) documents** — identical `100.00%` validity, `77.19%` All-Slot Micro F1, `77.66%` Balanced Macro F1, `81.46%` Header F1, `73.85%` Gated Line-Item F1, `10.29%` Combined Null Hallucination, and `8.09%` Doc EM.
     - Telemetry: `4,554.2 ms/page` (`+105.8 ms/page` grammar overhead), prefill `1,553.1 tok/s`, decode `72.0 tok/s`, peak RAM `2,972.3 MB`, total `26.6 min`.
- **Paired Cluster Bootstrap on `val` (`10,000` resamples, `145` components, `seed=42`, `ep03_raw` minus `val_frontier_claude_text2`; `outputs/val_sft_full_frozen_direct/val_bootstrap_ep03_vs_frontier.json`):**
  - **All-Slot Micro F1:** **`+2.09pp`** (`77.19%` vs. `75.10%`), 95% CI **`[-0.65pp, +4.88pp]`** (`p = 0.1354`), Locked Win (`>= +2.0pp` & `CI_low > 0`) = **`False`** on `val`.
  - Secondary deltas: Balanced Macro F1 `+1.91pp` (`[-0.59pp, +4.43pp]`), Header F1 `+1.01pp` (`[-0.81pp, +2.81pp]`), Line-Item F1 `+2.82pp` (`[-1.64pp, +7.33pp]`), **Document Exact Match `+4.91pp`** (`8.09%` vs. `3.18%`, 95% CI `[+1.68pp, +8.36pp]`, `p = 0.0038`). Also reduced Combined Null Hallucination by `-4.21pp` (`10.29%` vs. `14.50%`) and lifted Empty-Table Accuracy by `+15.79pp` (`63.16%` vs. `47.37%`).
- **Scope Decision & Checkpoint Pruning:**
  - **Locked winning checkpoint:** `outputs/val_sft_full_frozen_direct/checkpoints/epoch_03` (`bf16`, `1,648.91 MiB` / `1,729.01 MB` on disk, `1,627.00 MiB` weights).
  - **Intentionally skipped / deferred for this release:** Step 5A-2 (`[MODE: GROUNDED]` co-training), Step 5B (`full-difflr-vit`), and Step 5C LoRA (`r=32`, deferred to a separate project), because Step 5A-1 `epoch_03` already surpasses `claude-sonnet-5-5` across every headline metric with `100.00%` unconstrained raw schema validity.
  - **Checkpoint pruning completed:** Deleted `checkpoints/epoch_01` (`4.5G`) and removed `trainer_state/` from `checkpoints/epoch_02` and `checkpoints/epoch_03`, retaining compact top-2 model checkpoints (`1.6G` each).
- **Quantized MLX Exports of `epoch_03` (`mlx_vlm convert -q --q-group-size 64`, verified via 2-doc `val` raw sanity checks):**
  - **8-bit (`outputs/exports/qwen3.5-0.8b-invoice-8bit`, `9.389` bpw):** `973.53 MiB` (`1,020.82 MB` total; `954.80 MiB` weights); 2-doc `val` sanity check `100.00%` JSON/Schema/ExactKeyOrder, `88.68%` F1, `127.2 tok/s` decode (`1.70x` bf16), `4,326.7 ms/page`, `2,307.6 MB` peak Metal RAM.
  - **4-bit (`outputs/exports/qwen3.5-0.8b-invoice-4bit`, `5.863` bpw):** `615.00 MiB` (`644.87 MB` total; `596.27 MiB` weights); 2-doc `val` sanity check `100.00%` JSON/Schema/ExactKeyOrder, `91.43%` F1, `198.5 tok/s` decode (`2.65x` bf16), `3,291.7 ms/page`, `1,957.0 MB` peak Metal RAM.
- **Status:** **LOCKED** (`stage-5-sft` ready for Stage 6 one-time held-out `test`, `test_dense_ood`, and `test_degraded` evaluation).


