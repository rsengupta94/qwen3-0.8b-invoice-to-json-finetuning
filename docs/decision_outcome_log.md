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

