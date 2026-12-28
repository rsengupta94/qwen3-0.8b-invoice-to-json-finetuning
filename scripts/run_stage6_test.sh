#!/usr/bin/env bash
# Stage 6: Locked One-Time Held-Out Evaluation Runner (test, test_dense_ood, test_degraded)
#
# Idempotent and resumable:
#   - Skips any evaluation run whose `outputs/test_final/<run_id>/metrics.json` already exists.
#   - Frontier CLI runs pass `--resume` so interrupted runs continue from the last completed doc_id.
#   - Runs 10,000-resample Paired Cluster Bootstrap (`component_id`, seed=42) at the end.
#
# Recommended invocation in native macOS Terminal (on AC power):
#   caffeinate -dims bash scripts/run_stage6_test.sh 2>&1 | tee -a outputs/test_final/stage6_runner.log

set -euo pipefail
export PYTHONUNBUFFERED=1

SCRIPT_PATH="${BASH_SOURCE[0]:-$0}"
REPO_ROOT="$(cd "$(dirname "${SCRIPT_PATH}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${REPO_ROOT}/.venv/bin/python"
BASE_MODEL="Qwen/Qwen3.5-0.8B"
SFT_BF16_MODEL="outputs/val_sft_full_frozen_direct/checkpoints/epoch_03"
SFT_8BIT_MODEL="outputs/exports/qwen3.5-0.8b-invoice-8bit"
SFT_4BIT_MODEL="outputs/exports/qwen3.5-0.8b-invoice-4bit"
FRONTIER_MODEL="claude-sonnet-5-5"

TRAIN_SPLIT="data/splits/train.json"
TEST_SPLIT="data/splits/test.json"
TEST_DENSE_OOD_SPLIT="data/splits/test_dense_ood.json"
DEGRADED_IMG_DIR="data/images_degraded"

OUT_ROOT="outputs/test_final"
BOOTSTRAP_DIR="${OUT_ROOT}/bootstrap"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

require_file() {
  if [[ ! -f "$1" ]]; then
    log "ERROR: Required file missing: $1"
    exit 1
  fi
}

require_dir() {
  if [[ ! -d "$1" ]]; then
    log "ERROR: Required directory missing: $1"
    exit 1
  fi
}

# ---------------------------------------------------------------------------
# Pre-flight verification
# ---------------------------------------------------------------------------
log "=== Stage 6 Pre-Flight Checks ==="
require_file "${PYTHON}"
if ! command -v claude >/dev/null 2>&1; then
  log "ERROR: 'claude' CLI not found on PATH."
  exit 1
fi
require_file "${SFT_BF16_MODEL}/model.safetensors"
require_file "${SFT_8BIT_MODEL}/model.safetensors"
require_file "${SFT_4BIT_MODEL}/model.safetensors"
require_file "${TRAIN_SPLIT}"
require_file "${TEST_SPLIT}"
require_file "${TEST_DENSE_OOD_SPLIT}"
require_dir "${DEGRADED_IMG_DIR}"

mkdir -p "${OUT_ROOT}" "${BOOTSTRAP_DIR}"
log "Pre-flight OK. Python=$(${PYTHON} --version 2>&1), Claude=$(claude --version 2>&1 || true)"
log "Output root: ${REPO_ROOT}/${OUT_ROOT}"

# ---------------------------------------------------------------------------
# Step runner helpers
# ---------------------------------------------------------------------------
run_eval_step() {
  local label="$1"
  local run_id="$2"
  shift 2
  local run_dir="${OUT_ROOT}/${run_id}"
  local metrics_file="${run_dir}/metrics.json"

  if [[ -f "${metrics_file}" ]]; then
    log "[SKIP] ${label} (${run_id}) — ${metrics_file} already exists."
    return 0
  fi

  log "[START] ${label} (${run_id})"
  local t0
  t0="$(date +%s)"
  "$@"
  local t1
  t1="$(date +%s)"

  if [[ ! -f "${metrics_file}" ]]; then
    log "ERROR: ${label} (${run_id}) exited 0 but did not write ${metrics_file}."
    exit 1
  fi
  log "[DONE]  ${label} (${run_id}) in $((t1 - t0))s"
}

run_bootstrap_step() {
  local label="$1"
  local pred_a="$2"
  local pred_b="$3"
  local out_json="$4"

  if [[ -f "${out_json}" ]]; then
    log "[SKIP] Bootstrap ${label} — ${out_json} already exists."
    return 0
  fi

  require_file "${pred_a}"
  require_file "${pred_b}"
  log "[START] Bootstrap ${label}"
  "${PYTHON}" scripts/06_scorecard.py \
    --gt "${TEST_SPLIT}" \
    --preds "${pred_a}" \
    --compare-preds "${pred_b}" \
    --bootstrap-resamples 10000 \
    --seed 42 \
    --out "${out_json}"
  log "[DONE]  Bootstrap ${label} -> ${out_json}"
}

TOTAL_T0="$(date +%s)"

# ---------------------------------------------------------------------------
# 1–3. Untrained Qwen/Qwen3.5-0.8B Baselines on `test.json` (396 docs)
# ---------------------------------------------------------------------------
run_eval_step "[1/14]" "test_untrained_0shot_raw" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${BASE_MODEL}" \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot 0 \
    --decoding-mode raw \
    --max-new-tokens 2048 \
    --run-id "test_untrained_0shot_raw" \
    --output-dir "${OUT_ROOT}/test_untrained_0shot_raw"

run_eval_step "[2/14]" "test_untrained_0shot_llg" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${BASE_MODEL}" \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot 0 \
    --decoding-mode llguidance \
    --max-new-tokens 2048 \
    --run-id "test_untrained_0shot_llg" \
    --output-dir "${OUT_ROOT}/test_untrained_0shot_llg"

run_eval_step "[3/14]" "test_untrained_2shot_raw" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${BASE_MODEL}" \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot 2 \
    --decoding-mode raw \
    --max-new-tokens 2048 \
    --run-id "test_untrained_2shot_raw" \
    --output-dir "${OUT_ROOT}/test_untrained_2shot_raw"

# ---------------------------------------------------------------------------
# 4. Hosted Frontier Rival (claude-sonnet-5-5, 2 text JSON ex., tools=0) on `test.json`
# ---------------------------------------------------------------------------
run_eval_step "[4/14]" "test_frontier_claude_text2" \
  "${PYTHON}" scripts/05_eval_frontier.py \
    --backend claude-cli \
    --model "${FRONTIER_MODEL}" \
    --input-mode stream-json \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot-text 2 \
    --few-shot-images 0 \
    --resume \
    --max-transport-retries 4 \
    --timeout-sec 120 \
    --sleep-between-sec 0.5 \
    --run-id "test_frontier_claude_text2" \
    --output-dir "${OUT_ROOT}/test_frontier_claude_text2"

# ---------------------------------------------------------------------------
# 5–8. Winning Full-SFT Qwen3.5-0.8B (bf16 raw/llg + 8-bit raw + 4-bit raw) on `test.json`
# ---------------------------------------------------------------------------
run_eval_step "[5/14]" "test_sft_bf16_raw" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${SFT_BF16_MODEL}" \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot 0 \
    --decoding-mode raw \
    --max-new-tokens 2048 \
    --run-id "test_sft_bf16_raw" \
    --output-dir "${OUT_ROOT}/test_sft_bf16_raw"

run_eval_step "[6/14]" "test_sft_bf16_llg" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${SFT_BF16_MODEL}" \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot 0 \
    --decoding-mode llguidance \
    --max-new-tokens 2048 \
    --run-id "test_sft_bf16_llg" \
    --output-dir "${OUT_ROOT}/test_sft_bf16_llg"

run_eval_step "[7/14]" "test_sft_8bit_raw" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${SFT_8BIT_MODEL}" \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot 0 \
    --decoding-mode raw \
    --max-new-tokens 2048 \
    --run-id "test_sft_8bit_raw" \
    --output-dir "${OUT_ROOT}/test_sft_8bit_raw"

run_eval_step "[8/14]" "test_sft_4bit_raw" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${SFT_4BIT_MODEL}" \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot 0 \
    --decoding-mode raw \
    --max-new-tokens 2048 \
    --run-id "test_sft_4bit_raw" \
    --output-dir "${OUT_ROOT}/test_sft_4bit_raw"

# ---------------------------------------------------------------------------
# 9–11. Dense-Table OOD Stress Split (`test_dense_ood.json`, 29 docs, >15 rows)
# ---------------------------------------------------------------------------
run_eval_step "[9/14]" "test_dense_ood_sft_bf16_raw" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${SFT_BF16_MODEL}" \
    --split "${TEST_DENSE_OOD_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot 0 \
    --decoding-mode raw \
    --max-new-tokens 4096 \
    --run-id "test_dense_ood_sft_bf16_raw" \
    --output-dir "${OUT_ROOT}/test_dense_ood_sft_bf16_raw"

run_eval_step "[10/14]" "test_dense_ood_sft_bf16_llg" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${SFT_BF16_MODEL}" \
    --split "${TEST_DENSE_OOD_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot 0 \
    --decoding-mode llguidance \
    --max-new-tokens 4096 \
    --run-id "test_dense_ood_sft_bf16_llg" \
    --output-dir "${OUT_ROOT}/test_dense_ood_sft_bf16_llg"

run_eval_step "[11/14]" "test_dense_ood_frontier_claude_text2" \
  "${PYTHON}" scripts/05_eval_frontier.py \
    --backend claude-cli \
    --model "${FRONTIER_MODEL}" \
    --input-mode stream-json \
    --split "${TEST_DENSE_OOD_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot-text 2 \
    --few-shot-images 0 \
    --resume \
    --max-transport-retries 4 \
    --timeout-sec 120 \
    --sleep-between-sec 0.5 \
    --run-id "test_dense_ood_frontier_claude_text2" \
    --output-dir "${OUT_ROOT}/test_dense_ood_frontier_claude_text2"

# ---------------------------------------------------------------------------
# 12–13. Degraded-Scan Robustness Stress Split (`test.json` + `data/images_degraded/`)
# ---------------------------------------------------------------------------
run_eval_step "[12/14]" "test_degraded_sft_bf16_raw" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${SFT_BF16_MODEL}" \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --use-degraded-images \
    --few-shot 0 \
    --decoding-mode raw \
    --max-new-tokens 2048 \
    --run-id "test_degraded_sft_bf16_raw" \
    --output-dir "${OUT_ROOT}/test_degraded_sft_bf16_raw"

run_eval_step "[13/14]" "test_degraded_sft_bf16_llg" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${SFT_BF16_MODEL}" \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --use-degraded-images \
    --few-shot 0 \
    --decoding-mode llguidance \
    --max-new-tokens 2048 \
    --run-id "test_degraded_sft_bf16_llg" \
    --output-dir "${OUT_ROOT}/test_degraded_sft_bf16_llg"

# ---------------------------------------------------------------------------
# 14. MTP Speculative Decoding Speed & Greedy Byte-Parity Benchmark (20 `test` docs)
# ---------------------------------------------------------------------------
run_eval_step "[14/14]" "test_sft_bf16_mtp_bench" \
  "${PYTHON}" scripts/04_eval_local.py \
    --model "${SFT_BF16_MODEL}" \
    --split "${TEST_SPLIT}" \
    --train-split "${TRAIN_SPLIT}" \
    --few-shot 0 \
    --decoding-mode raw \
    --max-new-tokens 2048 \
    --max-samples 20 \
    --benchmark-mtp \
    --mtp-samples 20 \
    --mtp-source-model "${BASE_MODEL}" \
    --run-id "test_sft_bf16_mtp_bench" \
    --output-dir "${OUT_ROOT}/test_sft_bf16_mtp_bench"

# ---------------------------------------------------------------------------
# 10,000-Resample Paired Cluster Bootstrap over `component_id` (seed=42)
# ---------------------------------------------------------------------------
log "=== Stage 6 Paired Cluster Bootstrap (10,000 resamples, component_id, seed=42) ==="

run_bootstrap_step \
  "bf16_raw vs frontier" \
  "${OUT_ROOT}/test_sft_bf16_raw/predictions.jsonl" \
  "${OUT_ROOT}/test_frontier_claude_text2/predictions.jsonl" \
  "${BOOTSTRAP_DIR}/bf16_raw_vs_frontier.json"

run_bootstrap_step \
  "bf16_llg vs frontier" \
  "${OUT_ROOT}/test_sft_bf16_llg/predictions.jsonl" \
  "${OUT_ROOT}/test_frontier_claude_text2/predictions.jsonl" \
  "${BOOTSTRAP_DIR}/bf16_llg_vs_frontier.json"

run_bootstrap_step \
  "8bit_raw vs frontier" \
  "${OUT_ROOT}/test_sft_8bit_raw/predictions.jsonl" \
  "${OUT_ROOT}/test_frontier_claude_text2/predictions.jsonl" \
  "${BOOTSTRAP_DIR}/8bit_raw_vs_frontier.json"

run_bootstrap_step \
  "4bit_raw vs frontier" \
  "${OUT_ROOT}/test_sft_4bit_raw/predictions.jsonl" \
  "${OUT_ROOT}/test_frontier_claude_text2/predictions.jsonl" \
  "${BOOTSTRAP_DIR}/4bit_raw_vs_frontier.json"

run_bootstrap_step \
  "bf16_raw vs 8bit_raw" \
  "${OUT_ROOT}/test_sft_bf16_raw/predictions.jsonl" \
  "${OUT_ROOT}/test_sft_8bit_raw/predictions.jsonl" \
  "${BOOTSTRAP_DIR}/bf16_raw_vs_8bit_raw.json"

run_bootstrap_step \
  "bf16_raw vs 4bit_raw" \
  "${OUT_ROOT}/test_sft_bf16_raw/predictions.jsonl" \
  "${OUT_ROOT}/test_sft_4bit_raw/predictions.jsonl" \
  "${BOOTSTRAP_DIR}/bf16_raw_vs_4bit_raw.json"

# ---------------------------------------------------------------------------
# Consolidated Stage 6 Summary
# ---------------------------------------------------------------------------
TOTAL_T1="$(date +%s)"
log "=== Stage 6 Final Summary (total elapsed: $((TOTAL_T1 - TOTAL_T0))s) ==="

"${PYTHON}" - <<'PY'
import json
import pathlib

root = pathlib.Path("outputs/test_final")
runs = [
    "test_untrained_0shot_raw",
    "test_untrained_0shot_llg",
    "test_untrained_2shot_raw",
    "test_frontier_claude_text2",
    "test_sft_bf16_raw",
    "test_sft_bf16_llg",
    "test_sft_8bit_raw",
    "test_sft_4bit_raw",
    "test_dense_ood_sft_bf16_raw",
    "test_dense_ood_sft_bf16_llg",
    "test_dense_ood_frontier_claude_text2",
    "test_degraded_sft_bf16_raw",
    "test_degraded_sft_bf16_llg",
    "test_sft_bf16_mtp_bench",
]

print(f"{'RUN_ID':<38} {'N':>4} {'SCHEMA':>7} {'ALL_F1':>7} {'HDR_F1':>7} {'LI_F1':>7} {'NULL_H':>7} {'DOC_EM':>7} {'MS/PG':>8}")
print("-" * 102)
for r in runs:
    mp = root / r / "metrics.json"
    if not mp.is_file():
        print(f"{r:<38} MISSING")
        continue
    m = json.loads(mp.read_text(encoding="utf-8"))
    tel = m.get("telemetry", {})
    print(
        f"{r:<38} {m['n_docs']:>4d} "
        f"{m['validity']['schema_valid_rate']*100:>6.2f}% "
        f"{m['headline']['all_slot_micro_f1']*100:>6.2f}% "
        f"{m['header_metrics']['micro']['f1']*100:>6.2f}% "
        f"{m['line_item_metrics']['gated_hungarian']['f1']*100:>6.2f}% "
        f"{m['null_safety']['combined_null_hallucination_rate']*100:>6.2f}% "
        f"{m['exact_match']['document_exact_match']*100:>6.2f}% "
        f"{(tel.get('mean_ms_per_page') or 0.0):>8.1f}"
    )
    if "tool_lock_audit" in tel:
        tla = tel["tool_lock_audit"]
        print(
            f"   -> frontier audit: models={tel.get('resolved_models')} | "
            f"strict_zero_tools={tla.get('all_docs_strict_zero_tools_verified')} | "
            f"tools={tla.get('total_tool_uses_across_run')} | "
            f"transport_errors={tel.get('total_transport_errors')}"
        )
    if "mtp_benchmark" in m:
        mtp = m["mtp_benchmark"]
        print(
            f"   -> mtp benchmark: supported={mtp.get('supported')} | "
            f"source={mtp.get('drafter_source_model')} | "
            f"byte_exact={mtp.get('byte_exact_matches')}/{mtp.get('n_samples')} | "
            f"decode_speedup={mtp.get('mean_decode_tps_speedup_x')}x | "
            f"wall_speedup={mtp.get('mean_wall_speedup_x')}x"
        )

print("\nPaired Cluster Bootstrap (10,000 resamples, component_id, seed=42):")
bs_dir = root / "bootstrap"
for name in (
    "bf16_raw_vs_frontier.json",
    "bf16_llg_vs_frontier.json",
    "8bit_raw_vs_frontier.json",
    "4bit_raw_vs_frontier.json",
    "bf16_raw_vs_8bit_raw.json",
    "bf16_raw_vs_4bit_raw.json",
):
    bp = bs_dir / name
    if not bp.is_file():
        print(f"  {name:<30} MISSING")
        continue
    bs = json.loads(bp.read_text(encoding="utf-8"))["bootstrap"]
    print(
        f"  {name:<30} diff={bs['point_diff_pp']:+6.2f}pp | "
        f"95% CI=[{bs['ci_95_pp'][0]:+6.2f}pp, {bs['ci_95_pp'][1]:+6.2f}pp] | "
        f"locked_win={bs['statistically_significant_win']}"
    )
PY

log "Stage 6 runner completed cleanly."
