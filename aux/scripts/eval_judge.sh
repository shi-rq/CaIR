#!/usr/bin/env bash
# Evaluate one judge checkpoint on dev or test, as CaIR uses the judge at RL time (greedy, thinking off, RL-time
# verdict parser). Reads $AUX_EVAL_DATA/<split>.parquet (default: $AUX_DATA). Writes $AUX_EVAL/<name>__<split>.json
# (metrics) and .jsonl (per pair); prints a table.
# Usage: bash aux/scripts/eval_judge.sh <model dir or HF id> <name> [split=dev] [gpu=0] [extra eval_judge.py args]
#   e.g. bash aux/scripts/eval_judge.sh $AUX_RUNS/my_sft/global_step_1125/huggingface my_sft_epoch3 test
#        bash aux/scripts/eval_judge.sh Qwen/Qwen3.8-27B teacher dev 0 --normalize_bare_verdict
set -euo pipefail
source "$(dirname "$0")/_env.sh"
MODEL=${1:?model}; NAME=${2:?name}; SPLIT=${3:-dev}; GPU=${4:-0}; shift $(( $# < 4 ? $# : 4 ))
mkdir -p "$AUX_EVAL/logs"
"$AUX_PY" "$AUX/eval/eval_judge.py" --model "$MODEL" --name "$NAME" --data "${AUX_EVAL_DATA:-$AUX_DATA}/$SPLIT.parquet" \
  --out "$AUX_EVAL" --gpu "$GPU" "$@" 2>&1 | tee "$AUX_EVAL/logs/${NAME}__${SPLIT}.log"
