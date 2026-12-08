#!/usr/bin/env bash
# Pass@k evaluation of a checkpoint on the paper's test sets (eval/evaluate.py), on all GPUs of the node.
#
# Usage: bash eval/eval.sh <model> [dataset ...] [-- extra evaluate.py args]
#   datasets: math aime2025 codeforces supergpqa (default: all four)
#   e.g. bash eval/eval.sh $RL_CKPTS/math_cair_Qwen3-8B/global_step_200/actor/huggingface math aime2025
# Samples per prompt: 1024 for AIME2025, 64 otherwise (override with N=...).
# Max new tokens: 8192 for MATH and AIME2025 (in a 10240-token context), 6000 otherwise (evaluate.py default; override
# after --).
# Results: $RL_RESULTS/eval/<run>/<dataset>/{metrics.json,generations.jsonl}; <run> = EVAL_NAME or the model path
# below $RL_CKPTS with "/" replaced by "_".
set -euo pipefail
source "$(dirname "$0")/../rl/scripts/_env.sh"   # same python env and paths as rl/
MODEL=${1:?model}; shift
DATASETS=(); EXTRA=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi
  DATASETS+=("$1"); shift
done
[ ${#DATASETS[@]} -eq 0 ] && DATASETS=(math aime2025 codeforces supergpqa)
RUN=${EVAL_NAME:-$(echo "${MODEL#"$RL_CKPTS"/}" | sed 's#^/##; s#/#_#g')}

for D in "${DATASETS[@]}"; do
  case $D in
    aime2025) DEFAULT_N=1024; LEN=(--max_tokens 8192 --max_model_len 10240) ;;
    math)     DEFAULT_N=64;   LEN=(--max_tokens 8192 --max_model_len 10240) ;;
    *)        DEFAULT_N=64;   LEN=() ;;
  esac
  OUT=$RL_RESULTS/eval/$RUN/$D
  mkdir -p "$OUT"
  "$RL_PY" "$REPO/eval/evaluate.py" --model "$MODEL" --data "$RL_DATA/$D/test.parquet" --out_dir "$OUT" \
    --n "${N:-$DEFAULT_N}" "${LEN[@]}" "${EXTRA[@]}" 2>&1 | tee -a "$OUT/eval.log"
done
