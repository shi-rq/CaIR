#!/usr/bin/env bash
# Full recipe: distil the judge Qwen3-0.6B (from Qwen3-0.6B-Base) from the teacher Qwen3-32B, from data generation to
# evaluation. The SFT uses the same hyper-parameters as the Qwen3.5 recipe (AdamW, lr 1e-5, cosine schedule, batch 64,
# 3 epochs).
#   1. build the judge data with the teacher (aux/data_pipeline)
#   2. convert it (sft_train / dev / test)
#   3. SFT the student
#   4. copy the epoch-3 checkpoint to $AUX_RUNS/Qwen3-0.6B-AUX and evaluate it on dev and test
# Usage: bash aux/scripts/distill_qwen3-0.6b_from_qwen3-32b.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/_env.sh"
export AUX_TEACHER=Qwen/Qwen3-32B AUX_STUDENT=Qwen/Qwen3-0.6B-Base
TAG=qwen3-0.6b_from_qwen3-32b
EPOCHS=3 LR=1e-5 BATCH=64

export AUX_PIPELINE_ROOT=${AUX_PIPELINE_ROOT:-$AUX/workdir/pipeline}/$TAG
export AUX_DATA=$AUX/data/teacher_labels/Qwen3-32B   # sft_train / dev / test
bash "$AUX/data_pipeline/run_pipeline.sh" full
bash "$HERE/prepare_data.sh" "$AUX_PIPELINE_ROOT/main/final" "$AUX_DATA"

STUDENT_MODEL=$AUX_STUDENT EPOCHS=$EPOCHS LR=$LR BATCH=$BATCH bash "$HERE/run_sft.sh" "$TAG"

N=$("$AUX_PY" -c "import pyarrow.parquet as pq; print(pq.ParquetFile('$AUX_DATA/sft_train.parquet').metadata.num_rows)")
CKPT=$AUX_RUNS/$TAG/global_step_$(( N / BATCH * EPOCHS ))/huggingface
JUDGE=$AUX_RUNS/Qwen3-0.6B-AUX          # the trained judge (the last-epoch checkpoint), a Hugging Face model folder
mkdir -p "$JUDGE" && cp -r "$CKPT"/. "$JUDGE"/
"$AUX_PY" "$HERE/set_turn_end_eos.py" "$JUDGE"   # stop generation at the end of the answer
bash "$HERE/eval_judge.sh" "$JUDGE" Qwen3-0.6B-AUX dev 0 &
bash "$HERE/eval_judge.sh" "$JUDGE" Qwen3-0.6B-AUX test 1 &
wait
echo "judge: $JUDGE; results: $AUX_EVAL/Qwen3-0.6B-AUX__{dev,test}.json"
