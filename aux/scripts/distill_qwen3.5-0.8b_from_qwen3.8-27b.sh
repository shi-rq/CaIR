#!/usr/bin/env bash
# Full recipe: distil the judge Qwen3.5-0.8B from the teacher Qwen3.8-27B, from data generation to evaluation.
#   1. build the judge data with the teacher (aux/data_pipeline, about 12 h on 8 x H200)
#   2. convert it (sft_train / dev / test)
#   3. SFT the student, 3 epochs, lr 1e-5, batch 64 (about 40 min on 8 x H200)
#   4. copy the epoch-3 checkpoint to $AUX_RUNS/Qwen3.5-0.8B-AUX and evaluate it on dev and test
# The data go to aux/data/teacher_labels/Qwen3.8-27B/ (see aux/data/README.md). USE_RELEASED_DATA=1 skips steps 1-2 and
# trains on the files already there.
# Usage: bash aux/scripts/distill_qwen3.5-0.8b_from_qwen3.8-27b.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/_env.sh"
export AUX_TEACHER=Qwen/Qwen3.8-27B AUX_STUDENT=Qwen/Qwen3.5-0.8B
TAG=qwen3.5-0.8b_from_qwen3.8-27b
EPOCHS=3 LR=1e-5 BATCH=64

export AUX_DATA=$AUX/data/teacher_labels/Qwen3.8-27B   # sft_train / dev / test
if [ "${USE_RELEASED_DATA:-0}" != 1 ]; then
  export AUX_PIPELINE_ROOT=${AUX_PIPELINE_ROOT:-$AUX/workdir/pipeline}/$TAG
  bash "$AUX/data_pipeline/run_pipeline.sh" full
  bash "$HERE/prepare_data.sh" "$AUX_PIPELINE_ROOT/main/final" "$AUX_DATA"
fi

STUDENT_MODEL=$AUX_STUDENT EPOCHS=$EPOCHS LR=$LR BATCH=$BATCH bash "$HERE/run_sft.sh" "$TAG"

N=$("$AUX_PY" -c "import pyarrow.parquet as pq; print(pq.ParquetFile('$AUX_DATA/sft_train.parquet').metadata.num_rows)")
CKPT=$AUX_RUNS/$TAG/global_step_$(( N / BATCH * EPOCHS ))/huggingface
JUDGE=$AUX_RUNS/Qwen3.5-0.8B-AUX          # the trained judge (the last-epoch checkpoint), a Hugging Face model folder
mkdir -p "$JUDGE" && cp -r "$CKPT"/. "$JUDGE"/
"$AUX_PY" "$HERE/set_turn_end_eos.py" "$JUDGE"   # stop generation at the end of the answer
bash "$HERE/eval_judge.sh" "$JUDGE" Qwen3.5-0.8B-AUX dev 0 &
bash "$HERE/eval_judge.sh" "$JUDGE" Qwen3.5-0.8B-AUX test 1 &
wait
echo "judge: $JUDGE; results: $AUX_EVAL/Qwen3.5-0.8B-AUX__{dev,test}.json"
