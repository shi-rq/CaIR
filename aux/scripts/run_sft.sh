#!/usr/bin/env bash
# SFT of the judge on teacher judgements, with verl's SFT trainer (verl.trainer.sft_trainer, FSDP, all GPUs of a node).
#
# Input : $AUX_DATA/sft_train.parquet. messages = [user, assistant]; the user message is the filled comparison
#         template, rendered with the student's chat template with thinking off, exactly as CaIR runs the judge.
#         The loss covers only the assistant (teacher) tokens.
# Output: $AUX_RUNS/<run>/global_step_<n>/huggingface (one checkpoint per epoch).
#
# Usage: bash aux/scripts/run_sft.sh <run_name> [extra hydra overrides]
#   STUDENT_MODEL=Qwen/Qwen3.5-0.8B EPOCHS=3 LR=1e-5 BATCH=64 NGPUS=8 bash aux/scripts/run_sft.sh my_judge
set -euo pipefail
source "$(dirname "$0")/_env.sh"
RUN=${1:?run name}; shift

STUDENT_MODEL=${STUDENT_MODEL:-${AUX_STUDENT:-Qwen/Qwen3.5-0.8B}}
NGPUS=${NGPUS:-8}
EPOCHS=${EPOCHS:-3}
LR=${LR:-1e-5}
BATCH=${BATCH:-64}                          # sequences per optimizer step
MAX_LEN=${MAX_LEN:-16384}                   # longest sample ~9.4k tokens (Qwen3.5 tokenizer): task + 2 responses + answer
MAX_TOK_PER_GPU=${MAX_TOK_PER_GPU:-16384}   # packed micro-batch (no padding); must be >= MAX_LEN
N_TRAIN=$("$AUX_PY" -c "import pyarrow.parquet as pq; print(pq.ParquetFile('$AUX_DATA/sft_train.parquet').metadata.num_rows)")
STEPS_PER_EPOCH=$(( N_TRAIN / BATCH ))
LOGGER='["console"]'; [ -n "${SWANLAB_API_KEY:-}" ] && LOGGER='["console","swanlab"]'
# Qwen3 students need a one-line template fix for verl's turn-by-turn rendering (see sft_chat_template.py); the
# template goes through the environment, Hydra cannot take it on the command line.
TEMPLATE_ARGS=()
SFT_CHAT_TEMPLATE=$("$AUX_PY" "$AUX/scripts/sft_chat_template.py" "$STUDENT_MODEL" "$AUX_DATA/sft_train.parquet")
if [ -n "$SFT_CHAT_TEMPLATE" ]; then
  export SFT_CHAT_TEMPLATE
  TEMPLATE_ARGS=('model.custom_chat_template=${oc.env:SFT_CHAT_TEMPLATE}')
fi

OUT=$AUX_RUNS/$RUN
mkdir -p "$OUT"
cd "$OUT"   # Hydra writes its outputs/ here
"$AUX_PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$NGPUS \
  -m verl.trainer.sft_trainer \
  data.train_files="$AUX_DATA/sft_train.parquet" \
  data.val_files=null \
  data.messages_key=messages \
  data.enable_thinking_key=enable_thinking \
  data.train_batch_size=$BATCH \
  data.use_dynamic_bsz=True \
  data.max_token_len_per_gpu=$MAX_TOK_PER_GPU \
  data.pad_mode=no_padding \
  data.max_length=$MAX_LEN \
  data.truncation=error \
  model.path="$STUDENT_MODEL" \
  "${TEMPLATE_ARGS[@]}" \
  model.use_remove_padding=True \
  model.enable_gradient_checkpointing=True \
  engine=fsdp \
  engine.strategy=fsdp2 \
  engine.model_dtype=fp32 \
  optim.lr=$LR \
  optim.lr_scheduler_type=cosine \
  optim.lr_warmup_steps_ratio=0.03 \
  optim.min_lr_ratio=0.1 \
  optim.weight_decay=0.0 \
  'optim.betas=[0.9,0.95]' \
  optim.clip_grad=1.0 \
  checkpoint.save_contents='["model","optimizer","extra","hf_model"]' \
  trainer.default_local_dir="$OUT" \
  trainer.project_name="$AUX_PROJECT" \
  trainer.experiment_name="sft_$RUN" \
  trainer.logger="$LOGGER" \
  trainer.total_epochs=$EPOCHS \
  trainer.save_freq=${SAVE_FREQ:-$STEPS_PER_EPOCH} \
  trainer.test_freq=-1 \
  trainer.n_gpus_per_node=$NGPUS \
  "$@" 2>&1 | tee "$OUT/train.log"
