#!/usr/bin/env bash
# RL training of the paper: CaIR or a baseline on one domain, on 8 GPUs of one node.
#
#   cair : GRPO + clip-higher (0.28) + intrinsic reward, beta = 1
#   dapo : GRPO + clip-higher (0.28), beta = 0
#   grpo : GRPO, beta = 0
# The baselines still run the judge every step (beta = 0 leaves the reward unchanged), so their intrinsic-reward
# metrics (e.g. intrinsic_reward/avg_num_clusters) can be compared with CaIR's.
#
# Usage: bash rl/scripts/train.sh <math|codeforces|supergpqa> <cair|dapo|grpo> [extra hydra overrides]
#   e.g. bash rl/scripts/train.sh math cair intrinsic_reward.cross_verify_mode=random intrinsic_reward.num_random_pairs=3
set -euo pipefail
source "$(dirname "$0")/_env.sh"
DOMAIN=${1:?domain: math|codeforces|supergpqa}
METHOD=${2:?method: cair|dapo|grpo}
shift 2

case $DOMAIN in
  # policy, train / validation set, max prompt / response tokens, steps, validation every n steps, judge context
  math)       MODEL=Qwen/Qwen3-8B;                  TRAIN=dapo17k_boxed/train; VAL=math/test
              PROMPT_LEN=2048; RESPONSE_LEN=4096; STEPS=200; TEST_FREQ=4; JUDGE_LEN=14000 ;;
  codeforces) MODEL=Qwen/Qwen2.5-Coder-7B-Instruct; TRAIN=codeforces/train;    VAL=codeforces/test
              PROMPT_LEN=1536; RESPONSE_LEN=3072; STEPS=200; TEST_FREQ=2; JUDGE_LEN=12000 ;;
  supergpqa)  MODEL=meta-llama/Meta-Llama-3-8B-Instruct; TRAIN=supergpqa/train; VAL=supergpqa/test
              PROMPT_LEN=1536; RESPONSE_LEN=3072; STEPS=200; TEST_FREQ=4; JUDGE_LEN=12000 ;;
  *) echo "unknown domain: $DOMAIN" >&2; exit 1 ;;
esac
case $METHOD in
  cair) BETA=1.0; CLIP_HIGH=0.28 ;;
  dapo) BETA=0.0; CLIP_HIGH=0.28 ;;
  grpo) BETA=0.0; CLIP_HIGH=0.2 ;;
  *) echo "unknown method: $METHOD" >&2; exit 1 ;;
esac
NGPUS=${NGPUS:-8}
NAME=${NAME:-${DOMAIN}_${METHOD}_$(basename "$MODEL")}
LOGGER='["console"]'; [ -n "${SWANLAB_API_KEY:-}" ] && LOGGER='["console","swanlab"]'

mkdir -p "$RL_CKPTS/$NAME"
cd "$RL_CKPTS/$NAME"   # Hydra writes its outputs/ here
"$RL_PY" -m cair.main_cair \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$RL_DATA/$TRAIN.parquet" \
  data.val_files="$RL_DATA/$VAL.parquet" \
  data.train_batch_size=512 \
  data.max_prompt_length=$PROMPT_LEN \
  data.max_response_length=$RESPONSE_LEN \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  +data.apply_chat_template_kwargs.enable_thinking=True \
  actor_rollout_ref.model.path="$MODEL" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.lr_warmup_steps=4 \
  actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=$CLIP_HIGH \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.checkpoint.save_contents='["hf_model"]' \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
  actor_rollout_ref.rollout.max_num_seqs=1024 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
  reward.custom_reward_function.path="$RL/cair/reward_score.py" \
  intrinsic_reward.beta=$BETA \
  intrinsic_reward.model.path="$RL_JUDGE" \
  intrinsic_reward.rollout.gpu_memory_utilization=0.8 \
  intrinsic_reward.rollout.max_model_len=$JUDGE_LEN \
  trainer.project_name="$RL_PROJECT" \
  trainer.experiment_name="$NAME" \
  trainer.logger="$LOGGER" \
  trainer.n_gpus_per_node=$NGPUS \
  trainer.nnodes=1 \
  trainer.total_training_steps=$STEPS \
  trainer.save_freq=100 \
  trainer.test_freq=$TEST_FREQ \
  trainer.default_local_dir="$RL_CKPTS/$NAME" \
  trainer.validation_data_dir="$RL_RESULTS/$NAME" \
  "$@" 2>&1 | tee "$RL_CKPTS/$NAME/train.log"
