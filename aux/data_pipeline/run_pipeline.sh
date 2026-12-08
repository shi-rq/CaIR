#!/bin/bash
# Builds the judge data: policy responses -> correctness scores -> response pairs -> teacher votes -> balanced sets.
# Usage: bash aux/data_pipeline/run_pipeline.sh pilot|full
#   pilot: a small run (96 + 24 prompts per domain) to check the setup and measure speed.
#   full : the full data (8,000 SFT pairs per domain; dev/test from the two halves of each test split).
# Every step is incremental and both presets share one run directory ($AUX_PIPELINE_ROOT/main), so `full` reuses the
# pilot and a rerun after a failure resumes where it stopped. Output: $AUX_PIPELINE_ROOT/main/final/{sft,dev,test}.parquet
# and report.md.
# Needs: PIPE_PY = python with vLLM that runs the teacher and the policy snapshots (we used vllm 0.34);
#        AUX_PY = the aux env (verl 0.9.1), which scores the responses with CaIR's RL rewards (rl/cair);
#        RL_DATA = the RL data (rl/scripts/prepare_data.sh); AUX_POLICY_CKPTS = the RL checkpoints listed in config.py (policy snapshots). GPUs: $GPUS (default all 8).
PRESET=${1:?pilot or full}
RUN=main
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../scripts/_env.sh"
export RL_DATA=${RL_DATA:-$REPO/rl/data}
cd "$HERE"
PY=${PIPE_PY:?set PIPE_PY in aux/local_env.sh}
export AUX_PIPELINE_ROOT=${AUX_PIPELINE_ROOT:-$AUX/workdir/pipeline}
ROOT=${AUX_PIPELINE_ROOT}/${RUN}
LOGD=${ROOT}/logs; mkdir -p ${LOGD}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
INIT_GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}
EXTRA_GPUS=${EXTRA_GPUS:-}
log() { echo "$(date '+%F %T') $*" | tee -a ${LOGD}/pipeline.log; }

gpu_free() { [ "$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ]; }
extra_ready() {   # EXTRA_GPUS join once they are empty (checked per GPU at launch)
  [ -n "${EXTRA_GPUS}" ]
}

gpu_stage() {  # $1 stage name; runs until todo/ and doing/ are empty
  local st=$1 T=${ROOT}/tasks/$1 allowed="${INIT_GPUS}" expanded=0 g f pid
  declare -A WPID FAILS
  [ -d ${T}/todo ] || { log "stage ${st}: no tasks"; return 0; }
  mkdir -p ${T}/doing ${T}/done
  log "stage ${st}: $(ls ${T}/todo | wc -l) shards todo, $(ls ${T}/done | wc -l) done"
  while true; do
    if [ ${expanded} = 0 ] && extra_ready; then allowed="${allowed} ${EXTRA_GPUS}"; expanded=1; log "adding GPUs ${EXTRA_GPUS}"; fi
    for f in $(ls ${T}/doing 2>/dev/null); do          # shard of a dead worker -> back to todo
      pid=${f##*.pid}
      kill -0 ${pid} 2>/dev/null || { mv ${T}/doing/${f} ${T}/todo/${f%.gpu*}; log "requeued ${f%.gpu*} (worker ${pid} gone)"; }
    done
    for g in ${allowed}; do
      [ -n "${WPID[$g]}" ] && kill -0 ${WPID[$g]} 2>/dev/null && continue
      if [ -n "${WPID[$g]}" ]; then   # previous worker on this GPU exited
        wait ${WPID[$g]}; [ $? != 0 ] && FAILS[$g]=$(( ${FAILS[$g]:-0} + 1 )) && log "worker on gpu ${g} failed (${FAILS[$g]}x), see ${LOGD}/${st}_gpu${g}.log"
        WPID[$g]=""
      fi
      [ ${FAILS[$g]:-0} -ge 3 ] && continue
      [ -n "$(ls ${T}/todo)" ] || continue
      gpu_free ${g} || continue
      ${PY} gpu_worker.py --run ${RUN} --stage ${st} --gpu ${g} >> ${LOGD}/${st}_gpu${g}.log 2>&1 &
      WPID[$g]=$!
      log "stage ${st}: worker ${WPID[$g]} on gpu ${g}"
    done
    local live=0; for g in ${allowed}; do [ -n "${WPID[$g]}" ] && kill -0 ${WPID[$g]} 2>/dev/null && live=1; done
    if [ -z "$(ls ${T}/todo)" ] && [ -z "$(ls ${T}/doing)" ] && [ ${live} = 0 ]; then break; fi
    if [ ${live} = 0 ] && [ -n "$(ls ${T}/todo)" ]; then
      local ok=0; for g in ${allowed}; do [ ${FAILS[$g]:-0} -lt 3 ] && ok=1; done
      [ ${ok} = 0 ] && { log "stage ${st}: every GPU failed 3 times; stopping"; return 1; }
    fi
    sleep 60
  done
  log "stage ${st} finished: $(ls ${T}/done | wc -l) shards"
}

log "pipeline ${PRESET} start"
${PY} make_pools.py --preset ${PRESET} >> ${LOGD}/make_pools.log 2>&1 || { log "make_pools FAILED"; exit 1; }
log "pools: $(tail -1 ${LOGD}/make_pools.log)"
gpu_stage rollout || exit 1
PYTHONPATH=${REPO}/rl ${AUX_PY} score_rollouts.py >> ${LOGD}/score.log 2>&1 || { log "scoring FAILED"; exit 1; }
log "scored: $(grep -E 'rollouts, correct|errors' ${LOGD}/score.log | tail -4 | tr '\n' ' ')"
${PY} make_pairs.py --preset ${PRESET} build >> ${LOGD}/make_pairs.log 2>&1 || { log "make_pairs FAILED"; exit 1; }
gpu_stage judge_nothink || exit 1
if [ "${PRESET}" = full ]; then
  ${PY} make_pairs.py --preset ${PRESET} extra >> ${LOGD}/make_pairs.log 2>&1 || { log "make_pairs extra FAILED"; exit 1; }
  gpu_stage judge_extra || exit 1
fi
${PY} select_data.py --preset ${PRESET} > ${LOGD}/select_${PRESET}.log 2>&1 || { log "select FAILED"; exit 1; }
log "pipeline ${PRESET} done: ${ROOT}/final/report.md"
