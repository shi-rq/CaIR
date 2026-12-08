# Sourced by every aux script. Order: repo-wide settings (<repo>/local_env.sh), then aux settings (aux/local_env.sh);
# templates: <repo>/env.example.sh and aux/env.example.sh. Then fills in defaults for anything left unset.
AUX=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO=$(dirname "$AUX")
# Loaded once per run: scripts started by another aux script keep the settings it exported (e.g. a recipe's output
# paths) instead of reading the files again.
if [ -z "${AUX_ENV_LOADED:-}" ]; then
  [ -f "$REPO/local_env.sh" ] && source "$REPO/local_env.sh"
  [ -f "$AUX/local_env.sh" ] && source "$AUX/local_env.sh"
  export AUX_ENV_LOADED=1
fi
export AUX REPO
export AUX_PY=${AUX_PY:-python}                         # env with verl 0.9.1 (aux/setup_env.sh): SFT and evaluation
export AUX_DATA=${AUX_DATA:-$AUX/data/teacher_labels/Qwen3.8-27B}   # sft_train / dev / test parquet files
export AUX_RUNS=${AUX_RUNS:-$AUX/workdir/runs}          # SFT checkpoints
export AUX_EVAL=${AUX_EVAL:-$AUX/workdir/eval}          # evaluation results
export AUX_PROJECT=${AUX_PROJECT:-aux_judge}            # experiment-tracker project name
