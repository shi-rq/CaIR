# Sourced by every rl script. Order: repo-wide settings (<repo>/local_env.sh), then rl settings (rl/local_env.sh);
# templates: <repo>/env.example.sh and rl/env.example.sh. Then fills in defaults for anything left unset.
RL=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO=$(dirname "$RL")
if [ -z "${RL_ENV_LOADED:-}" ]; then
  [ -f "$REPO/local_env.sh" ] && source "$REPO/local_env.sh"
  [ -f "$RL/local_env.sh" ] && source "$RL/local_env.sh"
  export RL_ENV_LOADED=1
fi
export RL REPO
export RL_PY=${RL_PY:-python}                           # env with verl 0.9.1 and pulp (rl/setup_env.sh)
export RL_DATA=${RL_DATA:-$RL/data}                     # <dataset>/{train,test}.parquet (rl/scripts/prepare_data.sh)
export RL_CKPTS=${RL_CKPTS:-$RL/workdir/ckpts}          # actor checkpoints (Hugging Face format)
export RL_RESULTS=${RL_RESULTS:-$RL/workdir/results}    # validation generations, one jsonl per test step
export RL_JUDGE=${RL_JUDGE:-${AUX_RUNS:-$REPO/aux/workdir/runs}/Qwen3.5-0.8B-AUX}   # auxiliary judge (aux/)
export RL_PROJECT=${RL_PROJECT:-CaIR}                   # experiment-tracker project name
export PYTHONPATH=$RL${PYTHONPATH:+:$PYTHONPATH}
