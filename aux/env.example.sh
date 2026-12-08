# Settings of the auxiliary judge (aux/). Copy to aux/local_env.sh (git-ignored) and edit.
# Every aux script sources <repo>/local_env.sh first, then this file (aux/scripts/_env.sh).

# python of the env made by aux/setup_env.sh (verl 0.9.1): SFT and evaluation; default: python of the active env
# export AUX_PY=/path/to/env/bin/python

# --- only needed to rebuild the judge data (aux/data_pipeline) ---
# python with vLLM that can run the teacher and the policy models (we used vllm 0.34)
export PIPE_PY=$HOME/envs/aux_gen/bin/python
# RL data made by rl/scripts/prepare_data.sh (default: rl/data); responses are scored with AUX_PY and rl/cair
# export RL_DATA=/path/to/rl/data
# RL checkpoints used as policy snapshots (names in aux/data_pipeline/config.py)
export AUX_POLICY_CKPTS=/path/to/cair/checkpoints

# --- outputs (defaults under aux/workdir/) ---
# export AUX_PIPELINE_ROOT=/big/disk/aux/pipeline   # rollouts and teacher votes (~10 GB per run)
# export AUX_RUNS=/big/disk/aux/runs                # SFT checkpoints (~10 GB each with optimizer state)
# export AUX_EVAL=/big/disk/aux/eval
