#!/usr/bin/env bash
# Create the python env for RL training and evaluation (python 3.12, verl 0.9.1 + pulp), then build flash-attn as
# described in aux/README.md ("Environment").
#   bash rl/setup_env.sh                 # conda env named "cair"; then: conda activate cair
#   bash rl/setup_env.sh /path/to/env    # conda env at that path instead (e.g. on a large disk)
set -euo pipefail
if [ $# -ge 1 ]; then WHERE=(-p "$1"); else WHERE=(-n cair); fi
conda create -y "${WHERE[@]}" python=3.12
conda run "${WHERE[@]}" --no-capture-output pip install -r "$(dirname "$0")/requirements.txt"
conda run "${WHERE[@]}" --no-capture-output python -c \
  "import torch, vllm, verl, pulp; print('OK', torch.__version__, vllm.__version__, verl.__version__, pulp.__version__)"
