#!/usr/bin/env bash
# Create the python env for the judge's SFT and evaluation (python 3.12, verl 0.9.1); build flash-attn as described in
# aux/README.md ("Environment").
#   bash aux/setup_env.sh                 # conda env named "cair-aux"; then: conda activate cair-aux
#   bash aux/setup_env.sh /path/to/env    # conda env at that path instead (e.g. on a large disk)
set -euo pipefail
if [ $# -ge 1 ]; then WHERE=(-p "$1"); else WHERE=(-n cair-aux); fi
conda create -y "${WHERE[@]}" python=3.12
conda run "${WHERE[@]}" --no-capture-output pip install -r "$(dirname "$0")/requirements.txt"
conda run "${WHERE[@]}" --no-capture-output python -c \
  "import torch, vllm, transformers, verl; print('OK', torch.__version__, vllm.__version__, transformers.__version__, verl.__version__)"
