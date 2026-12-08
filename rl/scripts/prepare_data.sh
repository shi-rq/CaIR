#!/usr/bin/env bash
# Download and convert the paper's datasets to $RL_DATA/<dataset>/{train,test}.parquet.
# Usage: bash rl/scripts/prepare_data.sh [dataset ...]   (default: dapo17k_boxed math aime2025 codeforces supergpqa)
set -euo pipefail
source "$(dirname "$0")/_env.sh"
"$RL_PY" "$RL/data_preprocess/prepare_data.py" --out_dir "$RL_DATA" ${1:+--datasets "$@"}
