#!/usr/bin/env bash
# Convert the data pipeline's output (sft/dev/test.parquet) into the files used for SFT and evaluation.
# Usage: bash aux/scripts/prepare_data.sh <pipeline final dir> <out dir>
#   e.g. bash aux/scripts/prepare_data.sh $AUX_PIPELINE_ROOT/main/final $AUX_PIPELINE_ROOT/data
# The out dir is required, so existing data are never overwritten by accident.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
SRC=${1:?pipeline final dir}; DST=${2:?out dir}
"$AUX_PY" "$AUX/data/prepare_data.py" --src "$SRC" --dst "$DST"
