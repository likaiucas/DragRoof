#!/usr/bin/env bash
set -euo pipefail
CONFIG=$1
GPUS=$2
shift 2
python -m torch.distributed.launch --nproc_per_node="$GPUS" --master_port="${PORT:-29500}" \
  "$(dirname "$0")/train.py" --config "$CONFIG" --launcher pytorch "$@"
