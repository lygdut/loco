#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_TELEMETRY=1
export DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export USE_TF=0
export TRANSFORMERS_NO_TF=1

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 {cola|mnli|mrpc|qnli|qqp|rte|sst2|stsb} [training options]" >&2
  exit 2
fi

TASK="$1"
shift
CONFIG="$REPO_ROOT/configs/roberta_glue/$TASK.json"
if [[ ! -f "$CONFIG" ]]; then
  echo "Unknown task or missing configuration: $TASK" >&2
  exit 2
fi

cd "$REPO_ROOT"
exec "${PYTHON_BIN:-python}" train/roberta_glue.py --config "$CONFIG" "$@"
