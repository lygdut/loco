#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

if [[ -z "${HF_TOKEN:-}" ]]; then
    printf '%s\n' \
        'HF_TOKEN is required. Accept the Meta-Llama-3-8B license first, then export HF_TOKEN.' >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export USE_TF=0
export TRANSFORMERS_NO_TF=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# A new shell invocation starts a fresh Python process and fresh CUDA context.
exec "${PYTHON_BIN}" -u "${REPO_ROOT}/memory/llama3_commonsense170k.py" \
    --config "${REPO_ROOT}/configs/llama3_commonsense170k.json" \
    "$@"
