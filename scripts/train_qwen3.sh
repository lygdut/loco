#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
SEED=${1:-1234}
EVAL_DATASETS=${EVAL_DATASETS:-gsm8k,AQuA,SVAMP,mawps}

case "$SEED" in
    1234|1236|1238) ;;
    *)
        echo "Seed must be one of: 1234, 1236, 1238" >&2
        exit 2
        ;;
esac
if [[ $# -gt 0 ]]; then
    shift
fi
if [[ $# -gt 0 ]]; then
    echo "Unexpected positional arguments." >&2
    echo "Use MAX_STEPS and NUM_WORKERS environment variables for diagnostics." >&2
    exit 2
fi

OUTPUT_ROOT=${LOCO_OUTPUT_ROOT:-"${HOME}/loco-review-outputs"}
OUTPUT_DIR=${OUTPUT_DIR:-"$OUTPUT_ROOT/qwen3_math10k_loco_seed${SEED}"}
CHECKPOINT="$OUTPUT_DIR/checkpoint-best"
EVAL_DIR="$OUTPUT_DIR/eval_checkpoint-best"

if [[ -e "$OUTPUT_DIR" && ! -d "$OUTPUT_DIR" ]]; then
    echo "Output path exists and is not a directory: $OUTPUT_DIR" >&2
    exit 1
fi
if [[ -d "$OUTPUT_DIR" ]]; then
    shopt -s nullglob dotglob
    EXISTING_OUTPUTS=("$OUTPUT_DIR"/*)
    shopt -u nullglob dotglob
    if (( ${#EXISTING_OUTPUTS[@]} > 0 )); then
        echo "Refusing to mix a new run with existing output: $OUTPUT_DIR" >&2
        echo "Choose a new OUTPUT_DIR; existing files were not changed." >&2
        exit 1
    fi
fi

TRAIN_EXTRA_ARGS=()
if [[ -n "${MAX_STEPS:-}" ]]; then
    TRAIN_EXTRA_ARGS+=(--max-steps "$MAX_STEPS")
fi
if [[ -n "${NUM_WORKERS:-}" ]]; then
    TRAIN_EXTRA_ARGS+=(--num-workers "$NUM_WORKERS")
fi

export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export USE_TF=0
export TRANSFORMERS_NO_TF=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

cd "$ROOT_DIR"
"$PYTHON_BIN" -u train/qwen3_math10k.py \
    --config configs/qwen3_math10k.json \
    --seed "$SEED" \
    --output-dir "$OUTPUT_DIR" \
    "${TRAIN_EXTRA_ARGS[@]}"

if [[ ! -f "$CHECKPOINT/config.json" ]] || \
   { [[ ! -f "$CHECKPOINT/model.safetensors.index.json" ]] && \
     ! compgen -G "$CHECKPOINT/*.safetensors" >/dev/null; }; then
    echo "Best checkpoint is missing or incomplete: $CHECKPOINT" >&2
    exit 1
fi

"$PYTHON_BIN" -u evaluate/qwen3_math10k.py \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$EVAL_DIR" \
    --datasets "$EVAL_DATASETS" \
    --batch-size 8 \
    --num-beams 4 \
    --max-new-tokens 256 \
    --max-prompt-length 0
