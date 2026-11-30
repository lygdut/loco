# Low-Rank Co-Gradient Projection for Memory-Efficient Fine-Tuning

This repository contains the LoCo optimizer and the training and evaluation scripts for the paper.

## Environment

Create the environment and install LoCo from the repository root.

```bash
conda env create -f environment.yml
conda activate loco-review
python -m pip install -e . --no-deps
```

For Llama 3, accept the Meta-Llama-3-8B license on Hugging Face and set `HF_TOKEN` to a token with read access.

## Training and evaluation

### RoBERTa-base on GLUE

Fine-tune and evaluate RoBERTa-base on one GLUE task. This example runs MNLI.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_roberta_glue.sh mnli
```

### Qwen3-4B-Base on Math10K

Fine-tune on Math10K and evaluate the best checkpoint on GSM8K, AQuA, SVAMP, and MAWPS.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_qwen3.sh
```

### Llama 3 8B on Commonsense170K

Fine-tune on Commonsense170K using two GPUs, then evaluate the epoch-3 checkpoint on eight commonsense reasoning tasks.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_llama3.sh
CUDA_VISIBLE_DEVICES=0,1 python evaluate/llama3_commonsense.py \
  --model-name-or-path "$HOME/loco-review-outputs/llama3_commonsense170k/epoch_03"
```
