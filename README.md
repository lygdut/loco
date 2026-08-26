# LoCo Reproduction Artifact

This repository is a minimal, LoCo-only artifact for reproducing the experiments
and reserved-GPU-memory measurements described in the paper. It contains the
LoCo optimizer, the final experiment configurations, training/evaluation entry
points, and two focused memory benchmarks.

It intentionally does **not** contain model weights, datasets, generated
results, plotting code, exploratory tuning code, or implementations of other
optimizers. Models and datasets are downloaded from revision-pinned public
sources at runtime. The gated Llama model additionally requires the reviewer to
accept its license and supply a Hugging Face token through the environment.

## Environment

The checked environment uses Python 3.10, PyTorch 2.7.0, CUDA 12.6,
Transformers 4.51.3, and Datasets 2.20.0. Create it from the repository root:

```bash
conda env create -f environment.yml
conda activate loco-review
python -m pip install -e . --no-deps
```

The PyTorch wheel must be compatible with the local NVIDIA driver. All commands
below use logical CUDA device numbers, so choose physical devices through
`CUDA_VISIBLE_DEVICES`.

For Meta-Llama-3-8B, first accept the model license on Hugging Face, then export
a read-capable token. The scripts read it only from the environment and never
print or persist it:

```bash
export HF_TOKEN=your_hugging_face_token
```

Do not add the token to a configuration file or commit a local `.env` file.

## Reserved-memory reproduction

Both benchmarks use seed 666 and must start in a fresh Python process. They
synchronize the measured CUDA device(s), reset PyTorch caching-allocator peak
counters after model/data/optimizer setup, execute complete training steps,
synchronize again, and report exact byte counts together with MiB/GiB
conversions. The primary quantity is `torch.cuda.max_memory_reserved`.

### RoBERTa-base on MNLI

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/memory_roberta_mnli.sh
```

This fast benchmark fixes FP32, batch size 1, sequence length 432, three
training steps, and the paper's `functional_4` grouping. That grouping contains
four shared projectors over 72 matrices: attention q/k/v, attention output,
FFN up, and FFN down.

Using the pinned RoBERTa tokenizer over all 392,702 MNLI training examples, the
longest tokenized pair is 425 tokens including special tokens. A dynamic
collator configured with `pad_to_multiple_of=8` rounds that worst case to 432;
plain dynamic padding without this option stops at 425. Fixed padding at 432 is
used here so the worst-case tensor shape, and therefore its reserved-memory
footprint, can be reached immediately rather than waiting for the longest
sample. The full length scan can be independently rerun with:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/memory_roberta_mnli.sh --verify-max-length
```

As an integration check, the default command produced a peak reserved value of
1,744,830,464 bytes (1,664 MiB, 1.625 GiB) on an NVIDIA RTX 3090 with the
environment above. Exact reserved memory can vary with GPU model, driver,
PyTorch/CUDA build, and allocator configuration; compare the JSON protocol and
exact bytes when investigating a difference.

### Llama3-8B on Commonsense170K

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/memory_llama3.sh
```

This benchmark fixes batch size 1, padding length 512, BF16, and three complete
forward/backward/gradient-clipping/LoCo-step/zero-grad iterations. It uses one
process with a fixed serial-model-parallel topology: layers 0--15 on logical `cuda:0`, layers
16--31 plus the final norm and language-model head on logical `cuda:1`. The
LoCo layout has 20 shared projector groups over 224 target matrices.

The JSON report includes per-device allocator peaks, the maximum per-device
peak, and the sum of independently observed device peaks. Because independent
peaks need not occur simultaneously, it also synchronously samples both devices
at named phase boundaries and reports the largest true sampled cross-device
sum. These two sums are deliberately labeled separately.

Memory JSON files are written by default under
`~/loco-review-outputs/`, outside this repository. Override the destination with
`--output` for RoBERTa or `--output-json` for Llama.

## Training and evaluation

### RoBERTa-base on GLUE

Each task has a complete fixed configuration under `configs/roberta_glue/`.
For example:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_roberta_glue.sh mnli \
  --output-dir "$HOME/loco-review-outputs/roberta_glue/mnli"
```

Valid tasks are `cola`, `mnli`, `mrpc`, `qnli`, `qqp`, `rte`, `sst2`, and
`stsb`. Every configuration uses seed 666 and enforces `functional_4`, rank 4,
scale 4, oversampling 5, projector refresh interval 500, maximum length 512,
and 30 epochs. Task-specific batch sizes and learning rates match Appendix A.1.
These runs save metrics and resolved configuration only; `save_weights` is
fixed to `false` to keep the artifact small.

### Qwen3-4B-Base on Math10K

Use one visible GPU. The default seed is 666; seeds 1234 and 1236 remain
available for the other fixed reproduction runs:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_qwen3.sh       # seed 666
CUDA_VISIBLE_DEVICES=0 bash scripts/train_qwen3.sh 1234
CUDA_VISIBLE_DEVICES=0 bash scripts/train_qwen3.sh 1236
```

The script trains Qwen3-4B-Base, selects `checkpoint-best` by validation loss,
then evaluates GSM8K, AQuA, SVAMP, and MAWPS. The configuration uses five LoCo
projector groups (`q`, `kv`, `o`, `up_gate`, and `down`) over 252 matrices,
rank 32, scale 4, oversampling 32, global batch size 16, and BF16. Training and
evaluation data are checksum/revision pinned. Resumable evaluation records a
SHA256 fingerprint of every checkpoint file and refuses to mix predictions
from a different checkpoint or generation protocol.

For exact compatibility with the historical evaluation order, the four
processed test files come from a fixed commit of the public, third-party
LLM-Adapters benchmark release. They are not copied into this repository, and
each download is accepted only after its file-level SHA256 check succeeds.

Outputs default to `~/loco-review-outputs/qwen3_math10k_loco_seed<seed>`.
`LOCO_OUTPUT_ROOT` or `OUTPUT_DIR` may select another external location. A new
training run refuses a non-empty output directory; existing data are never
deleted. For a short smoke run, set `MAX_STEPS=1` in the environment.

### Llama3-8B on Commonsense170K

Expose exactly two GPUs and run one process:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_llama3.sh
```

The fixed recipe uses seed 666, Commonsense170K, BF16, cutoff length 512,
micro-batch size 1, gradient accumulation 8 (effective batch size 8), three
epochs, 3% linear warmup followed by linear decay to zero, and gradient
clipping at 1.0. LoCo uses rank 32, scale 4, oversampling 32, Krylov `q=2`, and
a projector refresh interval of 500. Model-only snapshots are saved after
epochs 2 and 3 under
`~/loco-review-outputs/llama3_commonsense170k`.

Evaluate the epoch-3 snapshot on all eight commonsense tasks with:

```bash
CUDA_VISIBLE_DEVICES=0,1 python evaluate/llama3_commonsense.py \
  --model-name-or-path "$HOME/loco-review-outputs/llama3_commonsense170k/epoch_03"
```

The evaluator downloads revision-pinned official Hugging Face versions of
BoolQ, PIQA, Social IQa, HellaSwag, WinoGrande, ARC-Challenge, ARC-Easy, and
OpenBookQA. Its 22,419 converted prompts and labels were checked sample by
sample against the experiment's processed evaluation inputs.

## Pinned online assets

| Purpose | Repository | Revision |
|---|---|---|
| RoBERTa model | `FacebookAI/roberta-base` | `e2da8e2f811d1448a5b465c236feacd80ffbac7b` |
| GLUE/MNLI data | `nyu-mll/glue` | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` |
| Qwen model | `Qwen/Qwen3-4B-Base` | `906bfd4b4dc7f14ee4320094d8b41684abff8539` |
| Math10K data | `lmms-lab/Math10K` | `cfdab7ff59b23ecaf407834c49fca062e332df37` |
| Llama model | `meta-llama/Meta-Llama-3-8B` | `8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920` |
| Commonsense170K data | `every123/commonsense_170k` | `3d257d8f29c7e42e49b5f4da0733fa9960db2de4` |

The Commonsense170K file is additionally checked against SHA256
`4651a3e707fbe28be03f486f96fcf57f8c38b2173f3e38812003108970793ac8`.
The individual evaluation files/repositories and their checksums or revisions
are recorded directly in the two evaluation programs.

## Repository layout

| Path | Contents |
|---|---|
| `src/loco/` | Minimal LoCo optimizer, memory helpers, and `functional_4` grouping |
| `configs/` | Fixed experiment configurations only |
| `train/` | LoCo-only training entry points |
| `evaluate/` | Revision-pinned evaluation entry points |
| `memory/` | The two reserved-memory reproduction programs |
| `scripts/` | Shell entry points that set paths and start fresh processes |
| `tests/` | Small optimizer and memory-helper regression tests |

Downloaded data, model weights, caches, checkpoints, logs, and generated
results are excluded by `.gitignore`. Default large caches live in
`~/.cache/loco-review`; default model outputs live in
`~/loco-review-outputs`. No plotting dependency or experiment-tracking service
is required.

## Local checks

Run the CPU unit tests and shell syntax checks with:

```bash
USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=src python -m unittest discover -s tests -v
for script in scripts/*.sh; do bash -n "$script"; done
```

The source code is licensed under Apache-2.0; see `LICENSE`. No dataset is
redistributed in this repository. Online models and datasets remain subject to
their upstream licenses and access terms; `DATA_LICENSE` is included for the
referenced data terms.
