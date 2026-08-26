#!/usr/bin/env python3
"""LoCo-only full fine-tuning of Llama 3 8B on Commonsense170K.

The paper recipe uses one process and two CUDA devices in serial model
parallelism. Layers 0--15 are placed on logical CUDA device 0 and layers
16--31 on logical CUDA device 1. LoCo shares one projector for each of five
matrix roles inside each eight-layer block, giving 20 projector groups over
224 target matrices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import torch
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    get_scheduler,
    set_seed,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

MODEL_ID = "meta-llama/Meta-Llama-3-8B"
MODEL_REVISION = "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920"
DATASET_ID = "every123/commonsense_170k"
DATASET_REVISION = "3d257d8f29c7e42e49b5f4da0733fa9960db2de4"
DATASET_SPLIT = "train"
DATASET_FILENAME = "train.json"
DATASET_URL = (
    "https://huggingface.co/datasets/every123/commonsense_170k/resolve/"
    f"{DATASET_REVISION}/{DATASET_FILENAME}"
)
DATASET_SHA256 = "4651a3e707fbe28be03f486f96fcf57f8c38b2173f3e38812003108970793ac8"
DATASET_SIZE = 170_420
DEFAULT_CONFIG = REPO_ROOT / "configs" / "llama3_commonsense170k.json"

EXPECTED_RECIPE = {
    "model_name_or_path": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "dataset_id": DATASET_ID,
    "dataset_revision": DATASET_REVISION,
    "dataset_split": DATASET_SPLIT,
    "dataset_filename": DATASET_FILENAME,
    "dataset_url": DATASET_URL,
    "dataset_sha256": DATASET_SHA256,
    "layout": "layer_blocks_20",
    "optimizer": "loco",
    "attention_implementation": "sdpa",
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "num_train_epochs": 3.0,
    "learning_rate": 3e-5,
    "cutoff_len": 512,
    "validation_size": 2000,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "seed": 666,
    "rank": 32,
    "update_proj_gap": 500,
    "scale": 4.0,
    "oversampling": 32,
    "krylov_q": 2,
    "max_refine_iters": 500,
    "subspace_tol": 1e-2,
    "training_dtype": "bfloat16",
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "linear",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repo_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def require_hf_token() -> str:
    """Read the gated-model credential from the environment without logging it."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "Meta-Llama-3-8B is gated. Accept its Hugging Face license and set "
            "HF_TOKEN in the process environment. Never pass the token as a CLI argument."
        )
    return token


def download_commonsense170k(args: argparse.Namespace) -> Path:
    """Download the revision-pinned train split and verify its exact bytes."""
    path = Path(
        hf_hub_download(
            repo_id=args.dataset_id,
            repo_type="dataset",
            revision=args.dataset_revision,
            filename=args.dataset_filename,
            cache_dir=str(repo_path(args.datasets_cache_dir)),
        )
    )
    actual_sha256 = _sha256(path)
    if actual_sha256 != args.dataset_sha256:
        raise RuntimeError(
            "Commonsense170K checksum mismatch: "
            f"expected {args.dataset_sha256}, got {actual_sha256}"
        )
    return path


def build_serial_device_map(config: Any) -> dict[str, int]:
    """Return the fixed 16-layer/16-layer single-process device topology."""
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError(
            "This recipe requires exactly two visible CUDA devices; set "
            "CUDA_VISIBLE_DEVICES to a two-device list."
        )
    if int(config.num_hidden_layers) != 32:
        raise RuntimeError(
            f"The layer_blocks_20 recipe requires 32 layers, got {config.num_hidden_layers}."
        )
    device_map: dict[str, int] = {
        "model.embed_tokens": 0,
        "model.norm": 1,
        "lm_head": 1,
    }
    for layer_index in range(32):
        device_map[f"model.layers.{layer_index}"] = 0 if layer_index < 16 else 1
    return device_map


def load_model_and_tokenizer(args: argparse.Namespace):
    token = require_hf_token()
    cache_dir = repo_path(args.hf_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=args.model_revision,
        use_fast=True,
        cache_dir=cache_dir,
        token=token,
    )
    # This is the padding convention used by the original experiment. Padding
    # positions are masked in both attention_mask and labels.
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"

    config = AutoConfig.from_pretrained(
        MODEL_ID,
        revision=args.model_revision,
        cache_dir=cache_dir,
        token=token,
    )
    config.use_cache = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=args.model_revision,
        config=config,
        torch_dtype=torch.bfloat16,
        device_map=build_serial_device_map(config),
        low_cpu_mem_usage=True,
        cache_dir=cache_dir,
        token=token,
        attn_implementation=args.attention_implementation,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.is_parallelizable = True
    model.model_parallel = True
    return model, tokenizer


def format_training_prompt(record: dict[str, Any]) -> str:
    instruction = str(record["instruction"])
    input_text = str(record.get("input") or "")
    output_text = str(record["output"])
    if input_text:
        return (
            "Below is an instruction that describes a task, paired with an input that "
            "provides further context. Write a response that appropriately completes "
            "the request.\n\n"
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            f"### Response:\n{output_text}"
        )
    return (
        "Below is an instruction that describes a task. Write a response that "
        "appropriately completes the request.\n\n"
        f"### Instruction:\n{instruction}\n\n"
        f"### Response:\n{output_text}"
    )


def tokenize_training_record(
    record: dict[str, Any],
    tokenizer: Any,
    cutoff_len: int,
    *,
    fixed_padding: bool = False,
) -> dict[str, list[int]]:
    encoded = tokenizer(
        format_training_prompt(record),
        truncation=True,
        max_length=cutoff_len,
        padding=False,
        return_tensors=None,
    )
    input_ids = list(encoded["input_ids"])
    attention_mask = list(encoded["attention_mask"])
    if (
        input_ids
        and input_ids[-1] != tokenizer.eos_token_id
        and len(input_ids) < cutoff_len
    ):
        input_ids.append(tokenizer.eos_token_id)
        attention_mask.append(1)

    labels = input_ids.copy()
    if fixed_padding:
        padding_length = cutoff_len - len(input_ids)
        if padding_length < 0:
            raise RuntimeError("Tokenizer returned a sequence longer than cutoff_len.")
        padding_ids = [int(tokenizer.pad_token_id)] * padding_length
        padding_attention = [0] * padding_length
        padding_labels = [-100] * padding_length
        if tokenizer.padding_side == "left":
            input_ids = padding_ids + input_ids
            attention_mask = padding_attention + attention_mask
            labels = padding_labels + labels
        else:
            input_ids += padding_ids
            attention_mask += padding_attention
            labels += padding_labels

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def load_commonsense170k(args: argparse.Namespace, tokenizer: Any) -> tuple[Dataset, Dataset]:
    data_path = download_commonsense170k(args)
    dataset = load_dataset(
        "json",
        data_files={args.dataset_split: str(data_path)},
        split=args.dataset_split,
        cache_dir=str(repo_path(args.datasets_cache_dir)),
    )
    if len(dataset) != DATASET_SIZE:
        raise RuntimeError(
            f"Expected {DATASET_SIZE:,} Commonsense170K records, found {len(dataset):,}."
        )
    split = dataset.train_test_split(
        test_size=args.validation_size,
        shuffle=True,
        seed=args.seed,
    )

    def tokenize(record: dict[str, Any]) -> dict[str, list[int]]:
        return tokenize_training_record(record, tokenizer, args.cutoff_len)

    train_dataset = split["train"].shuffle(seed=args.seed).map(
        tokenize,
        remove_columns=split["train"].column_names,
        desc="Tokenizing Commonsense170K train split",
    )
    validation_dataset = split["test"].shuffle(seed=args.seed).map(
        tokenize,
        remove_columns=split["test"].column_names,
        desc="Tokenizing Commonsense170K validation split",
    )
    return train_dataset, validation_dataset


ROLE_ASSIGNMENTS = {
    "q_proj": ("q", "right"),
    "k_proj": ("kv", "right"),
    "v_proj": ("kv", "right"),
    "o_proj": ("o", "left"),
    "up_proj": ("ug", "right"),
    "gate_proj": ("ug", "right"),
    "down_proj": ("d", "left"),
}


def build_layer_blocks_20_groups(
    model: nn.Module,
    args: argparse.Namespace | SimpleNamespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 4 layer blocks x 5 role groups and verify all 224 matrices."""
    grouped_parameters: dict[tuple[str, str], list[nn.Parameter]] = {}
    grouped_shapes: dict[tuple[str, str], set[tuple[int, ...]]] = {}
    grouped_names: dict[tuple[str, str], list[str]] = {}
    low_rank_ids: set[int] = set()
    matched_layers: set[int] = set()

    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        module_leaf = module_name.rsplit(".", 1)[-1]
        if module_leaf not in ROLE_ASSIGNMENTS or not module.weight.requires_grad:
            continue
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", module_name)
        if match is None:
            raise RuntimeError(f"Cannot parse a Llama layer index from {module_name!r}.")
        layer_index = int(match.group(1))
        if not 0 <= layer_index < 32:
            raise RuntimeError(f"Expected a Llama layer in [0, 31], got {layer_index}.")
        role, direction = ROLE_ASSIGNMENTS[module_leaf]
        block_start = (layer_index // 8) * 8
        projector_group = f"layers_{block_start:02d}_{block_start + 7:02d}_{role}"
        key = (projector_group, direction)
        grouped_parameters.setdefault(key, []).append(module.weight)
        grouped_shapes.setdefault(key, set()).add(tuple(module.weight.shape))
        grouped_names.setdefault(key, []).append(module_name)
        low_rank_ids.add(id(module.weight))
        matched_layers.add(layer_index)

    expected_groups = {
        (f"layers_{block:02d}_{block + 7:02d}_{role}", direction)
        for block in (0, 8, 16, 24)
        for role, direction in (
            ("q", "right"),
            ("kv", "right"),
            ("o", "left"),
            ("ug", "right"),
            ("d", "left"),
        )
    }
    if set(grouped_parameters) != expected_groups or matched_layers != set(range(32)):
        raise RuntimeError(
            "LoCo layer_blocks_20 coverage check failed: "
            f"found {len(grouped_parameters)} groups over layers {sorted(matched_layers)}."
        )
    incompatible = {
        name: sorted(shapes)
        for name, shapes in grouped_shapes.items()
        if len(shapes) != 1
    }
    if incompatible:
        raise RuntimeError(f"A shared projector group has incompatible shapes: {incompatible}")

    regular_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in low_rank_ids
    ]
    parameter_groups: list[dict[str, Any]] = [{"params": regular_parameters}]
    manifest: list[dict[str, Any]] = []
    for projector_group, direction in sorted(grouped_parameters):
        key = (projector_group, direction)
        parameters = grouped_parameters[key]
        parameter_groups.append(
            {
                "params": parameters,
                "rank": args.rank,
                "scale": args.scale,
                "seed": args.seed,
                "projector_group": projector_group,
                "proj_direction": direction,
            }
        )
        manifest.append(
            {
                "projector_group": projector_group,
                "direction": direction,
                "shape": list(next(iter(grouped_shapes[key]))),
                "tensor_count": len(parameters),
                "modules": grouped_names[key],
            }
        )

    target_count = sum(len(group["params"]) for group in parameter_groups[1:])
    if len(parameter_groups) != 21 or target_count != 224:
        raise RuntimeError(
            "LoCo layer_blocks_20 cardinality check failed: "
            f"projector_groups={len(parameter_groups) - 1}, target_matrices={target_count}."
        )
    return parameter_groups, manifest


def build_loco_optimizer(model: nn.Module, args: argparse.Namespace | SimpleNamespace):
    # Imported from the small public package, not from either development tree.
    from loco import LoCoAdamW

    parameter_groups, manifest = build_layer_blocks_20_groups(model, args)
    print(
        "LoCo grouping verified: 20 shared projector groups over 224 target matrices.",
        flush=True,
    )
    optimizer = LoCoAdamW(
        parameter_groups,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-6,
        weight_decay=args.weight_decay,
        update_proj_gap=args.update_proj_gap,
        seed=args.seed,
        oversampling=args.oversampling,
        krylov_q=args.krylov_q,
        max_refine_iters=args.max_refine_iters,
        subspace_tol=args.subspace_tol,
    )
    optimizer._loco_group_manifest = manifest
    return optimizer


class LoCoTrainer(Trainer):
    """Trainer hook that installs the sole optimizer exposed by this repository."""

    def create_optimizer_and_scheduler(self, num_training_steps: int) -> None:
        if self.optimizer is None:
            self.optimizer = build_loco_optimizer(self.model, self.args)
        if self.lr_scheduler is None:
            self.lr_scheduler = get_scheduler(
                self.args.lr_scheduler_type,
                optimizer=self.optimizer,
                num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                num_training_steps=num_training_steps,
            )

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ):
        # In serial model parallelism, loss is on the final device. A Python
        # integer avoids cross-device scalar division in Transformers 4.51.
        if torch.is_tensor(num_items_in_batch):
            num_items_in_batch = int(num_items_in_batch.item())
        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


class EpochModelSaver(TrainerCallback):
    """Save model/tokenizer snapshots only; optimizer state is intentionally omitted."""

    def __init__(self, output_dir: Path, tokenizer: Any, epochs: Iterable[int]):
        self.output_dir = output_dir
        self.tokenizer = tokenizer
        self.epochs = {int(epoch) for epoch in epochs}
        self.saved: set[int] = set()

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if not state.is_world_process_zero or state.epoch is None:
            return control
        epoch = int(round(state.epoch))
        if epoch not in self.epochs or epoch in self.saved:
            return control
        destination = self.output_dir / f"epoch_{epoch:02d}"
        model.save_pretrained(destination, safe_serialization=True)
        self.tokenizer.save_pretrained(destination)
        self.saved.add(epoch)
        return control


def _base_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LoCo-only Llama3-8B training on Commonsense170K",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--model-name-or-path", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--dataset-revision", default=DATASET_REVISION)
    parser.add_argument("--dataset-split", default=DATASET_SPLIT)
    parser.add_argument("--dataset-filename", default=DATASET_FILENAME)
    parser.add_argument("--dataset-url", default=DATASET_URL)
    parser.add_argument("--dataset-sha256", default=DATASET_SHA256)
    parser.add_argument("--datasets-cache-dir", default="~/.cache/loco-review/datasets")
    parser.add_argument("--hf-cache-dir", default="~/.cache/loco-review/huggingface")
    parser.add_argument("--output-dir", default="~/loco-review-outputs/llama3_commonsense170k")
    parser.add_argument("--layout", default="layer_blocks_20")
    parser.add_argument("--optimizer", default="loco")
    parser.add_argument("--training-dtype", default="bfloat16")
    parser.add_argument("--attention-implementation", default="sdpa", choices=("sdpa", "eager"))
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--cutoff-len", type=int, default=512)
    parser.add_argument("--validation-size", type=int, default=2000)
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler-type", default="linear")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--save-epochs", default="2,3")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--update-proj-gap", type=int, default=500)
    parser.add_argument("--scale", type=float, default=4.0)
    parser.add_argument("--oversampling", type=int, default=32)
    parser.add_argument("--krylov-q", type=int, default=2)
    parser.add_argument("--max-refine-iters", type=int, default=500)
    parser.add_argument("--subspace-tol", type=float, default=1e-2)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", default=str(DEFAULT_CONFIG))
    known, _ = preliminary.parse_known_args(argv)
    config_path = repo_path(known.config)
    config_values: dict[str, Any] = {}
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as stream:
            config_values = json.load(stream)

    parser = _base_parser()
    valid_keys = {action.dest for action in parser._actions}
    unknown_keys = sorted(set(config_values) - valid_keys)
    if unknown_keys:
        parser.error(f"Unknown config keys: {unknown_keys}")
    parser.set_defaults(**config_values)
    args = parser.parse_args(argv)
    args.config = str(config_path)
    if isinstance(args.save_epochs, str):
        args.save_epochs = [
            int(value.strip()) for value in args.save_epochs.split(",") if value.strip()
        ]
    else:
        args.save_epochs = [int(value) for value in args.save_epochs]
    return args


def validate_recipe(args: argparse.Namespace) -> None:
    mismatches = {
        key: (getattr(args, key), expected)
        for key, expected in EXPECTED_RECIPE.items()
        if getattr(args, key) != expected
    }
    if mismatches:
        details = ", ".join(
            f"{key}={actual!r} (expected {expected!r})"
            for key, (actual, expected) in mismatches.items()
        )
        raise ValueError(f"This artifact exposes only the paper LoCo recipe: {details}")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        raise RuntimeError("Use one process; this experiment is serial model parallel, not DDP.")


def run_training(args: argparse.Namespace) -> None:
    validate_recipe(args)
    output_dir = repo_path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            f"Refusing to mix a new run with existing output in {output_dir}. "
            "Choose a new --output-dir; existing files were not changed."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    model, tokenizer = load_model_and_tokenizer(args)
    train_dataset, validation_dataset = load_commonsense170k(args, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.micro_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        weight_decay=args.weight_decay,
        # Trainer applies this clipping after backward and before LoCoAdamW.step().
        max_grad_norm=args.max_grad_norm,
        bf16=True,
        fp16=False,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        prediction_loss_only=True,
        save_strategy="no",
        logging_steps=args.logging_steps,
        report_to=[],
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
        ddp_find_unused_parameters=None,
    )
    for name in (
        "rank", "update_proj_gap", "scale", "oversampling", "krylov_q",
        "max_refine_iters", "subspace_tol",
    ):
        setattr(training_args, name, getattr(args, name))

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
        return_tensors="pt",
    )
    trainer = LoCoTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        tokenizer=tokenizer,
        callbacks=[EpochModelSaver(output_dir, tokenizer, args.save_epochs)],
    )
    trainer.train()


def main(argv: list[str] | None = None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
