#!/usr/bin/env python3
"""Reproduce LoCo full fine-tuning of Qwen3-4B-Base on Math10K.

This entry point intentionally implements only the fixed reproduction configuration:
five shared LoCo projector groups (q, kv, o, up_gate, down), rank 32, and a
global batch size of 16. Both model and training data are loaded from pinned
Hugging Face revisions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from loco import LoCoAdamW


DATASET_ID = "lmms-lab/Math10K"
DATASET_REVISION = "cfdab7ff59b23ecaf407834c49fca062e332df37"
DATASET_SPLIT = "train"
MODEL_ID = "Qwen/Qwen3-4B-Base"
MODEL_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
REPRODUCTION_SEEDS = (1234, 1236, 1238)

TARGET_ASSIGNMENTS = {
    "q_proj": ("q", "right"),
    "k_proj": ("kv", "right"),
    "v_proj": ("kv", "right"),
    "o_proj": ("o", "left"),
    "up_proj": ("up_gate", "right"),
    "gate_proj": ("up_gate", "right"),
    "down_proj": ("down", "left"),
}
PROJECTOR_ORDER = ("q", "kv", "o", "up_gate", "down")


@dataclass
class RunConfig:
    model_name_or_path: str = MODEL_ID
    model_revision: str = MODEL_REVISION
    dataset_name: str = DATASET_ID
    dataset_revision: str = DATASET_REVISION
    dataset_split: str = DATASET_SPLIT
    output_dir: str = "~/loco-review-outputs/qwen3_math10k_loco_seed1234"
    seed: int = 1234
    learning_rate: float = 2e-5
    rank: int = 32
    update_proj_gap: int = 200
    scale: float = 4.0
    oversampling: int = 10
    krylov_q: int = 2
    max_refine_iters: int = 500
    subspace_tol: float = 1e-2
    beta2: float = 0.999
    micro_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    eval_batch_size: int = 4
    num_epochs: int = 3
    cutoff_len: int = 256
    val_set_size: int = 120
    warmup_steps: int = 100
    eval_steps: int = 80
    logging_steps: int = 10
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    max_steps: int = -1
    num_workers: int = 0

    @property
    def global_batch_size(self) -> int:
        return self.micro_batch_size * self.gradient_accumulation_steps


class TokenizedDataset(Dataset):
    def __init__(self, examples: Sequence[dict[str, list[int]]]):
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]


class CausalLMCollator:
    def __init__(self, pad_token_id: int, multiple: int = 8):
        self.pad_token_id = int(pad_token_id)
        self.multiple = int(multiple)

    @staticmethod
    def _left_pad(values: list[int], length: int, value: int) -> list[int]:
        return [value] * (length - len(values)) + values

    def __call__(
        self, examples: Sequence[dict[str, list[int]]]
    ) -> dict[str, torch.Tensor]:
        length = max(len(item["input_ids"]) for item in examples)
        length = math.ceil(length / self.multiple) * self.multiple
        return {
            "input_ids": torch.tensor(
                [
                    self._left_pad(item["input_ids"], length, self.pad_token_id)
                    for item in examples
                ],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [
                    self._left_pad(item["attention_mask"], length, 0)
                    for item in examples
                ],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [self._left_pad(item["labels"], length, -100) for item in examples],
                dtype=torch.long,
            ),
        }


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def alpaca_prompt(example: dict[str, str]) -> str:
    if example.get("input"):
        return (
            "Below is an instruction that describes a task, paired with an input "
            "that provides further context. Write a response that appropriately "
            "completes the request.\n\n"
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return (
        "Below is an instruction that describes a task. Write a response that "
        "appropriately completes the request.\n\n"
        f"### Instruction:\n{example['instruction']}\n\n"
        f"### Response:\n{example['output']}"
    )


def tokenize_example(
    example: dict[str, str], tokenizer, cutoff_len: int
) -> dict[str, list[int]]:
    encoded = tokenizer(
        alpaca_prompt(example),
        truncation=True,
        max_length=cutoff_len,
        padding=False,
        add_special_tokens=True,
    )
    input_ids = list(encoded["input_ids"])
    attention_mask = list(encoded["attention_mask"])
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and len(input_ids) < cutoff_len and (
        not input_ids or input_ids[-1] != eos_id
    ):
        input_ids.append(eos_id)
        attention_mask.append(1)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": input_ids.copy(),
    }


def prepare_datasets(
    config: RunConfig, tokenizer
) -> tuple[TokenizedDataset, TokenizedDataset]:
    raw = load_dataset(
        config.dataset_name,
        revision=config.dataset_revision,
        split=config.dataset_split,
    )
    if len(raw) != 9919:
        raise ValueError(f"Expected 9,919 Math10K examples, got {len(raw):,}")
    required = {"instruction", "input", "output"}
    missing_columns = required.difference(raw.column_names)
    if missing_columns:
        raise ValueError(f"Math10K is missing columns {sorted(missing_columns)}")
    for index, example in enumerate(raw):
        missing = required.difference(example)
        if missing:
            raise ValueError(f"Math10K row {index} is missing {sorted(missing)}")
    if not 0 < config.val_set_size < len(raw):
        raise ValueError("val_set_size must be positive and smaller than the dataset")

    order = list(range(len(raw)))
    random.Random(config.seed).shuffle(order)
    validation_ids = order[: config.val_set_size]
    training_ids = order[config.val_set_size :]

    def encode(indices: Iterable[int]) -> TokenizedDataset:
        return TokenizedDataset(
            [tokenize_example(raw[index], tokenizer, config.cutoff_len) for index in indices]
        )

    return encode(training_ids), encode(validation_ids)


def unique_parameters(model: nn.Module) -> list[nn.Parameter]:
    seen: set[int] = set()
    result: list[nn.Parameter] = []
    for parameter in model.parameters():
        if parameter.requires_grad and id(parameter) not in seen:
            result.append(parameter)
            seen.add(id(parameter))
    return result


def build_loco_optimizer(
    config: RunConfig, model: nn.Module
) -> tuple[LoCoAdamW, list[nn.Parameter], list[dict[str, Any]]]:
    grouped: dict[str, list[nn.Parameter]] = {name: [] for name in PROJECTOR_ORDER}
    group_shapes: dict[str, set[tuple[int, ...]]] = {
        name: set() for name in PROJECTOR_ORDER
    }
    target_ids: set[int] = set()
    manifest: list[dict[str, Any]] = []

    for module_name, module in model.named_modules():
        leaf = module_name.rsplit(".", 1)[-1]
        assignment = TARGET_ASSIGNMENTS.get(leaf)
        if assignment is None or not isinstance(module, nn.Linear):
            continue
        parameter = module.weight
        if parameter.ndim != 2 or not parameter.requires_grad or id(parameter) in target_ids:
            continue
        projector_group, direction = assignment
        grouped[projector_group].append(parameter)
        group_shapes[projector_group].add(tuple(parameter.shape))
        target_ids.add(id(parameter))
        manifest.append(
            {
                "parameter": f"{module_name}.weight",
                "shape": list(parameter.shape),
                "projector_group": projector_group,
                "direction": direction,
            }
        )

    missing = [name for name, parameters in grouped.items() if not parameters]
    incompatible = {
        name: sorted(shapes) for name, shapes in group_shapes.items() if len(shapes) != 1
    }
    if missing or incompatible:
        raise RuntimeError(
            f"Qwen3 LoCo grouping failed: missing={missing}, incompatible={incompatible}"
        )

    all_parameters = unique_parameters(model)
    regular = [parameter for parameter in all_parameters if id(parameter) not in target_ids]
    optimizer_groups: list[dict[str, Any]] = [{"params": regular}]
    for projector_group in PROJECTOR_ORDER:
        direction = next(
            value[1]
            for value in TARGET_ASSIGNMENTS.values()
            if value[0] == projector_group
        )
        optimizer_groups.append(
            {
                "params": grouped[projector_group],
                "rank": config.rank,
                "scale": config.scale,
                "betas": (0.9, config.beta2),
                "seed": config.seed,
                "projector_group": projector_group,
                "proj_direction": direction,
            }
        )

    optimizer = LoCoAdamW(
        optimizer_groups,
        lr=config.learning_rate,
        betas=(0.9, config.beta2),
        eps=1e-6,
        weight_decay=config.weight_decay,
        update_proj_gap=config.update_proj_gap,
        seed=config.seed,
        oversampling=config.oversampling,
        krylov_q=config.krylov_q,
        max_refine_iters=config.max_refine_iters,
        subspace_tol=config.subspace_tol,
    )
    return optimizer, all_parameters, manifest


def move_to_device(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device, non_blocking=True) for name, tensor in batch.items()}


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


@torch.inference_mode()
def validation_loss(model, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        loss = model(**move_to_device(batch, device)).loss
        total += float(loss.float())
        count += 1
    model.train()
    return total / max(count, 1)


def save_best_checkpoint(
    output_dir: Path,
    model,
    tokenizer,
    step: int,
    eval_loss: float,
) -> Path:
    checkpoint = output_dir / "checkpoint-best"
    temporary = output_dir / ".checkpoint-best.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    model.save_pretrained(temporary, safe_serialization=True)
    tokenizer.save_pretrained(temporary)
    with (temporary / "best_checkpoint.json").open("w", encoding="utf-8") as handle:
        json.dump({"step": step, "eval_loss": eval_loss}, handle, indent=2)
    if checkpoint.exists():
        shutil.rmtree(checkpoint)
    os.replace(temporary, checkpoint)
    return checkpoint


def epoch_loader(
    dataset: TokenizedDataset,
    collator: CausalLMCollator,
    config: RunConfig,
    epoch: int,
) -> DataLoader:
    order = list(range(len(dataset)))
    random.Random(config.seed + epoch).shuffle(order)
    ordered = TokenizedDataset([dataset[index] for index in order])
    return DataLoader(
        ordered,
        batch_size=config.micro_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=False,
    )


def validate_reproduction_config(config: RunConfig) -> None:
    expected = {
        "model_name_or_path": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset_name": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_split": DATASET_SPLIT,
        "learning_rate": 2e-5,
        "rank": 32,
        "update_proj_gap": 200,
        "scale": 4.0,
        "oversampling": 10,
        "krylov_q": 2,
        "max_refine_iters": 500,
        "subspace_tol": 1e-2,
        "beta2": 0.999,
        "micro_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "eval_batch_size": 4,
        "num_epochs": 3,
        "cutoff_len": 256,
        "val_set_size": 120,
        "warmup_steps": 100,
        "eval_steps": 80,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
    }
    changed = {
        name: {"expected": expected_value, "got": getattr(config, name)}
        for name, expected_value in expected.items()
        if getattr(config, name) != expected_value
    }
    if changed:
        raise ValueError(
            f"This entry point fixes the released reproduction setup: {changed}"
        )
    if config.seed not in REPRODUCTION_SEEDS:
        raise ValueError(
            f"seed must be one of the reproduction seeds {REPRODUCTION_SEEDS}"
        )
    if config.global_batch_size != 16:
        raise ValueError("The reproduction configuration uses global batch size 16")


def train(config: RunConfig) -> None:
    validate_reproduction_config(config)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")
    if torch.cuda.device_count() != 1:
        print(
            f"[warning] {torch.cuda.device_count()} GPUs are visible; only cuda:0 is used. "
            "Set CUDA_VISIBLE_DEVICES to one GPU for the reproduction topology."
        )

    seed_everything(config.seed)
    device = torch.device("cuda:0")
    output_dir = Path(config.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            f"Refusing to mix a new run with existing output in {output_dir}. "
            "Choose a new --output-dir; existing files were not changed."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        revision=config.model_revision,
        use_fast=True,
    )
    if tokenizer.eos_token_id is None:
        raise RuntimeError("Qwen3 tokenizer has no EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    training_set, validation_set = prepare_datasets(config, tokenizer)
    collator = CausalLMCollator(tokenizer.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        revision=config.model_revision,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    if model.config.model_type != "qwen3":
        raise RuntimeError(f"Expected model_type='qwen3', got {model.config.model_type!r}")
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.to(device)
    model.train()

    optimizer, trainable_parameters, target_manifest = build_loco_optimizer(
        config, model
    )
    micro_batches_per_epoch = math.ceil(len(training_set) / config.micro_batch_size)
    steps_per_epoch = math.ceil(
        micro_batches_per_epoch / config.gradient_accumulation_steps
    )
    total_steps = steps_per_epoch * config.num_epochs
    if config.max_steps > 0:
        total_steps = min(total_steps, config.max_steps)
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=min(config.warmup_steps, total_steps),
        num_training_steps=total_steps,
    )

    run_record = {
        **asdict(config),
        "method": "LoCo",
        "precision": "BF16",
        "gradient_checkpointing": True,
        "global_batch_size": config.global_batch_size,
        "train_samples": len(training_set),
        "validation_samples": len(validation_set),
        "optimizer_steps": total_steps,
        "projector_layout": "shared_up_gate",
        "projector_groups": list(PROJECTOR_ORDER),
        "target_tensor_count": len(target_manifest),
        "gpu": torch.cuda.get_device_name(device),
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_record, handle, indent=2, ensure_ascii=False)
    with (output_dir / "optimizer_targets.json").open("w", encoding="utf-8") as handle:
        json.dump(target_manifest, handle, indent=2)
    print(json.dumps(run_record, indent=2, ensure_ascii=False))

    validation_loader = DataLoader(
        validation_set,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    global_step = 0
    best_eval_loss = math.inf
    best_eval_step: int | None = None
    first_loss: float | None = None
    final_loss: float | None = None
    started = time.perf_counter()

    for epoch in range(config.num_epochs):
        loader = epoch_loader(training_set, collator, config, epoch)
        accumulated = 0
        accumulated_loss = 0.0
        for micro_index, cpu_batch in enumerate(loader):
            batch = move_to_device(cpu_batch, device)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss before step {global_step + 1}")
            loss_value = float(loss.detach().float())
            first_loss = loss_value if first_loss is None else first_loss
            final_loss = loss_value
            (loss / config.gradient_accumulation_steps).backward()
            accumulated += 1
            accumulated_loss += loss_value
            last_micro_batch = micro_index + 1 == len(loader)
            if accumulated < config.gradient_accumulation_steps and not last_micro_batch:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters, config.max_grad_norm
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient norm at step {global_step + 1}")
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            record = {
                "step": global_step,
                "epoch": epoch + (micro_index + 1) / len(loader),
                "loss": accumulated_loss / accumulated,
                "learning_rate": scheduler.get_last_lr()[0],
                "grad_norm": float(grad_norm.float()),
                "elapsed_seconds": time.perf_counter() - started,
                "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
            }
            append_jsonl(metrics_path, record)
            if global_step == 1 or global_step % config.logging_steps == 0:
                print(json.dumps(record))
            accumulated = 0
            accumulated_loss = 0.0

            should_evaluate = global_step % config.eval_steps == 0 or global_step == total_steps
            if should_evaluate:
                eval_loss = validation_loss(model, validation_loader, device)
                improved = eval_loss < best_eval_loss
                append_jsonl(
                    metrics_path,
                    {"step": global_step, "eval_loss": eval_loss, "is_best": improved},
                )
                print(f"[evaluation] step={global_step} loss={eval_loss:.6f}")
                if improved:
                    checkpoint = save_best_checkpoint(
                        output_dir, model, tokenizer, global_step, eval_loss
                    )
                    print(f"[checkpoint] saved {checkpoint}")
                    best_eval_loss = eval_loss
                    best_eval_step = global_step
            if global_step >= total_steps:
                break
        if global_step >= total_steps:
            break

    torch.cuda.synchronize(device)
    summary = {
        "success": True,
        "seed": config.seed,
        "optimizer_steps": global_step,
        "initial_loss": first_loss,
        "final_loss": final_loss,
        "best_eval_loss": best_eval_loss,
        "best_eval_step": best_eval_step,
        "best_checkpoint": str(output_dir / "checkpoint-best"),
        "training_seconds": time.perf_counter() - started,
        "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


def load_run_config(path: Path) -> RunConfig:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("The config file must contain a JSON object")
    known = {item.name for item in fields(RunConfig)}
    unknown = set(payload).difference(known | {"reproduction_seeds", "description"})
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    values = {name: value for name, value in payload.items() if name in known}
    return RunConfig(**values)


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qwen3_math10k.json")
    parser.add_argument("--seed", type=int, choices=REPRODUCTION_SEEDS)
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Short diagnostic run; omit for the canonical 3-epoch experiment.",
    )
    parser.add_argument("--num-workers", type=int)
    args = parser.parse_args()
    config = load_run_config(Path(args.config))
    for name in ("seed", "output_dir", "max_steps", "num_workers"):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    return config


if __name__ == "__main__":
    train(parse_args())
