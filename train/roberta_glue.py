#!/usr/bin/env python3
"""LoCo-only RoBERTa-base fine-tuning and validation on eight GLUE tasks."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from datasets import Dataset, load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_scheduler,
)

from loco import LoCoAdamW
from loco.roberta_grouping import GROUPING_NAME, build_loco_param_groups


MODEL_ID = "FacebookAI/roberta-base"
DATASET_ID = "nyu-mll/glue"
MODEL_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
TASK_KEYS = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
}

TASK_HPARAMETERS = {
    "cola": {"per_device_train_batch_size": 32, "learning_rate": 3e-5},
    "mnli": {"per_device_train_batch_size": 16, "learning_rate": 1e-5},
    "mrpc": {"per_device_train_batch_size": 16, "learning_rate": 3e-5},
    "qnli": {"per_device_train_batch_size": 16, "learning_rate": 1e-5},
    "qqp": {"per_device_train_batch_size": 16, "learning_rate": 1e-5},
    "rte": {"per_device_train_batch_size": 16, "learning_rate": 9e-6},
    "sst2": {"per_device_train_batch_size": 16, "learning_rate": 1e-5},
    "stsb": {"per_device_train_batch_size": 16, "learning_rate": 2e-5},
}

FIXED_HPARAMETERS = {
    "precision": "fp32",
    "seed": 1234,
    "grouping": GROUPING_NAME,
    "max_length": 512,
    "padding": "dynamic",
    "gradient_accumulation_steps": 1,
    "num_train_epochs": 30,
    "rank": 4,
    "update_proj_gap": 500,
    "scale": 4.0,
    "oversampling": 5,
    "krylov_q": 2,
    "max_refine_iters": 500,
    "subspace_tol": 1e-2,
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-6,
    "correct_bias": True,
    "weight_decay": 0.0,
    "scheduler_type": "linear",
    "warmup_steps": 0,
}

REQUIRED_CONFIG_KEYS = {
    "task",
    "model_name_or_path",
    "model_revision",
    "dataset_name",
    "dataset_revision",
    "precision",
    "seed",
    "grouping",
    "max_length",
    "padding",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "learning_rate",
    "num_train_epochs",
    "rank",
    "update_proj_gap",
    "scale",
    "oversampling",
    "krylov_q",
    "max_refine_iters",
    "subspace_tol",
    "adam_beta1",
    "adam_beta2",
    "adam_epsilon",
    "correct_bias",
    "weight_decay",
    "scheduler_type",
    "warmup_steps",
    "dataloader_num_workers",
    "primary_metric",
    "log_steps",
    "save_weights",
    "output_dir",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Paper configuration from configs/roberta_glue/*.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override the output directory in the JSON configuration.",
    )
    parser.add_argument("--device", default="cuda:0", help="Training device (default: cuda:0).")
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Diagnostic-only early stop; omit for the full paper run.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = sorted(REQUIRED_CONFIG_KEYS - set(config))
    if missing:
        raise ValueError(f"Configuration is missing explicit fields: {missing}")
    if config["task"] not in TASK_KEYS:
        raise ValueError(f"Unsupported GLUE task: {config['task']!r}")
    if config["model_name_or_path"] != MODEL_ID:
        raise ValueError(f"model_name_or_path must be {MODEL_ID!r}")
    if config["model_revision"] != MODEL_REVISION:
        raise ValueError(f"model_revision must be {MODEL_REVISION!r}")
    if config["dataset_name"] != DATASET_ID:
        raise ValueError(f"dataset_name must be {DATASET_ID!r}")
    if config["dataset_revision"] != DATASET_REVISION:
        raise ValueError(f"dataset_revision must be {DATASET_REVISION!r}")
    if config["precision"] != "fp32":
        raise ValueError("The RoBERTa experiments require precision='fp32'")
    if config["grouping"] != GROUPING_NAME:
        raise ValueError(f"The sole supported grouping is {GROUPING_NAME!r}")
    if config["padding"] != "dynamic":
        raise ValueError("Full GLUE training uses dynamic padding")
    if bool(config["save_weights"]):
        raise ValueError("The anonymous reproduction configuration does not save weights")

    expected = {**FIXED_HPARAMETERS, **TASK_HPARAMETERS[config["task"]]}
    changed = {
        name: {"expected": value, "got": config[name]}
        for name, value in expected.items()
        if config[name] != value
    }
    if changed:
        raise ValueError(f"Configuration differs from the fixed Appendix A.1 setup: {changed}")

    positive_integer_fields = (
        "seed",
        "max_length",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "num_train_epochs",
        "rank",
        "update_proj_gap",
        "oversampling",
        "krylov_q",
        "max_refine_iters",
        "log_steps",
    )
    for field in positive_integer_fields:
        if int(config[field]) <= 0:
            raise ValueError(f"{field} must be positive")
    if float(config["learning_rate"]) <= 0.0:
        raise ValueError("learning_rate must be positive")
    if float(config["scale"]) <= 0.0:
        raise ValueError("scale must be positive")
    if float(config["subspace_tol"]) <= 0.0:
        raise ValueError("subspace_tol must be positive")
    if int(config["warmup_steps"]) < 0 or int(config["dataloader_num_workers"]) < 0:
        raise ValueError("warmup_steps and dataloader_num_workers must be non-negative")
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def tokenize_split(
    split: Dataset,
    tokenizer: AutoTokenizer,
    *,
    task: str,
    max_length: int,
) -> Dataset:
    first_key, second_key = TASK_KEYS[task]

    def preprocess(batch: dict[str, list[Any]]) -> dict[str, Any]:
        text = (batch[first_key],) if second_key is None else (batch[first_key], batch[second_key])
        return tokenizer(*text, padding=False, truncation=True, max_length=max_length)

    removable = [column for column in split.column_names if column != "label"]
    return split.map(preprocess, batched=True, remove_columns=removable)


def load_glue(config: dict[str, Any], tokenizer: AutoTokenizer):
    task = config["task"]
    raw = load_dataset(DATASET_ID, task, revision=DATASET_REVISION)
    train = tokenize_split(
        raw["train"], tokenizer, task=task, max_length=int(config["max_length"])
    )
    validation_names = (
        ("validation_matched", "validation_mismatched")
        if task == "mnli"
        else ("validation",)
    )
    validation = {
        name: tokenize_split(
            raw[name], tokenizer, task=task, max_length=int(config["max_length"])
        )
        for name in validation_names
    }
    return raw, train, validation


def make_loaders(
    train: Dataset,
    validation: dict[str, Dataset],
    tokenizer: AutoTokenizer,
    config: dict[str, Any],
    device: torch.device,
):
    collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)
    generator = torch.Generator()
    generator.manual_seed(int(config["seed"]))
    common = {
        "collate_fn": collator,
        "num_workers": int(config["dataloader_num_workers"]),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        train,
        shuffle=True,
        generator=generator,
        batch_size=int(config["per_device_train_batch_size"]),
        **common,
    )
    validation_loaders = {
        name: DataLoader(
            split,
            shuffle=False,
            batch_size=int(config["per_device_eval_batch_size"]),
            **common,
        )
        for name, split in validation.items()
    }
    return train_loader, validation_loaders


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(np.float64) - float(np.mean(left))
    right = right.astype(np.float64) - float(np.mean(right))
    denominator = math.sqrt(float(np.dot(left, left)) * float(np.dot(right, right)))
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def tied_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0 + 1.0
        start = stop
    return ranks


def glue_metrics(task: str, predictions: np.ndarray, references: np.ndarray) -> dict[str, float]:
    if task == "stsb":
        pearson = correlation(predictions, references)
        spearman = correlation(tied_ranks(predictions), tied_ranks(references))
        return {
            "pearson": pearson,
            "spearmanr": spearman,
            "combined_score": (pearson + spearman) / 2.0,
        }

    predictions = predictions.astype(np.int64)
    references = references.astype(np.int64)
    accuracy = float(np.mean(predictions == references))
    if task == "cola":
        tp = int(np.sum((predictions == 1) & (references == 1)))
        tn = int(np.sum((predictions == 0) & (references == 0)))
        fp = int(np.sum((predictions == 1) & (references == 0)))
        fn = int(np.sum((predictions == 0) & (references == 1)))
        denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return {"matthews_correlation": (tp * tn - fp * fn) / denominator if denominator else 0.0}
    if task in {"mrpc", "qqp"}:
        tp = int(np.sum((predictions == 1) & (references == 1)))
        fp = int(np.sum((predictions == 1) & (references == 0)))
        fn = int(np.sum((predictions == 0) & (references == 1)))
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        return {"accuracy": accuracy, "f1": f1, "combined_score": (accuracy + f1) / 2.0}
    return {"accuracy": accuracy}


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        for key, value in batch.items()
    }


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    validation_loaders: dict[str, DataLoader],
    task: str,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    model.eval()
    result: dict[str, dict[str, float]] = {}
    for split_name, loader in validation_loaders.items():
        predictions: list[np.ndarray] = []
        references: list[np.ndarray] = []
        for cpu_batch in loader:
            batch = move_batch(cpu_batch, device)
            logits = model(**batch).logits
            predicted = logits.squeeze(-1) if task == "stsb" else logits.argmax(dim=-1)
            predictions.append(predicted.detach().float().cpu().numpy())
            references.append(batch["labels"].detach().float().cpu().numpy())
        result[split_name] = glue_metrics(
            task,
            np.concatenate(predictions),
            np.concatenate(references),
        )
    return result


def primary_score(config: dict[str, Any], metrics: dict[str, dict[str, float]]) -> float:
    split = "validation_matched" if config["task"] == "mnli" else "validation"
    return float(metrics[split][config["primary_metric"]])


def build_model_and_optimizer(config: dict[str, Any], num_labels: int, device: torch.device):
    model_config = AutoConfig.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        num_labels=num_labels,
        finetuning_task=config["task"],
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        config=model_config,
    )
    model.to(device)
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise RuntimeError("RoBERTa parameters must remain FP32")
    param_groups, records, grouping_metadata = build_loco_param_groups(
        model,
        rank=int(config["rank"]),
        scale=float(config["scale"]),
        seed=int(config["seed"]),
    )
    optimizer = LoCoAdamW(
        param_groups,
        lr=float(config["learning_rate"]),
        betas=(float(config["adam_beta1"]), float(config["adam_beta2"])),
        eps=float(config["adam_epsilon"]),
        weight_decay=float(config["weight_decay"]),
        correct_bias=bool(config["correct_bias"]),
        update_proj_gap=int(config["update_proj_gap"]),
        seed=int(config["seed"]),
        oversampling=int(config["oversampling"]),
        krylov_q=int(config["krylov_q"]),
        max_refine_iters=int(config["max_refine_iters"]),
        subspace_tol=float(config["subspace_tol"]),
    )
    return model, optimizer, records, grouping_metadata


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    repository_root = Path(__file__).resolve().parents[1]
    configured_output = Path(config["output_dir"])
    output_dir = args.output_dir or configured_output
    if not output_dir.is_absolute():
        output_dir = repository_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(int(config["seed"]))
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, use_fast=True
    )
    raw, train, validation = load_glue(config, tokenizer)
    num_labels = 1 if config["task"] == "stsb" else len(raw["train"].features["label"].names)
    model, optimizer, target_records, grouping_metadata = build_model_and_optimizer(
        config, num_labels, device
    )
    train_loader, validation_loaders = make_loaders(
        train, validation, tokenizer, config, device
    )

    accumulation = int(config["gradient_accumulation_steps"])
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    full_training_steps = updates_per_epoch * int(config["num_train_epochs"])
    requested_training_steps = args.max_steps or full_training_steps
    scheduler = get_scheduler(
        name=config["scheduler_type"],
        optimizer=optimizer,
        num_warmup_steps=int(config["warmup_steps"]),
        num_training_steps=requested_training_steps,
    )

    public_config = {
        **config,
        "config_file": str(config_path.relative_to(repository_root)),
        "output_dir": str(output_dir.relative_to(repository_root))
        if output_dir.is_relative_to(repository_root)
        else str(output_dir),
        "resolved_device": str(device),
        "full_training_steps": full_training_steps,
        "requested_training_steps": requested_training_steps,
        "target_matrix_count": len(target_records),
        "projector_groups": grouping_metadata,
    }
    atomic_json(output_dir / "resolved_config.json", public_config)

    log_path = output_dir / "train_log.jsonl"
    completed_steps = 0
    best_epoch: int | None = None
    best_score = -float("inf")
    best_metrics: dict[str, dict[str, float]] | None = None
    final_metrics: dict[str, dict[str, float]] | None = None
    start_time = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    with log_path.open("w", encoding="utf-8") as log_file:
        stop = False
        for epoch in range(int(config["num_train_epochs"])):
            model.train()
            accumulated_loss = 0.0
            for micro_step, cpu_batch in enumerate(train_loader):
                batch = move_batch(cpu_batch, device)
                output = model(**batch)
                group_start = (micro_step // accumulation) * accumulation
                group_size = min(accumulation, len(train_loader) - group_start)
                loss = output.loss / group_size
                accumulated_loss += float(output.loss.detach().cpu())
                loss.backward()
                boundary = (
                    (micro_step + 1) % accumulation == 0
                    or micro_step + 1 == len(train_loader)
                )
                if not boundary:
                    continue

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                completed_steps += 1
                step_loss = accumulated_loss / group_size
                accumulated_loss = 0.0
                if completed_steps == 1 or completed_steps % int(config["log_steps"]) == 0:
                    record = {
                        "type": "train",
                        "epoch": epoch + 1,
                        "step": completed_steps,
                        "loss": step_loss,
                        "learning_rate": float(scheduler.get_last_lr()[0]),
                    }
                    log_file.write(json.dumps(record, sort_keys=True) + "\n")
                    log_file.flush()
                    print(json.dumps(record, sort_keys=True), flush=True)
                if completed_steps >= requested_training_steps:
                    stop = True
                    break

            final_metrics = evaluate_model(model, validation_loaders, config["task"], device)
            score = primary_score(config, final_metrics)
            evaluation_record = {
                "type": "validation",
                "epoch": epoch + 1,
                "step": completed_steps,
                "primary_metric": config["primary_metric"],
                "primary_score": score,
                "metrics": final_metrics,
            }
            log_file.write(json.dumps(evaluation_record, sort_keys=True) + "\n")
            log_file.flush()
            print(json.dumps(evaluation_record, sort_keys=True), flush=True)
            if score > best_score:
                best_score = score
                best_epoch = epoch + 1
                best_metrics = final_metrics
            if stop:
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result = {
        "status": "completed",
        "task": config["task"],
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "optimizer": "LoCoAdamW",
        "grouping": GROUPING_NAME,
        "target_matrix_count": len(target_records),
        "projector_group_count": len(grouping_metadata),
        "completed_steps": completed_steps,
        "best_epoch": best_epoch,
        "primary_metric": config["primary_metric"],
        "best_primary_score": best_score,
        "best_validation_metrics": best_metrics,
        "final_validation_metrics": final_metrics,
        "test_metrics": None,
        "test_note": (
            "Official GLUE test labels are not public; validation metrics are "
            "reported as validation."
        ),
        "weights_saved": False,
        "elapsed_seconds": time.perf_counter() - start_time,
        "environment": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
    }
    atomic_json(output_dir / "metrics.json", result)
    print(json.dumps({"status": "completed", "metrics": str(output_dir / 'metrics.json')}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
