#!/usr/bin/env python3
"""Reproduce LoCo reserved GPU memory for RoBERTa-base on MNLI.

This program intentionally fixes every training and LoCo hyperparameter. Run it
through ``scripts/memory_roberta_mnli.sh`` so the measurement starts in a fresh
Python process.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from itertools import islice
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from loco import LoCoAdamW, finish_peak_memory_measurement, start_peak_memory_measurement
from loco.roberta_grouping import GROUPING_NAME, build_loco_param_groups


MODEL_ID = "FacebookAI/roberta-base"
DATASET_ID = "nyu-mll/glue"
MODEL_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
TASK = "mnli"
SPLIT = "train"

PROTOCOL = {
    "precision": "fp32",
    "batch_size": 1,
    "fixed_padding_length": 432,
    "steps": 3,
    "learning_rate": 3e-5,
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-6,
    "weight_decay": 0.0,
    "rank": 4,
    "scale": 4.0,
    "update_proj_gap": 500,
    "oversampling": 5,
    "krylov_q": 2,
    "max_refine_iters": 500,
    "subspace_tol": 1e-2,
    "seed": 1234,
    "grouping": GROUPING_NAME,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Logical CUDA device (default: 0).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("~/loco-review-outputs/memory_roberta_mnli.json"),
        help="JSON output path (default: ~/loco-review-outputs/memory_roberta_mnli.json).",
    )
    parser.add_argument(
        "--verify-max-length",
        action="store_true",
        help=(
            "Stream and tokenize the full MNLI training split, assert max=425, "
            "and assert 8-token alignment gives 432. This is not needed for "
            "the memory run."
        ),
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def memory_quantity(value: int) -> dict[str, float | int]:
    return {
        "bytes": int(value),
        "mib": float(value) / 2**20,
        "gib": float(value) / 2**30,
    }


def current_memory(device: torch.device) -> dict[str, dict[str, float | int]]:
    return {
        "allocated": memory_quantity(torch.cuda.memory_allocated(device)),
        "reserved": memory_quantity(torch.cuda.memory_reserved(device)),
    }


def fixed_batches(tokenizer: AutoTokenizer) -> list[dict[str, torch.Tensor]]:
    examples = load_dataset(
        DATASET_ID,
        TASK,
        revision=DATASET_REVISION,
        split=SPLIT,
        streaming=True,
    )
    example = next(row for row in examples if int(row["label"]) >= 0)
    encoded = tokenizer(
        example["premise"],
        example["hypothesis"],
        padding="max_length",
        truncation=True,
        max_length=PROTOCOL["fixed_padding_length"],
        return_tensors="pt",
    )
    encoded["labels"] = torch.tensor([example["label"]], dtype=torch.long)
    expected_shape = (PROTOCOL["batch_size"], PROTOCOL["fixed_padding_length"])
    if tuple(encoded["input_ids"].shape) != expected_shape:
        raise RuntimeError(
            f"Fixed-padding invariant failed: expected {expected_shape}, "
            f"got {tuple(encoded['input_ids'].shape)}"
        )
    return [
        {key: tensor.clone() for key, tensor in encoded.items()}
        for _ in range(PROTOCOL["steps"])
    ]


def verify_mnli_max_length(tokenizer: AutoTokenizer) -> dict[str, int]:
    """Optional full-split verification; deliberately excluded from the fast path."""
    examples = load_dataset(
        DATASET_ID,
        TASK,
        revision=DATASET_REVISION,
        split=SPLIT,
        streaming=True,
    )
    maximum = 0
    example_count = 0
    iterator = iter(examples)
    while True:
        rows = list(islice(iterator, 1024))
        if not rows:
            break
        encoded = tokenizer(
            [row["premise"] for row in rows],
            [row["hypothesis"] for row in rows],
            padding=False,
            truncation=False,
        )
        maximum = max(maximum, *(len(tokens) for tokens in encoded["input_ids"]))
        example_count += len(rows)
    aligned = ((maximum + 7) // 8) * 8
    if example_count != 392_702 or maximum != 425 or aligned != 432:
        raise RuntimeError(
            "MNLI length verification failed: "
            f"examples={example_count}, max={maximum}, aligned_to_8={aligned}"
        )
    return {
        "training_examples_scanned": example_count,
        "max_tokens_including_special_tokens": maximum,
        "aligned_to_multiple_of_8": aligned,
    }


def overall_peaks(step_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine exact per-step peaks; their maximum is the full three-step peak."""
    device_records = [row["peaks"]["per_device"][0] for row in step_records]
    allocated = max(row["peak_allocated_bytes"] for row in device_records)
    reserved = max(row["peak_reserved_bytes"] for row in device_records)
    first = device_records[0]
    aggregate = {
        "device": first["device"],
        "device_name": first["device_name"],
        "peak_allocated_bytes": allocated,
        "peak_allocated_mib": allocated / 2**20,
        "peak_allocated_gib": allocated / 2**30,
        "peak_reserved_bytes": reserved,
        "peak_reserved_mib": reserved / 2**20,
        "peak_reserved_gib": reserved / 2**30,
    }
    return {
        "per_device": [aggregate],
        "max_per_device_peak_allocated_bytes": allocated,
        "max_per_device_peak_reserved_bytes": reserved,
        "sum_of_device_peak_allocated_bytes": allocated,
        "sum_of_device_peak_reserved_bytes": reserved,
        "aggregation": "maximum of the three non-overlapping, reset-isolated training steps",
    }


def main() -> int:
    args = parse_args()
    cuda_initialized_at_entry = torch.cuda.is_initialized()
    if cuda_initialized_at_entry:
        raise RuntimeError("CUDA was already initialized; start this benchmark in a fresh process")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the reserved-memory benchmark")

    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    set_seed(PROTOCOL["seed"])

    print(f"Downloading/loading {DATASET_ID}/{TASK} and {MODEL_ID}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, use_fast=True
    )
    max_length_verification = (
        verify_mnli_max_length(tokenizer) if args.verify_max_length else None
    )
    batches = fixed_batches(tokenizer)
    model_config = AutoConfig.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        num_labels=3,
        finetuning_task=TASK,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        config=model_config,
    )
    model.train()
    model.to(device)
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise RuntimeError("The benchmark requires FP32 model parameters")

    param_groups, target_records, grouping_metadata = build_loco_param_groups(
        model,
        rank=PROTOCOL["rank"],
        scale=PROTOCOL["scale"],
        seed=PROTOCOL["seed"],
    )
    optimizer = LoCoAdamW(
        param_groups,
        lr=PROTOCOL["learning_rate"],
        betas=(PROTOCOL["adam_beta1"], PROTOCOL["adam_beta2"]),
        eps=PROTOCOL["adam_epsilon"],
        weight_decay=PROTOCOL["weight_decay"],
        correct_bias=True,
        update_proj_gap=PROTOCOL["update_proj_gap"],
        seed=PROTOCOL["seed"],
        oversampling=PROTOCOL["oversampling"],
        krylov_q=PROTOCOL["krylov_q"],
        max_refine_iters=PROTOCOL["max_refine_iters"],
        subspace_tol=PROTOCOL["subspace_tol"],
    )
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)

    setup_memory = current_memory(device)
    step_records: list[dict[str, Any]] = []
    benchmark_start = time.perf_counter()
    for step_index, cpu_batch in enumerate(batches, start=1):
        measured_devices = start_peak_memory_measurement([device], release_cache=False)
        baseline = current_memory(device)
        step_start = time.perf_counter()

        batch = {
            key: tensor.to(device, non_blocking=True)
            for key, tensor in cpu_batch.items()
        }
        output = model(**batch)
        loss = output.loss
        loss_value = float(loss.detach().cpu())
        loss.backward()
        del output, loss
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        del batch

        peaks = finish_peak_memory_measurement(measured_devices)
        elapsed_seconds = time.perf_counter() - step_start
        record = {
            "step": step_index,
            "loss": loss_value,
            "elapsed_seconds": elapsed_seconds,
            "baseline_after_reset": baseline,
            "peaks": peaks,
        }
        step_records.append(record)
        device_peak = peaks["per_device"][0]
        print(
            f"step={step_index} loss={loss_value:.6f} "
            f"peak_reserved={device_peak['peak_reserved_mib']:.3f} MiB "
            f"peak_allocated={device_peak['peak_allocated_mib']:.3f} MiB",
            flush=True,
        )

    overall = overall_peaks(step_records)
    repository_root = Path(__file__).resolve().parents[1]
    output_path = args.output.expanduser()
    if not output_path.is_absolute():
        output_path = repository_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": 1,
        "benchmark": "loco_roberta_base_mnli_reserved_memory",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "task": TASK,
        "split": SPLIT,
        "optimizer": "LoCoAdamW",
        "protocol": PROTOCOL,
        "padding_protocol": {
            "verified_max_mnli_train_tokens_including_special_tokens": 425,
            "dynamic_padding_multiple": 8,
            "dynamic_worst_case_padded_tokens": 432,
            "benchmark_padding": "fixed max_length=432",
            "reason": (
                "With pad_to_multiple_of=8, the longest RoBERTa-tokenized MNLI "
                "training example (425 tokens including special tokens) is padded "
                "to 432. Fixed padding reproduces that worst-case shape immediately."
            ),
            "full_split_verification_this_run": max_length_verification,
            "plain_dynamic_padding_note": (
                "Plain dynamic padding stops at the longest item in each batch; "
                "425 becomes 432 only when pad_to_multiple_of=8 is enabled."
            ),
            "fast_path": "one labeled streaming sample is reused for three fixed-shape steps",
        },
        "measurement_protocol": {
            "fresh_process_required": True,
            "cuda_initialized_at_program_entry": cuda_initialized_at_entry,
            "cache_release_before_reset": False,
            "per_step_order": [
                "torch.cuda.synchronize",
                "torch.cuda.reset_peak_memory_stats",
                "batch transfer",
                "forward",
                "backward",
                "LoCoAdamW.step",
                "zero_grad(set_to_none=True)",
                "torch.cuda.synchronize",
                "torch.cuda.max_memory_allocated",
                "torch.cuda.max_memory_reserved",
            ],
            "reported_reserved_memory": (
                "absolute PyTorch caching-allocator peak, not peak-minus-baseline"
            ),
            "scope": "model and optimizer are resident before each measured training step",
        },
        "target_matrix_count": len(target_records),
        "projector_groups": grouping_metadata,
        "setup_memory": setup_memory,
        "steps": step_records,
        "overall_peaks": overall,
        "elapsed_seconds": time.perf_counter() - benchmark_start,
        "environment": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "device_total_memory": memory_quantity(
                torch.cuda.get_device_properties(device).total_memory
            ),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
    }
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    print(f"Wrote {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
