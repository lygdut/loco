#!/usr/bin/env python3
"""Reproduce LoCo reserved-memory measurements for Llama3-8B.

The measured interval starts after model/data loading and optimizer
construction. It contains complete BS=1, fixed-length-512 training steps:
forward, backward, gradient clipping, ``LoCoAdamW.step()``, and ``zero_grad()``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import transformers
from datasets import load_dataset


REPO_ROOT = Path(__file__).resolve().parents[1]
for search_path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from loco import (  # noqa: E402
    finish_peak_memory_measurement,
    sample_current_memory,
    start_peak_memory_measurement,
)
from train.llama3_commonsense170k import (  # noqa: E402
    DATASET_SIZE,
    DEFAULT_CONFIG,
    build_loco_optimizer,
    download_commonsense170k,
    load_model_and_tokenizer,
    parse_args as parse_training_args,
    repo_path,
    tokenize_training_record,
    validate_recipe,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure LoCo Llama3-8B training memory with BS=1 and fixed padding=512"
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--optimizer-steps", type=int, default=3)
    parser.add_argument("--example-index", type=int, default=0)
    parser.add_argument(
        "--output-json",
        default="~/loco-review-outputs/memory_llama3_commonsense170k.json",
    )
    args = parser.parse_args(argv)
    if args.optimizer_steps <= 0:
        parser.error("--optimizer-steps must be positive")
    if args.example_index < 0:
        parser.error("--example-index must be non-negative")
    return args


def prepare_fixed_batch(training_args: argparse.Namespace, tokenizer: Any, index: int):
    data_path = download_commonsense170k(training_args)
    dataset = load_dataset(
        "json",
        data_files={training_args.dataset_split: str(data_path)},
        split=training_args.dataset_split,
        cache_dir=str(repo_path(training_args.datasets_cache_dir)),
    )
    if len(dataset) != DATASET_SIZE:
        raise RuntimeError(
            f"Expected {DATASET_SIZE:,} Commonsense170K records, found {len(dataset):,}."
        )
    if index >= len(dataset):
        raise IndexError(f"example-index {index} is outside a dataset of size {len(dataset)}")
    encoded = tokenize_training_record(
        dataset[index],
        tokenizer,
        cutoff_len=512,
        fixed_padding=True,
    )
    lengths = {key: len(value) for key, value in encoded.items()}
    if lengths != {"input_ids": 512, "attention_mask": 512, "labels": 512}:
        raise RuntimeError(f"Fixed-padding invariant failed: {lengths}")
    return {
        key: torch.tensor([value], dtype=torch.long, device="cuda:0")
        for key, value in encoded.items()
    }


def bytes_and_gib(value: int) -> dict[str, float | int]:
    return {"bytes": int(value), "gib": int(value) / 2**30}


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    training_args = parse_training_args(["--config", args.config])
    validate_recipe(training_args)
    if torch.cuda.device_count() != 2:
        raise RuntimeError(
            "Expose exactly two CUDA devices; for example, CUDA_VISIBLE_DEVICES=0,1."
        )

    transformers.set_seed(training_args.seed)
    model, tokenizer = load_model_and_tokenizer(training_args)
    batch = prepare_fixed_batch(training_args, tokenizer, args.example_index)
    optimizer = build_loco_optimizer(model, training_args)
    model.train()
    model.config.use_cache = False
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer.zero_grad(set_to_none=True)

    measured_devices = start_peak_memory_measurement((0, 1), release_cache=False)
    phase_samples = [sample_current_memory(measured_devices, label="after_reset")]

    losses: list[float] = []
    gradient_norms: list[float] = []
    for step_index in range(args.optimizer_steps):
        outputs = model(**batch)
        loss = outputs.loss
        phase_samples.append(
            sample_current_memory(measured_devices, label=f"step_{step_index + 1}_after_forward")
        )

        loss.backward()
        phase_samples.append(
            sample_current_memory(measured_devices, label=f"step_{step_index + 1}_after_backward")
        )

        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters, training_args.max_grad_norm
        )
        gradient_norms.append(float(grad_norm.detach().float().cpu()))
        phase_samples.append(
            sample_current_memory(
                measured_devices,
                label=f"step_{step_index + 1}_after_gradient_clipping",
            )
        )

        optimizer.step()
        phase_samples.append(
            sample_current_memory(
                measured_devices,
                label=f"step_{step_index + 1}_after_optimizer_step",
            )
        )
        losses.append(float(loss.detach().float().cpu()))
        del outputs, loss

        optimizer.zero_grad(set_to_none=True)
        phase_samples.append(
            sample_current_memory(measured_devices, label=f"step_{step_index + 1}_after_zero_grad")
        )

    allocator_peaks = finish_peak_memory_measurement(measured_devices)
    simultaneous_peak_reserved = max(
        phase_samples, key=lambda sample: sample["sum_reserved_bytes"]
    )
    simultaneous_peak_allocated = max(
        phase_samples, key=lambda sample: sample["sum_allocated_bytes"]
    )

    return {
        "benchmark": "loco_llama3_8b_commonsense170k_reserved_memory",
        "measurement_scope": (
            "After model/data loading and optimizer construction: synchronize every active "
            "device, reset PyTorch peak counters, then measure complete forward/backward/"
            "gradient-clipping/LoCo optimizer.step/zero_grad training steps, synchronize, "
            "and read peaks."
        ),
        "fresh_process_required": True,
        "allocator_protocol": {
            "backend": "PyTorch CUDA caching allocator",
            "reported_quantity": "absolute peak, not peak-minus-baseline",
            "empty_cache_before_reset": False,
            "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
            "counter_apis": [
                "torch.cuda.max_memory_allocated",
                "torch.cuda.max_memory_reserved"
            ],
        },
        "model": {
            "id": training_args.model_name_or_path,
            "revision": training_args.model_revision,
            "dtype": "bfloat16",
            "attention_implementation": training_args.attention_implementation,
            "topology": {
                "kind": "single_process_serial_model_parallel",
                "logical_cuda_0": "embedding and transformer layers 0-15",
                "logical_cuda_1": "transformer layers 16-31, final norm, and lm_head",
            },
        },
        "dataset": {
            "id": training_args.dataset_id,
            "revision": training_args.dataset_revision,
            "split": training_args.dataset_split,
            "url": training_args.dataset_url,
            "sha256": training_args.dataset_sha256,
            "example_index": args.example_index,
        },
        "workload": {
            "optimizer": "LoCoAdamW",
            "layout": "layer_blocks_20",
            "projector_groups": 20,
            "target_matrices": 224,
            "batch_size": 1,
            "padding": "fixed",
            "sequence_length": 512,
            "optimizer_steps": args.optimizer_steps,
            "gradient_accumulation_steps": 1,
            "max_grad_norm": training_args.max_grad_norm,
            "rank": training_args.rank,
            "update_proj_gap": training_args.update_proj_gap,
            "scale": training_args.scale,
            "oversampling_p": training_args.oversampling,
            "krylov_q": training_args.krylov_q,
            "max_refine_iters": training_args.max_refine_iters,
            "subspace_tol": training_args.subspace_tol,
            "losses": losses,
            "gradient_norms_before_clipping": gradient_norms,
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "allocator_peaks": allocator_peaks,
        "synchronized_phase_samples": phase_samples,
        "max_synchronized_sampled_sum_reserved": {
            "label": simultaneous_peak_reserved["label"],
            **bytes_and_gib(simultaneous_peak_reserved["sum_reserved_bytes"]),
            "note": (
                "This is the largest true cross-device sum sampled after synchronization "
                "at a named phase boundary; it is distinct from the sum of independent peaks."
            ),
        },
        "max_synchronized_sampled_sum_allocated": {
            "label": simultaneous_peak_allocated["label"],
            **bytes_and_gib(simultaneous_peak_allocated["sum_allocated_bytes"]),
        },
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = run_benchmark(args)
    output_path = repo_path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_path, output_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
