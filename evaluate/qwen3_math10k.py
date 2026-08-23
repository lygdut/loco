#!/usr/bin/env python3
"""Evaluate a LoCo Qwen3 Math10K checkpoint on the pinned benchmark files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


UPSTREAM_COMMIT = "816657208af4db747803f87ba40a4c71383fed7a"
DATASETS = {
    "gsm8k": {
        "path": "dataset/gsm8k/test.json",
        "sha256": "2cc616a1e0b23ea1df29370476365cde71c4e0aa823fb06cc194c5a8a9381abe",
    },
    "AQuA": {
        "path": "dataset/AQuA/test.json",
        "sha256": "de677f5f0139340009eb01f17c0db781b4161912cd1f4efa77292f2fcf3478ee",
    },
    "SVAMP": {
        "path": "dataset/SVAMP/test.json",
        "sha256": "ffed015784f738f317c5603177861d044c4fc94e09211d78b25e96d46c656e2c",
    },
    "mawps": {
        "path": "dataset/mawps/test.json",
        "sha256": "c1a708979cbf2b3df9ac4020baacf3e8e73fcf089e1de7dd1b305b810bfaa15f",
    },
}
DEFAULT_DATASETS = ("gsm8k", "AQuA", "SVAMP", "mawps")
NUMBER_PATTERN = re.compile(r"-?\d+\.?\d*")
LETTER_PATTERN = re.compile(r"A|B|C|D|E")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_fingerprint(checkpoint: Path) -> dict[str, Any]:
    """Hash every top-level checkpoint file before allowing resumable evaluation."""
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint}")
    files = sorted(path for path in checkpoint.iterdir() if path.is_file())
    weight_files = [path for path in files if path.suffix == ".safetensors"]
    if not (checkpoint / "config.json").is_file() or not weight_files:
        raise ValueError(
            f"Checkpoint is incomplete: expected config.json and safetensors in {checkpoint}"
        )

    aggregate = hashlib.sha256()
    records: list[dict[str, Any]] = []
    total_bytes = 0
    for path in files:
        size = path.stat().st_size
        checksum = file_sha256(path)
        aggregate.update(path.name.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(str(size).encode("ascii"))
        aggregate.update(b"\0")
        aggregate.update(checksum.encode("ascii"))
        aggregate.update(b"\0")
        total_bytes += size
        records.append({"path": path.name, "bytes": size, "sha256": checksum})
    return {
        "sha256": aggregate.hexdigest(),
        "files": records,
        "total_bytes": total_bytes,
    }


def canonical_dataset_name(name: str) -> str:
    lookup = {canonical.lower(): canonical for canonical in DATASETS}
    try:
        return lookup[name.strip().lower()]
    except KeyError as error:
        raise ValueError(
            f"Unsupported dataset {name!r}; choose from {', '.join(DATASETS)}"
        ) from error


def ensure_dataset(root: Path, dataset: str) -> Path:
    specification = DATASETS[dataset]
    relative_path = str(specification["path"])
    expected_sha256 = str(specification["sha256"])
    destination = root / dataset / "test.json"
    if destination.is_file():
        actual = file_sha256(destination)
        if actual != expected_sha256:
            raise ValueError(
                f"Checksum mismatch for {destination}: expected {expected_sha256}, "
                f"got {actual}. Remove or rename it before retrying."
            )
        return destination

    url = (
        "https://raw.githubusercontent.com/AGI-Edgerunners/LLM-Adapters/"
        f"{UPSTREAM_COMMIT}/{relative_path}"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.download")
    print(f"[data] downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open(
            "wb"
        ) as output:
            shutil.copyfileobj(response, output)
        actual = file_sha256(temporary)
        if actual != expected_sha256:
            raise ValueError(
                f"Checksum mismatch for download: expected {expected_sha256}, got {actual}"
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_dataset(root: Path, dataset: str) -> list[dict[str, Any]]:
    path = ensure_dataset(root, dataset)
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected a non-empty JSON array in {path}")
    required = {"instruction", "answer"}
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError(f"Invalid record {index} in {path}")
    return records


def alpaca_prompt(instruction: str, input_text: str = "") -> str:
    if input_text:
        return (
            "Below is an instruction that describes a task, paired with an input "
            "that provides further context. Write a response that appropriately "
            "completes the request.\n\n"
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            "### Response:\n"
        )
    return (
        "Below is an instruction that describes a task. Write a response that "
        "appropriately completes the request.\n\n"
        f"### Instruction:\n{instruction}\n\n"
        "### Response:\n"
    )


def extract_prediction(dataset: str, completion: str) -> float | str:
    """Match the answer extraction used for the reported Math10K results."""
    if dataset == "AQuA":
        matches = LETTER_PATTERN.findall(completion.strip())
        return matches[0] if matches else ""
    matches = NUMBER_PATTERN.findall(completion.replace(",", ""))
    return float(matches[-1]) if matches else math.inf


def is_correct(dataset: str, label: Any, prediction: float | str) -> bool:
    if dataset == "AQuA":
        return str(label).strip() == prediction
    return abs(float(label) - float(prediction)) <= 0.001


def batches(values: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def append_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, allow_nan=True) + "\n"
            )
        handle.flush()


def write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=True)
    os.replace(temporary, path)


def ensure_run_manifest(output_dir: Path, expected: dict[str, Any]) -> None:
    """Create a run manifest, or require an exact match before resuming."""
    manifest_path = output_dir / "run_config.json"
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != expected:
            raise ValueError(
                "The evaluation output belongs to a different checkpoint or protocol. "
                f"Choose a new --output-dir; existing files in {output_dir} were not changed."
            )
        return
    if any(output_dir.iterdir()):
        raise ValueError(
            f"Evaluation output is non-empty but has no run_config.json: {output_dir}. "
            "Choose a new --output-dir; existing files were not changed."
        )
    write_json(manifest_path, expected)


def load_progress(path: Path, total: int) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            expected_index = len(records)
            if record.get("index") != expected_index:
                raise ValueError(
                    f"Non-contiguous progress at line {line_number} in {path}: "
                    f"expected {expected_index}, got {record.get('index')}"
                )
            records.append(record)
    if len(records) > total:
        raise ValueError(f"Progress file {path} has more rows than the dataset")
    return records


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts: Sequence[str], args) -> list[str]:
    tokenized = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        truncation=args.max_prompt_length > 0,
        max_length=args.max_prompt_length if args.max_prompt_length > 0 else None,
        add_special_tokens=True,
    )
    tokenized = {
        name: tensor.to(model.device) for name, tensor in tokenized.items()
    }
    prompt_width = tokenized["input_ids"].shape[1]
    generated = model.generate(
        **tokenized,
        do_sample=False,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    return tokenizer.batch_decode(
        generated[:, prompt_width:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def evaluate_dataset(model, tokenizer, dataset: str, args) -> dict[str, Any]:
    records = load_dataset(args.dataset_root, dataset)
    if args.max_samples > 0:
        records = records[: args.max_samples]
    result_path = args.output_dir / f"{dataset}.jsonl"
    completed = load_progress(result_path, len(records))
    correct = sum(bool(record["correct"]) for record in completed)
    started = time.perf_counter()

    pending = list(range(len(completed), len(records)))
    progress = tqdm(
        total=len(records),
        initial=len(completed),
        desc=dataset,
        dynamic_ncols=True,
    )
    for index_batch in batches(pending, args.batch_size):
        source_batch = [records[index] for index in index_batch]
        prompts = [
            alpaca_prompt(
                str(record["instruction"]), str(record.get("input") or "")
            )
            for record in source_batch
        ]
        completions = generate_batch(model, tokenizer, prompts, args)
        output_batch: list[dict[str, Any]] = []
        for index, source, completion in zip(index_batch, source_batch, completions):
            prediction = extract_prediction(dataset, completion)
            matched = is_correct(dataset, source["answer"], prediction)
            correct += int(matched)
            output_batch.append(
                {
                    "index": index,
                    "instruction": source["instruction"],
                    "answer": source["answer"],
                    "completion": completion,
                    "prediction": prediction,
                    "correct": matched,
                }
            )
        append_jsonl(result_path, output_batch)
        progress.update(len(output_batch))
        progress.set_postfix(accuracy=f"{correct / progress.n:.4f}")
    progress.close()

    summary = {
        "dataset": dataset,
        "checkpoint": args.checkpoint,
        "samples": len(records),
        "correct": correct,
        "accuracy": correct / len(records),
        "new_evaluation_seconds": time.perf_counter() - started,
        "result_file": str(result_path),
        "data_commit": UPSTREAM_COMMIT,
        "data_sha256": DATASETS[dataset]["sha256"],
    }
    write_json(args.output_dir / f"{dataset}_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("~/.cache/loco-review/math-evaluation"),
    )
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help="Comma-separated subset of gsm8k,AQuA,SVAMP,mawps.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--max-prompt-length",
        type=int,
        default=0,
        help="Optional prompt truncation; 0 reproduces the reported evaluation.",
    )
    parser.add_argument("--max-samples", type=int, default=-1)
    args = parser.parse_args()
    args.datasets = [
        canonical_dataset_name(name)
        for name in args.datasets.split(",")
        if name.strip()
    ]
    if not args.datasets:
        parser.error("--datasets must select at least one dataset")
    if args.batch_size <= 0 or args.num_beams <= 0 or args.max_new_tokens <= 0:
        parser.error("batch-size, num-beams, and max-new-tokens must be positive")
    return args


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    args.checkpoint = str(checkpoint)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "protocol_version": 1,
        "checkpoint": args.checkpoint,
        "checkpoint_fingerprint": checkpoint_fingerprint(checkpoint),
        "datasets": args.datasets,
        "dataset_sha256": {
            dataset: DATASETS[dataset]["sha256"] for dataset in args.datasets
        },
        "batch_size": args.batch_size,
        "num_beams": args.num_beams,
        "max_new_tokens": args.max_new_tokens,
        "max_prompt_length": args.max_prompt_length,
        "max_samples": args.max_samples,
        "data_commit": UPSTREAM_COMMIT,
        "precision": "BF16",
        "do_sample": False,
    }
    ensure_run_manifest(args.output_dir, run_config)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    if tokenizer.eos_token_id is None:
        raise RuntimeError("The checkpoint tokenizer has no EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda:0")
    if model.config.model_type != "qwen3":
        raise RuntimeError(f"Expected model_type='qwen3', got {model.config.model_type!r}")
    model.eval()

    summaries = [
        evaluate_dataset(model, tokenizer, dataset, args) for dataset in args.datasets
    ]
    total_correct = sum(summary["correct"] for summary in summaries)
    total_samples = sum(summary["samples"] for summary in summaries)
    aggregate = {
        "checkpoint": args.checkpoint,
        "datasets": {summary["dataset"]: summary for summary in summaries},
        "macro_accuracy": sum(summary["accuracy"] for summary in summaries)
        / len(summaries),
        "micro_accuracy": total_correct / total_samples,
        "total_correct": total_correct,
        "total_samples": total_samples,
    }
    write_json(args.output_dir / "summary.json", aggregate)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
