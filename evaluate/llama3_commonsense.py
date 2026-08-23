#!/usr/bin/env python3
"""Evaluate a full LoCo Llama3 checkpoint on eight commonsense tasks.

All evaluation data are loaded online from revision-pinned Hugging Face dataset
repositories. No dataset examples, model weights, adapters, or plotting code
are bundled with this artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "meta-llama/Meta-Llama-3-8B"
MODEL_REVISION = "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920"
TASKS = (
    "boolq",
    "piqa",
    "social_i_qa",
    "hellaswag",
    "winogrande",
    "ARC-Challenge",
    "ARC-Easy",
    "openbookqa",
)


@dataclass(frozen=True)
class TaskSpec:
    repository: str
    revision: str
    split: str
    config: str | None
    expected_examples: int
    convert: Callable[[dict[str, Any]], tuple[str, str]]


def convert_boolq(row: dict[str, Any]) -> tuple[str, str]:
    instruction = (
        "Please answer the following question with true or false, question: "
        f"{row['question']}?\n\nAnswer format: true/false"
    )
    return instruction, "true" if bool(row["answer"]) else "false"


def convert_piqa(row: dict[str, Any]) -> tuple[str, str]:
    instruction = (
        f"Please choose the correct solution to the question: {row['goal']}\n\n"
        f"Solution1: {row['sol1']}\n\nSolution2: {row['sol2']}\n\n"
        "Answer format: solution1/solution2"
    )
    return instruction, f"solution{int(row['label']) + 1}"


def convert_social_i_qa(row: dict[str, Any]) -> tuple[str, str]:
    instruction = (
        "Please choose the correct answer to the question: "
        f"{row['context']} {row['question']}\n\n"
        f"Answer1: {row['answerA']} Answer2: {row['answerB']} "
        f"Answer3: {row['answerC']}\n\n"
        "Answer format: answer1/answer2/answer3"
    )
    return instruction, f"answer{int(row['label'])}"


def convert_hellaswag(row: dict[str, Any]) -> tuple[str, str]:
    endings = list(row["endings"])
    choices = " ".join(f"Ending{index + 1}: {text}" for index, text in enumerate(endings))
    instruction = (
        "Please choose the correct ending to complete the given sentence: "
        f"{row['activity_label']}: {row['ctx']}\n\n{choices}\n\n"
        "Answer format: ending1/ending2/ending3/ending4"
    )
    return instruction, f"ending{int(row['label']) + 1}"


def convert_winogrande(row: dict[str, Any]) -> tuple[str, str]:
    instruction = (
        "Please choose the correct answer to fill in the blank to complete the given "
        f"sentence: {row['sentence']}\n\nOption1: {row['option1']} "
        f"Option2: {row['option2']} Answer format: option1/option2"
    )
    return instruction, f"option{int(row['answer'])}"


def convert_arc(row: dict[str, Any]) -> tuple[str, str]:
    choice_text = list(row["choices"]["text"])
    choice_labels = list(row["choices"]["label"])
    rendered = " ".join(
        f"Answer{index + 1}: {text}" for index, text in enumerate(choice_text)
    )
    formats = "/".join(f"answer{index + 1}" for index in range(len(choice_text)))
    answer_index = choice_labels.index(str(row["answerKey"])) + 1
    instruction = (
        f"Please choose the correct answer to the question: {row['question']}\n\n"
        f"{rendered}\n\nAnswer format: {formats}"
    )
    return instruction, f"answer{answer_index}"


def convert_openbookqa(row: dict[str, Any]) -> tuple[str, str]:
    normalized = dict(row)
    normalized["question"] = row["question_stem"]
    return convert_arc(normalized)


TASK_SPECS = {
    "boolq": TaskSpec(
        "google/boolq", "35b264d03638db9f4ce671b711558bf7ff0f80d5",
        "validation", None, 3270, convert_boolq,
    ),
    "piqa": TaskSpec(
        "ybisk/piqa", "2e8ac2dffd59bac8c3c6714948f4c551a0848bb0",
        "validation", None, 1838, convert_piqa,
    ),
    "social_i_qa": TaskSpec(
        "allenai/social_i_qa", "8835ceb9141d7896d9d968634a9b21ae440e3ec5",
        "validation", None, 1954, convert_social_i_qa,
    ),
    "hellaswag": TaskSpec(
        "Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "validation", None, 10042, convert_hellaswag,
    ),
    "winogrande": TaskSpec(
        "allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
        "validation", "winogrande_xl", 1267, convert_winogrande,
    ),
    "ARC-Challenge": TaskSpec(
        "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
        "test", "ARC-Challenge", 1172, convert_arc,
    ),
    "ARC-Easy": TaskSpec(
        "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
        "test", "ARC-Easy", 2376, convert_arc,
    ),
    "openbookqa": TaskSpec(
        "allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454",
        "test", "main", 500, convert_openbookqa,
    ),
}

ANSWER_PATTERNS = {
    "boolq": r"\b(true|false)\b",
    "piqa": r"\b(solution1|solution2)\b",
    "social_i_qa": r"\b(answer1|answer2|answer3)\b",
    "hellaswag": r"\b(ending1|ending2|ending3|ending4)\b",
    "winogrande": r"\b(option1|option2)\b",
    "ARC-Challenge": r"\b(answer1|answer2|answer3|answer4|answer5)\b",
    "ARC-Easy": r"\b(answer1|answer2|answer3|answer4|answer5)\b",
    "openbookqa": r"\b(answer1|answer2|answer3|answer4|answer5)\b",
}


def repo_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate eight commonsense benchmarks")
    parser.add_argument("--model-name-or-path", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--tasks", default="all", help="all or a comma-separated task list")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-input-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cache-dir", default="~/.cache/loco-review/evaluation")
    parser.add_argument("--output-dir", default="~/loco-review-outputs/commonsense_evaluation")
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.max_input_length <= 0 or args.max_new_tokens <= 0:
        parser.error("batch size and token lengths must be positive")
    if args.num_beams <= 0:
        parser.error("--num-beams must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    return args


def requested_tasks(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(TASKS)
    selected = [item.strip() for item in value.split(",") if item.strip()]
    invalid = sorted(set(selected) - set(TASKS))
    if invalid:
        raise ValueError(f"Unknown tasks {invalid}; choose from {list(TASKS)}")
    return selected


def load_task(task: str, cache_dir: Path, limit: int | None) -> Dataset:
    spec = TASK_SPECS[task]
    dataset = load_dataset(
        spec.repository,
        spec.config,
        split=spec.split,
        revision=spec.revision,
        cache_dir=str(cache_dir),
        trust_remote_code=True,
    )
    if len(dataset) != spec.expected_examples:
        raise RuntimeError(
            f"{task} revision invariant failed: expected {spec.expected_examples}, "
            f"found {len(dataset)}"
        )
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    return dataset


def load_model(args: argparse.Namespace):
    model_path = Path(args.model_name_or_path).expanduser()
    if not model_path.is_absolute():
        model_path = REPO_ROOT / model_path
    is_local = model_path.exists()
    model_source = str(model_path) if is_local else args.model_name_or_path
    token = os.environ.get("HF_TOKEN")
    if not is_local and args.model_name_or_path == MODEL_ID and not token:
        raise RuntimeError(
            "Meta-Llama-3-8B is gated. Accept its license and export HF_TOKEN; "
            "the token is read only from the environment."
        )
    cache_dir = repo_path(args.cache_dir)
    revision = None if is_local else args.model_revision
    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
        use_fast=True,
    )
    tokenizer.padding_side = "left"
    tokenizer.pad_token_id = 0
    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    return model, tokenizer


def instruction_prompt(instruction: str) -> str:
    return (
        "Below is an instruction that describes a task. Write a response that "
        "appropriately completes the request.\n\n"
        f"### Instruction:\n{instruction}\n\n### Response:\n"
    )


def generate_batch(model, tokenizer, instructions: list[str], args: argparse.Namespace):
    prompts = [instruction_prompt(instruction) for instruction in instructions]
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_input_length,
    )
    input_device = model.get_input_embeddings().weight.device
    encoded = {key: value.to(input_device) for key, value in encoded.items()}
    prompt_width = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        sequences = model.generate(
            **encoded,
            do_sample=False,
            num_beams=args.num_beams,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = sequences[:, prompt_width:]
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


def extract_answer(task: str, generation: str) -> str:
    match = re.search(ANSWER_PATTERNS[task], generation, flags=re.IGNORECASE)
    return match.group(1).lower() if match else ""


def evaluate_task(model, tokenizer, task: str, args: argparse.Namespace) -> dict[str, Any]:
    cache_dir = repo_path(args.cache_dir)
    dataset = load_task(task, cache_dir, args.limit)
    spec = TASK_SPECS[task]
    output_rows: list[dict[str, Any]] = []
    correct = 0

    for start in range(0, len(dataset), args.batch_size):
        stop = min(start + args.batch_size, len(dataset))
        converted = [spec.convert(dataset[index]) for index in range(start, stop)]
        instructions = [item[0] for item in converted]
        labels = [item[1] for item in converted]
        generations = generate_batch(model, tokenizer, instructions, args)
        for offset, (instruction, label, generation) in enumerate(
            zip(instructions, labels, generations)
        ):
            prediction = extract_answer(task, generation)
            is_correct = prediction == label
            correct += int(is_correct)
            output_rows.append(
                {
                    "index": start + offset,
                    "instruction": instruction,
                    "generation": generation,
                    "prediction": prediction,
                    "label": label,
                    "correct": is_correct,
                }
            )
        if stop == len(dataset) or stop % max(args.batch_size * 25, 1) == 0:
            print(f"[{task}] {stop}/{len(dataset)}", flush=True)

    output_dir = repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / f"{task}.json"
    detail_path.write_text(json.dumps(output_rows, indent=2) + "\n", encoding="utf-8")
    return {
        "task": task,
        "correct": correct,
        "total": len(dataset),
        "accuracy": correct / len(dataset),
        "data_repository": spec.repository,
        "data_revision": spec.revision,
        "data_split": spec.split,
        "detail_file": detail_path.name,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    selected = requested_tasks(args.tasks)
    output_dir = repo_path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            f"Refusing to mix a new evaluation with existing output in {output_dir}. "
            "Choose a new --output-dir; existing files were not changed."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)
    model, tokenizer = load_model(args)
    summaries = [evaluate_task(model, tokenizer, task, args) for task in selected]
    aggregate = {
        "model_name_or_path": args.model_name_or_path,
        "model_revision": (
            None
            if (repo_path(args.model_name_or_path)).exists()
            else args.model_revision
        ),
        "tasks": summaries,
        "macro_accuracy": sum(item["accuracy"] for item in summaries) / len(summaries),
    }
    output_path = repo_path(args.output_dir) / "summary.json"
    output_path.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
