"""The fixed four-projector LoCo grouping used for RoBERTa-base.

RoBERTa-base has six target linear weights in each of its twelve encoder
layers. The 72 matrices are assigned to four shared projectors by function:
query/key/value, attention output, FFN expansion, and FFN contraction.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from torch import nn


GROUPING_NAME = "functional_4"
EXPECTED_LAYERS = 12
ROLE_ORDER = ("query", "key", "value", "attention_output", "ffn_up", "ffn_down")
GROUP_SPECS = (
    ("qkv", ("query", "key", "value"), "right"),
    ("attention_output", ("attention_output",), "left"),
    ("ffn_up", ("ffn_up",), "right"),
    ("ffn_down", ("ffn_down",), "left"),
)

_MODULE_PATTERN = re.compile(
    r"(?:^|\.)roberta\.encoder\.layer\.(?P<layer>\d+)\."
    r"(?P<module>attention\.self\.(?:query|key|value)|"
    r"attention\.output\.dense|intermediate\.dense|output\.dense)$"
)

_MODULE_TO_ROLE = {
    "attention.self.query": "query",
    "attention.self.key": "key",
    "attention.self.value": "value",
    "attention.output.dense": "attention_output",
    "intermediate.dense": "ffn_up",
    "output.dense": "ffn_down",
}


def collect_roberta_matrices(model: nn.Module) -> list[dict[str, Any]]:
    """Collect and validate all 72 LoCo target matrices in layer-major order."""
    records: list[dict[str, Any]] = []
    for module_name, module in model.named_modules():
        match = _MODULE_PATTERN.search(module_name)
        if match is None:
            continue
        if not isinstance(module, nn.Linear):
            raise TypeError(f"Expected a Linear module at {module_name!r}")
        if not module.weight.requires_grad:
            raise RuntimeError(f"LoCo target is frozen: {module_name}.weight")
        role = _MODULE_TO_ROLE[match.group("module")]
        records.append(
            {
                "name": f"{module_name}.weight",
                "parameter": module.weight,
                "layer": int(match.group("layer")),
                "role": role,
                "shape": tuple(int(value) for value in module.weight.shape),
            }
        )

    records.sort(key=lambda row: (row["layer"], ROLE_ORDER.index(row["role"])))
    expected_count = EXPECTED_LAYERS * len(ROLE_ORDER)
    if len(records) != expected_count:
        raise RuntimeError(
            f"{GROUPING_NAME} requires {expected_count} RoBERTa matrices, "
            f"but found {len(records)}"
        )

    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_layer[record["layer"]].append(record)
    if set(by_layer) != set(range(EXPECTED_LAYERS)):
        raise RuntimeError(
            f"Expected encoder layers 0..{EXPECTED_LAYERS - 1}, found {sorted(by_layer)}"
        )
    for layer, members in sorted(by_layer.items()):
        roles = [row["role"] for row in members]
        if roles != list(ROLE_ORDER):
            raise RuntimeError(f"Layer {layer} has unexpected LoCo roles: {roles}")

    hidden_size = int(getattr(model.config, "hidden_size", 0))
    intermediate_size = int(getattr(model.config, "intermediate_size", 0))
    if (hidden_size, intermediate_size) != (768, 3072):
        raise RuntimeError(
            "This grouping is fixed to RoBERTa-base "
            f"(hidden_size=768, intermediate_size=3072), got "
            f"({hidden_size}, {intermediate_size})"
        )
    expected_shapes = {
        "query": (hidden_size, hidden_size),
        "key": (hidden_size, hidden_size),
        "value": (hidden_size, hidden_size),
        "attention_output": (hidden_size, hidden_size),
        "ffn_up": (intermediate_size, hidden_size),
        "ffn_down": (hidden_size, intermediate_size),
    }
    incompatible = [
        (row["name"], row["shape"], expected_shapes[row["role"]])
        for row in records
        if row["shape"] != expected_shapes[row["role"]]
    ]
    if incompatible:
        raise RuntimeError(f"Unexpected RoBERTa-base target shapes: {incompatible}")
    return records


def build_loco_param_groups(
    model: nn.Module,
    *,
    rank: int,
    scale: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build the sole supported ``functional_4`` LoCo parameter grouping.

    Each projected group declares both ``projector_group`` and
    ``proj_direction`` explicitly; the optimizer therefore never falls back to
    shape-based projector selection.
    """
    if rank <= 0:
        raise ValueError("rank must be positive")
    if scale <= 0:
        raise ValueError("scale must be positive")

    records = collect_roberta_matrices(model)
    target_ids = {id(row["parameter"]) for row in records}
    regular = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in target_ids
    ]
    param_groups: list[dict[str, Any]] = [{"params": regular}]
    metadata: list[dict[str, Any]] = []

    for projector_group, roles, direction in GROUP_SPECS:
        members = [row for row in records if row["role"] in roles]
        param_groups.append(
            {
                "params": [row["parameter"] for row in members],
                "rank": int(rank),
                "scale": float(scale),
                "seed": int(seed),
                "projector_group": projector_group,
                "proj_direction": direction,
            }
        )
        shape_set = {tuple(row["shape"]) for row in members}
        metadata.append(
            {
                "projector_group": projector_group,
                "proj_direction": direction,
                "matrix_count": len(members),
                "roles": list(roles),
                "shapes": [list(shape) for shape in sorted(shape_set)],
                "matrices": [row["name"] for row in members],
            }
        )

    expected_counts = {
        "qkv": 36,
        "attention_output": 12,
        "ffn_up": 12,
        "ffn_down": 12,
    }
    actual_counts = {row["projector_group"]: row["matrix_count"] for row in metadata}
    if actual_counts != expected_counts:
        raise RuntimeError(f"Invalid {GROUPING_NAME} cardinalities: {actual_counts}")
    return param_groups, records, metadata


__all__ = [
    "GROUPING_NAME",
    "build_loco_param_groups",
    "collect_roberta_matrices",
]
