"""Small, explicit helpers for reproducible CUDA peak-memory reporting."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Union

import torch


DeviceLike = Union[int, str, torch.device]


def _devices(devices: Iterable[DeviceLike]) -> list[torch.device]:
    normalized = []
    for value in devices:
        if isinstance(value, int):
            device = torch.device("cuda", value)
        else:
            device = torch.device(value)
        if device.type != "cuda":
            raise ValueError(f"Expected a CUDA device, got {device}")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device not in normalized:
            normalized.append(device)
    if not normalized:
        raise ValueError("At least one CUDA device is required")
    return normalized


def start_peak_memory_measurement(
    devices: Iterable[DeviceLike], *, release_cache: bool = False
) -> list[torch.device]:
    """Synchronize and reset allocator peak counters on every measured device.

    Cache release, when requested, happens before counter reset and is therefore
    outside the measured interval. Model tensors remain allocated.
    """
    measured = _devices(devices)
    for device in measured:
        torch.cuda.synchronize(device)
    if release_cache:
        for device in measured:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
    for device in measured:
        torch.cuda.reset_peak_memory_stats(device)
    return measured


def finish_peak_memory_measurement(
    devices: Iterable[DeviceLike],
) -> dict:
    """Synchronize and return exact allocator peaks plus readable unit conversions."""
    measured = _devices(devices)
    for device in measured:
        torch.cuda.synchronize(device)

    records = []
    for device in measured:
        allocated = int(torch.cuda.max_memory_allocated(device))
        reserved = int(torch.cuda.max_memory_reserved(device))
        properties = torch.cuda.get_device_properties(device)
        records.append(
            {
                "device": str(device),
                "device_name": properties.name,
                "peak_allocated_bytes": allocated,
                "peak_allocated_mib": allocated / 2**20,
                "peak_allocated_gib": allocated / 2**30,
                "peak_reserved_bytes": reserved,
                "peak_reserved_mib": reserved / 2**20,
                "peak_reserved_gib": reserved / 2**30,
            }
        )

    allocated_values = [record["peak_allocated_bytes"] for record in records]
    reserved_values = [record["peak_reserved_bytes"] for record in records]
    return {
        "per_device": records,
        "max_per_device_peak_allocated_bytes": max(allocated_values),
        "max_per_device_peak_reserved_bytes": max(reserved_values),
        "sum_of_device_peak_allocated_bytes": sum(allocated_values),
        "sum_of_device_peak_reserved_bytes": sum(reserved_values),
        "sum_of_device_peaks_note": (
            "The sum adds independently observed per-device peaks; the peaks "
            "need not occur at the same instant."
        ),
    }


def sample_current_memory(
    devices: Iterable[DeviceLike], *, label: str
) -> dict:
    """Synchronously sample current memory and its true cross-device sum.

    This complements allocator peak counters. Unlike a sum of independent
    device peaks, the totals here describe one sampled phase boundary.
    """
    measured = _devices(devices)
    for device in measured:
        torch.cuda.synchronize(device)
    records = []
    for device in measured:
        allocated = int(torch.cuda.memory_allocated(device))
        reserved = int(torch.cuda.memory_reserved(device))
        records.append(
            {
                "device": str(device),
                "allocated_bytes": allocated,
                "reserved_bytes": reserved,
            }
        )
    return {
        "label": label,
        "per_device": records,
        "sum_allocated_bytes": sum(record["allocated_bytes"] for record in records),
        "sum_reserved_bytes": sum(record["reserved_bytes"] for record in records),
    }


__all__ = [
    "finish_peak_memory_measurement",
    "sample_current_memory",
    "start_peak_memory_measurement",
]
