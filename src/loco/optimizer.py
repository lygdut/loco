"""LoCo optimizer used by the review artifact.

The implementation keeps only the shared low-rank projector and AdamW update
needed by the released experiments. Every projected parameter group must be
described explicitly; there are no model-name or tensor-shape allowlists.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Iterable
import warnings

import torch
from torch.optim import Optimizer


class LoCoAdamW(Optimizer):
    """AdamW with a LoCo projector shared by explicitly grouped matrices.

    A parameter group with ``rank > 0`` must provide ``projector_group`` and
    ``proj_direction`` (``left`` for P.T @ G, ``right`` for G @ P).
    Every matrix in a shared projector group must have the same shape.
    Full-rank groups use ``rank = 0``.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        correct_bias: bool = True,
        update_proj_gap: int = 50,
        seed: int = 42,
        oversampling: int = 10,
        krylov_q: int = 2,
        max_refine_iters: int = 500,
        subspace_tol: float = 1e-2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight decay value: {weight_decay}")
        if update_proj_gap <= 0:
            raise ValueError("update_proj_gap must be positive")
        if oversampling < 0:
            raise ValueError("oversampling must be non-negative")
        if krylov_q < 1:
            raise ValueError("krylov_q must be at least one")
        if max_refine_iters <= 0:
            raise ValueError("max_refine_iters must be positive")
        if subspace_tol <= 0.0:
            raise ValueError("subspace_tol must be positive")

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "correct_bias": correct_bias,
        }
        super().__init__(params, defaults)

        self.completed_step = 0
        self.update_proj_gap = int(update_proj_gap)
        self.oversampling = int(oversampling)
        self.krylov_q = int(krylov_q)
        self.max_refine_iters = int(max_refine_iters)
        self.subspace_tol = float(subspace_tol)

        group_seeds = {
            int(group["seed"])
            for group in self.param_groups
            if group.get("seed") is not None
        }
        if len(group_seeds) > 1:
            warnings.warn(
                "Parameter groups specify different LoCo seeds; using the first.",
                RuntimeWarning,
            )
        self.base_seed = next(iter(group_seeds), int(seed))

        for group in self.param_groups:
            rank = int(group.get("rank", 0))
            if rank < 0:
                raise ValueError("rank must be non-negative")
            if rank == 0:
                continue
            if group.get("proj_direction") not in {"left", "right"}:
                raise ValueError(
                    "Projected groups require proj_direction='left' or 'right'"
                )
            if not group.get("projector_group"):
                raise ValueError("Projected groups require a non-empty projector_group")
            if float(group.get("scale", 1.0)) <= 0.0:
                raise ValueError("scale must be positive")
            shapes = {tuple(parameter.shape) for parameter in group["params"]}
            if not shapes or any(len(shape) != 2 for shape in shapes):
                raise ValueError("Projected groups require at least one 2D parameter")
            if len(shapes) != 1:
                raise ValueError(
                    "Every parameter in a shared projector group must have the same shape"
                )

        self._generators: dict[torch.device, torch.Generator] = {}
        self.projectors: dict[torch.device, dict[tuple, torch.Tensor]] = defaultdict(dict)

    def train(self):
        """Compatibility hook for Transformers/Accelerate."""
        return self

    def eval(self):
        """Compatibility hook for Transformers/Accelerate."""
        return self

    def state_dict(self):
        state = super().state_dict()
        state["_loco_shared_state"] = {
            "version": 1,
            "completed_step": self.completed_step,
            "base_seed": self.base_seed,
            "projectors": [
                (str(device), key, projector)
                for device, device_projectors in self.projectors.items()
                for key, projector in device_projectors.items()
            ],
            "generator_states": [
                (str(device), generator.get_state().cpu())
                for device, generator in self._generators.items()
            ],
        }
        return state

    def load_state_dict(self, state_dict) -> None:
        state_dict = dict(state_dict)
        shared = state_dict.pop("_loco_shared_state", None)
        super().load_state_dict(state_dict)

        self.projectors = defaultdict(dict)
        self._generators = {}
        if shared is None:
            self.completed_step = 0
            warnings.warn(
                "Checkpoint has no LoCo shared state; projectors restart at step 0.",
                RuntimeWarning,
            )
            return

        self.completed_step = int(shared.get("completed_step", 0))
        self.base_seed = int(shared.get("base_seed", self.base_seed))
        current_specs = []
        current_devices = []
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.device not in current_devices:
                    current_devices.append(parameter.device)
                key = self._projector_key(group, parameter)
                if key is not None and (parameter.device, key) not in current_specs:
                    current_specs.append((parameter.device, key))

        saved_projectors = shared.get("projectors", [])
        for device, key in current_specs:
            identity = self._key_identity(key)
            candidates = [
                record
                for record in saved_projectors
                if self._key_identity(record[1]) == identity
            ]
            if not candidates:
                continue
            candidates.sort(
                key=lambda record: (
                    record[1][3] != key[3],
                    record[0] != str(device),
                )
            )
            projector = candidates[0][2]
            self.projectors[device][key] = projector.to(device=device, dtype=key[3])

        for saved_device, generator_state in shared.get("generator_states", []):
            matching = [device for device in current_devices if str(device) == saved_device]
            if not matching and len(current_devices) == 1:
                matching = current_devices
            for device in matching:
                generator = torch.Generator(device=device)
                generator.set_state(generator_state.cpu())
                self._generators[device] = generator

    @staticmethod
    def _key_identity(key: tuple) -> tuple:
        return key[0], key[1], key[2], key[4]

    def _generator(self, device: torch.device) -> torch.Generator:
        generator = self._generators.get(device)
        if generator is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(self.base_seed)
            self._generators[device] = generator
        return generator

    @staticmethod
    def _projector_key(group, tensor: torch.Tensor):
        rank = int(group.get("rank", 0))
        if rank == 0 or tensor.ndim != 2:
            return None
        shape = tuple(tensor.shape)
        policy = "col" if group["proj_direction"] == "right" else "row"
        return shape, policy, rank, tensor.dtype, str(group["projector_group"])

    def _collect_projector_gradients(self):
        grouped = defaultdict(lambda: defaultdict(list))
        for group in self.param_groups:
            if int(group.get("rank", 0)) == 0:
                continue
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None or gradient.ndim != 2:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("LoCo does not support sparse gradients")
                key = self._projector_key(group, gradient)
                grouped[gradient.device][key].append(gradient)
        return grouped

    def _build_projectors(self, grouped) -> None:
        for device, keyed_gradients in grouped.items():
            for key, gradients in keyed_gradients.items():
                shape, policy, rank, _, _ = key
                expected_ambient = shape[1] if policy == "col" else shape[0]
                oriented = (
                    [gradient.transpose(0, 1) for gradient in gradients]
                    if policy == "col"
                    else gradients
                )
                ambient_dimensions = {int(gradient.shape[0]) for gradient in oriented}
                if ambient_dimensions != {expected_ambient}:
                    raise ValueError(
                        "Shared projector group has incompatible projected dimensions: "
                        f"{sorted(ambient_dimensions)}"
                    )
                narrowest = min(int(gradient.shape[1]) for gradient in oriented)
                if rank > min(expected_ambient, narrowest):
                    raise ValueError(
                        f"rank={rank} exceeds bound {min(expected_ambient, narrowest)} "
                        f"for group {key[4]}"
                    )
                projector = self._common_basis(oriented, rank)
                if projector.shape != (expected_ambient, rank):
                    raise RuntimeError(
                        f"Projector shape {tuple(projector.shape)} does not match "
                        f"{(expected_ambient, rank)}"
                    )
                self.projectors[device][key] = projector

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.completed_step % self.update_proj_gap == 0:
            self._build_projectors(self._collect_projector_gradients())

        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("LoCo does not support sparse gradients")

                key = self._projector_key(group, gradient)
                canonical = gradient
                projector = None
                policy = None
                if key is not None:
                    policy = key[1]
                    projector = self.projectors.get(gradient.device, {}).get(key)
                    if projector is not None:
                        canonical = (
                            canonical @ projector
                            if policy == "col"
                            else projector.transpose(0, 1) @ canonical
                        )

                parameter_state = self.state[parameter]
                if not parameter_state:
                    parameter_state["step"] = 0
                if (
                    "exp_avg" not in parameter_state
                    or parameter_state["exp_avg"].shape != canonical.shape
                ):
                    if "exp_avg" in parameter_state:
                        warnings.warn(
                            "Resetting Adam moments after the projection shape changed.",
                            RuntimeWarning,
                        )
                    parameter_state["step"] = 0
                    parameter_state["exp_avg"] = torch.zeros_like(canonical)
                    parameter_state["exp_avg_sq"] = torch.zeros_like(canonical)

                exp_avg = parameter_state["exp_avg"]
                exp_avg_sq = parameter_state["exp_avg_sq"]
                beta1, beta2 = group["betas"]
                parameter_state["step"] += 1
                exp_avg.mul_(beta1).add_(canonical, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(canonical, canonical, value=1.0 - beta2)
                denominator = exp_avg_sq.sqrt().add_(group["eps"])

                step_size = group["lr"]
                if group["correct_bias"]:
                    step = parameter_state["step"]
                    step_size *= math.sqrt(1.0 - beta2**step) / (1.0 - beta1**step)

                if projector is None or policy is None:
                    parameter.addcdiv_(exp_avg, denominator, value=-step_size)
                else:
                    update = denominator.reciprocal_().mul_(exp_avg)
                    alpha = -step_size * float(group.get("scale", 1.0))
                    if policy == "col":
                        parameter.addmm_(update, projector.t(), alpha=alpha)
                    else:
                        parameter.addmm_(projector, update, alpha=alpha)

                if group["weight_decay"] > 0.0:
                    parameter.mul_(1.0 - group["lr"] * group["weight_decay"])

        self.completed_step += 1
        return loss

    def _common_basis(self, gradients: list[torch.Tensor], rank: int) -> torch.Tensor:
        """Randomized block-Krylov initialization and subspace refinement."""
        if not gradients:
            raise ValueError("At least one gradient is required")
        device = gradients[0].device
        dtype = gradients[0].dtype
        ambient = int(gradients[0].shape[0])
        sketch_width = rank + self.oversampling
        generator = self._generator(device)

        krylov = torch.zeros((ambient, sketch_width), device=device, dtype=dtype)
        for gradient in gradients:
            random_matrix = torch.randn(
                (int(gradient.shape[1]), sketch_width),
                device=device,
                dtype=dtype,
                generator=generator,
            )
            krylov.addmm_(gradient, random_matrix)

        bases = [torch.linalg.qr(krylov.float(), mode="reduced").Q]
        buffer = torch.empty_like(krylov)
        for _ in range(self.krylov_q):
            buffer.zero_()
            for gradient in gradients:
                product = gradient.transpose(0, 1) @ krylov
                buffer.addmm_(gradient, product)
            bases.append(torch.linalg.qr(buffer.float(), mode="reduced").Q)
            krylov, buffer = buffer, krylov

        cross = bases[0].transpose(0, 1) @ bases[1]
        left, _, right_h = torch.linalg.svd(cross, full_matrices=False)
        combined = 0.5 * (
            bases[0] @ left[:, :rank]
            + bases[1] @ right_h.transpose(0, 1)[:, :rank]
        )
        basis = torch.linalg.qr(combined, mode="reduced").Q

        previous = torch.zeros_like(basis)
        accumulator = torch.empty_like(basis)
        for _ in range(self.max_refine_iters):
            accumulator.zero_()
            for krylov_basis in bases:
                accumulator.addmm_(
                    krylov_basis,
                    krylov_basis.transpose(0, 1) @ basis,
                )
            left, _, right_h = torch.linalg.svd(accumulator, full_matrices=False)
            basis = left @ right_h
            correlation = torch.linalg.matrix_norm(
                basis.transpose(0, 1) @ previous, "fro"
            ).square()
            distance = torch.sqrt(
                (2.0 * rank - 2.0 * correlation).clamp_min(0.0)
            ) / math.sqrt(rank)
            if float(distance) < self.subspace_tol:
                break
            previous.copy_(basis)

        return basis.to(dtype=dtype)


__all__ = ["LoCoAdamW"]
