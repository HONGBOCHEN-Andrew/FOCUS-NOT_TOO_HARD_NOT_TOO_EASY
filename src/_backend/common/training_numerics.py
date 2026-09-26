"""Transactional, finite-only L2 gradient clipping for the frozen training recipe.

Normal gradients use the same public PyTorch >= 2.8 operations as
``clip_grad_norm_``. Only a nonfinite norm of *finite* elements activates the
FP64 fallback. Nonfinite loss/gradient elements fail before any group is
modified; callers must call this function before ``optimizer.step()`` and must
not catch the error to silently skip/count a training step.

This guards optimizer updates; it does not repair a nonfinite forward/backward
operation or prove that an existing checkpoint/optimizer is healthy.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import torch


NUMERICS_VERSION = "finite-transactional-l2-v1"


@lru_cache(maxsize=1)
def _implementation_identity() -> tuple[str, str]:
    path = Path(__file__).resolve()
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def numerical_policy_audit() -> dict:
    """Return a fresh policy dictionary; read/hash the actual helper only once."""
    path, digest = _implementation_identity()
    return {
        "numerics_version": NUMERICS_VERSION,
        "numerics_helper_path": path,
        "numerics_helper_sha256": digest,
        "nonfinite_loss_policy": "raise_before_optimizer_update",
        "nonfinite_gradient_policy": "raise_before_any_group_clipping",
        "gradient_check_scope": "all_groups_before_any_group_mutation",
        "normal_clip_path": "torch_get_total_norm_then_clip_grads_with_norm",
        "finite_gradient_norm_overflow_policy": "fp64_norm_and_scale_original_gradients",
        "loss_finite_sync": "aggregate_microbatches_then_packed_update_preflight",
        "silent_nonfinite_step_skip": False,
        "clip_thresholds_changed": False,
    }


class NumericalSafetyError(RuntimeError):
    """An update was rejected before gradient clipping/optimizer mutation."""

    def __init__(self, reason: str, *, step=None, group=None):
        self.reason = reason
        self.step = step
        self.group = group
        super().__init__(
            f"{NUMERICS_VERSION}: step={step!r} group={group!r}: {reason}"
        )


@dataclass(frozen=True)
class GradientGroup:
    name: str
    parameters: Iterable[torch.Tensor]
    max_norm: float
    norm_type: float = 2.0
    foreach: Optional[bool] = None


@dataclass(frozen=True)
class ClipReport:
    # Normal-path tensors preserve PyTorch's dtype/value. Fallback norms are
    # FP64; callers must not downcast them before deciding whether they are finite.
    norms: Mapping[str, torch.Tensor]
    fallback_groups: tuple[str, ...]
    version: str = NUMERICS_VERSION

    @property
    def fallback_count(self) -> int:
        return len(self.fallback_groups)

    def audit(self) -> dict:
        """JSON-safe metadata; no device synchronization or global counters."""
        return {
            "numerics_version": self.version,
            "norm_overflow_fallback_count": self.fallback_count,
            "norm_overflow_fallback_groups": list(self.fallback_groups),
        }


class LossFiniteAccumulator:
    """Aggregate microbatch loss validity on-device, without calling item().

    Create/reset once per optimizer step, call ``add`` for each microbatch,
    then pass ``flag`` to ``clip_grad_groups_``. The clipping preflight transfers
    it with the group-norm flags in one packed host read on the normal path.
    """

    def __init__(self):
        self._flag: Optional[torch.Tensor] = None
        self.count = 0

    def add(self, loss: torch.Tensor) -> None:
        flag = torch.isfinite(loss.detach()).all()
        if self._flag is None:
            self._flag = flag
        else:
            self._flag = self._flag & flag.to(self._flag.device)
        self.count += 1

    @property
    def flag(self) -> Optional[torch.Tensor]:
        return self._flag

    def reset(self) -> None:
        self._flag = None
        self.count = 0


def _read_flags(flags: Sequence[torch.Tensor]) -> list[bool]:
    if not flags:
        return []
    # Empty parameter groups yield CPU zero norms. Prefer an available CUDA
    # device so those groups do not force separate GPU->CPU flag transfers.
    device = next((f.device for f in flags if f.device.type == "cuda"), flags[0].device)
    return torch.stack([f.to(device=device, dtype=torch.bool) for f in flags]).cpu().tolist()


def _loss_flag(value, *, step) -> Optional[torch.Tensor]:
    if value is None:
        return None
    if isinstance(value, bool):
        return torch.tensor(value)
    if not isinstance(value, torch.Tensor) or value.dtype != torch.bool or value.numel() != 1:
        raise ValueError(
            f"step={step!r}: loss_finite must be a scalar bool Tensor, bool, or None; "
            "pass LossFiniteAccumulator.flag, not the raw loss"
        )
    return value.detach().reshape(())


@torch.no_grad()
def clip_grad_groups_(
    groups: Sequence[GradientGroup], *, loss_finite=None, step=None
) -> ClipReport:
    """Check every group, then clip all groups with their unchanged L2 limits.

    A numerical failure in any group leaves every gradient untouched. Parameter
    groups must be disjoint and dense real floating tensors; unsupported inputs
    are rejected during preflight, never after clipping an earlier group.
    ``foreach`` controls PyTorch's ordinary path. The rare FP64 fallback is
    tensor-wise so the scale is not first rounded/underflowed to BF16/FP32.
    """
    if not hasattr(torch.nn.utils, "get_total_norm") or not hasattr(
        torch.nn.utils, "clip_grads_with_norm_"
    ):
        raise RuntimeError("Numerical safety requires PyTorch >= 2.8 public norm helpers")

    loss_flag = _loss_flag(loss_finite, step=step)
    prepared = []
    seen_names = set()
    seen_parameters = set()
    for group in groups:
        if not group.name or group.name in seen_names:
            raise ValueError(f"Duplicate/empty gradient group name: {group.name!r}")
        seen_names.add(group.name)
        if float(group.norm_type) != 2.0:
            raise ValueError("The frozen numerical policy supports L2 norm_type=2 only")
        if not math.isfinite(float(group.max_norm)) or float(group.max_norm) < 0:
            raise ValueError(f"Invalid max_norm for group {group.name!r}: {group.max_norm}")
        if group.foreach not in (None, True, False):
            raise ValueError("foreach must be None, True, or False")
        parameters = (
            [group.parameters] if isinstance(group.parameters, torch.Tensor)
            else list(group.parameters)
        )
        grads = []
        for p in parameters:
            if not isinstance(p, torch.Tensor):
                raise TypeError(f"Non-tensor parameter in group {group.name!r}")
            if id(p) in seen_parameters:
                raise ValueError("Gradient groups must not repeat/share a parameter")
            seen_parameters.add(id(p))
            if p.grad is not None:
                grad = p.grad
                if grad.layout != torch.strided or not grad.is_floating_point():
                    raise ValueError("Only dense real floating-point gradients are supported")
                if grad.device.type not in ("cpu", "cuda"):
                    raise ValueError("The frozen numerical policy supports CPU/CUDA gradients")
                grads.append(grad)
        # Public helper follows PyTorch's device/dtype bucketing and foreach
        # behavior. It never mutates tensors, even if a later group is invalid.
        norm = torch.nn.utils.get_total_norm(
            grads, norm_type=2.0, error_if_nonfinite=False, foreach=group.foreach
        )
        prepared.append((group, parameters, grads, norm))

    flags = [torch.isfinite(norm) for _, _, _, norm in prepared]
    if loss_flag is not None:
        flags.append(loss_flag)
    valid = _read_flags(flags)
    if loss_flag is not None and not valid[-1]:
        raise NumericalSafetyError("nonfinite accumulated loss", step=step, group="loss")

    resolved = []
    fallback_names = []
    for index, (group, parameters, grads, norm) in enumerate(prepared):
        fallback = not valid[index]
        if fallback:
            element_flags = _read_flags([torch.isfinite(g).all() for g in grads])
            bad = [j for j, finite in enumerate(element_flags) if not finite]
            if bad:
                raise NumericalSafetyError(
                    f"nonfinite gradient elements in tensor indices {bad[:8]}",
                    step=step, group=group.name,
                )
            # Each tensor is promoted separately: no full-group concatenation
            # or full-group FP64 copy. This is invoked only on norm overflow.
            first_device = grads[0].device
            component_norms = [
                torch.linalg.vector_norm(g.to(dtype=torch.float64), ord=2).to(first_device)
                for g in grads
            ]
            norm = torch.linalg.vector_norm(torch.stack(component_norms), ord=2)
            if not _read_flags([torch.isfinite(norm)])[0]:
                raise NumericalSafetyError(
                    "FP64 norm remains nonfinite despite finite gradient elements",
                    step=step, group=group.name,
                )
            fallback_names.append(group.name)
        resolved.append((group, parameters, grads, norm, fallback))

    # Transaction boundary: every loss/norm/element check has passed. There has
    # been no gradient, parameter, or optimizer mutation above this point.
    for group, parameters, grads, norm, fallback in resolved:
        if fallback:
            coefficient = (float(group.max_norm) / (norm + 1e-6)).clamp(max=1.0)
            for grad in grads:
                grad.copy_((grad.to(torch.float64) * coefficient.to(grad.device)).to(grad.dtype))
        else:
            torch.nn.utils.clip_grads_with_norm_(
                parameters, group.max_norm, norm, foreach=group.foreach
            )
    return ClipReport(
        norms={group.name: norm for group, _, _, norm, _ in resolved},
        fallback_groups=tuple(fallback_names),
    )


@torch.no_grad()
def validate_finite_training_state(
    parameters: Iterable[torch.Tensor], optimizer=None, *, step=None, context="checkpoint"
) -> None:
    """Read-only checkpoint/optimizer finite check, intended for load boundaries.

    This is deliberately not a claim of checkpoint provenance or complete RNG
    restoration. The caller must restore/validate those separately.
    """
    tensors = []
    for i, parameter in enumerate(parameters):
        tensors.append((f"parameter[{i}]", parameter.detach()))

    def collect(value, path):
        if isinstance(value, torch.Tensor):
            tensors.append((path, value.detach()))
        elif isinstance(value, Mapping):
            for key, child in value.items():
                collect(child, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for i, child in enumerate(value):
                collect(child, f"{path}[{i}]")
        elif isinstance(value, float) and not math.isfinite(value):
            raise NumericalSafetyError(
                f"nonfinite scalar {path}", step=step, group=context
            )

    if optimizer is not None:
        for i, state in enumerate(optimizer.state.values()):
            collect(state, f"optimizer.state[{i}]")
        for i, group in enumerate(optimizer.param_groups):
            # Parameters were checked above; inspect restored LR/betas/eps etc.
            # without a second full scan of the same parameter tensors.
            collect({key: value for key, value in group.items() if key != "params"},
                    f"optimizer.param_groups[{i}]")
    valid = _read_flags([torch.isfinite(t).all() for _, t in tensors])
    bad = [name for (name, _), finite in zip(tensors, valid) if not finite]
    if bad:
        raise NumericalSafetyError(
            f"nonfinite state tensors: {bad[:8]}", step=step, group=context
        )
