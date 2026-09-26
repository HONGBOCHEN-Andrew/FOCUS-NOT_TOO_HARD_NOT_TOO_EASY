from __future__ import annotations

import hashlib
import json
import os
import struct
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping, Sequence


REFERENCE_EXECUTION_ENV = "FIG1_REFERENCE_EXECUTION"
PERFORMANCE_REVISION = "protocol-preserving-v4-20260913"


def reference_execution(environment: Mapping[str, str] | None = None) -> bool:
    """Return whether the auditable legacy execution path was requested.

    The switch deliberately changes implementation only.  It never changes a
    task sampler, optimizer, loss, recurrence horizon, or training budget.
    """

    env = os.environ if environment is None else environment
    raw = str(env.get(REFERENCE_EXECUTION_ENV, "0")).strip()
    if raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(
        f"{REFERENCE_EXECUTION_ENV} must be exactly 0 or 1, got {raw!r}"
    )


def execution_audit(*, task: str, pipeline: Mapping[str, Any] | None = None) -> dict[str, Any]:
    from training_numerics import numerical_policy_audit

    reference = reference_execution()
    payload: dict[str, Any] = {
        "performance_revision": PERFORMANCE_REVISION,
        "execution_mode": "reference" if reference else "optimized",
        "reference_execution": reference,
        "telemetry_sync_mode": "per_scalar" if reference else "packed_at_logging_boundary",
        "task": str(task),
        "numerical_policy": numerical_policy_audit(),
    }
    if pipeline:
        payload["pipeline"] = dict(pipeline)
    return payload


def update_json_audit(path: str | Path, audit: Mapping[str, Any]) -> None:
    """Atomically merge execution evidence into an existing runtime manifest."""

    if os.environ.get('FOCUS_VERBOSE') != '1':
        return

    target = Path(path)
    payload: dict[str, Any] = {}
    if target.is_file():
        loaded = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Runtime manifest must contain an object: {target}")
        payload.update(loaded)
    payload["figure1_execution"] = dict(audit)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)


def _pack_bytes(payload: bytes) -> bytes:
    return struct.pack(">Q", len(payload)) + payload


def _tensor_payload(tensor: Any) -> bytes:
    """Canonical bytes for an already-CPU tensor without synchronizing a GPU."""

    if str(getattr(tensor, "device", "cpu")) != "cpu":
        raise ValueError("RollingInputHash must be updated before CPU-to-GPU transfer")
    value = tensor.detach().contiguous()
    shape = json.dumps(list(value.shape), separators=(",", ":")).encode("ascii")
    dtype = str(value.dtype).encode("ascii")
    # numpy().tobytes() preserves integer masks/labels exactly and avoids a
    # Python loop over tokens.  Every tensor hashed here is owned by the CPU
    # input pipeline, so this operation cannot introduce a CUDA sync.
    raw = value.numpy().tobytes(order="C")
    return _pack_bytes(dtype) + _pack_bytes(shape) + _pack_bytes(raw)


class RollingInputHash:
    """A resumable hash chain over realized training batches.

    A hash chain, instead of a live hashlib object, lets checkpoints persist the
    current digest and continue it after a safe resume.  Batch order, within-
    batch sample order, tokenization, masks, and labels are all bound.
    """

    schema = "figure1-realized-input-chain-v1"

    def __init__(self, digest: str = "", batches: int = 0) -> None:
        if digest:
            state = bytes.fromhex(str(digest))
            if len(state) != hashlib.sha256().digest_size:
                raise ValueError("Rolling input digest must be a SHA-256 hex digest")
            self._state = state
        else:
            self._state = hashlib.sha256(self.schema.encode("ascii")).digest()
        self.batches = int(batches)
        if self.batches < 0:
            raise ValueError("Rolling input batch count cannot be negative")

    @property
    def hexdigest(self) -> str:
        return self._state.hex()

    def update(
        self,
        *,
        sample_ids: Sequence[object],
        input_ids: Any,
        attention_mask: Any,
        labels: Any,
    ) -> str:
        batch = hashlib.sha256()
        batch.update(b"figure1-batch-v1\0")
        batch.update(struct.pack(">Q", len(sample_ids)))
        for sample_id in sample_ids:
            batch.update(_pack_bytes(str(sample_id).encode("utf-8")))
        for name, tensor in (
            ("input_ids", input_ids),
            ("attention_mask", attention_mask),
            ("labels", labels),
        ):
            batch.update(_pack_bytes(name.encode("ascii")))
            batch.update(_tensor_payload(tensor))
        self._state = hashlib.sha256(self._state + batch.digest()).digest()
        self.batches += 1
        return self.hexdigest

    def evidence(self) -> dict[str, Any]:
        return {
            "input_hash_schema": self.schema,
            "input_rolling_sha256": self.hexdigest,
            "input_batches_hashed": self.batches,
        }


def pack_host_scalars(values: Mapping[str, Any]) -> dict[str, float]:
    """Copy scalar diagnostics once per device without changing reductions.

    The caller computes each scalar exactly as in its reference implementation.
    We do not sum/average on the GPU or reorder later Python accumulation.
    Homogeneous groups keep their dtype; heterogeneous groups use float64 to
    avoid narrowing any scalar and preserve integer-to-Python-float rounding
    as in ``float(tensor.item())``. All values
    are detached: this helper must not be used to replace differentiable loss.
    """
    import torch

    result: dict[str, float] = {}
    groups: dict[Any, list[tuple[str, Any]]] = {}
    for key, value in values.items():
        if torch.is_tensor(value):
            if value.numel() != 1 or value.is_complex():
                raise ValueError(f"Packed diagnostic {key!r} must be a real scalar")
            groups.setdefault(value.device, []).append((key, value.detach().reshape(())))
        else:
            result[key] = float(value)
    for group in groups.values():
        tensors = [value for _, value in group]
        if len({value.dtype for value in tensors}) > 1:
            tensors = [value.to(dtype=torch.float64) for value in tensors]
        packed = torch.stack(tensors)
        host = packed.cpu().tolist()
        result.update((key, float(value)) for (key, _), value in zip(group, host))
    return {key: result[key] for key in values}


class OrderedScalarLog:
    """Defer scalar copies, then replay the original Python additions in order.

    Unlike a GPU running sum, this preserves float32-to-Python-float conversion
    and double-precision accumulation exactly. Only detached scalar diagnostics
    are retained, never losses used for backward or recurrent histories.
    """

    def __init__(self) -> None:
        self._events: list[tuple[str, Any, float]] = []

    def add(self, key: str, value: Any, *, weight: float = 1.0) -> None:
        import torch

        if torch.is_tensor(value):
            if value.numel() != 1 or value.is_complex():
                raise ValueError("Ordered training telemetry requires real scalars")
            # Match add_scalar_running's original cast, before Python arithmetic.
            # Own the scalar: a view could otherwise retain a whole history or
            # change after enqueue. This small device copy trades launch work
            # for avoiding a blocking host transfer, not fewer CUDA operations.
            value = value.detach().float().reshape(()).clone()
        else:
            value = float(value)
        self._events.append((key, value, float(weight)))

    def items(self):
        host = pack_host_scalars({str(i): value for i, (_, value, _) in enumerate(self._events)})
        totals: dict[str, float] = {}
        for i, (key, _, weight) in enumerate(self._events):
            totals[key] = totals.get(key, 0.0) + host[str(i)] * weight
        return totals.items()


class DeferredScalarAccumulator:
    """Accumulate detached CUDA scalars and transfer them in one packed copy."""

    def __init__(self) -> None:
        self._tensor_totals: MutableMapping[str, Any] = {}
        self._host_totals: MutableMapping[str, float] = {}
        self._counts: MutableMapping[str, float] = {}

    def add(self, key: str, value: Any, *, weight: float = 1.0) -> None:
        if hasattr(value, "detach"):
            scalar = value.detach()
            if int(scalar.numel()) != 1:
                raise ValueError(f"Telemetry value {key!r} is not scalar: {tuple(scalar.shape)}")
            # Stable clipping may return a finite FP64 norm beyond FP32's
            # range. Do not turn that repaired diagnostic back into Inf.
            # All pre-existing non-double telemetry keeps its FP32 path.
            import torch

            scalar = scalar.reshape(())
            if scalar.dtype != torch.float64:
                scalar = scalar.float()
            previous = self._tensor_totals.get(key)
            self._tensor_totals[key] = scalar * float(weight) if previous is None else previous + scalar * float(weight)
        else:
            self._host_totals[key] = self._host_totals.get(key, 0.0) + float(value) * float(weight)
        self._counts[key] = self._counts.get(key, 0.0) + float(weight)

    def averages(self, *, clear: bool = True) -> dict[str, float]:
        result = {
            key: total / max(self._counts.get(key, 1.0), 1e-12)
            for key, total in self._host_totals.items()
        }
        if self._tensor_totals:
            ordered = sorted(self._tensor_totals)
            values = [self._tensor_totals[key] for key in ordered]
            device = values[0].device
            if any(value.device != device for value in values):
                raise ValueError("Packed telemetry scalars must be on one device")
            # One device-to-host transfer and one synchronization for the whole
            # logging window, rather than one .item() per scalar per microbatch.
            import torch

            packed = torch.stack(values)
            host_values = packed.cpu().tolist()
            for key, total in zip(ordered, host_values):
                result[key] = float(total) / max(self._counts.get(key, 1.0), 1e-12)
        if clear:
            self.clear()
        return result

    def clear(self) -> None:
        self._tensor_totals.clear()
        self._host_totals.clear()
        self._counts.clear()


class OneBatchLookahead:
    """Prefetch exactly one ``next()`` call without reordering an iterator.

    This is intentionally a one-worker/one-future wrapper.  It never asks the
    source iterator for batch n+2 before batch n+1 has been delivered, which is
    important for the frozen, stateful data-order contract.
    """

    def __init__(self, iterator: Iterable[Any]) -> None:
        self._iterator = iter(iterator)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fig1-maze-prefetch")
        # Fetch batch zero synchronously on the first __next__, matching the
        # reference iterator's RNG-consumption point exactly.  Only later
        # batches are looked ahead.
        self._future: Future[Any] | None = None
        self._started = False
        self._closed = False

    def __iter__(self) -> "OneBatchLookahead":
        return self

    def __next__(self) -> Any:
        if not self._started:
            self._started = True
            try:
                value = next(self._iterator)
            except StopIteration:
                self.close()
                raise
        else:
            if self._future is None:
                raise StopIteration
            future = self._future
            try:
                value = future.result()
            except StopIteration:
                self.close()
                raise
        self._future = self._pool.submit(next, self._iterator)
        return value

    def synchronize(self) -> None:
        """Wait for the pending batch without consuming or reordering it.

        Evaluation calls use this boundary before touching tokenizer/collator
        state.  The already-fetched batch remains the next value returned by
        ``__next__``; only the background worker becomes idle.
        """

        if self._future is not None:
            try:
                self._future.result()
            except StopIteration:
                # Preserve normal iterator semantics: the following
                # ``__next__`` observes the same exhausted future.
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        future, self._future = self._future, None
        if future is not None:
            future.cancel()
        self._pool.shutdown(wait=True, cancel_futures=True)

    def __del__(self) -> None:  # pragma: no cover - best-effort interpreter cleanup
        try:
            self.close()
        except Exception:
            pass


def move_batch(
    batch: Mapping[str, Any],
    device: Any,
    *,
    non_blocking: bool,
) -> dict[str, Any]:
    """Move tensor values while preserving strings and other audit metadata."""

    return {
        key: value.to(device, non_blocking=bool(non_blocking))
        if hasattr(value, "to") and hasattr(value, "device")
        else value
        for key, value in batch.items()
    }


def pin_cpu_batch(batch: Mapping[str, Any], *, enabled: bool) -> dict[str, Any]:
    if not enabled:
        return dict(batch)
    return {
        key: value.pin_memory()
        if hasattr(value, "pin_memory") and str(getattr(value, "device", "cpu")) == "cpu"
        else value
        for key, value in batch.items()
    }
