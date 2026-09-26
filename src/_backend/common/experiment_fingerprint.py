"""Small, auditable fingerprints for matched experimental runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Tuple


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def trainable_state_fingerprint(model: Any) -> Tuple[str, Dict[str, Any]]:
    """Hash trainable tensors before the first optimizer update.

    The tensor name, dtype, shape, and contiguous raw bytes are included.  This
    makes independently launched arms with the same seed directly comparable
    without hashing the frozen parent-model weights on every run.
    """
    import torch

    digest = hashlib.sha256()
    tensors = []
    parameter_count = 0
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        if not bool(parameter.requires_grad):
            continue
        value = parameter.detach().cpu().contiguous()
        shape = [int(x) for x in value.shape]
        header = {
            "name": str(name),
            "dtype": str(value.dtype),
            "shape": shape,
        }
        digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.view(torch.uint8).numpy().tobytes(order="C"))
        digest.update(b"\0")
        count = int(value.numel())
        parameter_count += count
        tensors.append({**header, "numel": count})
    return digest.hexdigest(), {
        "sha256": digest.hexdigest(),
        "trainable_parameter_count": parameter_count,
        "tensor_count": len(tensors),
        "tensors": tensors,
    }


def write_initialization_fingerprint(
    output_dir: str | Path,
    model: Any,
    *,
    task: str,
    variant: str,
    seed: int,
) -> Dict[str, Any]:
    fingerprint, details = trainable_state_fingerprint(model)
    payload = {
        "schema": "cfc-matched-initialization-v1",
        "task": str(task),
        "variant": str(variant),
        "seed": int(seed),
        **details,
    }
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "initialization_fingerprint.json").write_text(
        json.dumps({key: value for key, value in payload.items() if key != 'tensors'},
                   indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def canonical_args_fingerprint(
    values: Mapping[str, Any],
    *,
    excluded: Iterable[str] = (),
) -> str:
    excluded_set = {str(key) for key in excluded}
    payload = {str(key): value for key, value in values.items() if str(key) not in excluded_set}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
