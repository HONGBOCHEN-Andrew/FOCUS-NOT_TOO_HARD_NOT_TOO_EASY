"""Deterministic, purpose-separated RNG helpers for causal ablations.

The original trainers used one mutable RNG stream for auxiliary gates, source
selection, candidate selection, and state corruption.  Different variants
consume different numbers of draws, so a shared seed did not imply a shared
schedule.  These helpers derive a stable seed from immutable coordinates such
as (base_seed, task, step, microbatch, purpose).
"""
from __future__ import annotations

import hashlib
import random
from typing import Any, Sequence, TypeVar

import torch

T = TypeVar("T")


def stable_seed(base_seed: int, *parts: Any, bits: int = 63) -> int:
    """Return a process-independent integer seed.

    Python's built-in hash is salted per process, so it must not be used for
    experiment contracts.  BLAKE2b is deterministic across hosts and Python
    versions for the same textual payload.
    """
    payload = "\x1f".join([str(int(base_seed)), *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=16, person=b"cfc-rng-v2").digest()
    value = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return value & ((1 << int(bits)) - 1)


def python_rng(base_seed: int, *parts: Any) -> random.Random:
    return random.Random(stable_seed(base_seed, *parts))


def uniform01(base_seed: int, *parts: Any) -> float:
    return python_rng(base_seed, *parts).random()


def choice(values: Sequence[T], base_seed: int, *parts: Any) -> T:
    if not values:
        raise ValueError("choice requires a non-empty sequence")
    return values[python_rng(base_seed, *parts).randrange(len(values))]


def torch_generator(device: torch.device | str, base_seed: int, *parts: Any) -> torch.Generator:
    dev = torch.device(device)
    generator = torch.Generator(device=dev if dev.type == "cuda" else "cpu")
    generator.manual_seed(stable_seed(base_seed, *parts))
    return generator


def seed_global_torch(base_seed: int, *parts: Any) -> int:
    """Seed CPU/CUDA RNGs for one deterministic stochastic forward.

    Use only at a clearly defined microbatch boundary.  DataLoader shuffling in
    this package uses its own generator, so resetting the model RNG cannot alter
    the example order.
    """
    seed = stable_seed(base_seed, *parts)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed
