"""Only replace recurrent replay memory, never the answer or task context.

The initialization is the *captured t=0 hidden state from the same deterministic
clean-start probe*. Passing None to the recurrent model would instead initialize
from z_t*, which is a different ablation. Both arms detach the starting state.
No random numbers, model calls, zero tensors or additional trainable parameters
are introduced here. This module has no inference-time role.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Tuple
import torch

MODES = ("full", "reset_init")

def prepare_replay_state(
    selected_logits: torch.Tensor,
    selected_hidden: torch.Tensor,
    clean_initial_hidden: torch.Tensor,
    mode: str,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    if mode not in MODES:
        raise ValueError(f"replay_memory_mode must be one of {MODES}, got {mode!r}")
    if not all(torch.is_tensor(x) for x in (selected_logits, selected_hidden, clean_initial_hidden)):
        raise TypeError("Replay states must be tensors; clean u0 must be captured, not reconstructed.")
    if selected_hidden.shape != clean_initial_hidden.shape:
        raise ValueError(f"u_t and u0 shapes differ: {selected_hidden.shape} != {clean_initial_hidden.shape}")
    if selected_hidden.device != clean_initial_hidden.device or selected_hidden.dtype != clean_initial_hidden.dtype:
        raise ValueError("u_t and u0 must share dtype and device from the same probe")
    if selected_logits.shape != selected_hidden.shape[:-1]:
        raise ValueError("Expected logits [B,N,C] and hidden [B,N,C,D]")
    z = selected_logits.detach()
    u0 = clean_initial_hidden.detach()
    ut = selected_hidden.detach()
    u = u0 if mode == "reset_init" else ut
    with torch.no_grad():
        gap = (ut.float() - u0.float()).flatten(1)
        changed = (ut != u).flatten(1).any(dim=1)
        # Pack scalar telemetry into a single device->host transfer, identical
        # code in both arms. This affects neither the objective nor RNG streams.
        values = torch.stack((
            gap.square().mean().sqrt(),
            (ut.float()-u.float()).square().mean().sqrt(),
            changed.float().mean(),
            u0.float().square().mean().sqrt(),
        )).cpu().tolist()
    stats = {
        "replay_memory_reset_mode": float(mode == "reset_init"),
        "replay_memory_selected_vs_init_rms": float(values[0]),
        "replay_memory_applied_change_rms": float(values[1]),
        "replay_memory_effective_changed_fraction": float(values[2]),
        "replay_memory_init_rms": float(values[3]),
        "replay_memory_start_detached": float(not z.requires_grad and not u.requires_grad),
    }
    return z, u, stats


def record_first_replay_event(output_dir, *, mode, step, microbatch, stats):
    """Small append-free audit artifact; do not manufacture a successful gate."""
    path = Path(output_dir) / "replay_memory_first_event.json"
    if path.exists():
        return
    event = {
        "schema": "focus-reset-replay-memory-v1",
        "replay_memory_mode": mode,
        "step": int(step),
        "microbatch": int(microbatch),
        "init_source": "same_clean_probe_hidden_at_t0",
        "answer_state_changed": False,
        "selection_performed_before_reset": True,
        **stats,
    }
    with path.open("x", encoding="utf-8") as f:
        json.dump(event, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
