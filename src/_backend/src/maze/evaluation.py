"""Checkpoint restoration and decoding used by the Maze evaluation entry point."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .canonical import canonical_parent_decode
from .energy import length_topk_decode
from .model import MazeSolver


def _load_checkpoint_weights(model: MazeSolver, checkpoint_dir: str) -> Dict[str, Any]:
    if not str(checkpoint_dir).strip():
        return {"loaded": False, "resume_step": 0}
    root = Path(checkpoint_dir)
    if not root.exists():
        raise FileNotFoundError(f"init_checkpoint does not exist: {root}")

    state: Optional[Dict[str, torch.Tensor]] = None
    source = ""
    for name in ("mvp36_qtrm_adapter.pt", "mvp36_qtrm_cfc_v5_adapter.pt", "mvp36_qtrm_cfc_v4_adapter.pt"):
        path = root / name
        if path.is_file():
            payload = torch.load(path, map_location="cpu")
            state = payload.get("state_dict", payload)
            source = str(path)
            break
    trainer_state = root / "trainer_state.pt"
    resume_step = 0
    trainer_payload = None
    if trainer_state.is_file():
        trainer_payload = torch.load(trainer_state, map_location="cpu")
        raw_step = trainer_payload.get("step", 0)
        try:
            resume_step = int(raw_step)
        except Exception:
            resume_step = 0
        if state is None and isinstance(trainer_payload.get("model"), dict):
            state = trainer_payload["model"]
            source = str(trainer_state)

    if state is None:
        raise FileNotFoundError(
            f"No mvp36_qtrm_adapter.pt, mvp36_qtrm_cfc_v5_adapter.pt, mvp36_qtrm_cfc_v4_adapter.pt, or trainer_state.pt under {root}"
        )
    missing, unexpected = model.load_state_dict(state, strict=False)
    # New model intentionally has the same parameterized core.  Qwen keys may be absent
    # because its LoRA is loaded separately from qwen_adapter/.
    serious_missing = [key for key in missing if not key.startswith("qwen.")]
    serious_unexpected = [key for key in unexpected if not key.startswith("qwen.")]
    print(json.dumps({
        "event": "load_checkpoint",
        "checkpoint": str(root),
        "weight_source": source,
        "resume_step": resume_step,
        "missing_non_qwen": serious_missing,
        "unexpected_non_qwen": serious_unexpected,
    }, ensure_ascii=False))
    return {
        "loaded": True,
        "resume_step": resume_step,
        "trainer_payload": trainer_payload,
        "missing": missing,
        "unexpected": unexpected,
    }


def _decode(
    args,
    logits: torch.Tensor,
    open_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    wall_mask: torch.Tensor,
    length_ratio_logit: Optional[torch.Tensor],
    length_residual_logits: Optional[torch.Tensor] = None,
    canonical_parent_logits: Optional[torch.Tensor] = None,
    canonical_distance_pred: Optional[torch.Tensor] = None,
    mode_override: Optional[str] = None,
) -> torch.Tensor:
    mode = str(mode_override or args.decode_mode).lower()
    if mode == "canonical_parent" and canonical_parent_logits is not None and canonical_distance_pred is not None:
        return canonical_parent_decode(
            canonical_parent_logits,
            canonical_distance_pred,
            wall_mask,
            start_mask,
            goal_mask,
            parent_weight=float(args.canonical_decode_parent_weight),
            distance_weight=float(args.canonical_decode_distance_weight),
            max_distance=float(args.canonical_distance_max),
            max_steps=int(args.canonical_decode_max_steps),
            tie_order=str(args.canonical_order),
        )
    if mode in {"length_topk", "hybrid"} and length_ratio_logit is not None:
        return length_topk_decode(
            logits,
            open_mask,
            start_mask,
            goal_mask,
            wall_mask,
            length_ratio_logit,
            length_residual_logits=length_residual_logits,
            residual_radius=int(args.length_residual_radius),
            length_scale=float(args.decode_length_scale),
            enforce_grid_parity=bool(args.decode_grid_parity),
        )
    probs = logits.float().softmax(dim=-1)[..., 1]
    pred = (probs >= float(args.decode_threshold)).long()
    pred[start_mask.bool()] = 1
    pred[goal_mask.bool()] = 1
    pred[wall_mask.bool()] = 0
    return pred
