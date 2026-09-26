from __future__ import annotations
from review_logging import compact_log

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from table2_baselines.numerics import (
    GradientGroup, LossFiniteAccumulator, clip_grad_groups_,
    validate_finite_training_state,
)
import torch.nn.functional as F
from torch.utils.data import DataLoader

from table2_baselines.performance import (
    DeferredScalarAccumulator,
    OneBatchLookahead,
    RollingInputHash,
    execution_audit,
    move_batch as move_batch_to_device,
    pack_host_scalars,
    reference_execution,
    update_json_audit,
)

from .maze_cfc_v5 import (
    cfc_energy_per_sample,
    contraction_defect,
    length_topk_decode,
    per_sample_decoder_aligned_losses,
    per_sample_hard_decode_stats,
    per_sample_hard_component_stats,
    per_sample_global_connectivity_losses,
    per_sample_length_count_loss,
    per_sample_length_residual_ce,
    per_sample_open_ce,
    per_sample_topk_boundary_margin,
    predicted_interior_count,
    select_frontier_time,
)
from .maze_data import MazeCollator, MazeJSONLDataset
from .maze_canonical_v5 import (
    canonical_parent_decode,
    canonical_parent_distance_losses,
)
from .maze_utils import (
    evaluate_predicted_path,
    late_power_weights,
    maze_soft_path_losses,
    parse_k_schedule,
    stage_choice,
)
from .qtrm_maze_model_cfc_v5 import MazeQTRMCFCV5Config, QwenConditionedMazeTRMCFCV5


def _write_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(compact_log(payload), ensure_ascii=False) + "\n")


def _parse_ints(text: str) -> List[int]:
    return sorted({int(x.strip()) for x in str(text).split(",") if x.strip()})


def _scheduled_probability(step: int, start_step: int, start: float, end: float, ramp_steps: int) -> float:
    if step < int(start_step):
        return 0.0
    if int(ramp_steps) <= 0:
        return float(end)
    frac = min(max((step - int(start_step)) / float(ramp_steps), 0.0), 1.0)
    return float(start) + frac * (float(end) - float(start))


def _validate_final_only_fast_path(args) -> bool:
    """Allow the shortcut only for the frozen clean-start final-CE objective."""
    if reference_execution():
        return False
    enabled = bool(int(args.final_only_fast_path))
    if not enabled:
        return False
    zero_weight_names = (
        "deep_ce_weight_clean", "deep_ce_weight_corrupt", "deep_ce_weight_self",
        "improvement_ce_weight_clean", "improvement_ce_weight_corrupt",
        "improvement_ce_weight_self", "dice_weight", "length_density_weight",
        "degree_weight", "endpoint_weight", "edge_weight", "branch_weight",
        "dead_weight", "wall_weight", "topology_deep_weight", "length_head_weight",
        "length_count_weight", "length_residual_weight", "topk_boundary_weight",
        "decoder_aligned_weight", "connectivity_goal_weight",
        "connectivity_component_weight", "connectivity_gold_weight",
        "canonical_parent_weight", "canonical_path_parent_weight",
        "canonical_distance_weight", "canonical_consistency_weight", "teacher_kl_weight",
        "cfc_defect_weight", "cfc_rebound_weight",
    )
    active = {
        name: float(getattr(args, name))
        for name in zero_weight_names
        if float(getattr(args, name)) != 0.0
    }
    if active:
        raise ValueError(f"final_only_fast_path has active non-final weights: {active}")
    actual = {
        "final_ce_weight_clean": float(args.final_ce_weight_clean),
        "final_ce_weight_corrupt": float(args.final_ce_weight_corrupt),
        "final_ce_weight_self": float(args.final_ce_weight_self),
        "start_clean_prob": float(args.start_clean_prob),
        "start_corrupt_prob": float(args.start_corrupt_prob),
        "start_self_prob": float(args.start_self_prob),
    }
    expected = {
        "final_ce_weight_clean": 1.0,
        "final_ce_weight_corrupt": 0.0,
        "final_ce_weight_self": 0.0,
        "start_clean_prob": 1.0,
        "start_corrupt_prob": 0.0,
        "start_self_prob": 0.0,
    }
    if actual != expected:
        raise ValueError(f"final_only_fast_path requires the clean final-only mixture: {actual}")
    if bool(args.cfc_enabled) or bool(args.matched_fixed_override):
        raise ValueError("final_only_fast_path cannot run a curator auxiliary branch")
    if bool(args.use_length_head) or bool(args.use_length_residual_head) or bool(args.use_canonical_heads):
        raise ValueError("final_only_fast_path requires all unused auxiliary heads disabled")
    return True


def _inactive_loss(logits: torch.Tensor, *, host_zero: bool = False):
    # The validated clean final-only objective never uses these constants in
    # its autograd graph. Keeping them on the host also avoids device mul/add
    # kernels in deferred telemetry for every disabled loss, every microbatch.
    return 0.0 if host_zero else logits.new_tensor(0.0)


def _zero_terms(logits: torch.Tensor, names: Sequence[str], *, host_zero: bool = False):
    if host_zero:
        return dict.fromkeys(names, 0.0)
    return {name: logits.new_zeros(()) for name in names}


def _capture_trainable_tensors(
    model, *, gradients: bool
) -> Dict[str, Optional[torch.Tensor]]:
    values: Dict[str, Optional[torch.Tensor]] = {}
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        if not parameter.requires_grad:
            continue
        tensor = parameter.grad if gradients else parameter
        if tensor is None:
            values[name] = None
            continue
        values[name] = tensor.detach().float().cpu().clone()
    return values


def _save_equivalence_capture(
    directory: Optional[Path], filename: str, payload: Dict[str, Any]
) -> None:
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".{filename}.tmp"
    torch.save(payload, temporary)
    temporary.replace(directory / filename)


def _select_cfc_candidate_baseline(
    mode: str,
    defect_tensor: torch.Tensor,
    energy_tensor: torch.Tensor,
    eligible_tensor: torch.Tensor,
    residual_tensor: torch.Tensor,
    gamma: float,
    residual_bonus: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select from the exact same candidate pool under alternative curators.

    Tensors have shape [num_candidates, batch].  ``cfc`` uses the original
    frontier rule, ``energy_hard`` picks the highest-energy eligible state,
    and ``random`` samples uniformly among eligible states.  Candidate
    generation, clean probe horizon, and decoder-aligned eligibility stay fixed.
    """
    mode = str(mode).strip().lower()
    if mode == "cfc":
        return select_frontier_time(
            defect_tensor, eligible_tensor, residual_tensor,
            gamma=float(gamma), residual_bonus=float(residual_bonus),
        )
    T, B = eligible_tensor.shape
    selected = torch.zeros((B,), dtype=torch.long, device=eligible_tensor.device)
    valid = eligible_tensor.any(dim=0)
    for b in range(B):
        inds = torch.nonzero(eligible_tensor[:, b], as_tuple=False).flatten()
        if inds.numel() == 0:
            continue
        if mode == "energy_hard":
            values = energy_tensor.index_select(0, inds)[:, b]
            selected[b] = inds[int(values.argmax().item())]
        elif mode == "random":
            selected[b] = inds[random.randrange(int(inds.numel()))]
        else:
            raise ValueError(f"unsupported cfc_selection_mode={mode}")
    return selected, valid


def _base_mode(args, step: int, rng: random.Random) -> str:
    choices: List[Tuple[str, float]] = []
    if float(args.start_clean_prob) > 0:
        choices.append(("clean", float(args.start_clean_prob)))
    if step >= int(args.corrupt_start_step) and float(args.start_corrupt_prob) > 0:
        choices.append(("corrupt", float(args.start_corrupt_prob)))
    if step >= int(args.self_condition_start_step) and float(args.start_self_prob) > 0:
        choices.append(("self", float(args.start_self_prob)))
    total = sum(weight for _, weight in choices)
    if total <= 0:
        return "clean"
    value = rng.random() * total
    acc = 0.0
    for mode, weight in choices:
        acc += weight
        if value <= acc:
            return mode
    return choices[-1][0]


def _teacher_mode_for_update(state_mode: str, auxiliary_update: bool) -> Optional[str]:
    """Teacher trajectories supervise only the shared, time-aligned base branch."""
    return None if bool(auxiliary_update) else str(state_mode)


def _effective_cfc_dynamics_weights(args) -> Tuple[float, float]:
    """Return defect and rebound weights under the selection-only contract."""
    defect_weight = float(args.cfc_defect_weight)
    rebound_weight = float(args.cfc_rebound_weight) if defect_weight > 0.0 else 0.0
    return defect_weight, rebound_weight


def _canonical_supervision_available(args, out: Dict[str, Any], batch: Dict[str, Any]) -> bool:
    """Canonical targets supervise every state source when the required tensors exist."""
    return (
        bool(args.use_canonical_targets)
        and out.get("canonical_parent_logits") is not None
        and "canonical_parent" in batch
    )


def _weighted_mean(values, weights: Optional[torch.Tensor]):
    if weights is None:
        if isinstance(values, float):
            return values
        return values.mean()
    w = weights.to(values.device, dtype=values.dtype).clamp_min(0.0)
    return (values * w).sum() / w.sum().clamp_min(1e-6)


def _clamp_predicted_count(pred_count: torch.Tensor, open_count: torch.Tensor) -> torch.Tensor:
    """Clamp each predicted count to its sample-specific number of open cells."""
    return torch.minimum(pred_count.float().clamp_min(0.0), open_count.float())


def _weighted_open_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    open_mask: torch.Tensor,
    sample_weights: Optional[torch.Tensor],
) -> torch.Tensor:
    return _weighted_mean(per_sample_open_ce(logits, labels, open_mask), sample_weights)


def _param_groups(model: torch.nn.Module) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    adapter: List[torch.nn.Parameter] = []
    lora: List[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("qwen."):
            lora.append(param)
        else:
            adapter.append(param)
    return adapter, lora


def _load_qwen_and_lora(args):
    # Heavy training dependencies are imported lazily so mathematical/unit tests can
    # import the CFC helpers in a lightweight environment.
    from .train_qtrm_maze import maybe_apply_lora, maybe_build_qwen
    tokenizer, qwen = maybe_build_qwen(args.model_name, gradient_checkpointing=bool(args.gradient_checkpointing))
    checkpoint = Path(args.init_checkpoint) if str(args.init_checkpoint).strip() else None
    adapter_dir = checkpoint / "qwen_adapter" if checkpoint is not None else None
    if qwen is not None and adapter_dir is not None and adapter_dir.is_dir():
        from peft import PeftModel
        qwen = PeftModel.from_pretrained(qwen, str(adapter_dir), is_trainable=True)
    else:
        qwen = maybe_apply_lora(qwen, args)
    return tokenizer, qwen


def _load_checkpoint_weights(model: QwenConditionedMazeTRMCFCV5, checkpoint_dir: str) -> Dict[str, Any]:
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


@torch.no_grad()
def _trajectory_cfc_start(
    args,
    model: QwenConditionedMazeTRMCFCV5,
    batch: Dict[str, Any],
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    """Choose a *formal-decoder-aligned* on-policy repair frontier.

    CFC-v4 used argmax cell errors to decide whether a trajectory state was solved,
    while formal evaluation used learned length-topK decoding.  That mismatch can
    select states that are irrelevant to exact/valid inference.  V5 evaluates every
    candidate with the actual fixed decoder and only admits near-repairable states:
    high-overlap, approximately length-calibrated states that remain non-exact or
    become unstable over the local defect horizon.
    """
    was_training = model.training
    model.eval()
    labels = batch["path_labels"].to(device)
    wall = batch["wall_mask"].to(device)
    start_mask = batch["start_mask"].to(device)
    goal = batch["goal_mask"].to(device)
    open_mask = batch["open_mask"].to(device)
    y0 = batch["y0"].to(device)

    candidate_steps = _parse_ints(args.cfc_candidate_steps)
    defect_h = max(int(args.cfc_defect_h), 1)
    if not candidate_steps:
        candidate_steps = [2, 4, 8, 12, 16]
    candidate_steps = [t for t in candidate_steps if t >= 0]
    probe_k = max(int(args.cfc_probe_k), max(candidate_steps) + defect_h)

    context = model.encode_context(
        batch["input_ids"].to(device), batch["attention_mask"].to(device), y0.shape[1]
    )
    length_logit = context.get("length_ratio_logit")
    length_residual_logits = context.get("length_residual_logits")
    if length_logit is None:
        if was_training:
            model.train()
        return None

    probe = model.forward_from_context(
        context,
        y0,
        wall,
        start_mask,
        goal,
        open_mask,
        k_steps=probe_k,
        return_history=False,
        capture_hidden_steps=candidate_steps,
    )
    trajectory = probe["trajectory_logits"]

    defects: List[torch.Tensor] = []
    energies: List[torch.Tensor] = []
    after_energies: List[torch.Tensor] = []
    residuals: List[torch.Tensor] = []
    eligibilities: List[torch.Tensor] = []
    f1_values: List[torch.Tensor] = []
    length_errors: List[torch.Tensor] = []
    degree_errors: List[torch.Tensor] = []
    component_counts: List[torch.Tensor] = []
    unreachable_fractions: List[torch.Tensor] = []
    goal_connected_values: List[torch.Tensor] = []
    usable_steps: List[int] = []

    for t in candidate_steps:
        if t + defect_h >= trajectory.shape[1] or t not in probe["hidden_captures"]:
            continue
        before = trajectory[:, t]
        after = trajectory[:, t + defect_h]
        e0 = cfc_energy_per_sample(
            before,
            labels,
            wall,
            start_mask,
            goal,
            open_mask,
            rank_weight=float(args.cfc_rank_energy_weight),
            decoder_weight=float(args.cfc_decoder_energy_weight),
        )
        e1 = cfc_energy_per_sample(
            after,
            labels,
            wall,
            start_mask,
            goal,
            open_mask,
            rank_weight=float(args.cfc_rank_energy_weight),
            decoder_weight=float(args.cfc_decoder_energy_weight),
        )
        pred0 = length_topk_decode(
            before,
            open_mask,
            start_mask,
            goal,
            wall,
            length_logit,
            length_residual_logits=length_residual_logits,
            residual_radius=int(args.length_residual_radius),
            length_scale=float(args.decode_length_scale),
            enforce_grid_parity=bool(args.decode_grid_parity),
        )
        pred1 = length_topk_decode(
            after,
            open_mask,
            start_mask,
            goal,
            wall,
            length_logit,
            length_residual_logits=length_residual_logits,
            residual_radius=int(args.length_residual_radius),
            length_scale=float(args.decode_length_scale),
            enforce_grid_parity=bool(args.decode_grid_parity),
        )
        s0 = per_sample_hard_decode_stats(pred0, labels, open_mask, start_mask, goal)
        s1 = per_sample_hard_decode_stats(pred1, labels, open_mask, start_mask, goal)
        residual = torch.maximum(s0["wrong_fraction"], s1["wrong_fraction"])
        components0 = per_sample_hard_component_stats(pred0, start_mask, goal, wall)
        unstable_exact = (s0["exact"] > 0.5) & (s1["exact"] < 0.5)
        near_frontier = (
            (s0["exact"] < 0.5)
            & (s0["f1"] >= float(args.cfc_min_f1))
            & (s0["wrong_fraction"] <= float(args.cfc_max_wrong_fraction))
            & (s0["length_rel_error"] <= float(args.cfc_max_length_rel_error))
            & (s0["degree_violation_rate"] <= float(args.cfc_max_degree_violation))
            & (components0["component_count"] <= float(args.cfc_max_components))
            & (components0["unreachable_fraction"] <= float(args.cfc_max_unreachable_fraction))
        )
        eligible = near_frontier | unstable_exact

        usable_steps.append(t)
        energies.append(e0)
        after_energies.append(e1)
        residuals.append(residual)
        eligibilities.append(eligible)
        f1_values.append(s0["f1"])
        length_errors.append(s0["length_rel_error"])
        degree_errors.append(s0["degree_violation_rate"])
        component_counts.append(components0["component_count"])
        unreachable_fractions.append(components0["unreachable_fraction"])
        goal_connected_values.append(components0["goal_connected"])
        defects.append(
            contraction_defect(
                e0,
                e1,
                h=defect_h,
                rho=float(args.cfc_rho),
                floor=float(args.cfc_energy_floor),
            )
        )

    if not defects:
        if was_training:
            model.train()
        return None

    defect_tensor = torch.stack(defects, dim=0)
    energy_tensor = torch.stack(energies, dim=0)
    after_tensor = torch.stack(after_energies, dim=0)
    residual_tensor = torch.stack(residuals, dim=0)
    eligible_tensor = torch.stack(eligibilities, dim=0)
    f1_tensor = torch.stack(f1_values, dim=0)
    length_tensor = torch.stack(length_errors, dim=0)
    degree_tensor = torch.stack(degree_errors, dim=0)
    component_tensor = torch.stack(component_counts, dim=0)
    unreachable_tensor = torch.stack(unreachable_fractions, dim=0)
    goal_connected_tensor = torch.stack(goal_connected_values, dim=0)

    selected_local, valid_sample = _select_cfc_candidate_baseline(
        args.cfc_selection_mode,
        defect_tensor,
        energy_tensor,
        eligible_tensor,
        residual_tensor,
        gamma=float(args.cfc_gamma),
        residual_bonus=float(args.cfc_residual_bonus),
    )
    if not bool(valid_sample.any().item()):
        if was_training:
            model.train()
        return None

    selected_times: List[int] = []
    selected_logits: List[torch.Tensor] = []
    selected_hidden: List[torch.Tensor] = []
    selected_e0: List[torch.Tensor] = []
    selected_e1: List[torch.Tensor] = []
    selected_defect: List[torch.Tensor] = []
    selected_residual: List[torch.Tensor] = []
    selected_f1: List[torch.Tensor] = []
    selected_length_error: List[torch.Tensor] = []
    selected_degree_error: List[torch.Tensor] = []
    selected_component_count: List[torch.Tensor] = []
    selected_unreachable_fraction: List[torch.Tensor] = []
    selected_goal_connected: List[torch.Tensor] = []
    batch_size = labels.shape[0]
    for b in range(batch_size):
        local_idx = int(selected_local[b].item())
        t = usable_steps[local_idx]
        selected_times.append(t)
        selected_logits.append(trajectory[b, t].detach())
        selected_hidden.append(probe["hidden_captures"][t][b].detach())
        selected_e0.append(energy_tensor[local_idx, b].detach())
        selected_e1.append(after_tensor[local_idx, b].detach())
        selected_defect.append(defect_tensor[local_idx, b].detach())
        selected_residual.append(residual_tensor[local_idx, b].detach())
        selected_f1.append(f1_tensor[local_idx, b].detach())
        selected_length_error.append(length_tensor[local_idx, b].detach())
        selected_degree_error.append(degree_tensor[local_idx, b].detach())
        selected_component_count.append(component_tensor[local_idx, b].detach())
        selected_unreachable_fraction.append(unreachable_tensor[local_idx, b].detach())
        selected_goal_connected.append(goal_connected_tensor[local_idx, b].detach())

    validf = valid_sample.float()
    residual = torch.stack(selected_residual)
    sample_weight = validf * (1.0 + float(args.cfc_failure_weight) * residual)
    if float(sample_weight.sum().item()) <= 0:
        if was_training:
            model.train()
        return None
    sample_weight = sample_weight / (sample_weight.sum() / validf.sum().clamp_min(1.0)).clamp_min(1e-6)

    final_pred = length_topk_decode(
        trajectory[:, -1],
        open_mask,
        start_mask,
        goal,
        wall,
        length_logit,
        length_residual_logits=length_residual_logits,
        residual_radius=int(args.length_residual_radius),
        length_scale=float(args.decode_length_scale),
        enforce_grid_parity=bool(args.decode_grid_parity),
    )
    final_stats = per_sample_hard_decode_stats(final_pred, labels, open_mask, start_mask, goal)

    if was_training:
        model.train()
    return {
        "initial_logits": torch.stack(selected_logits, dim=0),
        "initial_hidden": torch.stack(selected_hidden, dim=0),
        "energy_before": torch.stack(selected_e0),
        "probe_energy_after": torch.stack(selected_e1),
        "selected_defect": torch.stack(selected_defect),
        "sample_weight": sample_weight,
        "valid_sample": valid_sample,
        "selected_times": torch.tensor(selected_times, device=device, dtype=torch.float32),
        "selected_residual": residual,
        "selected_f1": torch.stack(selected_f1),
        "selected_length_error": torch.stack(selected_length_error),
        "selected_degree_error": torch.stack(selected_degree_error),
        "selected_component_count": torch.stack(selected_component_count),
        "selected_unreachable_fraction": torch.stack(selected_unreachable_fraction),
        "selected_goal_connected": torch.stack(selected_goal_connected),
        "probe_exact_rate": float(final_stats["exact"].mean().item()),
        "eligible_rate": float(eligible_tensor.float().mean().item()),
        "frontier_positive_rate": float((torch.stack(selected_defect) >= float(args.cfc_gamma)).float().mean().item()),
        "selection_mode_cfc": float(str(args.cfc_selection_mode) == "cfc"),
        "selection_mode_energy_hard": float(str(args.cfc_selection_mode) == "energy_hard"),
        "selection_mode_random": float(str(args.cfc_selection_mode) == "random"),
        "candidate_times": torch.tensor(usable_steps, device=device, dtype=torch.long),
        "candidate_logits": torch.stack([trajectory[:, t].detach() for t in usable_steps], dim=1),
        "candidate_hidden": torch.stack([probe["hidden_captures"][t].detach() for t in usable_steps], dim=1),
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


def _evaluation_predictions_to_host(predictions: Sequence[torch.Tensor]) -> torch.Tensor:
    """One batch-sized D2H copy, with K/decoder/example order kept intact."""
    return torch.stack(list(predictions), dim=0).cpu()


def _accumulate_evaluation_batch(
    args, model, batch, eval_ks, trajectory, context, out,
    length_logit, length_residual_logits, sums,
) -> None:
    """Keep the original reductions and metric order; batch only host transport.

    The reference branch in evaluate remains the old per-scalar/per-example
    implementation. This path does not combine CE reductions across examples or
    batches: each original ce.sum() is transported at its original precision.
    """
    labels = batch["path_labels"]
    wall, start, goal, open_mask = (
        batch["wall_mask"], batch["start_mask"], batch["goal_mask"], batch["open_mask"]
    )
    scalar_terms = {}
    predictions = []
    records = []
    diagnostic_keys = ("exact", "valid_path", "optimal_path", "path_f1", "topology_violations")
    for record_index, k in enumerate(eval_ks):
        logits = trajectory[:, k] if k < trajectory.shape[1] else trajectory[:, -1]
        parent_logits = distance_pred = None
        if k > 0 and out is not None and context is not None:
            hidden = out.get("hidden_captures", {}).get(int(k))
            if hidden is not None:
                heads = model.canonical_heads_from_hidden(hidden, context["cell_ctx"])
                parent_logits = heads.get("canonical_parent_logits")
                distance_pred = heads.get("canonical_distance_pred")
        pred = _decode(
            args, logits, open_mask, start, goal, wall,
            length_logit if k > 0 else None,
            length_residual_logits if k > 0 else None, parent_logits, distance_pred,
        )
        ce = per_sample_open_ce(logits, labels, open_mask)
        prefix = f"eval_k{k}_"
        scalar_keys = [(f"{record_index}:ce", prefix + "ce")]
        scalar_terms[scalar_keys[-1][0]] = ce.sum()
        if length_logit is not None and k > 0:
            open_count = open_mask.float().sum(dim=-1).clamp_min(1.0)
            target_count = (labels.float() * open_mask.float()).sum(dim=-1)
            pred_count = predicted_interior_count(
                length_logit, open_count, length_residual_logits,
                residual_radius=int(args.length_residual_radius),
            )
            pred_count = _clamp_predicted_count(pred_count, open_count)
            scalar_keys.append((f"{record_index}:length_count_mae", prefix + "length_count_mae"))
            scalar_terms[scalar_keys[-1][0]] = (pred_count - target_count).abs().sum()
        decoder_records = [(prefix, len(predictions), None)]
        predictions.append(pred)
        if k > 0 and length_logit is not None:
            length_pred = _decode(
                args, logits, open_mask, start, goal, wall,
                length_logit, length_residual_logits, None, None,
                mode_override="length_topk",
            )
            decoder_records.append((prefix + "length_", len(predictions), diagnostic_keys))
            predictions.append(length_pred)
        if k > 0 and parent_logits is not None and distance_pred is not None:
            parent_pred = _decode(
                args, logits, open_mask, start, goal, wall,
                length_logit, length_residual_logits, parent_logits, distance_pred,
                mode_override="canonical_parent",
            )
            decoder_records.append((prefix + "parent_", len(predictions), diagnostic_keys))
            predictions.append(parent_pred)
        records.append((scalar_keys, decoder_records))

    if not records:
        return
    # Two explicit transport boundaries per batch, independent of batch size,
    # number of evaluated horizons, and enabled decoder diagnostics.
    host_scalars = pack_host_scalars(scalar_terms)
    host_predictions = _evaluation_predictions_to_host(predictions)
    for scalar_keys, decoder_records in records:
        for packed_key, metric_key in scalar_keys:
            sums[metric_key] = sums.get(metric_key, 0.0) + host_scalars[packed_key]
        for prefix, prediction_index, metric_keys in decoder_records:
            for b in range(labels.shape[0]):
                metrics = evaluate_predicted_path(
                    batch["questions"][b], batch["answers"][b], host_predictions[prediction_index, b]
                )
                for key in metrics if metric_keys is None else metric_keys:
                    sums[prefix + key] = sums.get(prefix + key, 0.0) + float(metrics[key])


@torch.no_grad()
def evaluate(
    args,
    model: QwenConditionedMazeTRMCFCV5,
    loader: DataLoader,
    device: torch.device,
    eval_ks: Sequence[int],
) -> Dict[str, float]:
    model.eval()
    max_k = max(eval_ks) if eval_ks else 0
    sums: Dict[str, float] = {}
    count = 0
    capture_steps = sorted({int(k) for k in eval_ks if int(k) > 0})
    for batch in loader:
        batch = move_batch_to_device(
            batch,
            device,
            non_blocking=bool(device.type == "cuda" and not reference_execution()),
        )
        labels = batch["path_labels"].to(device)
        wall = batch["wall_mask"].to(device)
        start_mask = batch["start_mask"].to(device)
        goal = batch["goal_mask"].to(device)
        open_mask = batch["open_mask"].to(device)
        y0 = batch["y0"].to(device)
        batch_size = labels.shape[0]
        if max_k > 0:
            context = model.encode_context(
                batch["input_ids"].to(device), batch["attention_mask"].to(device), y0.shape[1]
            )
            out = model.forward_from_context(
                context,
                y0,
                wall,
                start_mask,
                goal,
                open_mask,
                k_steps=max_k,
                return_history=False,
                capture_hidden_steps=capture_steps,
            )
            trajectory = out["trajectory_logits"]
            length_logit = context.get("length_ratio_logit")
            length_residual_logits = context.get("length_residual_logits")
        else:
            context = None
            out = None
            trajectory = y0.clamp_min(1e-6).log().unsqueeze(1)
            length_logit = None
            length_residual_logits = None

        if not reference_execution():
            _accumulate_evaluation_batch(
                args, model, batch, eval_ks, trajectory, context, out,
                length_logit, length_residual_logits, sums,
            )
            count += batch_size
            continue

        for k in eval_ks:
            logits = trajectory[:, k] if k < trajectory.shape[1] else trajectory[:, -1]
            parent_logits = None
            distance_pred = None
            if k > 0 and out is not None and context is not None:
                hidden = out.get("hidden_captures", {}).get(int(k))
                if hidden is not None:
                    heads = model.canonical_heads_from_hidden(hidden, context["cell_ctx"])
                    parent_logits = heads.get("canonical_parent_logits")
                    distance_pred = heads.get("canonical_distance_pred")

            pred = _decode(
                args,
                logits,
                open_mask,
                start_mask,
                goal,
                wall,
                length_logit if k > 0 else None,
                length_residual_logits if k > 0 else None,
                parent_logits,
                distance_pred,
            )
            ce = per_sample_open_ce(logits, labels, open_mask)
            prefix = f"eval_k{k}_"
            sums[prefix + "ce"] = sums.get(prefix + "ce", 0.0) + float(ce.sum().item())
            if length_logit is not None and k > 0:
                open_count = open_mask.float().sum(dim=-1).clamp_min(1.0)
                target_count = (labels.float() * open_mask.float()).sum(dim=-1)
                pred_count = predicted_interior_count(
                    length_logit,
                    open_count,
                    length_residual_logits,
                    residual_radius=int(args.length_residual_radius),
                )
                pred_count = _clamp_predicted_count(pred_count, open_count)
                sums[prefix + "length_count_mae"] = sums.get(prefix + "length_count_mae", 0.0) + float((pred_count - target_count).abs().sum().item())

            for b in range(batch_size):
                metrics = evaluate_predicted_path(batch["questions"][b], batch["answers"][b], pred[b].cpu())
                for key, value in metrics.items():
                    sums[prefix + key] = sums.get(prefix + key, 0.0) + float(value)

            # Decoder-specific diagnostics. Checkpoint selection still uses the fixed
            # --decode_mode chosen on dev, never a per-example oracle.
            if k > 0 and length_logit is not None:
                length_pred = _decode(
                    args, logits, open_mask, start_mask, goal, wall,
                    length_logit, length_residual_logits, None, None,
                    mode_override="length_topk",
                )
                for b in range(batch_size):
                    metrics = evaluate_predicted_path(batch["questions"][b], batch["answers"][b], length_pred[b].cpu())
                    for key in ("exact", "valid_path", "optimal_path", "path_f1", "topology_violations"):
                        sums[prefix + "length_" + key] = sums.get(prefix + "length_" + key, 0.0) + float(metrics[key])
            if k > 0 and parent_logits is not None and distance_pred is not None:
                parent_pred = _decode(
                    args, logits, open_mask, start_mask, goal, wall,
                    length_logit, length_residual_logits, parent_logits, distance_pred,
                    mode_override="canonical_parent",
                )
                for b in range(batch_size):
                    metrics = evaluate_predicted_path(batch["questions"][b], batch["answers"][b], parent_pred[b].cpu())
                    for key in ("exact", "valid_path", "optimal_path", "path_f1", "topology_violations"):
                        sums[prefix + "parent_" + key] = sums.get(prefix + "parent_" + key, 0.0) + float(metrics[key])
        count += batch_size

    result = {key: value / max(count, 1) for key, value in sums.items()}
    for k in eval_ks:
        prefix = f"eval_k{k}_"
        exact = result.get(prefix + "exact", 0.0)
        valid = result.get(prefix + "valid_path", 0.0)
        optimal = result.get(prefix + "optimal_path", 0.0)
        f1 = result.get(prefix + "path_f1", 0.0)
        topo = result.get(prefix + "topology_violations", 1e3)
        result[prefix + "exact_selection_score"] = 100.0 * exact + 10.0 * valid + 2.0 * optimal + f1 - 0.0005 * topo
        result[prefix + "valid_selection_score"] = 100.0 * valid + 10.0 * optimal + f1 - 0.001 * topo
    model.train()
    return result


def _decoder_metric(metrics: Dict[str, float], prefix: str, decoder: str, key: str, default_decode: str) -> float:
    decoder = str(decoder).lower()
    if decoder == "length_topk":
        return float(metrics.get(prefix + "length_" + key, metrics.get(prefix + key, 0.0) if default_decode == "length_topk" else 0.0))
    if decoder == "canonical_parent":
        return float(metrics.get(prefix + "parent_" + key, metrics.get(prefix + key, 0.0) if default_decode == "canonical_parent" else 0.0))
    return float(metrics.get(prefix + key, 0.0))


def _write_selection_metadata(root: Path, decoder: str, k: int, score_tuple: Tuple[float, ...], kind: str) -> None:
    payload = {
        "kind": str(kind),
        "decoder": str(decoder),
        "k": int(k),
        "score_tuple": [float(x) for x in score_tuple],
    }
    (root / "selection.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_checkpoint(
    model,
    optimizer,
    scheduler,
    args,
    global_step: int,
    output_dir: str,
    tag: str,
) -> Path:
    root = Path(output_dir) / f"checkpoint-{tag}"
    root.mkdir(parents=True, exist_ok=True)
    # Adapter weights and Qwen LoRA are stored by their native lightweight savers
    # below.  Avoid serializing the frozen 8B base model into trainer_state.pt.
    torch.save({
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": int(global_step),
        "args": vars(args),
    }, root / "trainer_state.pt")
    model.save_adapter(str(root))
    if model.qwen is not None and hasattr(model.qwen, "save_pretrained"):
        model.qwen.save_pretrained(str(root / "qwen_adapter"))
    with (root / "args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2)
    return root


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--train_jsonl", required=True)
    parser.add_argument("--val_jsonl", required=True)
    parser.add_argument("--test_jsonl", default="")
    parser.add_argument("--teacher_jsonl", default="")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--init_checkpoint", default="")
    parser.add_argument("--resume_optimizer", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=12000, help="Number of new optimizer updates.")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_eval_samples", type=int, default=0)
    parser.add_argument("--max_test_samples", type=int, default=0)
    parser.add_argument("--require_protocol_check", type=int, default=1)
    parser.add_argument("--min_train_rows", type=int, default=7000)
    parser.add_argument("--expected_train_rows", type=int, default=7200)
    parser.add_argument("--expected_dev_rows", type=int, default=100)
    parser.add_argument("--allow_val_test_same", type=int, default=0)

    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--adapter_layers", type=int, default=2)
    parser.add_argument("--adapter_heads", type=int, default=4)
    parser.add_argument("--adapter_dropout", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--delta_init_std", type=float, default=0.0)
    parser.add_argument("--delta_clip", type=float, default=2.0)
    parser.add_argument("--center_logits", type=int, default=0)
    parser.add_argument("--logit_clip", type=float, default=0.0)
    parser.add_argument("--use_local_message_passing", type=int, default=1)
    parser.add_argument("--use_length_head", type=int, default=1)
    parser.add_argument("--symbol_mode", default="semantic")
    parser.add_argument("--use_maze_diagnostics", type=int, default=1)
    parser.add_argument("--open_path_prior", type=float, default=0.20)

    parser.add_argument("--clean_k_schedule", default="1,2;2,4;4,8;8,16;8,16")
    parser.add_argument("--corrupt_k_schedule", default="1,2;2,4;4,8;4,8;4,8")
    parser.add_argument("--self_k_schedule", default="1,2;2,4;4,8;8,16;8,16")
    parser.add_argument("--k_stage_steps", type=int, default=1000)
    parser.add_argument("--eval_k", default="0,1,2,4,8,16,32,64,128")

    parser.add_argument("--final_ce_weight_clean", type=float, default=1.0)
    parser.add_argument("--final_ce_weight_corrupt", type=float, default=0.6)
    parser.add_argument("--final_ce_weight_self", type=float, default=0.9)
    parser.add_argument("--deep_ce_weight_clean", type=float, default=0.5)
    parser.add_argument("--deep_ce_weight_corrupt", type=float, default=0.25)
    parser.add_argument("--deep_ce_weight_self", type=float, default=0.4)
    parser.add_argument("--deep_gamma_clean", type=float, default=2.0)
    parser.add_argument("--deep_gamma_corrupt", type=float, default=0.0)
    parser.add_argument("--deep_gamma_self", type=float, default=1.0)
    parser.add_argument("--improvement_ce_weight_clean", type=float, default=0.08)
    parser.add_argument("--improvement_ce_weight_corrupt", type=float, default=0.02)
    parser.add_argument("--improvement_ce_weight_self", type=float, default=0.06)
    parser.add_argument("--improve_gamma_clean", type=float, default=2.0)
    parser.add_argument("--improve_gamma_corrupt", type=float, default=0.0)
    parser.add_argument("--improve_gamma_self", type=float, default=1.0)
    parser.add_argument("--improve_start_frac_clean", type=float, default=0.5)
    parser.add_argument("--improve_start_frac_corrupt", type=float, default=0.0)
    parser.add_argument("--improve_start_frac_self", type=float, default=0.25)
    parser.add_argument("--improvement_margin", type=float, default=0.0)

    # Keep the successful 15% objective intact.
    parser.add_argument("--dice_weight", type=float, default=0.45)
    parser.add_argument("--length_density_weight", type=float, default=0.20)
    parser.add_argument("--degree_weight", type=float, default=0.12)
    parser.add_argument("--endpoint_weight", type=float, default=0.10)
    parser.add_argument("--edge_weight", type=float, default=0.30)
    parser.add_argument("--branch_weight", type=float, default=0.18)
    parser.add_argument("--dead_weight", type=float, default=0.08)
    parser.add_argument("--wall_weight", type=float, default=0.05)
    parser.add_argument("--topology_deep_weight", type=float, default=0.04)
    parser.add_argument("--length_head_weight", type=float, default=0.25, help="Legacy ratio-MSE retained to reproduce the 15%% core.")
    parser.add_argument("--length_count_weight", type=float, default=0.005)
    parser.add_argument("--length_count_start_step", type=int, default=3000)
    parser.add_argument("--length_count_ramp_steps", type=int, default=2000)
    parser.add_argument("--length_count_beta", type=float, default=1.0)
    parser.add_argument("--use_length_residual_head", type=int, default=0)
    parser.add_argument("--length_residual_radius", type=int, default=16)
    parser.add_argument("--length_residual_weight", type=float, default=0.0)
    parser.add_argument("--length_residual_start_step", type=int, default=1000)
    parser.add_argument("--length_residual_ramp_steps", type=int, default=1000)
    parser.add_argument("--length_residual_label_smoothing", type=float, default=0.01)
    parser.add_argument("--topk_boundary_weight", type=float, default=0.02)
    parser.add_argument("--topk_boundary_start_step", type=int, default=4000)
    parser.add_argument("--topk_boundary_ramp_steps", type=int, default=2000)
    parser.add_argument("--decoder_aligned_weight", type=float, default=0.04)
    parser.add_argument("--decoder_aligned_start_step", type=int, default=3000)
    parser.add_argument("--decoder_aligned_ramp_steps", type=int, default=2000)
    parser.add_argument("--decoder_topk_temperature", type=float, default=0.20)
    parser.add_argument("--decoder_tail_fraction", type=float, default=0.10)
    parser.add_argument("--decoder_worst_edge_target", type=float, default=0.80)
    parser.add_argument("--topk_boundary_margin", type=float, default=0.35)
    parser.add_argument("--topk_boundary_temperature", type=float, default=0.20)

    # Global path connectivity and dense canonical process supervision.  The
    # canonical targets are generated offline/at dataset load time; formal
    # inference never runs BFS or a shortest-path solver.
    parser.add_argument("--connectivity_goal_weight", type=float, default=0.05)
    parser.add_argument("--connectivity_component_weight", type=float, default=0.08)
    parser.add_argument("--connectivity_gold_weight", type=float, default=0.03)
    parser.add_argument("--connectivity_start_step", type=int, default=500)
    parser.add_argument("--connectivity_ramp_steps", type=int, default=1500)
    parser.add_argument("--connectivity_temperature", type=float, default=0.15)
    parser.add_argument("--connectivity_steps", type=int, default=160)

    parser.add_argument("--use_canonical_targets", type=int, default=1)
    parser.add_argument("--verify_canonical_reference", type=int, default=0)
    parser.add_argument("--canonical_relabel_answer", type=int, default=1)
    parser.add_argument("--canonical_teacher_aug0_only", type=int, default=1)
    parser.add_argument("--canonical_order", default="DLRU")
    parser.add_argument("--use_canonical_heads", type=int, default=1)
    parser.add_argument("--canonical_parent_weight", type=float, default=0.05)
    parser.add_argument("--canonical_path_parent_weight", type=float, default=0.08)
    parser.add_argument("--canonical_distance_weight", type=float, default=0.03)
    parser.add_argument("--canonical_consistency_weight", type=float, default=0.01)
    parser.add_argument("--canonical_start_step", type=int, default=0)
    parser.add_argument("--canonical_ramp_steps", type=int, default=1500)
    parser.add_argument("--canonical_path_parent_boost", type=float, default=1.0)
    parser.add_argument("--canonical_distance_max", type=float, default=256.0)
    parser.add_argument("--canonical_decode_parent_weight", type=float, default=1.0)
    parser.add_argument("--canonical_decode_distance_weight", type=float, default=0.35)
    parser.add_argument("--canonical_decode_max_steps", type=int, default=256)

    parser.add_argument("--teacher_kl_weight", type=float, default=0.005)
    parser.add_argument("--teacher_kl_start_step", type=int, default=3000)
    parser.add_argument("--teacher_kl_warmup_steps", type=int, default=2000)
    parser.add_argument("--teacher_temperature", type=float, default=4.0)
    parser.add_argument("--teacher_modes", default="clean")
    parser.add_argument("--teacher_align_max_steps", type=int, default=4)
    parser.add_argument("--teacher_early_gamma", type=float, default=1.0)
    parser.add_argument("--strict_teacher_cache", type=int, default=1)
    parser.add_argument("--allow_prefix_teacher", type=int, default=0)
    parser.add_argument("--prefix_teacher_steps", type=int, default=8)

    parser.add_argument("--start_clean_prob", type=float, default=0.45)
    parser.add_argument("--start_corrupt_prob", type=float, default=0.35)
    parser.add_argument("--start_self_prob", type=float, default=0.20)
    parser.add_argument("--corrupt_start_step", type=int, default=100)
    parser.add_argument("--self_condition_start_step", type=int, default=1500)
    parser.add_argument("--corrupt_mask_prob_min", type=float, default=0.25)
    parser.add_argument("--corrupt_mask_prob_max", type=float, default=0.70)
    parser.add_argument("--corrupt_flip_prob_min", type=float, default=0.02)
    parser.add_argument("--corrupt_flip_prob_max", type=float, default=0.08)
    parser.add_argument("--corrupt_confidence", type=float, default=0.90)
    parser.add_argument("--corrupt_bridge_prob", type=float, default=0.50)
    parser.add_argument("--bridge_keep_prob_min", type=float, default=0.05)
    parser.add_argument("--bridge_keep_prob_max", type=float, default=0.20)
    parser.add_argument("--bridge_false_path_prob_min", type=float, default=0.00)
    parser.add_argument("--bridge_false_path_prob_max", type=float, default=0.03)
    parser.add_argument("--self_condition_k_choices", default="1,2,4,8")
    parser.add_argument("--self_filter_density_min", type=float, default=0.04)
    parser.add_argument("--self_filter_density_max", type=float, default=0.35)
    parser.add_argument("--self_filter_entropy_min", type=float, default=0.05)
    parser.add_argument("--self_filter_entropy_max", type=float, default=1.50)
    parser.add_argument("--self_filter_max_prob_max", type=float, default=0.995)
    parser.add_argument("--self_filter_degree_err_min", type=float, default=0.0)
    parser.add_argument("--self_filter_degree_err_max", type=float, default=1.50)
    parser.add_argument("--self_select_prefer_late", type=int, default=0)
    parser.add_argument("--self_fallback_mode", default="clean")
    parser.add_argument("--self_accept_best_fallback", type=int, default=1)
    parser.add_argument("--self_blend_clean_alpha", type=float, default=0.10)

    parser.add_argument("--cfc_enabled", type=int, default=1)
    parser.add_argument(
        "--matched_fixed_override",
        type=int,
        default=0,
        help="Run the same scheduled probe/auxiliary update as CFC, but draw the answer state from the fixed clean/corrupt/self mixture.",
    )
    parser.add_argument("--cfc_selection_mode", choices=("cfc", "energy_hard", "random"), default="cfc")
    parser.add_argument("--cfc_start_step", type=int, default=8000)
    parser.add_argument("--cfc_prob_start", type=float, default=0.03)
    parser.add_argument("--cfc_prob_end", type=float, default=0.08)
    parser.add_argument("--cfc_ramp_steps", type=int, default=1500)
    parser.add_argument("--cfc_candidate_steps", default="2,4,8,12,16")
    parser.add_argument("--cfc_probe_k", type=int, default=20)
    parser.add_argument("--cfc_defect_h", type=int, default=4)
    parser.add_argument("--cfc_rho", type=float, default=0.97)
    parser.add_argument("--cfc_gamma", type=float, default=0.0)
    parser.add_argument("--cfc_energy_floor", type=float, default=0.10)
    parser.add_argument("--cfc_defect_weight", type=float, default=0.02)
    parser.add_argument("--cfc_failure_weight", type=float, default=1.0)
    parser.add_argument("--cfc_residual_bonus", type=float, default=0.02)
    parser.add_argument("--cfc_rank_energy_weight", type=float, default=0.04)
    parser.add_argument("--cfc_decoder_energy_weight", type=float, default=0.10)
    parser.add_argument("--cfc_min_f1", type=float, default=0.90)
    parser.add_argument("--cfc_max_wrong_fraction", type=float, default=0.15)
    parser.add_argument("--cfc_max_length_rel_error", type=float, default=0.06)
    parser.add_argument("--cfc_max_degree_violation", type=float, default=0.15)
    parser.add_argument("--cfc_max_components", type=float, default=3.0)
    parser.add_argument("--cfc_max_unreachable_fraction", type=float, default=0.20)
    parser.add_argument("--cfc_train_h", type=int, default=8)
    parser.add_argument("--cfc_rebound_weight", type=float, default=0.01)
    parser.add_argument("--cfc_rebound_margin", type=float, default=0.0)
    parser.add_argument("--cfc_final_ce_weight", type=float, default=1.0)
    parser.add_argument("--cfc_deep_ce_weight", type=float, default=0.25)

    parser.add_argument("--decode_mode", default="length_topk", choices=["threshold", "length_topk", "hybrid", "canonical_parent"])
    parser.add_argument("--decode_threshold", type=float, default=0.35)
    parser.add_argument("--decode_length_scale", type=float, default=1.0)
    parser.add_argument("--decode_grid_parity", type=int, default=0)
    parser.add_argument("--best_eval_k", type=int, default=16)
    parser.add_argument("--selection_ks", default="16,32")
    parser.add_argument("--selection_decoders", default="length_topk,canonical_parent")
    parser.add_argument("--early_stop_patience", type=int, default=12, help="Number of evaluations without dev exact improvement; 0 disables.")
    parser.add_argument("--early_stop_min_step", type=int, default=6000)
    parser.add_argument("--save_best", type=int, default=1)

    parser.add_argument("--adapter_lr", type=float, default=1e-4)
    parser.add_argument("--lora_lr", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--adapter_max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lora_max_grad_norm", type=float, default=1.0)
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--eval_test", type=int, default=0)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", type=int, default=1)
    parser.add_argument(
        "--final_only_fast_path",
        type=int,
        choices=(0, 1),
        default=0,
        help="Skip only zero-weight final-only bookkeeping; K-step BPTT is unchanged.",
    )
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")



def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _maze_loader_settings(device: torch.device) -> Dict[str, Any]:
    """Resolve execution-only loader knobs without touching sample semantics."""

    reference = reference_execution()
    if reference:
        return {
            "reference": True,
            "train_num_workers": 0,
            "eval_num_workers": 0,
            "pin_memory": False,
            "eval_persistent_workers": False,
            "eval_prefetch_factor": None,
            "train_lookahead_batches": 0,
            "non_blocking_h2d": False,
            "cache_static": False,
            "cache_tokenization": False,
        }
    cuda = device.type == "cuda"
    return {
        "reference": False,
        # Keep the original main-process RandomSampler/global torch RNG.  A
        # multi-worker train loader can duplicate a stateful dataset RNG and
        # move epoch-boundary RNG consumption, so it is not used formally.
        "train_num_workers": 0,
        # Never fork a DataLoader process while the strict-order training
        # lookahead thread exists.  Forking a multithreaded Python process can
        # deadlock, and an ambient worker-count knob must not change the path
        # covered by the equivalence gate.
        "eval_num_workers": 0,
        "pin_memory": cuda,
        "eval_persistent_workers": False,
        "eval_prefetch_factor": None,
        "train_lookahead_batches": 1,
        "train_prefetch_constraint": "single-thread strict-next-order",
        "eval_collator_isolated": True,
        "lookahead_synchronized_before_eval": True,
        "fork_workers_while_lookahead_active": False,
        "non_blocking_h2d": cuda,
        "cache_static": True,
        "cache_tokenization": True,
    }


def _loader_kwargs(settings: Mapping[str, Any], *, train: bool) -> Dict[str, Any]:
    workers = int(settings["train_num_workers"] if train else settings["eval_num_workers"])
    kwargs: Dict[str, Any] = {
        "num_workers": workers,
        "pin_memory": bool(settings["pin_memory"]),
    }
    if workers > 0:
        kwargs.update(
            {
                "persistent_workers": bool(settings["eval_persistent_workers"]),
                "prefetch_factor": int(settings["eval_prefetch_factor"]),
            }
        )
    return kwargs


def _count_jsonl_rows(path: str) -> int:
    with open(path, "r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _validate_protocol(args) -> Dict[str, int]:
    train_rows = _count_jsonl_rows(args.train_jsonl)
    dev_rows = _count_jsonl_rows(args.val_jsonl)
    test_rows = _count_jsonl_rows(args.test_jsonl) if str(args.test_jsonl).strip() else 0
    same_eval = False
    if str(args.test_jsonl).strip():
        same_eval = Path(args.val_jsonl).resolve() == Path(args.test_jsonl).resolve()
    report = {
        "train_rows": train_rows,
        "dev_rows": dev_rows,
        "test_rows": test_rows,
        "val_test_same": int(same_eval),
    }
    if bool(args.require_protocol_check):
        if int(args.expected_train_rows) > 0 and train_rows != int(args.expected_train_rows):
            raise RuntimeError(
                f"Training JSONL has {train_rows} rows; expected {args.expected_train_rows}. "
                "Use the matched train900 D4x8 protocol. Set --expected_train_rows 0 only for a documented ablation."
            )
        if train_rows < int(args.min_train_rows):
            raise RuntimeError(
                f"Training JSONL has {train_rows} rows, below min_train_rows={args.min_train_rows}. "
                "The 15% baseline used the explicit train900 D4-expanded 7,200-row protocol. "
                "Use maze_train900_d4x8.jsonl or disable --require_protocol_check only for debugging."
            )
        if int(args.expected_dev_rows) > 0 and dev_rows != int(args.expected_dev_rows):
            raise RuntimeError(
                f"Dev JSONL has {dev_rows} rows; expected {args.expected_dev_rows}. "
                "Use maze_dev100.jsonl for checkpoint/horizon selection."
            )
        if same_eval and not bool(args.allow_val_test_same):
            raise RuntimeError(
                "val_jsonl and test_jsonl resolve to the same file. This leaks the formal test set into "
                "checkpoint selection. Use dev100 for validation and test1000 only after locking the run."
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MVP36 Maze CFC-v5 exact-repair trainer")
    _add_arguments(parser)
    args = parser.parse_args()
    final_only_fast_path = _validate_final_only_fast_path(args)
    capture_raw = str(os.environ.get("FIG1_EQUIVALENCE_CAPTURE_DIR", "")).strip()
    equivalence_capture_dir = Path(capture_raw).expanduser() if capture_raw else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2)
    metrics_path = output_dir / "metrics.jsonl"

    _set_seed(int(args.seed))
    protocol_report = _validate_protocol(args)
    print(json.dumps({
        "event": "protocol_check",
        "execution_mode": "final_only_fast_path" if final_only_fast_path else "reference",
        "final_only_fast_path": final_only_fast_path,
        **protocol_report,
    }, ensure_ascii=False))
    rng = random.Random(int(args.seed))
    # Reuse the proven MVP36 state generators and loss schedules.
    from .train_qtrm_maze import (
        build_mode_loss_plan, effective_teacher_weight, maybe_corrupt_start,
        select_self_conditioned_start, teacher_enabled_for_mode, teacher_plan_for_mode,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader_settings = _maze_loader_settings(device)

    tokenizer, qwen = _load_qwen_and_lora(args)
    if tokenizer is None:
        raise RuntimeError("A real tokenizer/model_name is required for training; use unit tests for qwen=None smoke checks.")
    from qtrm_backbone_compat import (
        infer_lm_hidden_size,
        update_runtime_parameter_counts,
        write_runtime_manifest,
    )

    hidden_size = 4096 if qwen is None else infer_lm_hidden_size(qwen)
    requested_targets = [
        item.strip() for item in str(args.lora_target_modules).split(",") if item.strip()
    ]
    selected_targets = sorted(
        set().union(
            *(set(config.target_modules or []) for config in getattr(qwen, "peft_config", {}).values())
        )
    )
    write_runtime_manifest(
        str(output_dir),
        model_name=str(args.model_name),
        model=qwen,
        requested_targets=requested_targets,
        selected_targets=selected_targets,
        task="maze_cfc_v5",
    )
    config = MazeQTRMCFCV5Config(
        hidden_dim=int(args.hidden_dim),
        qwen_hidden_size=hidden_size,
        num_layers=int(args.adapter_layers),
        num_heads=int(args.adapter_heads),
        dropout=float(args.adapter_dropout),
        beta=float(args.beta),
        symbol_mode=str(args.symbol_mode),
        use_maze_diagnostics=bool(args.use_maze_diagnostics),
        delta_init_std=float(args.delta_init_std),
        delta_clip=float(args.delta_clip),
        use_local_message_passing=bool(args.use_local_message_passing),
        use_length_head=bool(args.use_length_head),
        center_logits=bool(args.center_logits),
        logit_clip=float(args.logit_clip),
        use_length_residual_head=bool(args.use_length_residual_head),
        length_residual_radius=int(args.length_residual_radius),
        use_canonical_heads=bool(args.use_canonical_heads),
        canonical_parent_classes=5,
        canonical_distance_max=float(args.canonical_distance_max),
    )
    model = QwenConditionedMazeTRMCFCV5(qwen, config).to(device)
    update_runtime_parameter_counts(str(output_dir), model)
    runtime_path = output_dir / "backbone_runtime_manifest.json"
    maze_audit = execution_audit(task="maze", pipeline=loader_settings)
    maze_audit.update({
        "objective_execution_mode": "final_only_fast_path" if final_only_fast_path else "reference",
        "final_only_fast_path": final_only_fast_path,
    })
    update_json_audit(runtime_path, maze_audit)
    load_info = _load_checkpoint_weights(model, args.init_checkpoint)
    resume_step = int(load_info.get("resume_step", 0))

    train_ds = MazeJSONLDataset(
        args.train_jsonl,
        split="train",
        teacher_jsonl=args.teacher_jsonl or None,
        train_aug=False,
        seed=int(args.seed),
        strict_teacher_cache=bool(args.strict_teacher_cache),
        allow_prefix_teacher=bool(args.allow_prefix_teacher),
        prefix_teacher_steps=int(args.prefix_teacher_steps),
        open_path_prior=float(args.open_path_prior),
        use_canonical_targets=bool(args.use_canonical_targets),
        canonical_order=str(args.canonical_order),
        verify_canonical_reference=bool(args.verify_canonical_reference),
        canonical_relabel_answer=bool(args.canonical_relabel_answer),
        canonical_teacher_aug0_only=bool(args.canonical_teacher_aug0_only),
        cache_static=bool(loader_settings["cache_static"]),
    )
    val_ds = MazeJSONLDataset(
        args.val_jsonl,
        split="dev",
        teacher_jsonl=None,
        train_aug=False,
        seed=int(args.seed) + 1,
        open_path_prior=float(args.open_path_prior),
        use_canonical_targets=bool(args.use_canonical_targets),
        canonical_order=str(args.canonical_order),
        verify_canonical_reference=bool(args.verify_canonical_reference),
        canonical_relabel_answer=bool(args.canonical_relabel_answer),
        canonical_teacher_aug0_only=bool(args.canonical_teacher_aug0_only),
        cache_static=bool(loader_settings["cache_static"]),
    )
    test_ds = None
    if str(args.test_jsonl).strip():
        test_ds = MazeJSONLDataset(
            args.test_jsonl,
            split="test",
            teacher_jsonl=None,
            train_aug=False,
            seed=int(args.seed) + 2,
            open_path_prior=float(args.open_path_prior),
            use_canonical_targets=bool(args.use_canonical_targets),
            canonical_order=str(args.canonical_order),
            verify_canonical_reference=bool(args.verify_canonical_reference),
            cache_static=bool(loader_settings["cache_static"]),
        )
    if int(args.max_train_samples) > 0:
        train_ds.items = train_ds.items[: int(args.max_train_samples)]
    if int(args.max_eval_samples) > 0:
        val_ds.items = val_ds.items[: int(args.max_eval_samples)]
    if test_ds is not None and int(args.max_test_samples) > 0:
        test_ds.items = test_ds.items[: int(args.max_test_samples)]

    train_collator = MazeCollator(
        tokenizer,
        max_length=int(args.max_length),
        cache_tokenization=bool(loader_settings["cache_tokenization"]),
    )
    # Keep evaluation caches isolated from the asynchronously populated train
    # cache.  Tokenization is deterministic, so this changes no examples or
    # labels while eliminating shared mutable collator state.
    val_collator = MazeCollator(
        tokenizer,
        max_length=int(args.max_length),
        cache_tokenization=bool(loader_settings["cache_tokenization"]),
    )
    test_collator = MazeCollator(
        tokenizer,
        max_length=int(args.max_length),
        cache_tokenization=bool(loader_settings["cache_tokenization"]),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        collate_fn=train_collator,
        **_loader_kwargs(loader_settings, train=True),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.eval_batch_size),
        shuffle=False,
        collate_fn=val_collator,
        **_loader_kwargs(loader_settings, train=False),
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=int(args.eval_batch_size),
            shuffle=False,
            collate_fn=test_collator,
            **_loader_kwargs(loader_settings, train=False),
        )
        if test_ds
        else None
    )
    train_iter = (
        OneBatchLookahead(iter(train_loader))
        if int(loader_settings["train_lookahead_batches"]) == 1
        else iter(train_loader)
    )

    adapter_params, lora_params = _param_groups(model)
    optimizer = torch.optim.AdamW([
        {"params": adapter_params, "lr": float(args.adapter_lr), "weight_decay": float(args.weight_decay)},
        {"params": lora_params, "lr": float(args.lora_lr), "weight_decay": float(args.weight_decay)},
    ])
    from transformers import get_cosine_schedule_with_warmup
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_steps),
        num_training_steps=max(int(args.max_steps), 1),
    )
    if bool(args.resume_optimizer) and load_info.get("trainer_payload"):
        payload = load_info["trainer_payload"]
        try:
            optimizer.load_state_dict(payload["optimizer"])
            scheduler.load_state_dict(payload["scheduler"])
            print(json.dumps({"event": "resume_optimizer", "status": "loaded"}))
        except Exception as exc:
            print(json.dumps({"event": "resume_optimizer", "status": "skipped", "error": str(exc)}))

    schedules = {
        "clean": parse_k_schedule(args.clean_k_schedule),
        "corrupt": parse_k_schedule(args.corrupt_k_schedule),
        "self": parse_k_schedule(args.self_k_schedule),
    }
    eval_ks = _parse_ints(args.eval_k)
    selection_ks = [k for k in _parse_ints(args.selection_ks) if k in eval_ks]
    if not selection_ks:
        selection_ks = [int(args.best_eval_k)]
    selection_decoders = [x.strip().lower() for x in str(args.selection_decoders).split(",") if x.strip()]
    selection_decoders = [x for x in selection_decoders if x in {"length_topk", "canonical_parent", "threshold"}]
    if not selection_decoders:
        selection_decoders = [str(args.decode_mode).lower()]
    best_exact_by_k: Dict[Tuple[str, int], Tuple[float, ...]] = {}
    best_valid_by_k: Dict[Tuple[str, int], Tuple[float, ...]] = {}
    best_global_exact: Optional[Tuple[float, ...]] = None
    best_global_valid: Optional[Tuple[float, ...]] = None
    evals_without_improve = 0
    stop_requested = False
    update_step = 0
    running: Dict[str, float] = {}
    running_count: Dict[str, int] = {}
    deferred_running = DeferredScalarAccumulator()
    resume_args = (
        load_info.get("trainer_payload", {}).get("args", {})
        if bool(args.resume_optimizer) and isinstance(load_info.get("trainer_payload"), dict)
        else {}
    )
    input_hash = RollingInputHash(
        str(resume_args.get("input_rolling_sha256", "")),
        int(resume_args.get("input_batches_hashed", 0)),
    )
    update_json_audit(runtime_path, {**maze_audit, **input_hash.evidence()})
    validate_finite_training_state(model.parameters(), optimizer, step=resume_step, context="maze initialization/resume")
    numerical_norm_fallback_groups = 0
    model.train()

    while update_step < int(args.max_steps):
        optimizer.zero_grad(set_to_none=True)
        loss_finiteness = LossFiniteAccumulator()
        capture_effective_loss = 0.0
        capture_final_logits: Optional[torch.Tensor] = None
        capture_final_hidden: Optional[torch.Tensor] = None
        for _micro in range(int(args.grad_accum)):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = (
                    OneBatchLookahead(iter(train_loader))
                    if int(loader_settings["train_lookahead_batches"]) == 1
                    else iter(train_loader)
                )
                batch = next(train_iter)

            input_hash.update(
                sample_ids=batch["sample_ids"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["path_labels"],
            )
            args.input_rolling_sha256 = input_hash.hexdigest
            args.input_batches_hashed = input_hash.batches
            args.input_hash_schema = input_hash.schema
            batch = move_batch_to_device(
                batch,
                device,
                non_blocking=bool(loader_settings["non_blocking_h2d"]),
            )

            curator_enabled = bool(args.cfc_enabled) or bool(args.matched_fixed_override)
            cfc_prob = _scheduled_probability(
                update_step,
                int(args.cfc_start_step),
                float(args.cfc_prob_start),
                float(args.cfc_prob_end),
                int(args.cfc_ramp_steps),
            ) if curator_enabled else 0.0
            requested_auxiliary = rng.random() < cfc_prob
            cfc_state = _trajectory_cfc_start(args, model, batch, device) if requested_auxiliary else None
            auxiliary_update = requested_auxiliary and cfc_state is not None
            fixed_auxiliary = auxiliary_update and bool(args.matched_fixed_override)
            if auxiliary_update:
                k_steps = int(args.cfc_train_h)
                if fixed_auxiliary:
                    fixed_source = _base_mode(args, update_step, rng)
                    mode = "fixed_aux"
                    objective_mode = fixed_source
                    initial_logits = None
                    initial_hidden = None
                    self_stats = {
                        "fixed_aux_clean_fraction": float(fixed_source == "clean"),
                        "fixed_aux_corrupt_fraction": float(fixed_source == "corrupt"),
                        "fixed_aux_self_fraction": float(fixed_source == "self"),
                    }
                    if fixed_source == "clean":
                        y0 = batch["y0"].to(device)
                    elif fixed_source == "corrupt":
                        generator = torch.Generator(device=device)
                        generator.manual_seed(
                            int(args.seed) + resume_step + update_step * int(args.grad_accum) + _micro
                        )
                        y0, _, corrupt_stats = maybe_corrupt_start(args, batch, device, generator)
                        self_stats.update(corrupt_stats)
                    else:
                        candidate_count = int(cfc_state["candidate_times"].numel())
                        candidate_idx = rng.randrange(candidate_count)
                        y0 = batch["y0"].to(device)
                        initial_logits = cfc_state["candidate_logits"][:, candidate_idx]
                        initial_hidden = cfc_state["candidate_hidden"][:, candidate_idx]
                        self_stats["fixed_aux_self_step_mean"] = float(
                            cfc_state["candidate_times"][candidate_idx].item()
                        )
                    # Reuse the probe-derived per-sample weights so the control
                    # changes the selected answer state, not batch weighting.
                    sample_weights = cfc_state["sample_weight"]
                else:
                    mode = "cfc"
                    objective_mode = "cfc"
                    y0 = batch["y0"].to(device)
                    initial_logits = cfc_state["initial_logits"]
                    initial_hidden = cfc_state["initial_hidden"]
                    sample_weights = cfc_state["sample_weight"]
                    self_stats = {}
                plan = {
                    "final_ce_weight": float(args.cfc_final_ce_weight),
                    "deep_ce_weight": float(args.cfc_deep_ce_weight),
                    "deep_step_weights": late_power_weights(k_steps, 1.0, 0.0),
                    "improvement_ce_weight": 0.05,
                    "improvement_step_weights": late_power_weights(max(k_steps - 1, 1), 1.0, 0.0),
                }
            else:
                mode = _base_mode(args, update_step, rng)
                objective_mode = mode
                initial_logits = None
                initial_hidden = None
                sample_weights = None
                if mode == "clean":
                    y0 = batch["y0"].to(device)
                    self_stats = {}
                elif mode == "corrupt":
                    generator = torch.Generator(device=device)
                    generator.manual_seed(int(args.seed) + resume_step + update_step * int(args.grad_accum) + _micro)
                    y0, _, self_stats = maybe_corrupt_start(args, batch, device, generator)
                else:
                    y0, self_stats = select_self_conditioned_start(args, model, batch, device, rng)
                k_steps = stage_choice(schedules[mode], update_step, int(args.k_stage_steps), rng)
                plan = build_mode_loss_plan(args, mode, k_steps)

            labels = batch["path_labels"].to(device)
            wall = batch["wall_mask"].to(device)
            start = batch["start_mask"].to(device)
            goal = batch["goal_mask"].to(device)
            open_mask = batch["open_mask"].to(device)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda" and bool(args.bf16)),
            ):
                out = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    y0,
                    wall,
                    start,
                    goal,
                    open_mask,
                    k_steps=k_steps,
                    return_history=not final_only_fast_path,
                    initial_hidden=initial_hidden,
                    initial_logits=initial_logits,
                    final_only_fast_path=final_only_fast_path,
                )
                logits = out["logits"]
                if equivalence_capture_dir is not None and update_step == 0 and _micro == 0:
                    capture_final_logits = logits.detach().float().cpu().clone()
                    capture_final_hidden = out["final_hidden"].detach().float().cpu().clone()
                history = out.get("logits_history")
                loss_final = _weighted_open_ce(logits, labels, open_mask, sample_weights)
                loss = float(plan["final_ce_weight"]) * loss_final

                loss_deep = _inactive_loss(logits, host_zero=final_only_fast_path)
                if float(plan["deep_ce_weight"]) > 0 and history is not None:
                    weights = plan["deep_step_weights"] or [1.0 / history.shape[1]] * history.shape[1]
                    for t, weight in enumerate(weights):
                        if t < history.shape[1] and weight > 0:
                            loss_deep = loss_deep + float(weight) * _weighted_open_ce(
                                history[:, t], labels, open_mask, sample_weights
                            )
                    loss = loss + float(plan["deep_ce_weight"]) * loss_deep

                loss_improve = _inactive_loss(logits, host_zero=final_only_fast_path)
                if (
                    float(plan["improvement_ce_weight"]) > 0
                    and history is not None
                    and history.shape[1] > 1
                ):
                    ce_steps = [per_sample_open_ce(history[:, t], labels, open_mask) for t in range(history.shape[1])]
                    weights = plan["improvement_step_weights"] or [1.0 / (history.shape[1] - 1)] * (history.shape[1] - 1)
                    for t in range(1, history.shape[1]):
                        weight = weights[t - 1] if t - 1 < len(weights) else 0.0
                        if weight > 0:
                            violation = F.relu(ce_steps[t] - ce_steps[t - 1] + float(args.improvement_margin))
                            loss_improve = loss_improve + float(weight) * _weighted_mean(violation, sample_weights)
                    loss = loss + float(plan["improvement_ce_weight"]) * loss_improve

                loss_teacher = _inactive_loss(logits, host_zero=final_only_fast_path)
                teacher_weight = effective_teacher_weight(args, update_step)
                teacher_mode = _teacher_mode_for_update(objective_mode, auxiliary_update)
                if (
                    teacher_weight > 0
                    and history is not None
                    and teacher_mode is not None
                    and teacher_enabled_for_mode(args, teacher_mode)
                ):
                    tplan = teacher_plan_for_mode(args, teacher_mode, k_steps)
                    teacher = batch["teacher_logits"].to(device)
                    teacher_mask = batch["teacher_mask"].to(device)
                    max_t = min(history.shape[1], teacher.shape[1])
                    for t in range(max_t):
                        weight = (tplan[t] if tplan and t < len(tplan) else 1.0 / max(max_t, 1))
                        if weight <= 0:
                            continue
                        available = teacher_mask[:, t].bool()
                        if not bool(available.any().item()):
                            continue
                        mask = open_mask & available.view(-1, 1)
                        loss_teacher = loss_teacher + float(weight) * model.teacher_kl(
                            history[:, t], teacher[:, t], mask, temperature=float(args.teacher_temperature)
                        )
                    loss = loss + float(teacher_weight) * loss_teacher

                topology_weights = (
                    float(args.dice_weight), float(args.length_density_weight),
                    float(args.degree_weight), float(args.endpoint_weight),
                    float(args.edge_weight), float(args.branch_weight),
                    float(args.dead_weight), float(args.wall_weight),
                )
                if final_only_fast_path and not any(weight != 0.0 for weight in topology_weights):
                    topo = _zero_terms(logits, (
                        "dice_loss", "length_loss", "degree_loss", "endpoint_loss",
                        "edge_loss", "branch_loss", "dead_loss", "wall_loss",
                    ), host_zero=True)
                else:
                    topo = maze_soft_path_losses(logits, labels, open_mask, start, goal, wall)
                    loss = loss + float(args.dice_weight) * topo["dice_loss"]
                    loss = loss + float(args.length_density_weight) * topo["length_loss"]
                    loss = loss + float(args.degree_weight) * topo["degree_loss"]
                    loss = loss + float(args.endpoint_weight) * topo["endpoint_loss"]
                    loss = loss + float(args.edge_weight) * topo["edge_loss"]
                    loss = loss + float(args.branch_weight) * topo["branch_loss"]
                    loss = loss + float(args.dead_weight) * topo["dead_loss"]
                    loss = loss + float(args.wall_weight) * topo["wall_loss"]

                loss_topology_deep = _inactive_loss(logits, host_zero=final_only_fast_path)
                if float(args.topology_deep_weight) > 0 and history is not None:
                    deep_weights = late_power_weights(history.shape[1], gamma=1.0, start_frac=0.5)
                    for t, weight in enumerate(deep_weights):
                        if weight > 0:
                            td = maze_soft_path_losses(history[:, t], labels, open_mask, start, goal, wall)
                            loss_topology_deep = loss_topology_deep + float(weight) * td["topo_loss_unweighted"]
                    loss = loss + float(args.topology_deep_weight) * loss_topology_deep

                connectivity_scale = _scheduled_probability(
                    update_step, int(args.connectivity_start_step), 0.0, 1.0, int(args.connectivity_ramp_steps)
                )
                connectivity_weights = (
                    float(args.connectivity_goal_weight),
                    float(args.connectivity_component_weight),
                    float(args.connectivity_gold_weight),
                )
                if final_only_fast_path and not any(weight != 0.0 for weight in connectivity_weights):
                    connectivity_terms = _zero_terms(logits, (
                        "goal", "component", "gold_reach", "goal_strength",
                        "reachable_selected_fraction",
                    ), host_zero=True)
                    loss_connect_goal = 0.0
                    loss_connect_component = 0.0
                    loss_connect_gold = 0.0
                else:
                    connectivity_terms = per_sample_global_connectivity_losses(
                        logits, labels, open_mask, start, goal, wall,
                        temperature=float(args.connectivity_temperature),
                        steps=int(args.connectivity_steps),
                    )
                    loss_connect_goal = _weighted_mean(connectivity_terms["goal"], sample_weights)
                    loss_connect_component = _weighted_mean(connectivity_terms["component"], sample_weights)
                    loss_connect_gold = _weighted_mean(connectivity_terms["gold_reach"], sample_weights)
                    loss = loss + float(connectivity_scale) * (
                        float(args.connectivity_goal_weight) * loss_connect_goal
                        + float(args.connectivity_component_weight) * loss_connect_component
                        + float(args.connectivity_gold_weight) * loss_connect_gold
                    )

                canonical_scale = _scheduled_probability(
                    update_step, int(args.canonical_start_step), 0.0, 1.0, int(args.canonical_ramp_steps)
                )
                loss_canonical_parent = _inactive_loss(logits, host_zero=final_only_fast_path)
                loss_canonical_path_parent = _inactive_loss(logits, host_zero=final_only_fast_path)
                loss_canonical_distance = _inactive_loss(logits, host_zero=final_only_fast_path)
                loss_canonical_consistency = _inactive_loss(logits, host_zero=final_only_fast_path)
                if _canonical_supervision_available(args, out, batch):
                    canonical_terms = canonical_parent_distance_losses(
                        out.get("canonical_parent_logits"),
                        out.get("canonical_distance_pred"),
                        batch["canonical_parent"].to(device),
                        batch["canonical_distance"].to(device),
                        batch["canonical_reachable"].to(device),
                        labels,
                        start,
                        max_distance=float(args.canonical_distance_max),
                        path_parent_boost=float(args.canonical_path_parent_boost),
                    )
                    loss_canonical_parent = canonical_terms["parent"]
                    loss_canonical_path_parent = canonical_terms["parent_path"]
                    loss_canonical_distance = canonical_terms["distance"]
                    loss_canonical_consistency = canonical_terms["consistency"]
                    loss = loss + float(canonical_scale) * (
                        float(args.canonical_parent_weight) * loss_canonical_parent
                        + float(args.canonical_path_parent_weight) * loss_canonical_path_parent
                        + float(args.canonical_distance_weight) * loss_canonical_distance
                        + float(args.canonical_consistency_weight) * loss_canonical_consistency
                    )

                loss_length_ratio = _inactive_loss(logits, host_zero=final_only_fast_path)
                loss_length_count = _inactive_loss(logits, host_zero=final_only_fast_path)
                loss_length_residual = _inactive_loss(logits, host_zero=final_only_fast_path)
                length_count_mae = _inactive_loss(logits, host_zero=final_only_fast_path)
                residual_abs_mean = _inactive_loss(logits, host_zero=final_only_fast_path)
                length_ratio_logit = out.get("length_ratio_logit")
                length_residual_logits = out.get("length_residual_logits")
                if length_ratio_logit is not None:
                    # Preserve the successful 15% core objective.
                    if float(args.length_head_weight) > 0:
                        target_ratio = ((labels.float() * open_mask.float()).sum(dim=-1)
                                        / open_mask.float().sum(dim=-1).clamp_min(1.0)).clamp(0.0, 1.0)
                        pred_ratio = length_ratio_logit.float().sigmoid()
                        ratio_per_sample = (pred_ratio - target_ratio).pow(2)
                        loss_length_ratio = _weighted_mean(ratio_per_sample, sample_weights)
                        loss = loss + float(args.length_head_weight) * loss_length_ratio

                    count_scale = _scheduled_probability(
                        update_step,
                        int(args.length_count_start_step),
                        0.0,
                        float(args.length_count_weight),
                        int(args.length_count_ramp_steps),
                    )
                    per_sample_length, pred_count, target_count = per_sample_length_count_loss(
                        length_ratio_logit, labels, open_mask, beta=float(args.length_count_beta)
                    )
                    loss_length_count = _weighted_mean(per_sample_length, sample_weights)
                    length_count_mae = _weighted_mean((pred_count - target_count).abs(), sample_weights)
                    loss = loss + float(count_scale) * loss_length_count

                    if length_residual_logits is not None and float(args.length_residual_weight) > 0.0:
                        residual_scale = _scheduled_probability(
                            update_step,
                            int(args.length_residual_start_step),
                            0.0,
                            float(args.length_residual_weight),
                            int(args.length_residual_ramp_steps),
                        )
                        residual_per_sample, target_residual = per_sample_length_residual_ce(
                            length_ratio_logit,
                            length_residual_logits,
                            labels,
                            open_mask,
                            radius=int(args.length_residual_radius),
                            label_smoothing=float(args.length_residual_label_smoothing),
                        )
                        loss_length_residual = _weighted_mean(residual_per_sample, sample_weights)
                        residual_abs_mean = _weighted_mean(target_residual.float().abs(), sample_weights)
                        loss = loss + float(residual_scale) * loss_length_residual
                    else:
                        residual_scale = 0.0
                else:
                    count_scale = 0.0
                    residual_scale = 0.0

                rank_scale = _scheduled_probability(
                    update_step,
                    int(args.topk_boundary_start_step),
                    0.0,
                    float(args.topk_boundary_weight),
                    int(args.topk_boundary_ramp_steps),
                )
                if final_only_fast_path and float(rank_scale) == 0.0:
                    loss_rank = 0.0
                else:
                    loss_rank = _weighted_mean(
                        per_sample_topk_boundary_margin(
                            logits,
                            labels,
                            open_mask,
                            margin=float(args.topk_boundary_margin),
                            temperature=float(args.topk_boundary_temperature),
                        ),
                        sample_weights,
                    )
                    loss = loss + float(rank_scale) * loss_rank

                decoder_scale = _scheduled_probability(
                    update_step,
                    int(args.decoder_aligned_start_step),
                    0.0,
                    float(args.decoder_aligned_weight),
                    int(args.decoder_aligned_ramp_steps),
                )
                if final_only_fast_path and float(decoder_scale) == 0.0:
                    decoder_terms = _zero_terms(logits, (
                        "edge_dice", "worst_edge", "positive_tail", "negative_tail",
                        "endpoint", "internal", "branch", "dead",
                    ), host_zero=True)
                    loss_decoder_aligned = 0.0
                else:
                    decoder_terms = per_sample_decoder_aligned_losses(
                        logits,
                        labels,
                        wall,
                        start,
                        goal,
                        open_mask,
                        temperature=float(args.decoder_topk_temperature),
                        tail_fraction=float(args.decoder_tail_fraction),
                        edge_target=float(args.decoder_worst_edge_target),
                    )
                    decoder_per_sample = (
                        0.20 * decoder_terms["edge_dice"]
                        + 0.25 * decoder_terms["worst_edge"]
                        + 0.15 * decoder_terms["positive_tail"]
                        + 0.10 * decoder_terms["negative_tail"]
                        + 0.10 * decoder_terms["endpoint"]
                        + 0.10 * decoder_terms["internal"]
                        + 0.06 * decoder_terms["branch"]
                        + 0.04 * decoder_terms["dead"]
                    )
                    loss_decoder_aligned = _weighted_mean(decoder_per_sample, sample_weights)
                    loss = loss + float(decoder_scale) * loss_decoder_aligned

                loss_cfc = _inactive_loss(logits, host_zero=final_only_fast_path)
                loss_cfc_rebound = _inactive_loss(logits, host_zero=final_only_fast_path)
                cfc_train_defect = _inactive_loss(logits, host_zero=final_only_fast_path)
                if mode == "cfc":
                    effective_defect_weight, effective_rebound_weight = _effective_cfc_dynamics_weights(args)
                    defect_h = max(1, min(int(args.cfc_defect_h), history.shape[1]))
                    mid_logits = history[:, defect_h - 1]
                    e_mid = cfc_energy_per_sample(
                        mid_logits,
                        labels,
                        wall,
                        start,
                        goal,
                        open_mask,
                        rank_weight=float(args.cfc_rank_energy_weight),
                        decoder_weight=float(args.cfc_decoder_energy_weight),
                    )
                    defect = contraction_defect(
                        cfc_state["energy_before"],
                        e_mid,
                        h=defect_h,
                        rho=float(args.cfc_rho),
                        floor=float(args.cfc_energy_floor),
                    )
                    cfc_train_defect = _weighted_mean(defect, sample_weights)
                    loss_cfc = _weighted_mean(F.relu(defect - float(args.cfc_gamma)).pow(2), sample_weights)
                    loss = loss + effective_defect_weight * loss_cfc

                    if history.shape[1] > defect_h and effective_rebound_weight > 0:
                        e_late = cfc_energy_per_sample(
                            history[:, -1],
                            labels,
                            wall,
                            start,
                            goal,
                            open_mask,
                            rank_weight=float(args.cfc_rank_energy_weight),
                            decoder_weight=float(args.cfc_decoder_energy_weight),
                        )
                        rebound = F.relu(e_late - e_mid + float(args.cfc_rebound_margin)).pow(2)
                        loss_cfc_rebound = _weighted_mean(rebound, sample_weights)
                        loss = loss + effective_rebound_weight * loss_cfc_rebound

                scaled_loss = loss / float(args.grad_accum)
                if equivalence_capture_dir is not None and update_step == 0:
                    capture_effective_loss += float(scaled_loss.detach().float().cpu())
                loss_finiteness.add(scaled_loss)
                scaled_loss.backward()

            values = {
                "loss": loss,
                "loss_final_ce": loss_final,
                "loss_deep_ce": loss_deep,
                "loss_improvement_ce": loss_improve,
                "loss_teacher_kl": loss_teacher,
                "loss_dice": topo["dice_loss"],
                "loss_length_density": topo["length_loss"],
                "loss_degree": topo["degree_loss"],
                "loss_endpoint": topo["endpoint_loss"],
                "loss_edge": topo["edge_loss"],
                "loss_branch": topo["branch_loss"],
                "loss_dead": topo["dead_loss"],
                "loss_topology_deep": loss_topology_deep,
                "loss_connectivity_goal": loss_connect_goal,
                "loss_connectivity_component": loss_connect_component,
                "loss_connectivity_gold": loss_connect_gold,
                "connectivity_weight_active": float(connectivity_scale),
                "connectivity_goal_strength": _weighted_mean(connectivity_terms["goal_strength"], sample_weights),
                "connectivity_selected_fraction": _weighted_mean(connectivity_terms["reachable_selected_fraction"], sample_weights),
                "loss_canonical_parent": loss_canonical_parent,
                "loss_canonical_path_parent": loss_canonical_path_parent,
                "loss_canonical_distance": loss_canonical_distance,
                "loss_canonical_consistency": loss_canonical_consistency,
                "canonical_weight_active": float(canonical_scale),
                "loss_length_ratio": loss_length_ratio,
                "loss_length_count": loss_length_count,
                "length_count_weight_active": float(count_scale),
                "length_count_mae": length_count_mae,
                "loss_length_residual": loss_length_residual,
                "length_residual_weight_active": float(residual_scale),
                "length_residual_abs_target": residual_abs_mean,
                "loss_topk_boundary": loss_rank,
                "topk_boundary_weight_active": float(rank_scale),
                "loss_decoder_aligned": loss_decoder_aligned,
                "decoder_aligned_weight_active": float(decoder_scale),
                "loss_decoder_worst_edge": _weighted_mean(decoder_terms["worst_edge"], sample_weights),
                "loss_decoder_positive_tail": _weighted_mean(decoder_terms["positive_tail"], sample_weights),
                "loss_decoder_negative_tail": _weighted_mean(decoder_terms["negative_tail"], sample_weights),
                "loss_cfc_defect": loss_cfc,
                "loss_cfc_rebound": loss_cfc_rebound,
                "cfc_train_defect_mean": cfc_train_defect,
                "state_open_path_prob": out.get("state_open_path_prob", 0.0),
                "mode_clean_fraction": float(mode == "clean"),
                "mode_corrupt_fraction": float(mode == "corrupt"),
                "mode_self_fraction": float(mode == "self"),
                "mode_cfc_fraction": float(mode == "cfc"),
                "mode_fixed_aux_fraction": float(mode == "fixed_aux"),
                "objective_mode_clean_fraction": float(objective_mode == "clean"),
                "objective_mode_corrupt_fraction": float(objective_mode == "corrupt"),
                "objective_mode_self_fraction": float(objective_mode == "self"),
                "cfc_probability_active": float(cfc_prob),
                "curator_auxiliary_requested_fraction": float(requested_auxiliary),
                "curator_auxiliary_realized_fraction": float(auxiliary_update),
            }
            if mode == "cfc":
                values.update({
                    "cfc_selected_t_mean": cfc_state["selected_times"].mean(),
                    "cfc_selected_defect_mean": cfc_state["selected_defect"].mean(),
                    "cfc_selected_residual_mean": cfc_state["selected_residual"].mean(),
                    "cfc_selected_f1_mean": cfc_state["selected_f1"].mean(),
                    "cfc_selected_length_error_mean": cfc_state["selected_length_error"].mean(),
                    "cfc_selected_degree_error_mean": cfc_state["selected_degree_error"].mean(),
                    "cfc_selected_component_count_mean": cfc_state["selected_component_count"].mean(),
                    "cfc_selected_unreachable_fraction_mean": cfc_state["selected_unreachable_fraction"].mean(),
                    "cfc_selected_goal_connected_rate": cfc_state["selected_goal_connected"].mean(),
                    "cfc_eligible_rate": float(cfc_state["eligible_rate"]),
                    "cfc_frontier_positive_rate": float(cfc_state["frontier_positive_rate"]),
                    "cfc_probe_exact_rate": float(cfc_state["probe_exact_rate"]),
                })
            values.update(self_stats)
            if bool(loader_settings["reference"]):
                for key, value in values.items():
                    scalar = (
                        float(value.detach().cpu())
                        if torch.is_tensor(value)
                        else float(value)
                    )
                    running[key] = running.get(key, 0.0) + scalar
                    running_count[key] = running_count.get(key, 0) + 1
            else:
                for key, value in values.items():
                    deferred_running.add(key, value)

        if equivalence_capture_dir is not None and update_step == 0:
            _save_equivalence_capture(
                equivalence_capture_dir,
                "pre_step.pt",
                {
                    "schema": "figure1-equivalence-capture-v1",
                    "task": "maze",
                    "execution_mode": "final_only_fast_path" if final_only_fast_path else "reference",
                    "optimizer_step": resume_step + 1,
                    "effective_loss": capture_effective_loss,
                    "first_micro_final_logits": capture_final_logits,
                    "first_micro_final_hidden": capture_final_hidden,
                    "trainable_parameter_names": sorted(
                        name for name, parameter in model.named_parameters()
                        if parameter.requires_grad
                    ),
                    "gradients": _capture_trainable_tensors(model, gradients=True),
                },
            )
        clip_report = clip_grad_groups_(
            [GradientGroup("adapter", adapter_params, float(args.adapter_max_grad_norm)),
             GradientGroup("lora", lora_params, float(args.lora_max_grad_norm))],
            loss_finite=loss_finiteness.flag, step=resume_step + update_step + 1,
        )
        adapter_norm, lora_norm = clip_report.norms["adapter"], clip_report.norms["lora"]
        numerical_norm_fallback_groups += len(clip_report.fallback_groups)
        maze_audit["numerical_norm_fallback_groups"] = numerical_norm_fallback_groups
        maze_audit["numerical_guarded_updates_this_run"] = update_step + 1
        if bool(loader_settings["reference"]):
            adapter_norm = float(adapter_norm.item()) if torch.is_tensor(adapter_norm) else float(adapter_norm)
            lora_norm = float(lora_norm.item()) if torch.is_tensor(lora_norm) else float(lora_norm)
        optimizer.step()
        if equivalence_capture_dir is not None and update_step == 0:
            _save_equivalence_capture(
                equivalence_capture_dir,
                "post_step.pt",
                {
                    "schema": "figure1-equivalence-capture-v1",
                    "task": "maze",
                    "execution_mode": "final_only_fast_path" if final_only_fast_path else "reference",
                    "optimizer_step": resume_step + 1,
                    "trainable_parameter_names": sorted(
                        name for name, parameter in model.named_parameters()
                        if parameter.requires_grad
                    ),
                    "parameters": _capture_trainable_tensors(model, gradients=False),
                },
            )
        scheduler.step()
        update_step += 1
        global_step = resume_step + update_step

        if update_step % int(args.logging_steps) == 0:
            if bool(loader_settings["reference"]):
                logged_values = {
                    key: value / max(running_count.get(key, 1), 1)
                    for key, value in running.items()
                }
            else:
                deferred_running.add("adapter_grad_norm", adapter_norm)
                deferred_running.add("lora_grad_norm", lora_norm)
                logged_values = deferred_running.averages()
            payload: Dict[str, Any] = {
                "step": global_step,
                "finetune_step": update_step,
                "lr_adapter": optimizer.param_groups[0]["lr"],
                "lr_lora": optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else 0.0,
                "adapter_grad_norm": float(logged_values.pop("adapter_grad_norm", adapter_norm)),
                "lora_grad_norm": float(logged_values.pop("lora_grad_norm", lora_norm)),
                **maze_audit,
                **input_hash.evidence(),
            }
            payload.update(logged_values)
            print(json.dumps(compact_log(payload), ensure_ascii=False))
            _write_jsonl(metrics_path, payload)
            update_json_audit(runtime_path, {**maze_audit, **input_hash.evidence()})
            running.clear()
            running_count.clear()

        if update_step % int(args.eval_steps) == 0 or update_step == int(args.max_steps):
            if isinstance(train_iter, OneBatchLookahead):
                train_iter.synchronize()
            dev = evaluate(args, model, val_loader, device, eval_ks)
            payload = {
                "step": global_step,
                "finetune_step": update_step,
                "split": "dev",
                **maze_audit,
                **input_hash.evidence(),
                **dev,
            }
            print(json.dumps(compact_log(payload), ensure_ascii=False))
            _write_jsonl(metrics_path, payload)
            global_exact_candidates: List[Tuple[Tuple[float, ...], str, int]] = []
            global_valid_candidates: List[Tuple[Tuple[float, ...], str, int]] = []
            for selected_k in selection_ks:
                prefix = f"eval_k{selected_k}_"
                for decoder_name in selection_decoders:
                    exact_value = _decoder_metric(dev, prefix, decoder_name, "exact", str(args.decode_mode).lower())
                    valid_value = _decoder_metric(dev, prefix, decoder_name, "valid_path", str(args.decode_mode).lower())
                    optimal_value = _decoder_metric(dev, prefix, decoder_name, "optimal_path", str(args.decode_mode).lower())
                    f1_value = _decoder_metric(dev, prefix, decoder_name, "path_f1", str(args.decode_mode).lower())
                    topo_value = _decoder_metric(dev, prefix, decoder_name, "topology_violations", str(args.decode_mode).lower())
                    exact_tuple = (exact_value, valid_value, optimal_value, f1_value, -topo_value)
                    valid_tuple = (valid_value, optimal_value, exact_value, f1_value, -topo_value)
                    global_exact_candidates.append((exact_tuple, decoder_name, selected_k))
                    global_valid_candidates.append((valid_tuple, decoder_name, selected_k))
                    key = (decoder_name, selected_k)
                    tag_decoder = decoder_name.replace("_", "-")
                    if bool(args.save_best) and (key not in best_exact_by_k or exact_tuple > best_exact_by_k[key]):
                        best_exact_by_k[key] = exact_tuple
                        root = _save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir, f"best-exact-{tag_decoder}-k{selected_k}")
                        _write_selection_metadata(root, decoder_name, selected_k, exact_tuple, "exact")
                        event = {"step": global_step, "event": "save_best_exact_decoder_k", "decoder": decoder_name, "k": selected_k, "tuple": list(exact_tuple)}
                        print(json.dumps(compact_log(event))); _write_jsonl(metrics_path, event)
                    if bool(args.save_best) and (key not in best_valid_by_k or valid_tuple > best_valid_by_k[key]):
                        best_valid_by_k[key] = valid_tuple
                        root = _save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir, f"best-valid-{tag_decoder}-k{selected_k}")
                        _write_selection_metadata(root, decoder_name, selected_k, valid_tuple, "valid")
                        event = {"step": global_step, "event": "save_best_valid_decoder_k", "decoder": decoder_name, "k": selected_k, "tuple": list(valid_tuple)}
                        print(json.dumps(compact_log(event))); _write_jsonl(metrics_path, event)

            current_global_exact, current_exact_decoder, current_exact_k = max(global_exact_candidates, key=lambda item: item[0])
            current_global_valid, current_valid_decoder, current_valid_k = max(global_valid_candidates, key=lambda item: item[0])
            exact_improved = best_global_exact is None or current_global_exact > best_global_exact
            if exact_improved:
                best_global_exact = current_global_exact
                evals_without_improve = 0
                if bool(args.save_best):
                    root = _save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir, "best-exact")
                    _write_selection_metadata(root, current_exact_decoder, current_exact_k, current_global_exact, "exact")
                    event = {"step": global_step, "event": "save_best_exact", "decoder": current_exact_decoder, "k": current_exact_k, "tuple": list(current_global_exact)}
                    print(json.dumps(compact_log(event))); _write_jsonl(metrics_path, event)
            else:
                evals_without_improve += 1
            if best_global_valid is None or current_global_valid > best_global_valid:
                best_global_valid = current_global_valid
                if bool(args.save_best):
                    root = _save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir, "best-valid")
                    _write_selection_metadata(root, current_valid_decoder, current_valid_k, current_global_valid, "valid")
                    event = {"step": global_step, "event": "save_best_valid", "decoder": current_valid_decoder, "k": current_valid_k, "tuple": list(current_global_valid)}
                    print(json.dumps(compact_log(event))); _write_jsonl(metrics_path, event)

            if (
                int(args.early_stop_patience) > 0
                and global_step >= int(args.early_stop_min_step)
                and evals_without_improve >= int(args.early_stop_patience)
            ):
                event = {
                    "step": global_step,
                    "event": "early_stop",
                    "evals_without_exact_improvement": evals_without_improve,
                    "selection_ks": selection_ks,
                    "selection_decoders": selection_decoders,
                }
                print(json.dumps(compact_log(event))); _write_jsonl(metrics_path, event)
                stop_requested = True

            if bool(args.eval_test) and test_loader is not None:
                test = evaluate(args, model, test_loader, device, eval_ks)
                payload = {
                    "step": global_step,
                    "finetune_step": update_step,
                    "split": "test",
                    **maze_audit,
                    **input_hash.evidence(),
                    **test,
                }
                print(json.dumps(compact_log(payload), ensure_ascii=False))
                _write_jsonl(metrics_path, payload)

        if update_step % int(args.save_steps) == 0:
            _save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir, str(global_step))
        if stop_requested:
            break

    if isinstance(train_iter, OneBatchLookahead):
        train_iter.close()
    update_json_audit(runtime_path, {**maze_audit, **input_hash.evidence()})
    _save_checkpoint(model, optimizer, scheduler, args, resume_step + update_step, args.output_dir, "last")


if __name__ == "__main__":
    main()
