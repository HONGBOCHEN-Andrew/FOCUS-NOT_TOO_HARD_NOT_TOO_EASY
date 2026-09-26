from __future__ import annotations
from review_logging import compact_log

import argparse
import json
import math
import os
import random
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from table2_baselines.numerics import (
    GradientGroup, LossFiniteAccumulator, clip_grad_groups_,
    validate_finite_training_state,
)
import torch.nn.functional as F
from torch.utils.data import DataLoader

from table2_baselines.performance import (
    DeferredScalarAccumulator,
    RollingInputHash,
    execution_audit,
    reference_execution,
    update_json_audit,
)

from .frontier_task_sampler_v7 import CleanFrontierTaskBatcherV7
from .qtrm_model_exact_v7 import QTRMExactV7Config, QwenConditionedGridTRMExactV7
from .sudoku_data_v4 import MultiSourceSudokuCorpus, QTRMSudokuCollatorV4, SudokuJsonlDatasetV4
from .sudoku_utils import soft_sudoku_constraint_per_sample
from .sudoku_training_performance import (
    DeterministicEvalBatchCache,
    move_state_batch,
    update_task_scores,
)
from .train_qtrm_sudoku_cfc_exact_v5 import (
    _bool,
    _grad_norm,
    add_running,
    add_scalar_running,
    build_teacher,
    early_power_weights,
    effective_trm_weight,
    evaluate,
    get_teacher_logits,
    late_power_weights,
    move_batch,
    parse_int_list,
    parse_k_schedule,
    set_seed,
    sudoku_energy_per_sample,
    contraction_defect,
    build_corrupted_start,
    logits_from_probs,
)


def parse_float_list(raw: str, default: Sequence[float]) -> List[float]:
    vals = [float(x) for x in str(raw).replace(";", ",").replace("|", ",").split(",") if x.strip()]
    return vals or list(default)


_SUDOKU_LOG_KEYS = (
    "loss", "loss_final_ce", "loss_deep_ce", "loss_trm_kl", "loss_improvement_ce",
    "loss_hard_cell", "loss_puzzle_cvar", "loss_margin", "loss_worst_margin",
    "loss_logit_l2", "loss_structural", "loss_deep_structural", "loss_monotone",
    "loss_gate_regularization", "loss_fixed_point", "delta_abs_mean", "delta_std_mean",
    "delta_gate_mean", "logit_change_mean", "state_nongiven_max_prob",
    "state_nongiven_entropy", "state_nongiven_logit_std", "state_all_max_prob",
    "state_all_entropy", "step_ce_first", "step_ce_last", "loss_cfc_defect",
    "cfc_train_defect_mean", "cfc_train_energy_before", "cfc_train_energy_after",
    "task_clean_wrong_fraction", "task_clean_exact_fail_rate",
    "task_clean_structural_score", "teacher_gate_mean", "teacher_better_fraction",
    "teacher_target_prob_mean", "teacher_ce_mean", "student_ce_for_teacher_mean",
    "teacher_effective_weight_mean",
)


def _add_deferred_output(
    accumulator: DeferredScalarAccumulator,
    output: Dict[str, Any],
    *,
    prefix: str = "",
) -> None:
    for key in _SUDOKU_LOG_KEYS:
        if key in output:
            accumulator.add(f"{prefix}{key}", output[key])


def _validate_final_only_fast_path(args) -> bool:
    """Fail closed unless the requested shortcut is exactly final-CE-only."""
    reference_raw = str(os.environ.get("FIG1_REFERENCE_EXECUTION", "0")).strip()
    if reference_raw not in {"0", "1"}:
        raise ValueError("FIG1_REFERENCE_EXECUTION must be exactly 0 or 1")
    if reference_raw == "1":
        return False
    enabled = bool(int(args.final_only_fast_path))
    if not enabled:
        return False
    weights = {
        name: float(getattr(args, name))
        for name in (
            "deep_ce_weight",
            "improvement_ce_weight",
            "hard_cell_weight",
            "puzzle_cvar_weight",
            "margin_weight",
            "worst_margin_weight",
            "logit_l2_weight",
            "structural_weight",
            "deep_structural_weight",
            "monotone_weight",
            "trm_kl_weight",
            "frontier_contraction_weight",
            "frontier_defect_weighting",
        )
    }
    active = {name: value for name, value in weights.items() if value != 0.0}
    if active:
        raise ValueError(f"final_only_fast_path has active non-final weights: {active}")
    if _bool(args.frontier_enabled) or str(args.curator_mode) != "none":
        raise ValueError("final_only_fast_path requires the clean-start curator-free branch")
    if float(args.final_ce_weight) != 1.0:
        raise ValueError("final_only_fast_path requires final_ce_weight=1.0")
    return True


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
    directory: Optional[Path],
    filename: str,
    payload: Dict[str, Any],
) -> None:
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".{filename}.tmp"
    torch.save(payload, temporary)
    temporary.replace(directory / filename)


def choose_stage_value(step: int, stages: List[List[int]], stage_steps: int) -> int:
    idx = min(max(int(step), 0) // max(int(stage_steps), 1), len(stages) - 1)
    return random.choice(stages[idx])


def piecewise_cosine_lr(
    step: int,
    phase_ends: Sequence[int],
    peaks: Sequence[float],
    warmups: Sequence[int],
    min_ratio: float,
) -> Tuple[float, int, float]:
    if not (len(phase_ends) == len(peaks) == len(warmups)):
        raise ValueError("phase_ends, peaks, and warmups must have equal lengths")
    prev_end = 0
    phase = len(phase_ends) - 1
    for i, end in enumerate(phase_ends):
        if step <= int(end):
            phase = i
            break
        prev_end = int(end)
    end = int(phase_ends[phase])
    local = max(1, int(step) - prev_end)
    total = max(1, end - prev_end)
    warm = min(max(int(warmups[phase]), 0), total - 1 if total > 1 else 0)
    if warm > 0 and local <= warm:
        scale = float(local) / float(warm)
    else:
        denom = max(total - warm, 1)
        progress = min(1.0, max(0.0, float(local - warm) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        floor = min(max(float(min_ratio), 0.0), 1.0)
        scale = floor + (1.0 - floor) * cosine
    return float(peaks[phase]) * scale, phase, scale


def cosine_knot_lr(
    step: int,
    knot_steps: Sequence[int],
    knot_values: Sequence[float],
) -> Tuple[float, int, float]:
    """Continuously interpolate a learning rate through fixed cosine knots.

    The first rising segment is a linear warmup. Every later segment uses
    half-cosine interpolation, so the learning rate is continuous and never
    receives the abrupt upward restarts used by the historical V7 schedule.
    """
    if len(knot_steps) != len(knot_values) or len(knot_steps) < 2:
        raise ValueError("LR knot steps/values must have equal length >= 2")
    s = int(step)
    if s <= int(knot_steps[0]):
        return float(knot_values[0]), 0, 0.0
    for segment in range(len(knot_steps) - 1):
        left = int(knot_steps[segment])
        right = int(knot_steps[segment + 1])
        if s <= right:
            progress = min(1.0, max(0.0, float(s - left) / float(max(right - left, 1))))
            if segment == 0 and float(knot_values[segment + 1]) >= float(knot_values[segment]):
                interpolation = progress
            else:
                interpolation = 0.5 - 0.5 * math.cos(math.pi * progress)
            value = (
                (1.0 - interpolation) * float(knot_values[segment])
                + interpolation * float(knot_values[segment + 1])
            )
            return value, segment, progress
    return float(knot_values[-1]), len(knot_values) - 2, 1.0


def ramp_probability(step: int, start_step: int, start: float, end: float, ramp_steps: int) -> float:
    if int(step) < int(start_step):
        return 0.0
    frac = min(1.0, max(0.0, float(step - start_step + 1) / float(max(ramp_steps, 1))))
    return float(start) + frac * (float(end) - float(start))


def find_adapter_payload(checkpoint_dir: str) -> str:
    if not checkpoint_dir:
        return ""
    for name in (
        "mvp33_qtrm_exact_v7_adapter.pt",
        "mvp33_qtrm_exact_v5_adapter.pt",
        "mvp33_qtrm_exact_v4_adapter.pt",
        "mvp33_qtrm_adapter.pt",
    ):
        path = os.path.join(checkpoint_dir, name)
        if os.path.isfile(path):
            return path
    return ""


def infer_checkpoint_step(checkpoint_dir: str) -> int:
    if not checkpoint_dir:
        return 0
    m = re.fullmatch(r"checkpoint-(\d+)", os.path.basename(os.path.normpath(checkpoint_dir)))
    if m:
        return int(m.group(1))
    trainer = os.path.join(checkpoint_dir, "trainer_state.pt")
    if os.path.isfile(trainer):
        try:
            return int(torch.load(trainer, map_location="cpu").get("step", 0))
        except Exception:
            pass
    return 0


def validate_resume_checkpoint(checkpoint_dir: str) -> None:
    if not checkpoint_dir:
        return
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(checkpoint_dir)
    if not find_adapter_payload(checkpoint_dir):
        raise FileNotFoundError(f"No MVP33 adapter payload found in {checkpoint_dir}")
    lora_dir = os.path.join(checkpoint_dir, "qwen_lora")
    if not os.path.isfile(os.path.join(lora_dir, "adapter_config.json")):
        raise FileNotFoundError(f"Missing qwen_lora/adapter_config.json in {checkpoint_dir}")


def load_non_qwen_adapter(model, checkpoint_dir: str) -> Dict[str, Any]:
    path = find_adapter_payload(checkpoint_dir)
    if not path:
        return {"loaded": False, "path": "", "missing": [], "unexpected": []}
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    result = model.load_state_dict(state, strict=False)
    return {
        "loaded": True,
        "path": path,
        "missing": [k for k in result.missing_keys if not k.startswith("qwen.")],
        "unexpected": [k for k in result.unexpected_keys if not k.startswith("qwen.")],
    }


def save_checkpoint_v7(
    model,
    tokenizer,
    out_dir: str,
    step: int,
    optimizer=None,
    tag: str = "",
    task_sampler=None,
    input_audit: Optional[Dict[str, Any]] = None,
) -> str:
    audit = getattr(model, "_audit_session", None)
    if audit is not None:
        return audit.export_weights(tag, step)
    ckpt = os.path.join(out_dir, tag if tag else f"checkpoint-{step}")
    os.makedirs(ckpt, exist_ok=True)
    model.save_adapter(ckpt)
    if hasattr(model.qwen, "save_pretrained"):
        try:
            model.qwen.save_pretrained(os.path.join(ckpt, "qwen_lora"), safe_serialization=False)
        except TypeError:
            model.qwen.save_pretrained(os.path.join(ckpt, "qwen_lora"))
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(ckpt)
    if optimizer is not None:
        state = {"step": int(step), "optimizer": optimizer.state_dict()}
        if task_sampler is not None:
            state["task_sampler"] = task_sampler.state_dict()
        if input_audit:
            state.update(input_audit)
        torch.save(state, os.path.join(ckpt, "trainer_state.pt"))
    return ckpt


def _slice_tensor(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return x.index_select(0, indices.to(x.device))


def select_frontier_candidate_v7(
    defect_values: Sequence[float],
    energy_values: Sequence[float],
    times: Sequence[int],
    gamma: float,
    residual_energy_min: float,
    selection_mode: str = "cfc",
) -> Tuple[int, str, bool]:
    """Select one state from the *same* clean-trajectory candidate pool.

    ``cfc`` minimizes distance to the contraction frontier. ``energy_hard``
    selects the highest-energy eligible state, and ``random_trajectory`` samples
    uniformly.  The latter two are compute-matched curator baselines: candidate
    generation and the no-gradient clean rollout are unchanged.
    """
    if not (len(defect_values) == len(energy_values) == len(times)) or not times:
        raise ValueError("defect_values, energy_values, and times must have equal non-zero length")
    mode = str(selection_mode).strip().lower()
    valid = [i for i, e in enumerate(energy_values) if float(e) >= float(residual_energy_min)]
    low_energy_fallback = not valid
    if not valid:
        valid = list(range(len(times)))
    vals = [float(defect_values[i]) for i in valid]
    has_inside = any(v < float(gamma) for v in vals)
    has_outside = any(v >= float(gamma) for v in vals)
    if mode == "cfc":
        chosen = min(
            valid,
            key=lambda i: (
                abs(float(defect_values[i]) - float(gamma)),
                -float(energy_values[i]),
                int(times[i]),
            ),
        )
        prefix = "frontier"
    elif mode == "energy_hard":
        chosen = max(valid, key=lambda i: (float(energy_values[i]), float(defect_values[i]), -int(times[i])))
        prefix = "energy_hard"
    elif mode == "random_trajectory":
        chosen = random.choice(valid)
        prefix = "random"
    else:
        raise ValueError(f"unsupported trajectory selection mode: {selection_mode}")
    if low_energy_fallback:
        kind = f"{prefix}_low_energy"
    elif has_inside and has_outside:
        kind = f"{prefix}_bracket"
    elif has_outside:
        kind = f"{prefix}_outside_only"
    else:
        kind = f"{prefix}_inside_only"
    return int(chosen), kind, bool(has_inside and has_outside)


def _effective_frontier_defect_weighting(args) -> float:
    """Disable all defect-dependent weighting for selection-only controls."""
    if str(args.curator_mode) != "cfc" or not _bool(args.frontier_use_contraction_loss):
        return 0.0
    return float(args.frontier_defect_weighting)


def _shared_clean_task_score(
    wrong_fraction: torch.Tensor,
    exact: torch.Tensor,
    structural_error: torch.Tensor,
) -> torch.Tensor:
    """One clean-branch weighting rule shared by every curator variant."""
    return (
        0.70 * wrong_fraction
        + 0.10 * (~exact.bool()).float()
        + 0.20 * structural_error
    ).clamp(0.0, 1.0)


@torch.no_grad()
def build_clean_start_frontier_v7(
    args,
    model,
    cell_ctx: torch.Tensor,
    bd: Dict[str, Any],
    probe_k: int,
    segment_h: int,
) -> Dict[str, Any]:
    """Select the first stalled segment on the model's actual clean trajectory.

    CFC-v7 does not interpolate from the target.  It rolls out the exact formal
    clean-start state, keeps the full recurrent state (logits and hidden state), and
    finds where finite-horizon task-energy decrease first becomes insufficient.
    """
    was_training = model.training
    qwen_was_training = bool(model.qwen.training) if getattr(model, "qwen", None) is not None else False
    model.eval()
    probe_k = max(int(probe_k), int(segment_h), 1)
    segment_h = max(1, min(int(segment_h), probe_k))
    out = model.forward_from_cell_context(
        cell_ctx=cell_ctx.detach(),
        y0=bd["y0"],
        given_mask=bd["given_mask"],
        given_labels=bd["given_labels"],
        solution_labels=None,
        k_steps=probe_k,
        final_ce_weight=0.0,
        deep_ce_weight=0.0,
        trm_kl_weight=0.0,
        improvement_ce_weight=0.0,
        return_history=True,
        return_hidden_history=True,
    )
    if was_training:
        model.train()
    if getattr(model, "qwen", None) is not None and not qwen_was_training:
        model.qwen.eval()

    initial_logits = out["initial_logits"].float()
    logits_hist = out["logits_history"].float()
    initial_hidden = out["initial_hidden_state"]
    hidden_hist = out["hidden_history"]
    logits_seq = torch.cat([initial_logits.unsqueeze(1), logits_hist], dim=1)
    hidden_seq = torch.cat([initial_hidden.unsqueeze(1), hidden_hist], dim=1)

    requested = sorted(set(max(0, t) for t in parse_int_list(args.frontier_start_times, [0, 2, 4, 8, 12, 16, 24, 32])))
    times = [t for t in requested if t + segment_h <= probe_k]
    if not times:
        times = [0]
    before_list, after_list = [], []
    for t in times:
        before_list.append(sudoku_energy_per_sample(
            logits_seq[:, t], bd["solution_labels"], bd["given_mask"],
            ce_weight=args.frontier_energy_ce_weight,
            conflict_weight=args.frontier_energy_conflict_weight,
            hard_cell_weight=args.frontier_energy_hard_cell_weight,
            hard_cell_fraction=args.frontier_energy_hard_cell_fraction,
        ))
        after_list.append(sudoku_energy_per_sample(
            logits_seq[:, t + segment_h], bd["solution_labels"], bd["given_mask"],
            ce_weight=args.frontier_energy_ce_weight,
            conflict_weight=args.frontier_energy_conflict_weight,
            hard_cell_weight=args.frontier_energy_hard_cell_weight,
            hard_cell_fraction=args.frontier_energy_hard_cell_fraction,
        ))
    e_before = torch.stack(before_list, dim=1)
    e_after = torch.stack(after_list, dim=1)
    defects = contraction_defect(
        e_after, e_before, segment_h, args.frontier_rho, args.frontier_energy_floor
    )

    final_logits = logits_seq[:, -1]
    labels = bd["solution_labels"].long()
    unknown = ~bd["given_mask"].bool()
    final_wrong = (final_logits.argmax(dim=-1) != labels) & unknown
    wrong_frac_final = final_wrong.float().sum(dim=1) / unknown.float().sum(dim=1).clamp_min(1.0)
    final_exact = ~final_wrong.any(dim=1)
    final_struct = soft_sudoku_constraint_per_sample(final_logits).clamp(0.0, 1.0)

    B = labels.shape[0]
    selected_j = torch.zeros((B,), dtype=torch.long, device=labels.device)
    active = torch.zeros((B,), dtype=torch.bool, device=labels.device)
    crossing = torch.zeros((B,), dtype=torch.bool, device=labels.device)
    kinds: List[str] = []
    gamma = float(args.frontier_gamma)
    for b in range(B):
        if bool(final_exact[b].item()):
            kinds.append("solved")
            continue
        j, kind, is_crossing = select_frontier_candidate_v7(
            [float(defects[b, q].item()) for q in range(len(times))],
            [float(e_before[b, q].item()) for q in range(len(times))],
            times,
            gamma,
            float(args.frontier_residual_energy_min),
            selection_mode=args.curator_mode,
        )
        crossing[b] = bool(is_crossing)
        kinds.append(kind)
        selected_j[b] = int(j)
        active[b] = True

    time_tensor = torch.tensor(times, device=labels.device, dtype=torch.long)
    selected_t = time_tensor[selected_j]
    batch_idx = torch.arange(B, device=labels.device)
    selected_logits = logits_seq[batch_idx, selected_t]
    selected_hidden = hidden_seq[batch_idx, selected_t]
    selected_defect = defects[batch_idx, selected_j]
    selected_energy = e_before[batch_idx, selected_j]
    selected_pred = selected_logits.argmax(dim=-1)
    selected_wrong = (selected_pred != labels) & unknown
    selected_wrong_frac = selected_wrong.float().sum(dim=1) / unknown.float().sum(dim=1).clamp_min(1.0)

    max_defect = defects.max(dim=1).values
    # Clean-branch supervision must not depend on the chosen curator.  Defect is
    # reserved for CFC state selection/regularization, not clean sample weighting.
    task_score = _shared_clean_task_score(wrong_frac_final, final_exact, final_struct)
    clean_weights = (float(args.clean_solved_weight) + float(args.clean_failure_boost) * task_score).clamp(
        float(args.clean_solved_weight), float(args.clean_weight_cap)
    )
    # ``cfc_no_defect`` keeps the CFC-selected state but must remove every
    # defect-dependent training signal, including sample reweighting.  Coupling
    # this term to the explicit contraction-loss switch makes that contract
    # robust to wrapper defaults and command-line overrides.
    defect_weighting = _effective_frontier_defect_weighting(args)
    frontier_weights = (
        1.0
        + float(args.frontier_wrong_weight) * selected_wrong_frac
        + defect_weighting * torch.relu(selected_defect)
    ).clamp(0.5, float(args.frontier_weight_cap))
    frontier_weights = frontier_weights * active.float()

    active_idx = torch.nonzero(active, as_tuple=False).flatten()
    kind_counts = {k: float(kinds.count(k) / max(len(kinds), 1)) for k in set(kinds)}
    info: Dict[str, float] = {
        "probe_k": float(probe_k),
        "frontier_segment_h": float(segment_h),
        "probe_final_exact_rate": float(final_exact.float().mean().item()),
        "probe_final_wrong_fraction": float(wrong_frac_final.mean().item()),
        "frontier_active_rate": float(active.float().mean().item()),
        "frontier_crossing_rate": float(crossing.float().mean().item()),
        "frontier_start_t_mean": float(selected_t[active].float().mean().item()) if active.any() else 0.0,
        "frontier_defect_mean": float(selected_defect[active].mean().item()) if active.any() else 0.0,
        "frontier_abs_defect_mean": float((selected_defect[active] - gamma).abs().mean().item()) if active.any() else 0.0,
        "frontier_energy_mean": float(selected_energy[active].mean().item()) if active.any() else 0.0,
        "frontier_wrong_fraction": float(selected_wrong_frac[active].mean().item()) if active.any() else 0.0,
        "task_score_mean": float(task_score.mean().item()),
    }
    for kind, frac in kind_counts.items():
        info[f"frontier_kind_{kind}_fraction"] = frac
    return {
        "active_indices": active_idx,
        "selected_logits": selected_logits.detach(),
        "selected_hidden": selected_hidden.detach(),
        "frontier_weights": frontier_weights.detach(),
        "clean_weights": clean_weights.detach(),
        "task_scores": task_score.detach(),
        "task_defects": max_defect.detach(),
        "selected_defects": selected_defect.detach(),
        "info": info,
    }


@torch.no_grad()
def build_fixed_source_aux_v1(
    args,
    model,
    cell_ctx: torch.Tensor,
    bd: Dict[str, Any],
    probe_k: int,
    segment_h: int,
) -> Dict[str, Any]:
    """Build a compute-matched fixed-source auxiliary state.

    Every call optionally runs the same clean trajectory probe as CFC, so the
    comparison does not confound state selection with additional recurrent
    compute.  The auxiliary state is then sampled from a pre-specified fixed
    mixture of clean, target-corrupted, and learner-generated states.  Teacher
    supervision remains identical on the always-on clean branch rather than
    becoming a distinct, misaligned start-state trajectory.
    """
    was_training = model.training
    qwen_was_training = bool(model.qwen.training) if getattr(model, "qwen", None) is not None else False
    model.eval()
    B = bd["y0"].shape[0]
    probe_k = max(int(probe_k), int(segment_h), 1)
    run_probe = bool(args.fixed_compute_match_probe) or float(args.fixed_self_prob) > 0.0
    logits_seq = hidden_seq = None
    final_exact = torch.zeros((B,), dtype=torch.bool, device=bd["y0"].device)
    wrong_frac_final = torch.ones((B,), dtype=torch.float32, device=bd["y0"].device)
    final_struct = torch.ones((B,), dtype=torch.float32, device=bd["y0"].device)
    if run_probe:
        out = model.forward_from_cell_context(
            cell_ctx=cell_ctx.detach(), y0=bd["y0"], given_mask=bd["given_mask"],
            given_labels=bd["given_labels"], solution_labels=None, k_steps=probe_k,
            final_ce_weight=0.0, deep_ce_weight=0.0, trm_kl_weight=0.0,
            improvement_ce_weight=0.0, return_history=True, return_hidden_history=True,
        )
        logits_seq = torch.cat([out["initial_logits"].float().unsqueeze(1), out["logits_history"].float()], dim=1)
        hidden_seq = torch.cat([out["initial_hidden_state"].unsqueeze(1), out["hidden_history"]], dim=1)
        labels = bd["solution_labels"].long()
        unknown = ~bd["given_mask"].bool()
        final_wrong = (logits_seq[:, -1].argmax(dim=-1) != labels) & unknown
        wrong_frac_final = final_wrong.float().sum(dim=1) / unknown.float().sum(dim=1).clamp_min(1.0)
        final_exact = ~final_wrong.any(dim=1)
        final_struct = soft_sudoku_constraint_per_sample(logits_seq[:, -1]).clamp(0.0, 1.0)
    if was_training:
        model.train()
    if getattr(model, "qwen", None) is not None and not qwen_was_training:
        model.qwen.eval()

    probs = torch.tensor(
        [float(args.fixed_clean_prob), float(args.fixed_corrupt_prob), float(args.fixed_self_prob)],
        dtype=torch.float64,
    ).clamp_min(0)
    if float(probs.sum().item()) <= 0:
        raise ValueError("fixed source probabilities must sum to a positive value")
    probs /= probs.sum()
    source_idx = int(torch.multinomial(probs, 1).item())
    source = ("clean", "corrupt", "self")[source_idx]
    gm, gl = bd["given_mask"], bd["given_labels"]
    selected_t = torch.zeros((B,), dtype=torch.long, device=bd["y0"].device)
    if source == "clean":
        selected_logits = logits_from_probs(bd["y0"], gm, gl).float()
        selected_hidden = model._make_symbol_state(cell_ctx.detach(), selected_logits.softmax(-1), gm, gl)
    elif source == "corrupt":
        y_corrupt, _ = build_corrupted_start(args, bd)
        selected_logits = logits_from_probs(y_corrupt, gm, gl).float()
        selected_hidden = model._make_symbol_state(cell_ctx.detach(), selected_logits.softmax(-1), gm, gl)
    else:
        if logits_seq is None or hidden_seq is None:
            raise RuntimeError("self-conditioned fixed source requires a clean trajectory probe")
        candidates = [t for t in parse_int_list(args.fixed_self_times, [2,4,8,12,16,24,32]) if 0 <= t <= probe_k]
        t = random.choice(candidates or [min(probe_k, logits_seq.shape[1]-1)])
        selected_t.fill_(int(t))
        selected_logits = logits_seq[:, t]
        selected_hidden = hidden_seq[:, t]

    labels = bd["solution_labels"].long()
    unknown = ~gm.bool()
    selected_wrong = (selected_logits.argmax(dim=-1) != labels) & unknown
    selected_wrong_frac = selected_wrong.float().sum(dim=1) / unknown.float().sum(dim=1).clamp_min(1.0)
    task_score = _shared_clean_task_score(wrong_frac_final, final_exact, final_struct)
    clean_weights = (float(args.clean_solved_weight) + float(args.clean_failure_boost) * task_score).clamp(
        float(args.clean_solved_weight), float(args.clean_weight_cap)
    )
    active = ~final_exact if bool(args.fixed_skip_solved) else torch.ones_like(final_exact)
    frontier_weights = (1.0 + float(args.frontier_wrong_weight) * selected_wrong_frac).clamp(
        0.5, float(args.frontier_weight_cap)
    ) * active.float()
    active_idx = torch.nonzero(active, as_tuple=False).flatten()
    info = {
        "probe_k": float(probe_k),
        "frontier_segment_h": float(max(1, min(segment_h, probe_k))),
        "probe_final_exact_rate": float(final_exact.float().mean().item()),
        "probe_final_wrong_fraction": float(wrong_frac_final.mean().item()),
        "frontier_active_rate": float(active.float().mean().item()),
        "frontier_crossing_rate": 0.0,
        "frontier_start_t_mean": float(selected_t[active].float().mean().item()) if active.any() else 0.0,
        "frontier_defect_mean": 0.0,
        "frontier_abs_defect_mean": 0.0,
        "frontier_energy_mean": 0.0,
        "frontier_wrong_fraction": float(selected_wrong_frac[active].mean().item()) if active.any() else 0.0,
        "task_score_mean": float(task_score.mean().item()),
        f"fixed_source_{source}_fraction": 1.0,
    }
    return {
        "active_indices": active_idx,
        "selected_logits": selected_logits.detach(),
        "selected_hidden": selected_hidden.detach(),
        "frontier_weights": frontier_weights.detach(),
        "clean_weights": clean_weights.detach(),
        "task_scores": task_score.detach(),
        "task_defects": torch.zeros_like(task_score),
        "selected_defects": torch.zeros_like(task_score),
        "info": info,
    }


def contraction_regularizer(
    out: Dict[str, Any],
    solution_labels: torch.Tensor,
    given_mask: torch.Tensor,
    horizon: int,
    rho: float,
    floor: float,
    ce_weight: float = 1.0,
    conflict_weight: float = 0.20,
    hard_cell_weight: float = 0.25,
    hard_cell_fraction: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Differentiable finite-horizon task-energy contraction penalty.

    The initial energy is treated as a fixed training-state property.  Gradients flow
    only through the repaired state, matching CFC's role as a training criterion rather
    than a learnable state generator.
    """
    initial = out["initial_logits"]
    repaired = out["logits"]
    e0 = sudoku_energy_per_sample(
        initial.detach(), solution_labels, given_mask,
        ce_weight=ce_weight, conflict_weight=conflict_weight,
        hard_cell_weight=hard_cell_weight, hard_cell_fraction=hard_cell_fraction,
    )
    e1 = sudoku_energy_per_sample(
        repaired, solution_labels, given_mask,
        ce_weight=ce_weight, conflict_weight=conflict_weight,
        hard_cell_weight=hard_cell_weight, hard_cell_fraction=hard_cell_fraction,
    )
    defect = contraction_defect(e1, e0, int(horizon), float(rho), float(floor))
    loss = torch.relu(defect).pow(2).mean()
    return loss, {
        "defect_mean": defect.detach().mean(),
        "defect_positive_rate": (defect.detach() > 0).float().mean(),
        "energy_before": e0.detach().mean(),
        "energy_after": e1.detach().mean(),
    }


def task_error_from_clean(
    out: Dict[str, Any],
    solution_labels: torch.Tensor,
    given_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Continuous per-task clean-start failure score used by the task curriculum."""
    logits = out["logits"].detach()
    labels = solution_labels.to(logits.device).long()
    unknown = ~given_mask.to(logits.device).bool()
    wrong = (logits.argmax(dim=-1) != labels) & unknown
    wrong_frac = wrong.float().sum(dim=1) / unknown.float().sum(dim=1).clamp_min(1.0)
    fail = wrong.any(dim=1).float()
    struct = soft_sudoku_constraint_per_sample(logits).clamp(0.0, 1.0)
    score = (0.75 * wrong_frac + 0.10 * fail + 0.15 * struct).clamp(0.0, 1.0)
    return score, {
        "task_clean_wrong_fraction": wrong_frac.mean(),
        "task_clean_exact_fail_rate": fail.mean(),
        "task_clean_structural_score": struct.mean(),
    }


def task_scores_from_output(out: Dict[str, Any], bd: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    score, stats = task_error_from_clean(out, bd["solution_labels"], bd["given_mask"])
    return score, torch.zeros_like(score), stats


def main() -> None:
    p = argparse.ArgumentParser(description="CFC-v7 clean-start occupancy frontier training for Sudoku")
    p.add_argument("--model_name", required=True)
    p.add_argument("--train_jsonl", required=True)
    p.add_argument("--synthetic_jsonl", default="")
    p.add_argument("--val_jsonl", required=True)
    p.add_argument("--val_perm_jsonl", default="")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--primary_group_size", type=int, default=101)
    p.add_argument("--primary_group_key", default="")
    p.add_argument("--synthetic_group_key", default="")
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_synthetic_samples", type=int, default=0)
    p.add_argument("--max_eval_samples", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--max_steps", type=int, default=70000)

    # Proven V5 recurrent core.  V7 changes curation, not the solver architecture.
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--adapter_layers", type=int, default=2)
    p.add_argument("--adapter_heads", type=int, default=4)
    p.add_argument("--adapter_dropout", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.80)
    p.add_argument("--delta_init_std", type=float, default=1e-3)
    p.add_argument("--delta_clip", type=float, default=1.50)
    p.add_argument("--logit_clip", type=float, default=10.0)
    p.add_argument("--use_peer_messages", type=_bool, default=True)
    p.add_argument("--use_recurrent_gate", type=_bool, default=True)
    p.add_argument("--inject_gate_bias", type=float, default=-0.5)
    p.add_argument("--delta_gate_bias", type=float, default=-0.5)
    p.add_argument("--hidden_refresh", type=float, default=0.0)
    p.add_argument("--delta_gate_floor", type=float, default=0.0)
    p.add_argument("--delta_gate_ceiling", type=float, default=1.0)
    p.add_argument("--memory_dropout", type=float, default=0.03)
    p.add_argument("--symbol_mode", default="equivariant")
    p.add_argument("--use_sudoku_diagnostics", type=_bool, default=True)

    # Always-on clean branch.
    p.add_argument("--clean_k_schedule", default="2,4;4,8;8,16;12,16,24;16,24,32,48")
    p.add_argument("--clean_k_stage_steps", type=int, default=7000)
    p.add_argument("--clean_solved_weight", type=float, default=0.75)
    p.add_argument("--clean_failure_boost", type=float, default=0.75)
    p.add_argument("--clean_weight_cap", type=float, default=1.75)

    # Clean-start CFC: long stop-gradient probe + short full-state BPTT window.
    p.add_argument("--frontier_enabled", type=_bool, default=True)
    p.add_argument("--frontier_start_step", type=int, default=4000)
    p.add_argument("--frontier_prob_start", type=float, default=0.20)
    p.add_argument("--frontier_prob_end", type=float, default=0.40)
    p.add_argument("--frontier_prob_ramp_steps", type=int, default=12000)
    p.add_argument("--frontier_microbatches_per_step", type=int, default=2)
    p.add_argument("--frontier_deterministic_dynamics", type=_bool, default=True)
    p.add_argument("--frontier_probe_k_schedule", default="8,16;16,32;32,64;64,96;96,128")
    p.add_argument("--frontier_probe_stage_steps", type=int, default=10000)
    p.add_argument("--frontier_segment_h_schedule", default="4;4;8;8;8")
    p.add_argument("--frontier_start_times", default="0,2,4,8,12,16,24,32,48,64,80,96,112")
    p.add_argument("--frontier_rho", type=float, default=0.96)
    p.add_argument("--frontier_gamma", type=float, default=0.0)
    p.add_argument("--frontier_energy_floor", type=float, default=0.10)
    p.add_argument("--frontier_residual_energy_min", type=float, default=0.15)
    p.add_argument("--frontier_residual_bonus", type=float, default=0.08)
    p.add_argument("--frontier_aux_weight", type=float, default=0.35)
    p.add_argument("--frontier_contraction_weight", type=float, default=0.05)
    p.add_argument("--frontier_wrong_weight", type=float, default=1.25)
    p.add_argument("--frontier_defect_weighting", type=float, default=0.20)
    p.add_argument("--frontier_weight_cap", type=float, default=2.50)
    p.add_argument("--frontier_energy_ce_weight", type=float, default=1.0)
    p.add_argument("--frontier_energy_conflict_weight", type=float, default=0.20)
    p.add_argument("--frontier_energy_hard_cell_weight", type=float, default=0.25)
    p.add_argument("--frontier_energy_hard_cell_fraction", type=float, default=0.25)
    p.add_argument("--curator_mode", choices=("cfc", "fixed_mixture", "random_trajectory", "energy_hard", "none"), default="cfc")
    p.add_argument("--frontier_use_contraction_loss", type=_bool, default=True)
    p.add_argument("--fixed_clean_prob", type=float, default=0.50)
    p.add_argument("--fixed_corrupt_prob", type=float, default=0.25)
    p.add_argument("--fixed_self_prob", type=float, default=0.25)
    p.add_argument("--fixed_compute_match_probe", type=_bool, default=True)
    p.add_argument("--fixed_skip_solved", type=_bool, default=True)
    p.add_argument("--fixed_self_times", default="2,4,8,12,16,24,32,48,64")
    p.add_argument("--corrupt_mask_prob_min", type=float, default=0.20)
    p.add_argument("--corrupt_mask_prob_max", type=float, default=0.65)
    p.add_argument("--corrupt_flip_prob_min", type=float, default=0.02)
    p.add_argument("--corrupt_flip_prob_max", type=float, default=0.10)
    p.add_argument("--corrupt_confidence", type=float, default=0.92)

    # Explicit source/task curriculum for generalization.
    p.add_argument("--task_primary_prob_start", type=float, default=0.15)
    p.add_argument("--task_primary_prob_end", type=float, default=0.45)
    p.add_argument("--task_source_ramp_steps", type=int, default=45000)
    p.add_argument("--task_uniform_strength", type=float, default=0.30)
    p.add_argument("--task_coverage_strength", type=float, default=0.35)
    p.add_argument("--task_frontier_strength", type=float, default=0.30)
    p.add_argument("--task_hard_strength", type=float, default=0.05)
    p.add_argument("--task_frontier_quantile", type=float, default=0.50)
    p.add_argument("--task_frontier_temperature", type=float, default=0.12)
    p.add_argument("--task_frontier_min_temperature", type=float, default=0.06)
    p.add_argument("--task_hard_power", type=float, default=1.5)
    p.add_argument("--task_difficulty_ema", type=float, default=0.97)
    p.add_argument("--task_probability_refresh_steps", type=int, default=50)

    # Exact-aware supervised objective.
    p.add_argument("--final_ce_weight", type=float, default=1.0)
    p.add_argument("--deep_ce_weight", type=float, default=0.40)
    p.add_argument("--deep_gamma", type=float, default=2.0)
    p.add_argument("--improvement_ce_weight", type=float, default=0.08)
    p.add_argument("--improvement_gamma", type=float, default=2.0)
    p.add_argument("--improvement_start_frac", type=float, default=0.35)
    p.add_argument("--improvement_margin", type=float, default=0.0)
    p.add_argument("--nongiven_only_loss", type=_bool, default=True)
    p.add_argument("--hard_cell_weight", type=float, default=0.18)
    p.add_argument("--hard_cell_fraction", type=float, default=0.25)
    p.add_argument("--puzzle_cvar_weight", type=float, default=0.08)
    p.add_argument("--puzzle_cvar_fraction", type=float, default=0.50)
    p.add_argument("--margin_weight", type=float, default=0.05)
    p.add_argument("--margin_target", type=float, default=1.0)
    p.add_argument("--worst_margin_weight", type=float, default=0.05)
    p.add_argument("--worst_margin_temperature", type=float, default=0.25)
    p.add_argument("--logit_l2_weight", type=float, default=0.0002)
    p.add_argument("--structural_weight", type=float, default=0.09)
    p.add_argument("--deep_structural_weight", type=float, default=0.025)
    p.add_argument("--monotone_weight", type=float, default=0.05)
    p.add_argument("--monotone_confidence", type=float, default=0.60)
    p.add_argument("--monotone_margin", type=float, default=0.0)

    # Clean-mode process teacher only.
    p.add_argument("--trm_ckpt", default="")
    p.add_argument("--trm_device", default="")
    p.add_argument("--trm_steps", type=int, default=16)
    p.add_argument("--trm_align_mode", default="scaled")
    p.add_argument("--trm_checkpoint_step", type=int, default=None)
    p.add_argument("--trm_kl_weight", type=float, default=0.05)
    p.add_argument("--trm_kl_start_step", type=int, default=800)
    p.add_argument("--trm_kl_warmup_steps", type=int, default=1200)
    p.add_argument("--trm_kl_decay_start_step", type=int, default=10**9)
    p.add_argument("--trm_kl_decay_end_step", type=int, default=10**9 + 1)
    p.add_argument("--trm_kl_min_ratio", type=float, default=1.0)
    p.add_argument("--trm_temperature", type=float, default=2.0)
    p.add_argument("--teacher_advantage_gating", type=_bool, default=True)
    p.add_argument("--teacher_advantage_margin", type=float, default=0.02)
    p.add_argument("--teacher_gate_temperature", type=float, default=0.10)
    p.add_argument("--teacher_min_target_prob", type=float, default=0.0)
    p.add_argument("--teacher_gate_floor", type=float, default=0.05)
    p.add_argument("--trm_align_max_steps", type=int, default=4)
    p.add_argument("--trm_early_gamma", type=float, default=1.0)

    # Historical phase schedule remains the default for exact reproduction.
    # The backbone ablation uses the opt-in continuous smooth schedule below.
    p.add_argument("--lr_schedule", choices=("phased", "smooth"), default="phased")
    p.add_argument("--lr_phase_ends", default="30000,50000,70000")
    p.add_argument("--adapter_lr_phases", default="3e-4,8e-5,2e-5")
    p.add_argument("--lora_lr_phases", default="1e-5,3e-6,1e-6")
    p.add_argument("--lr_phase_warmups", default="500,300,300")
    p.add_argument("--lr_min_ratio", type=float, default=0.15)
    p.add_argument("--lr_knot_steps", default="0,500,8000,16000,24000,36000,52000,70000")
    p.add_argument("--adapter_lr_knots", default="0,3e-4,2.2e-4,1e-4,4e-5,1.5e-5,5e-6,1.5e-6")
    p.add_argument("--lora_lr_knots", default="0,1e-5,7e-6,3e-6,1.5e-6,7e-7,3e-7,1e-7")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--adapter_max_grad_norm", type=float, default=2.0)
    p.add_argument("--lora_max_grad_norm", type=float, default=0.50)

    p.add_argument("--resume_checkpoint", default="")
    p.add_argument("--resume_optimizer", type=_bool, default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", type=_bool, default=True)
    p.add_argument("--gradient_checkpointing", type=_bool, default=True)
    p.add_argument("--deterministic_qwen_memory", type=_bool, default=True)
    p.add_argument(
        "--final_only_fast_path",
        type=int,
        choices=(0, 1),
        default=0,
        help="Skip only zero-weight final-only bookkeeping; K-step BPTT is unchanged.",
    )
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--trust_remote_code", type=_bool, default=True)
    p.add_argument("--digit_perm_prob", type=float, default=1.0)
    p.add_argument("--grid_perm_prob", type=float, default=1.0)
    p.add_argument("--transpose_prob", type=float, default=0.5)
    p.add_argument("--eval_k", default="0,1,2,4,8,16,32,64,128")
    p.add_argument("--logging_steps", type=int, default=20)
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--save_steps", type=int, default=1000)
    p.add_argument("--audit_manifest", default="", help="Opt-in audited Sudoku final-only runner manifest")
    args = p.parse_args()
    if args.audit_manifest:
        from figure1_backbone_ladder.sudoku_audit.protocol import validate_args
        validate_args(args)
    final_only_fast_path = _validate_final_only_fast_path(args)
    capture_raw = str(os.environ.get("FIG1_EQUIVALENCE_CAPTURE_DIR", "")).strip()
    equivalence_capture_dir = Path(capture_raw).expanduser() if capture_raw else None

    phase_ends = parse_int_list(args.lr_phase_ends, [30000, 50000, args.max_steps])
    adapter_peaks = parse_float_list(args.adapter_lr_phases, [3e-4, 8e-5, 2e-5])
    lora_peaks = parse_float_list(args.lora_lr_phases, [1e-5, 3e-6, 1e-6])
    phase_warmups = parse_int_list(args.lr_phase_warmups, [500, 300, 300])
    lr_knot_steps = parse_int_list(
        args.lr_knot_steps,
        [0, 500, 8000, 16000, 24000, 36000, 52000, args.max_steps],
    )
    adapter_lr_knots = parse_float_list(
        args.adapter_lr_knots,
        [0.0, 3e-4, 2.2e-4, 1e-4, 4e-5, 1.5e-5, 5e-6, 1.5e-6],
    )
    lora_lr_knots = parse_float_list(
        args.lora_lr_knots,
        [0.0, 1e-5, 7e-6, 3e-6, 1.5e-6, 7e-7, 3e-7, 1e-7],
    )
    if args.lr_schedule == "phased":
        if phase_ends[-1] != int(args.max_steps):
            raise ValueError(f"Final lr_phase_end {phase_ends[-1]} must equal max_steps {args.max_steps}")
        if not (len(phase_ends) == len(adapter_peaks) == len(lora_peaks) == len(phase_warmups)):
            raise ValueError("LR phase lists must have equal lengths")
    else:
        if lr_knot_steps[0] != 0 or lr_knot_steps[-1] != int(args.max_steps):
            raise ValueError(
                f"lr_knot_steps must start at 0 and end at max_steps={args.max_steps}: {lr_knot_steps}"
            )
        if sorted(lr_knot_steps) != lr_knot_steps or len(set(lr_knot_steps)) != len(lr_knot_steps):
            raise ValueError("lr_knot_steps must be strictly increasing")
        if not (len(lr_knot_steps) == len(adapter_lr_knots) == len(lora_lr_knots)):
            raise ValueError("LR knot lists must have equal lengths")

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    validate_resume_checkpoint(args.resume_checkpoint)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.bf16 and device.type == "cuda" else torch.float32
    amp_dtype = torch.bfloat16 if args.bf16 and device.type == "cuda" else None

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from qtrm_backbone_compat import (
        infer_lm_hidden_size,
        load_hidden_state_lm,
        load_tokenizer_compat,
        resolve_lora_target_modules,
        update_runtime_parameter_counts,
        write_runtime_manifest,
    )

    tokenizer = load_tokenizer_compat(args.model_name, trust_remote_code=args.trust_remote_code)
    qwen_base = load_hidden_state_lm(
        args.model_name,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    if tokenizer.pad_token_id is not None:
        qwen_base.config.pad_token_id = tokenizer.pad_token_id
    if args.gradient_checkpointing and hasattr(qwen_base, "gradient_checkpointing_enable"):
        qwen_base.gradient_checkpointing_enable()
    if args.resume_checkpoint:
        qwen = PeftModel.from_pretrained(qwen_base, os.path.join(args.resume_checkpoint, "qwen_lora"), is_trainable=True)
        selected_targets = sorted(
            set().union(*(set(config.target_modules or []) for config in qwen.peft_config.values()))
        )
    else:
        requested_targets = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
        selected_targets = resolve_lora_target_modules(qwen_base, requested_targets)
        qwen = get_peft_model(qwen_base, LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=selected_targets,
        ))
    qwen.print_trainable_parameters()
    requested_targets = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    hidden_size = infer_lm_hidden_size(qwen)
    write_runtime_manifest(
        args.output_dir,
        model_name=args.model_name,
        model=qwen,
        requested_targets=requested_targets,
        selected_targets=selected_targets,
        task="sudoku_cfc_v7",
    )
    cfg = QTRMExactV7Config(
        hidden_dim=args.hidden_dim,
        qwen_hidden_size=hidden_size,
        num_layers=args.adapter_layers,
        num_heads=args.adapter_heads,
        dropout=args.adapter_dropout,
        beta=args.beta,
        symbol_mode="equivariant",
        use_sudoku_diagnostics=args.use_sudoku_diagnostics,
        delta_init_std=args.delta_init_std,
        delta_clip=args.delta_clip,
        logit_clip=args.logit_clip,
        use_peer_messages=args.use_peer_messages,
        use_recurrent_gate=args.use_recurrent_gate,
        inject_gate_bias=args.inject_gate_bias,
        delta_gate_bias=args.delta_gate_bias,
        hidden_refresh=args.hidden_refresh,
        delta_gate_floor=args.delta_gate_floor,
        delta_gate_ceiling=args.delta_gate_ceiling,
        memory_dropout=args.memory_dropout,
    )
    model = QwenConditionedGridTRMExactV7(qwen, cfg).to(device)
    update_runtime_parameter_counts(args.output_dir, model)
    runtime_path = Path(args.output_dir) / "backbone_runtime_manifest.json"
    reference_mode = reference_execution()
    sudoku_audit = execution_audit(
        task="sudoku",
        pipeline={
            "sampler": "CleanFrontierTaskBatcherV7",
            "sampler_update_sync": "preserved_per_microbatch",
            "sampler_host_copies_per_microbatch": 2 if reference_mode else 1,
            "eval_input_cache": not reference_mode,
            "eval_loader_rng_draw": "preserved_every_iteration",
            "pinned_nonblocking_transfer": not reference_mode and device.type == "cuda",
            "sample_order_changed": False,
        },
    )
    sudoku_audit.update({
        "objective_execution_mode": "final_only_fast_path" if final_only_fast_path else "reference",
        "final_only_fast_path": final_only_fast_path,
    })
    if args.audit_manifest:
        from figure1_backbone_ladder.sudoku_audit.batching import SAMPLING_POLICY
        sudoku_audit.update({
            "sampler": "PackedPairTaskBatcher",
            "batch_execution_policy": (SAMPLING_POLICY if args.batch_size == 8 else "logical-pairs-physical2-accum8-v3"),
            "physical_batch_size": args.batch_size,
            "gradient_accumulation": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "logical_sampling_batch_size": 2,
            "sampler_update_sync": "ordered_per_example_after_physical_microbatch_before_next_refresh",
            "sample_order_changed": None,
            "historical_2x8_trajectory_equivalence": "not_claimed",
        })
    update_json_audit(runtime_path, sudoku_audit)
    resume_info = load_non_qwen_adapter(model, args.resume_checkpoint) if args.resume_checkpoint else {"loaded": False}

    primary_ds = SudokuJsonlDatasetV4(
        args.train_jsonl,
        args.max_train_samples,
        source_name="primary",
        group_size=args.primary_group_size,
        group_key=args.primary_group_key,
    )
    datasets = [primary_ds]
    if args.synthetic_jsonl:
        datasets.append(SudokuJsonlDatasetV4(
            args.synthetic_jsonl,
            args.max_synthetic_samples,
            source_name="synthetic",
            group_size=0,
            group_key=args.synthetic_group_key,
        ))
    corpus = MultiSourceSudokuCorpus(datasets)
    train_collator = QTRMSudokuCollatorV4(
        tokenizer,
        args.max_length,
        args.digit_perm_prob,
        args.seed,
        grid_perm_prob=args.grid_perm_prob,
        transpose_prob=args.transpose_prob,
    )
    batcher_class = CleanFrontierTaskBatcherV7
    if args.audit_manifest:
        from figure1_backbone_ladder.sudoku_audit.batching import PackedPairTaskBatcher
        batcher_class = PackedPairTaskBatcher
    train_batcher = batcher_class(
        corpus,
        train_collator,
        args.batch_size,
        seed=args.seed,
        primary_prob_start=args.task_primary_prob_start,
        primary_prob_end=args.task_primary_prob_end,
        source_ramp_steps=args.task_source_ramp_steps,
        uniform_strength=args.task_uniform_strength,
        coverage_strength=args.task_coverage_strength,
        frontier_strength=args.task_frontier_strength,
        hard_strength=args.task_hard_strength,
        frontier_quantile=args.task_frontier_quantile,
        frontier_temperature=args.task_frontier_temperature,
        frontier_min_temperature=args.task_frontier_min_temperature,
        hard_power=args.task_hard_power,
        difficulty_ema=args.task_difficulty_ema,
        probability_refresh_steps=args.task_probability_refresh_steps,
    )
    val_ds = SudokuJsonlDatasetV4(args.val_jsonl, args.max_eval_samples, source_name="validation")
    perm_ds = SudokuJsonlDatasetV4(args.val_perm_jsonl, args.max_eval_samples, source_name="validation_perm") if args.val_perm_jsonl and os.path.isfile(args.val_perm_jsonl) else None
    eval_collator = QTRMSudokuCollatorV4(tokenizer, args.max_length, 0.0, args.seed)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=eval_collator)
    perm_loader = DataLoader(perm_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=eval_collator) if perm_ds else None
    if not reference_mode:
        val_loader = DeterministicEvalBatchCache(val_loader, pin_memory=device.type == "cuda")
        if perm_loader is not None:
            perm_loader = DeterministicEvalBatchCache(perm_loader, pin_memory=device.type == "cuda")
    teacher = build_teacher(args)

    adapter_params, lora_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (lora_params if name.startswith("qwen.") else adapter_params).append(param)
    initial_adapter_lr = adapter_lr_knots[0] if args.lr_schedule == "smooth" else adapter_peaks[0]
    initial_lora_lr = lora_lr_knots[0] if args.lr_schedule == "smooth" else lora_peaks[0]
    optimizer = torch.optim.AdamW(
        [{"params": adapter_params, "lr": initial_adapter_lr}, {"params": lora_params, "lr": initial_lora_lr}],
        weight_decay=args.weight_decay,
    )
    start_step = infer_checkpoint_step(args.resume_checkpoint)
    state: Dict[str, Any] = {}
    if args.resume_checkpoint and _bool(args.resume_optimizer):
        state_path = os.path.join(args.resume_checkpoint, "trainer_state.pt")
        if os.path.isfile(state_path):
            state = torch.load(state_path, map_location="cpu")
            if "optimizer" in state:
                optimizer.load_state_dict(state["optimizer"])
                for st in optimizer.state.values():
                    for k, v in list(st.items()):
                        if torch.is_tensor(v):
                            st[k] = v.to(device)
            if "task_sampler" in state:
                train_batcher.load_state_dict(state["task_sampler"])
            start_step = int(state.get("step", start_step))

    clean_schedules = parse_k_schedule(args.clean_k_schedule)
    probe_schedules = parse_k_schedule(args.frontier_probe_k_schedule)
    segment_schedules = parse_k_schedule(args.frontier_segment_h_schedule)
    eval_k = parse_int_list(args.eval_k, [0, 1, 2, 4, 8, 16, 32, 64, 128])
    best_exact = -1.0
    best_k128 = -1.0
    running: Dict[str, float] = {}
    running_counts: Dict[str, float] = {}
    deferred_running = DeferredScalarAccumulator()
    input_hash = RollingInputHash(
        str(state.get("input_rolling_sha256", "")),
        int(state.get("input_batches_hashed", 0)),
    )
    update_json_audit(runtime_path, {**sudoku_audit, **input_hash.evidence()})

    validate_finite_training_state(model.parameters(), optimizer, step=start_step, context="sudoku initialization/resume")
    numerical_norm_fallback_groups = 0

    print(json.dumps({
        "event": "train_start_v7",
        "method": f"qtrm-sudoku-ablation-v1:{args.curator_mode}",
        "curator_mode": args.curator_mode,
        "start_step": start_step,
        "max_steps": args.max_steps,
        "corpus": corpus.summary(),
        "resume_info": resume_info,
        "lr_schedule": args.lr_schedule,
        "lr_phase_ends": phase_ends,
        "adapter_lr_phases": adapter_peaks,
        "lora_lr_phases": lora_peaks,
        "lr_knot_steps": lr_knot_steps,
        "adapter_lr_knots": adapter_lr_knots,
        "lora_lr_knots": lora_lr_knots,
        "execution_mode": "final_only_fast_path" if final_only_fast_path else "reference",
        "final_only_fast_path": final_only_fast_path,
        "checkpoint_selection_rule": "highest eval exact across locked K; earliest step wins ties",
    }, ensure_ascii=False), flush=True)

    model.train()
    # Keep task memory deterministic while still allowing gradients through LoRA.
    # eval() only disables dropout; it does not disable autograd.  The recurrent
    # adapter remains in train mode and therefore matches the clean formal memory
    # used at evaluation more closely.
    if _bool(args.deterministic_qwen_memory) and model.qwen is not None:
        model.qwen.eval()
    audit = None
    if args.audit_manifest:
        from figure1_backbone_ladder.sudoku_audit.session import Session
        audit = Session(args, model, optimizer, train_batcher, tokenizer, input_hash, deferred_running)
        model._audit_session = audit
        restored = audit.start()
        start_step = audit.completed
        best_exact = restored.get("best_exact", best_exact)
        best_k128 = restored.get("best_k128", best_k128)
        running = restored.get("running", running)
        running_counts = restored.get("running_counts", running_counts)
        numerical_norm_fallback_groups = restored.get("numerical_norm_fallback_groups", 0)
        # Boundary zero is a real restorable initial state, not a completion.
        if not restored:
            audit.boundary(dict(best_exact=best_exact, best_k128=best_k128,
                                running=running, running_counts=running_counts,
                                numerical_norm_fallback_groups=numerical_norm_fallback_groups))
    for step in range(start_step + 1, args.max_steps + 1):
        if audit is not None:
            audit.begin_step(step)
        if args.lr_schedule == "smooth":
            adapter_lr, lr_phase, lr_scale = cosine_knot_lr(step, lr_knot_steps, adapter_lr_knots)
            lora_lr, _, _ = cosine_knot_lr(step, lr_knot_steps, lora_lr_knots)
        else:
            adapter_lr, lr_phase, lr_scale = piecewise_cosine_lr(
                step, phase_ends, adapter_peaks, phase_warmups, args.lr_min_ratio
            )
            lora_lr, _, _ = piecewise_cosine_lr(
                step, phase_ends, lora_peaks, phase_warmups, args.lr_min_ratio
            )
        optimizer.param_groups[0]["lr"] = adapter_lr
        optimizer.param_groups[1]["lr"] = lora_lr
        optimizer.zero_grad(set_to_none=True)
        loss_finiteness = LossFiniteAccumulator()
        capture_effective_loss = 0.0
        capture_final_logits: Optional[torch.Tensor] = None
        capture_final_hidden: Optional[torch.Tensor] = None

        for _micro in range(args.grad_accum):
            if audit is not None:
                audit.before_sample(_micro)
            batch = train_batcher.next_batch(step)
            input_hash.update(
                sample_ids=[
                    f"{group_id}:{row_index}"
                    for group_id, row_index in zip(
                        batch["task_group_id"], batch["task_row_index"]
                    )
                ],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["solution_labels"],
            )
            bd = move_state_batch(batch, device, reference=reference_mode)
            k_clean = choose_stage_value(step - 1, clean_schedules, args.clean_k_stage_steps)
            eligible_frontier_micro = _micro < max(int(args.frontier_microbatches_per_step), 0)
            use_frontier = (
                _bool(args.frontier_enabled)
                and str(args.curator_mode) != "none"
                and eligible_frontier_micro
                and random.random() < ramp_probability(
                    step,
                    args.frontier_start_step,
                    args.frontier_prob_start,
                    args.frontier_prob_end,
                    args.frontier_prob_ramp_steps,
                )
            )
            frontier = None
            if audit is not None:
                audit.record_batch(batch)
            ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" and amp_dtype is not None else nullcontext()
            with ctx:
                # Run the 8B backbone once.  The clean branch keeps gradients through
                # task memory; the CFC probe receives a detached deterministic copy so
                # state selection cannot train or perturb the LM memory path.
                qwen_hidden = model._run_qwen(bd["input_ids"], bd["attention_mask"])
                cell_ctx = model._cell_context(qwen_hidden, bd["attention_mask"], 81)
                probe_ctx = None
                if use_frontier:
                    probe_k = choose_stage_value(step - 1, probe_schedules, args.frontier_probe_stage_steps)
                    segment_h = choose_stage_value(step - 1, segment_schedules, args.frontier_probe_stage_steps)
                    if _bool(args.frontier_deterministic_dynamics):
                        was_training = model.training
                        model.eval()
                        with torch.no_grad():
                            probe_ctx = model._cell_context(qwen_hidden.detach(), bd["attention_mask"], 81).detach()
                        if was_training:
                            model.train()
                        if _bool(args.deterministic_qwen_memory) and model.qwen is not None:
                            model.qwen.eval()
                    else:
                        probe_ctx = cell_ctx.detach()
                    if str(args.curator_mode) == "fixed_mixture":
                        frontier = build_fixed_source_aux_v1(args, model, probe_ctx, bd, probe_k, segment_h)
                    else:
                        frontier = build_clean_start_frontier_v7(args, model, probe_ctx, bd, probe_k, segment_h)
                    if _bool(args.deterministic_qwen_memory) and model.qwen is not None:
                        model.qwen.eval()
                    clean_weights = frontier["clean_weights"]
                else:
                    clean_weights = None

                trm_w = effective_trm_weight(args, step)
                teacher_logits = None
                teacher_weights: List[float] = []
                if teacher is not None and trm_w > 0.0:
                    Tn = min(int(args.trm_align_max_steps), int(k_clean))
                    if Tn > 0:
                        teacher_logits = get_teacher_logits(teacher, batch["puzzle_digits"], Tn)
                        if teacher_logits is not None:
                            teacher_logits = teacher_logits.to(device)
                            teacher_weights = early_power_weights(Tn, args.trm_early_gamma)

                clean_out = model.forward_from_cell_context(
                    cell_ctx=cell_ctx,
                    y0=bd["y0"],
                    given_mask=bd["given_mask"],
                    given_labels=bd["given_labels"],
                    solution_labels=bd["solution_labels"],
                    k_steps=k_clean,
                    teacher_logits=teacher_logits,
                    teacher_step_weights=teacher_weights,
                    final_ce_weight=args.final_ce_weight,
                    deep_ce_weight=args.deep_ce_weight,
                    deep_step_weights=late_power_weights(k_clean, args.deep_gamma),
                    trm_kl_weight=trm_w,
                    trm_temperature=args.trm_temperature,
                    teacher_advantage_gating=args.teacher_advantage_gating,
                    teacher_advantage_margin=args.teacher_advantage_margin,
                    teacher_gate_temperature=args.teacher_gate_temperature,
                    teacher_min_target_prob=args.teacher_min_target_prob,
                    teacher_gate_floor=args.teacher_gate_floor,
                    improvement_ce_weight=args.improvement_ce_weight,
                    improvement_step_weights=late_power_weights(k_clean, args.improvement_gamma, args.improvement_start_frac),
                    improvement_margin=args.improvement_margin,
                    nongiven_only_loss=args.nongiven_only_loss,
                    hard_cell_weight=args.hard_cell_weight,
                    hard_cell_fraction=args.hard_cell_fraction,
                    puzzle_cvar_weight=args.puzzle_cvar_weight,
                    puzzle_cvar_fraction=args.puzzle_cvar_fraction,
                    margin_weight=args.margin_weight,
                    margin_target=args.margin_target,
                    worst_margin_weight=args.worst_margin_weight,
                    worst_margin_temperature=args.worst_margin_temperature,
                    logit_l2_weight=args.logit_l2_weight,
                    structural_weight=args.structural_weight,
                    deep_structural_weight=args.deep_structural_weight,
                    monotone_weight=args.monotone_weight,
                    monotone_confidence=args.monotone_confidence,
                    monotone_margin=args.monotone_margin,
                    sample_weights=clean_weights,
                    return_history=not final_only_fast_path,
                    return_final_hidden=(
                        equivalence_capture_dir is not None
                        and step == start_step + 1
                        and _micro == 0
                    ),
                    final_only_fast_path=final_only_fast_path,
                )
                if (
                    equivalence_capture_dir is not None
                    and step == start_step + 1
                    and _micro == 0
                ):
                    capture_final_logits = clean_out["logits"].detach().float().cpu().clone()
                    capture_final_hidden = (
                        clean_out["final_hidden_state"].detach().float().cpu().clone()
                    )
                total_loss = clean_out["loss"]
                frontier_out = None
                if frontier is not None and frontier["active_indices"].numel() > 0:
                    idx = frontier["active_indices"]
                    selected_logits = _slice_tensor(frontier["selected_logits"], idx)
                    selected_hidden = _slice_tensor(frontier["selected_hidden"], idx)
                    sub_ctx = _slice_tensor(probe_ctx if probe_ctx is not None else cell_ctx.detach(), idx)
                    sub_gm = _slice_tensor(bd["given_mask"], idx)
                    sub_gl = _slice_tensor(bd["given_labels"], idx)
                    sub_labels = _slice_tensor(bd["solution_labels"], idx)
                    sub_weights = _slice_tensor(frontier["frontier_weights"], idx)
                    segment_h = int(round(frontier["info"]["frontier_segment_h"]))
                    frontier_was_training = model.training
                    if _bool(args.frontier_deterministic_dynamics):
                        model.eval()
                    frontier_out = model.forward_from_cell_context(
                        cell_ctx=sub_ctx,
                        y0=selected_logits.softmax(dim=-1),
                        given_mask=sub_gm,
                        given_labels=sub_gl,
                        solution_labels=sub_labels,
                        k_steps=segment_h,
                        final_ce_weight=1.0,
                        deep_ce_weight=0.35,
                        deep_step_weights=late_power_weights(segment_h, 2.0),
                        trm_kl_weight=0.0,
                        improvement_ce_weight=0.08,
                        improvement_step_weights=late_power_weights(segment_h, 2.0, 0.25),
                        nongiven_only_loss=True,
                        hard_cell_weight=0.15,
                        hard_cell_fraction=args.hard_cell_fraction,
                        puzzle_cvar_weight=0.05,
                        puzzle_cvar_fraction=args.puzzle_cvar_fraction,
                        margin_weight=0.04,
                        margin_target=args.margin_target,
                        worst_margin_weight=0.04,
                        worst_margin_temperature=args.worst_margin_temperature,
                        logit_l2_weight=args.logit_l2_weight,
                        structural_weight=0.08,
                        deep_structural_weight=0.02,
                        monotone_weight=0.05,
                        monotone_confidence=args.monotone_confidence,
                        monotone_margin=args.monotone_margin,
                        sample_weights=sub_weights,
                        initial_logits_override=selected_logits,
                        initial_hidden_state=selected_hidden,
                        return_history=True,
                    )
                    if frontier_was_training:
                        model.train()
                    if _bool(args.deterministic_qwen_memory) and model.qwen is not None:
                        model.qwen.eval()
                    e0 = sudoku_energy_per_sample(
                        selected_logits.detach(), sub_labels, sub_gm,
                        ce_weight=args.frontier_energy_ce_weight,
                        conflict_weight=args.frontier_energy_conflict_weight,
                        hard_cell_weight=args.frontier_energy_hard_cell_weight,
                        hard_cell_fraction=args.frontier_energy_hard_cell_fraction,
                    )
                    e1 = sudoku_energy_per_sample(
                        frontier_out["logits"], sub_labels, sub_gm,
                        ce_weight=args.frontier_energy_ce_weight,
                        conflict_weight=args.frontier_energy_conflict_weight,
                        hard_cell_weight=args.frontier_energy_hard_cell_weight,
                        hard_cell_fraction=args.frontier_energy_hard_cell_fraction,
                    )
                    d_train = contraction_defect(e1, e0.detach(), segment_h, args.frontier_rho, args.frontier_energy_floor)
                    norm_w = sub_weights / sub_weights.sum().clamp_min(1e-8)
                    defect_loss = (torch.relu(d_train - float(args.frontier_gamma)).pow(2) * norm_w).sum()
                    active_frac = float(idx.numel()) / float(bd["y0"].shape[0])
                    use_defect = (
                        str(args.curator_mode) == "cfc"
                        and _bool(args.frontier_use_contraction_loss)
                        and float(args.frontier_contraction_weight) > 0.0
                    )
                    frontier_total = frontier_out["loss"] + (float(args.frontier_contraction_weight) * defect_loss if use_defect else 0.0)
                    total_loss = total_loss + float(args.frontier_aux_weight) * active_frac * frontier_total
                    frontier_out["loss_frontier_contraction"] = defect_loss.detach()
                    frontier_out["frontier_train_defect_mean"] = d_train.detach().mean()

                # Task-level curation is updated from the always-on supervised
                # clean branch for every microbatch.  Do not switch to the longer CFC
                # probe score on frontier batches: mixing horizons would make two
                # otherwise identical tasks appear to have different difficulty merely
                # because one happened to be CFC-eligible.
                task_scores, task_defects, task_stats = task_scores_from_output(clean_out, bd)
                update_task_scores(
                    train_batcher, bd["task_group_id"], task_scores, task_defects,
                    reference=reference_mode,
                )
            loss = total_loss / float(args.grad_accum)
            if equivalence_capture_dir is not None and step == start_step + 1:
                capture_effective_loss += float(loss.detach().float().cpu())
            loss_finiteness.add(loss)
            if audit is not None:
                audit.before_backward(loss)
            loss.backward()
            if audit is not None:
                audit.after_backward()

            clean_for_log = dict(clean_out)
            clean_for_log["loss"] = total_loss.detach()
            if reference_mode:
                add_running(running, running_counts, clean_for_log)
                add_scalar_running(running, running_counts, "clean_k", float(k_clean))
                add_scalar_running(running, running_counts, "frontier_batch_fraction", float(frontier is not None))
                if frontier is not None:
                    for k, v in frontier["info"].items():
                        add_scalar_running(running, running_counts, k, v)
                if frontier_out is not None:
                    for key in ("loss_final_ce", "loss_deep_ce", "loss_structural", "loss_frontier_contraction", "frontier_train_defect_mean"):
                        if key in frontier_out:
                            add_scalar_running(running, running_counts, f"frontier_{key}", frontier_out[key])
                for k, v in task_stats.items():
                    add_scalar_running(running, running_counts, k, v)
            else:
                _add_deferred_output(deferred_running, clean_for_log)
                deferred_running.add("clean_k", float(k_clean))
                deferred_running.add("frontier_batch_fraction", float(frontier is not None))
                if frontier is not None:
                    for k, v in frontier["info"].items():
                        deferred_running.add(k, v)
                if frontier_out is not None:
                    for key in ("loss_final_ce", "loss_deep_ce", "loss_structural", "loss_frontier_contraction", "frontier_train_defect_mean"):
                        if key in frontier_out:
                            deferred_running.add(f"frontier_{key}", frontier_out[key])
                for k, v in task_stats.items():
                    deferred_running.add(k, v)
            for source in corpus.source_names():
                sources = list(batch.get("task_source", []))
                value = float(sum(s == source for s in sources) / max(len(sources), 1))
                if reference_mode:
                    add_scalar_running(
                        running, running_counts, f"task_source_{source}_fraction", value
                    )
                else:
                    deferred_running.add(f"task_source_{source}_fraction", value)

        if equivalence_capture_dir is not None and step == start_step + 1:
            _save_equivalence_capture(
                equivalence_capture_dir,
                "pre_step.pt",
                {
                    "schema": "figure1-equivalence-capture-v1",
                    "task": "sudoku",
                    "execution_mode": "final_only_fast_path" if final_only_fast_path else "reference",
                    "optimizer_step": step,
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
        if audit is not None:
            audit.pre_update(loss_finiteness.flag)
        clip_report = clip_grad_groups_(
            [GradientGroup("adapter", adapter_params, args.adapter_max_grad_norm),
             GradientGroup("lora", lora_params, args.lora_max_grad_norm)],
            loss_finite=loss_finiteness.flag, step=step,
        )
        adapter_grad_norm = clip_report.norms["adapter"]
        lora_grad_norm = clip_report.norms["lora"]
        if reference_mode:
            adapter_grad_norm, lora_grad_norm = float(adapter_grad_norm), float(lora_grad_norm)
        numerical_norm_fallback_groups += len(clip_report.fallback_groups)
        sudoku_audit["numerical_norm_fallback_groups"] = numerical_norm_fallback_groups
        sudoku_audit["numerical_guarded_updates_this_run"] = step - start_step
        if audit is not None:
            audit.after_clip(clip_report)
        optimizer.step()
        if audit is not None:
            audit.after_optimizer()
            sudoku_audit["effective_updates_committed_this_run"] = audit.completed - start_step
        if equivalence_capture_dir is not None and step == start_step + 1:
            _save_equivalence_capture(
                equivalence_capture_dir,
                "post_step.pt",
                {
                    "schema": "figure1-equivalence-capture-v1",
                    "task": "sudoku",
                    "execution_mode": "final_only_fast_path" if final_only_fast_path else "reference",
                    "optimizer_step": step,
                    "trainable_parameter_names": sorted(
                        name for name, parameter in model.named_parameters()
                        if parameter.requires_grad
                    ),
                    "parameters": _capture_trainable_tensors(model, gradients=False),
                },
            )

        if step % args.logging_steps == 0:
            if reference_mode:
                logged_values = {
                    k: v / max(running_counts.get(k, 1.0), 1e-8)
                    for k, v in sorted(running.items())
                }
            else:
                deferred_running.add("adapter_grad_norm", adapter_grad_norm)
                deferred_running.add("lora_grad_norm", lora_grad_norm)
                logged_values = deferred_running.averages()
            payload: Dict[str, Any] = {
                "step": step,
                "curator_mode": args.curator_mode,
                "frontier_use_contraction_loss": bool(args.frontier_use_contraction_loss),
                "lr_schedule": args.lr_schedule,
                "lr_phase": lr_phase,
                "lr_scale": lr_scale,
                "adapter_lr": adapter_lr,
                "lora_lr": lora_lr,
                "adapter_grad_norm": float(logged_values.pop("adapter_grad_norm", adapter_grad_norm)),
                "lora_grad_norm": float(logged_values.pop("lora_grad_norm", lora_grad_norm)),
                "frontier_probability_eligible": ramp_probability(
                    step, args.frontier_start_step, args.frontier_prob_start, args.frontier_prob_end, args.frontier_prob_ramp_steps
                ),
                "frontier_probability_effective": ramp_probability(
                    step, args.frontier_start_step, args.frontier_prob_start, args.frontier_prob_end, args.frontier_prob_ramp_steps
                ) * min(max(int(args.frontier_microbatches_per_step), 0), int(args.grad_accum)) / max(int(args.grad_accum), 1),
                "trm_kl_weight_effective": effective_trm_weight(args, step),
                **sudoku_audit,
                **input_hash.evidence(),
            }
            payload.update(logged_values)
            payload.update(train_batcher.diagnostics(step))
            print(json.dumps(compact_log(payload), sort_keys=True), flush=True)
            with open(os.path.join(args.output_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(compact_log(payload), sort_keys=True) + "\n")
            running, running_counts = {}, {}
            update_json_audit(runtime_path, {**sudoku_audit, **input_hash.evidence()})

        if step % args.eval_steps == 0 or step == args.max_steps:
            if audit is not None:
                audit.eval_begin()
            metrics = evaluate(model, val_loader, device, eval_k, amp_dtype, prefix="eval_")
            if perm_loader is not None:
                metrics.update(evaluate(model, perm_loader, device, eval_k, amp_dtype, prefix="eval_perm_"))
            if audit is not None:
                audit.eval_end()
            metrics["step"] = step
            metrics.update(sudoku_audit)
            metrics.update(input_hash.evidence())
            print(json.dumps(compact_log(metrics), sort_keys=True), flush=True)
            with open(os.path.join(args.output_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(compact_log(metrics), sort_keys=True) + "\n")
            raw_exact = max([float(v) for k, v in metrics.items() if k.startswith("eval_k") and k.endswith("_exact")], default=-1.0)
            k128_exact = float(metrics.get("eval_k128_exact", -1.0))
            if raw_exact > best_exact:
                best_exact = raw_exact
                save_checkpoint_v7(
                    model, tokenizer, args.output_dir, step, optimizer,
                    "best-exact", train_batcher, input_hash.evidence(),
                )
            if k128_exact > best_k128:
                best_k128 = k128_exact
                save_checkpoint_v7(
                    model, tokenizer, args.output_dir, step, optimizer,
                    "best-k128", train_batcher, input_hash.evidence(),
                )
            with open(os.path.join(args.output_dir, "best_exact.json"), "w", encoding="utf-8") as f:
                json.dump({"step": step, "best_exact": best_exact, "best_k128": best_k128}, f, indent=2)
            model.train()
            if _bool(args.deterministic_qwen_memory) and model.qwen is not None:
                model.qwen.eval()

        if step % args.save_steps == 0 or step == args.max_steps:
            save_checkpoint_v7(
                model, tokenizer, args.output_dir, step, optimizer,
                "", train_batcher, input_hash.evidence(),
            )

        if audit is not None and audit.boundary(dict(
            best_exact=best_exact, best_k128=best_k128, running=running,
            running_counts=running_counts,
            numerical_norm_fallback_groups=numerical_norm_fallback_groups,
        )):
            break

    update_json_audit(runtime_path, {**sudoku_audit, **input_hash.evidence()})


if __name__ == "__main__":
    main()
