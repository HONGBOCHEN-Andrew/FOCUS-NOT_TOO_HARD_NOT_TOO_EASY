from __future__ import annotations
from review_logging import compact_log

import argparse
import json
import math
import os
import random
import re
import time
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from table2_baselines.numerics import (
    GradientGroup, LossFiniteAccumulator, clip_grad_groups_,
    numerical_policy_audit, validate_finite_training_state,
)
import torch.nn.functional as F
from torch.utils.data import DataLoader

from deterministic_rng import python_rng, seed_global_torch, torch_generator
from experiment_fingerprint import canonical_args_fingerprint, write_initialization_fingerprint
from reset_replay_memory import prepare_replay_state, record_first_replay_event
from focus_selection import (
    SelectionAudit, enabled as selector_experiment_enabled, selector_mode,
    selection_packet, validate_selector_contract,
)
from table2_baselines.performance import (
    OrderedScalarLog, RollingInputHash, reference_execution, pack_host_scalars, update_json_audit,
)

from .frontier_task_sampler_v7 import CleanFrontierTaskBatcherV7
from .qtrm_model_exact_v7 import QTRMExactV7Config, QwenConditionedGridTRMExactV7
from .sudoku_data_v4 import MultiSourceSudokuCorpus, QTRMSudokuCollatorV4, SudokuJsonlDatasetV4
from .sudoku_utils import corrupt_answer_state, soft_sudoku_constraint_per_sample
from .sudoku_training_performance import (
    DeterministicEvalBatchCache,
    move_state_batch,
    packed_training_diagnostics,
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


SUDOKU_MATCHED_VARIANT_CONTRACTS: Dict[str, Dict[str, Any]] = {
    # Fixed is deliberately independent of trajectory defect and eligibility.
    # It receives the same scheduled auxiliary-update opportunities and executes
    # the same long recurrent probe, but samples its state source from a frozen
    # clean/corrupt/self mixture.
    "fixed": {
        "curator_mode": "fixed_mixture",
        "frontier_use_contraction_loss": False,
        "state_source": "fixed_clean_corrupt_self_mixture",
        "selection": "fixed_source_rng",
    },
    # Random and Energy-Hard use the exact same trajectory, candidate times, and
    # unresolved-task gate as CFC. Only the selector is changed.
    "random": {
        "curator_mode": "random_trajectory",
        "frontier_use_contraction_loss": False,
        "state_source": "clean_trajectory_full_state",
        "selection": "uniform_eligible_candidate",
    },
    "energy_hard": {
        "curator_mode": "energy_hard",
        "frontier_use_contraction_loss": False,
        "state_source": "clean_trajectory_full_state",
        "selection": "maximum_energy_eligible_candidate",
    },
    # Frontier Only isolates defect-based state selection from the differentiable
    # defect penalty. It shares CFC's selector but not its regularizer.
    "frontier_only": {
        "curator_mode": "cfc",
        "frontier_use_contraction_loss": False,
        "state_source": "clean_trajectory_full_state",
        "selection": "nearest_contraction_frontier",
    },
    "cfc": {
        "curator_mode": "cfc",
        "frontier_use_contraction_loss": True,
        "state_source": "clean_trajectory_full_state",
        "selection": "nearest_contraction_frontier",
    },
}


def sudoku_matched_variant_contract(name: str) -> Dict[str, Any]:
    """Return the frozen task-specific contract for one matched Sudoku arm."""
    key = str(name).strip().lower()
    if key not in SUDOKU_MATCHED_VARIANT_CONTRACTS:
        allowed = ", ".join(SUDOKU_MATCHED_VARIANT_CONTRACTS)
        raise ValueError(f"unsupported Sudoku matched variant {name!r}; choose one of: {allowed}")
    return dict(SUDOKU_MATCHED_VARIANT_CONTRACTS[key])


def parse_float_list(raw: str, default: Sequence[float]) -> List[float]:
    vals = [float(x) for x in str(raw).replace(";", ",").replace("|", ",").split(",") if x.strip()]
    return vals or list(default)


def choose_stage_value(
    step: int,
    stages: List[List[int]],
    stage_steps: int,
    rng: Optional[random.Random] = None,
) -> int:
    idx = min(max(int(step), 0) // max(int(stage_steps), 1), len(stages) - 1)
    chooser = rng if rng is not None else random
    return chooser.choice(stages[idx])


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


def save_checkpoint_v7(model, tokenizer, out_dir: str, step: int, optimizer=None, tag: str = "", task_sampler=None, input_trace=None) -> str:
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
        if input_trace is not None:
            state["input_trace"] = input_trace.evidence()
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
    rng: Optional[random.Random] = None,
    residual_values: Optional[Sequence[float]] = None,
    residual_bonus: float = 0.0,
) -> Tuple[int, str, bool]:
    """Select one state from the *same* clean-trajectory candidate pool.

    ``cfc`` minimizes distance to the contraction frontier. ``energy_hard``
    selects the highest-energy eligible state, and ``random_trajectory`` samples
    uniformly.  The latter two are compute-matched curator baselines: candidate
    generation and the no-gradient clean rollout are unchanged.
    """
    if not (len(defect_values) == len(energy_values) == len(times)) or not times:
        raise ValueError("defect_values, energy_values, and times must have equal non-zero length")
    if residual_values is not None and len(residual_values) != len(times):
        raise ValueError("residual_values must have the same length as times")
    mode = str(selection_mode).strip().lower()
    residual = [0.0] * len(times) if residual_values is None else [float(x) for x in residual_values]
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
                abs(float(defect_values[i]) - float(gamma))
                - float(residual_bonus) * residual[i],
                -float(energy_values[i]),
                int(times[i]),
            ),
        )
        prefix = "frontier"
    elif mode == "energy_hard":
        # Defect is not a tie-breaker for this control: Energy-Hard must be
        # causally independent of the CFC score. Earliest time breaks exact
        # energy ties deterministically.
        chosen = max(valid, key=lambda i: (float(energy_values[i]), -int(times[i])))
        prefix = "energy_hard"
    elif mode == "random_trajectory":
        chooser = rng if rng is not None else random
        chosen = chooser.choice(valid)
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


def _sudoku_auxiliary_gradient_parameter_groups(
    model: torch.nn.Module,
) -> Dict[str, List[torch.nn.Parameter]]:
    """Select only the three causal parameter groups required by the smoke.

    In particular, arbitrary non-Qwen prediction heads are not recurrent-adapter
    or task-memory evidence and are deliberately excluded from this contract.
    """
    task_memory_prefixes = (
        "memory_proj",
        "cell_queries",
        "pos_embed",
        "row_embed",
        "col_embed",
        "box_embed",
        "cell_cross_attn",
        "cell_norm",
    )
    recurrent_prefixes = (
        "semantic_symbol_embed",
        "input_proj",
        "state_inject",
        "inject_gate",
        "recurrent_norm",
        "blocks",
        "peer_message",
        "post_step_norm",
        "delta_head",
        "delta_gate",
    )

    def matches(name: str, prefixes: Sequence[str]) -> bool:
        return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)

    groups: Dict[str, List[torch.nn.Parameter]] = {
        "recurrent": [],
        "task_memory": [],
        "lora": [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lower = name.lower()
        if "lora_" in lower:
            groups["lora"].append(parameter)
        elif matches(name, task_memory_prefixes):
            groups["task_memory"].append(parameter)
        elif matches(name, recurrent_prefixes):
            groups["recurrent"].append(parameter)
    return groups


def verify_auxiliary_gradient_contract(
    auxiliary_loss: torch.Tensor,
    recurrent_params: Sequence[torch.nn.Parameter],
    task_memory_params: Sequence[torch.nn.Parameter],
    lora_params: Sequence[torch.nn.Parameter],
) -> Dict[str, float]:
    """Verify gradients from the process-state objective alone.

    This smoke-only check intentionally uses ``autograd.grad`` before the normal
    clean-plus-auxiliary backward pass. It cannot be satisfied by gradients from
    the always-on clean branch.
    """
    if not auxiliary_loss.requires_grad:
        raise RuntimeError("auxiliary gradient contract failed: auxiliary loss is detached")
    grouped_params = {
        "recurrent": list(recurrent_params),
        "task_memory": list(task_memory_params),
        "lora": list(lora_params),
    }
    empty = [name for name, params in grouped_params.items() if not params]
    if empty:
        raise RuntimeError(
            "auxiliary gradient contract failed: no parameters for groups "
            + ", ".join(empty)
        )
    params = [
        parameter
        for group in ("recurrent", "task_memory", "lora")
        for parameter in grouped_params[group]
    ]
    grads = torch.autograd.grad(
        auxiliary_loss,
        params,
        retain_graph=True,
        allow_unused=True,
    )

    def summarize(group: str, group_grads: Sequence[Optional[torch.Tensor]]) -> Dict[str, float]:
        connected = [grad for grad in group_grads if grad is not None]
        if not connected:
            raise RuntimeError(f"auxiliary gradient contract failed: {group} is disconnected")
        if any(not bool(torch.isfinite(grad).all().item()) for grad in connected):
            raise RuntimeError(f"auxiliary gradient contract failed: {group} has non-finite gradients")
        norm_sq = sum(float(grad.detach().float().pow(2).sum().item()) for grad in connected)
        norm = math.sqrt(max(norm_sq, 0.0))
        if not math.isfinite(norm) or norm <= 0.0:
            raise RuntimeError(f"auxiliary gradient contract failed: {group} gradient norm is {norm}")
        return {
            f"aux_gradient_{group}_norm": norm,
            f"aux_gradient_{group}_connected_tensors": float(len(connected)),
        }

    result: Dict[str, float] = {}
    offset = 0
    for group in ("recurrent", "task_memory", "lora"):
        width = len(grouped_params[group])
        result.update(summarize(group, grads[offset: offset + width]))
        offset += width
    result["aux_gradient_adapter_norm"] = math.sqrt(
        result["aux_gradient_recurrent_norm"] ** 2
        + result["aux_gradient_task_memory_norm"] ** 2
    )
    return result


def _effective_frontier_defect_weighting(args) -> float:
    """Disable all defect-dependent weighting for selection-only controls."""
    allowed = str(args.curator_mode) == "cfc" or str(args.defect_regularizer_scope) == "all_trajectory"
    if not allowed or not _bool(args.frontier_use_contraction_loss):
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
def probe_clean_trajectory_v3(
    model,
    cell_ctx: torch.Tensor,
    bd: Dict[str, Any],
    probe_k: int,
) -> Dict[str, Any]:
    """Run the one shared no-gradient trajectory probe used by all five arms.

    Keeping this rollout outside the selector prevents Fixed from accidentally
    running a second probe and guarantees that selector controls see numerically
    identical candidate states for the same seed, step, and microbatch.
    """
    was_training = model.training
    qwen_was_training = bool(model.qwen.training) if getattr(model, "qwen", None) is not None else False
    model.eval()
    probe_k = max(int(probe_k), 1)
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

    logits_seq = torch.cat(
        [out["initial_logits"].float().unsqueeze(1), out["logits_history"].float()],
        dim=1,
    )
    hidden_seq = torch.cat(
        [out["initial_hidden_state"].unsqueeze(1), out["hidden_history"]],
        dim=1,
    )
    labels = bd["solution_labels"].long()
    unknown = ~bd["given_mask"].bool()
    final_logits = logits_seq[:, -1]
    final_wrong = (final_logits.argmax(dim=-1) != labels) & unknown
    wrong_frac_final = final_wrong.float().sum(dim=1) / unknown.float().sum(dim=1).clamp_min(1.0)
    return {
        "probe_k": int(probe_k),
        "logits_seq": logits_seq.detach(),
        "hidden_seq": hidden_seq.detach(),
        "final_exact": (~final_wrong.any(dim=1)).detach(),
        "wrong_frac_final": wrong_frac_final.detach(),
        "final_struct": soft_sudoku_constraint_per_sample(final_logits).clamp(0.0, 1.0).detach(),
    }


@torch.no_grad()
def build_clean_start_frontier_v7(
    args,
    model,
    cell_ctx: torch.Tensor,
    bd: Dict[str, Any],
    probe_k: int,
    segment_h: int,
    selection_rng: Optional[random.Random] = None,
    trajectory_probe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Select a state from the model's actual clean trajectory.

    CFC-v7 does not interpolate from the target.  It rolls out the exact formal
    clean-start state, keeps the full recurrent state (logits and hidden state), and
    selects the nearest finite-horizon frontier (or a uniform eligible state
    when the explicit selector-only Random control is requested).
    """
    probe_k = max(int(probe_k), int(segment_h), 1)
    segment_h = max(1, min(int(segment_h), probe_k))
    probe = trajectory_probe or probe_clean_trajectory_v3(model, cell_ctx, bd, probe_k)
    if int(probe["probe_k"]) != probe_k:
        raise ValueError(f"trajectory probe K={probe['probe_k']} does not match requested K={probe_k}")
    logits_seq = probe["logits_seq"]
    hidden_seq = probe["hidden_seq"]
    labels = bd["solution_labels"].long()
    unknown = ~bd["given_mask"].bool()

    requested = sorted(set(max(0, t) for t in parse_int_list(args.frontier_start_times, [0, 2, 4, 8, 12, 16, 24, 32])))
    times = [t for t in requested if t + segment_h <= probe_k]
    if not times:
        times = [0]
    before_list, after_list, residual_list = [], [], []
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
        candidate_wrong = (logits_seq[:, t].argmax(dim=-1) != labels) & unknown
        residual_list.append(
            candidate_wrong.float().sum(dim=1)
            / unknown.float().sum(dim=1).clamp_min(1.0)
        )
    e_before = torch.stack(before_list, dim=1)
    e_after = torch.stack(after_list, dim=1)
    candidate_residual = torch.stack(residual_list, dim=1)
    defects = contraction_defect(
        e_after, e_before, segment_h, args.frontier_rho, args.frontier_energy_floor
    )

    wrong_frac_final = probe["wrong_frac_final"]
    final_exact = probe["final_exact"]
    final_struct = probe["final_struct"]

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
            selection_mode=selector_mode(args, "sudoku", args.curator_mode),
            rng=selection_rng,
            residual_values=[float(candidate_residual[b, q].item()) for q in range(len(times))],
            residual_bonus=float(args.frontier_residual_bonus),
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
    selected_residual = candidate_residual[batch_idx, selected_j]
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
        "frontier_candidate_residual_mean": float(selected_residual[active].mean().item()) if active.any() else 0.0,
        "frontier_wrong_fraction": float(selected_wrong_frac[active].mean().item()) if active.any() else 0.0,
        "task_score_mean": float(task_score.mean().item()),
    }
    for kind, frac in kind_counts.items():
        info[f"frontier_kind_{kind}_fraction"] = frac
    selection_evidence = None
    if selector_experiment_enabled(args):
        # Preserve the inherited gate: omit examples solved at the probe endpoint.
        # It is NOT an added per-candidate exactness gate.
        eligible = e_before >= float(args.frontier_residual_energy_min)
        missing = ~eligible.any(dim=1)
        eligible[missing] = True  # same low-energy fallback as the native selector
        eligible &= active[:, None]
        selection_evidence = selection_packet(
            selector=args.focus_selector, times=times, eligible=eligible,
            selected=selected_j, energy=e_before, defects=defects,
            probe_k=probe_k, h=segment_h,
        )
    return {
        "selection_evidence": selection_evidence,
        "active_indices": active_idx,
        "selected_logits": selected_logits.detach(),
        "selected_hidden": selected_hidden.detach(),
        "frontier_weights": frontier_weights.detach(),
        "clean_weights": clean_weights.detach(),
        "task_scores": task_score.detach(),
        "task_defects": max_defect.detach(),
        "selected_defects": selected_defect.detach(),
        "clean_initial_hidden": hidden_seq[:, 0].detach(),
        "selected_times": selected_t.detach(),
        "info": info,
    }


@torch.no_grad()
def build_fixed_source_aux_legacy_v1(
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


@torch.no_grad()
def _build_corrupted_start_deterministic(
    args,
    bd: Dict[str, Any],
    generator: torch.Generator,
    parameter_rng: random.Random,
) -> torch.Tensor:
    lo, hi = sorted((float(args.corrupt_mask_prob_min), float(args.corrupt_mask_prob_max)))
    mask_p = lo + parameter_rng.random() * (hi - lo)
    lo, hi = sorted((float(args.corrupt_flip_prob_min), float(args.corrupt_flip_prob_max)))
    flip_p = lo + parameter_rng.random() * (hi - lo)
    y, _ = corrupt_answer_state(
        bd["solution_labels"],
        bd["given_mask"],
        bd["given_labels"],
        mask_prob=mask_p,
        flip_prob=flip_p,
        confidence=float(args.corrupt_confidence),
        generator=generator,
    )
    return y.to(device=bd["y0"].device, dtype=bd["y0"].dtype)


@torch.no_grad()
def build_fixed_source_aux_v2(
    args,
    model,
    cell_ctx: torch.Tensor,
    bd: Dict[str, Any],
    probe_k: int,
    segment_h: int,
    source_rng: random.Random,
    self_time_rng: random.Random,
    corrupt_parameter_rng: random.Random,
    corrupt_generator: torch.Generator,
    trajectory_probe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """A genuinely fixed clean/corrupt/self state mixture.

    The optional clean probe is executed only to match recurrent compute and to
    supply self-rollout states.  CFC eligibility, defect, gamma, and residual
    weights never control whether the scheduled update happens or how it is
    weighted.  This is the baseline required by the paper's causal claim.
    """
    B = bd["y0"].shape[0]
    probe_k = max(int(probe_k), int(segment_h), 1)
    run_probe = bool(args.fixed_compute_match_probe) or float(args.fixed_self_prob) > 0.0
    logits_seq = hidden_seq = None
    final_exact = torch.zeros((B,), dtype=torch.bool, device=bd["y0"].device)
    wrong_frac_final = torch.ones((B,), dtype=torch.float32, device=bd["y0"].device)
    final_struct = torch.ones((B,), dtype=torch.float32, device=bd["y0"].device)
    if run_probe:
        probe = trajectory_probe or probe_clean_trajectory_v3(model, cell_ctx, bd, probe_k)
        if int(probe["probe_k"]) != probe_k:
            raise ValueError(f"trajectory probe K={probe['probe_k']} does not match requested K={probe_k}")
        logits_seq = probe["logits_seq"]
        hidden_seq = probe["hidden_seq"]
        wrong_frac_final = probe["wrong_frac_final"]
        final_exact = probe["final_exact"]
        final_struct = probe["final_struct"]

    probs = [
        max(float(args.fixed_clean_prob), 0.0),
        max(float(args.fixed_corrupt_prob), 0.0),
        max(float(args.fixed_self_prob), 0.0),
    ]
    total = sum(probs)
    if total <= 0.0:
        raise ValueError("fixed source probabilities must sum to a positive value")
    probs = [p / total for p in probs]

    gm, gl = bd["given_mask"], bd["given_labels"]
    clean_logits = logits_from_probs(bd["y0"], gm, gl).float()
    clean_hidden = model._make_symbol_state(cell_ctx.detach(), clean_logits.softmax(-1), gm, gl)
    corrupt_probs = _build_corrupted_start_deterministic(
        args, bd, corrupt_generator, corrupt_parameter_rng
    )
    corrupt_logits = logits_from_probs(corrupt_probs, gm, gl).float()
    corrupt_hidden = model._make_symbol_state(cell_ctx.detach(), corrupt_logits.softmax(-1), gm, gl)

    self_times = [
        t for t in parse_int_list(args.fixed_self_times, [2, 4, 8, 12, 16, 24, 32])
        if 0 <= t <= probe_k
    ]
    if not self_times:
        self_times = [min(probe_k, logits_seq.shape[1] - 1) if logits_seq is not None else 0]

    selected_logits = clean_logits.clone()
    selected_hidden = clean_hidden.clone()
    selected_t = torch.zeros((B,), dtype=torch.long, device=bd["y0"].device)
    source_names: List[str] = []
    for b in range(B):
        r = source_rng.random()
        if r < probs[0]:
            source = "clean"
        elif r < probs[0] + probs[1]:
            source = "corrupt"
            selected_logits[b] = corrupt_logits[b]
            selected_hidden[b] = corrupt_hidden[b]
        else:
            source = "self"
            if logits_seq is None or hidden_seq is None:
                # A zero-self configuration can disable the probe.  Fail closed to
                # clean rather than borrowing any CFC eligibility decision.
                source = "clean"
            else:
                t = self_times[self_time_rng.randrange(len(self_times))]
                selected_t[b] = int(t)
                selected_logits[b] = logits_seq[b, t]
                selected_hidden[b] = hidden_seq[b, t]
        source_names.append(source)

    labels = bd["solution_labels"].long()
    unknown = ~gm.bool()
    selected_wrong = (selected_logits.argmax(dim=-1) != labels) & unknown
    selected_wrong_frac = selected_wrong.float().sum(dim=1) / unknown.float().sum(dim=1).clamp_min(1.0)
    task_score = _shared_clean_task_score(wrong_frac_final, final_exact, final_struct)
    clean_weights = (float(args.clean_solved_weight) + float(args.clean_failure_boost) * task_score).clamp(
        float(args.clean_solved_weight), float(args.clean_weight_cap)
    )

    gate_policy = str(args.fixed_gate_policy).strip().lower()
    if gate_policy == "all":
        active = torch.ones_like(final_exact)
    elif gate_policy == "unresolved":
        active = ~final_exact
    else:
        raise ValueError(f"unsupported fixed_gate_policy={args.fixed_gate_policy!r}")

    weight_policy = str(args.fixed_weight_policy).strip().lower()
    if weight_policy == "uniform":
        frontier_weights = torch.ones_like(selected_wrong_frac)
    elif weight_policy == "wrong_fraction":
        frontier_weights = (1.0 + float(args.frontier_wrong_weight) * selected_wrong_frac).clamp(
            0.5, float(args.frontier_weight_cap)
        )
    else:
        raise ValueError(f"unsupported fixed_weight_policy={args.fixed_weight_policy!r}")
    frontier_weights = frontier_weights * active.float()
    reference = reference_execution()
    # Formal Fixed has a statically all-active gate. Avoid a CUDA nonzero sync,
    # without changing eligibility for the optional legacy unresolved policy.
    active_idx = (
        torch.arange(B, device=active.device)
        if not reference and gate_policy == "all"
        else torch.nonzero(active, as_tuple=False).flatten()
    )
    source_counts = {name: source_names.count(name) / max(len(source_names), 1) for name in ("clean", "corrupt", "self")}
    if reference:
        diagnostic = {
            "probe_final_exact_rate": float(final_exact.float().mean().item()),
            "probe_final_wrong_fraction": float(wrong_frac_final.mean().item()),
            "frontier_active_rate": float(active.float().mean().item()),
            "frontier_start_t_mean": float(selected_t[active].float().mean().item()) if active.any() else 0.0,
            "frontier_wrong_fraction": float(selected_wrong_frac[active].mean().item()) if active.any() else 0.0,
            "task_score_mean": float(task_score.mean().item()),
        }
    else:
        has_active = active_idx.numel() > 0
        diagnostic = pack_host_scalars({
            "probe_final_exact_rate": final_exact.float().mean(),
            "probe_final_wrong_fraction": wrong_frac_final.mean(),
            "frontier_active_rate": active.float().mean(),
            "frontier_start_t_mean": selected_t.index_select(0, active_idx).float().mean() if has_active else 0.0,
            "frontier_wrong_fraction": selected_wrong_frac.index_select(0, active_idx).mean() if has_active else 0.0,
            "task_score_mean": task_score.mean(),
        })
    info = {
        "probe_k": float(probe_k),
        "frontier_segment_h": float(max(1, min(segment_h, probe_k))),
        "probe_final_exact_rate": diagnostic["probe_final_exact_rate"],
        "probe_final_wrong_fraction": diagnostic["probe_final_wrong_fraction"],
        "frontier_active_rate": diagnostic["frontier_active_rate"],
        "frontier_crossing_rate": 0.0,
        "frontier_start_t_mean": diagnostic["frontier_start_t_mean"],
        "frontier_defect_mean": 0.0,
        "frontier_abs_defect_mean": 0.0,
        "frontier_energy_mean": 0.0,
        "frontier_wrong_fraction": diagnostic["frontier_wrong_fraction"],
        "task_score_mean": diagnostic["task_score_mean"],
        "fixed_gate_all_fraction": float(gate_policy == "all"),
        "fixed_gate_unresolved_fraction": float(gate_policy == "unresolved"),
        "fixed_weight_uniform_fraction": float(weight_policy == "uniform"),
        "fixed_weight_wrong_fraction": float(weight_policy == "wrong_fraction"),
        **{f"fixed_source_{name}_fraction": float(frac) for name, frac in source_counts.items()},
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


def validate_full_cfc_v3_args(args) -> None:
    """Fail closed on any violation of the matched Sudoku-v3 contract.

    The standalone Full-CFC-v3 invocation remains the default. A matched arm
    changes only its state selector and, for CFC versus Frontier Only, the
    finite-horizon defect penalty. The clean branch, auxiliary schedule,
    candidate trajectory, optimizer, and evaluation horizon stay frozen.
    """
    validate_selector_contract(args, "sudoku")
    errors: List[str] = []
    variant = str(getattr(args, "matched_variant", "cfc")).strip().lower()
    try:
        contract = sudoku_matched_variant_contract(variant)
    except ValueError as exc:
        errors.append(str(exc))
        contract = SUDOKU_MATCHED_VARIANT_CONTRACTS["cfc"]
    if not _bool(args.frontier_enabled):
        errors.append("frontier_enabled must be true")
    expected_mode = str(contract["curator_mode"])
    if str(args.curator_mode) != expected_mode:
        errors.append(
            f"matched_variant={variant} requires curator_mode={expected_mode}, "
            f"got {args.curator_mode}"
        )
    expected_defect_loss = bool(contract["frontier_use_contraction_loss"])
    if _bool(args.frontier_use_contraction_loss) != expected_defect_loss:
        errors.append(
            f"matched_variant={variant} requires frontier_use_contraction_loss="
            f"{str(expected_defect_loss).lower()}"
        )
    if str(args.defect_regularizer_scope) != "cfc_only":
        errors.append("defect_regularizer_scope must be cfc_only")
    if abs(float(args.frontier_residual_bonus)) > 1e-12:
        errors.append("frontier_residual_bonus must be 0 (pure nearest-frontier selection)")
    if abs(float(args.frontier_wrong_weight)) > 1e-12:
        errors.append("frontier_wrong_weight must be 0 (no extra sample weighting)")
    if abs(float(args.frontier_defect_weighting)) > 1e-12:
        errors.append("frontier_defect_weighting must be 0 (regularization is applied explicitly)")
    if _bool(args.frontier_global_weight_scale):
        errors.append("frontier_global_weight_scale must be false")
    if abs(float(args.frontier_weight_cap) - 1.0) > 1e-12:
        errors.append("frontier_weight_cap must be 1 (uniform auxiliary weighting)")
    if int(args.frontier_microbatches_per_step) <= 0:
        errors.append("frontier_microbatches_per_step must be positive")
    if int(args.frontier_microbatches_per_step) > int(args.grad_accum):
        errors.append("frontier_microbatches_per_step cannot exceed grad_accum")
    if not (0.0 < float(args.frontier_rho) < 1.0):
        errors.append("frontier_rho must be in (0,1)")
    if float(args.frontier_prob_end) >= 0.80:
        errors.append("frontier_prob_end must remain below 0.80 to preserve clean occupancy")
    if _bool(getattr(args, "force_auxiliary_for_smoke", False)):
        if not _bool(getattr(args, "verify_aux_gradient", False)):
            errors.append("force_auxiliary_for_smoke requires verify_aux_gradient=true")
        if int(getattr(args, "max_steps", 0)) > 4:
            errors.append("force_auxiliary_for_smoke is allowed only when max_steps<=4")
    formal_matched = _bool(getattr(args, "formal_matched_run", False))
    lock_data_order = _bool(getattr(args, "lock_matched_data_order", False))
    if formal_matched and not lock_data_order:
        errors.append("formal_matched_run requires lock_matched_data_order=true")
    if variant != "cfc" and not lock_data_order:
        errors.append(f"matched_variant={variant} requires lock_matched_data_order=true")
    if abs(float(args.frontier_residual_energy_min)) > 1e-12:
        errors.append("frontier_residual_energy_min must be 0 (identical complete candidate pool)")
    if variant == "fixed":
        expected_probs = (0.50, 0.25, 0.25)
        actual_probs = (
            float(args.fixed_clean_prob),
            float(args.fixed_corrupt_prob),
            float(args.fixed_self_prob),
        )
        if any(abs(a - b) > 1e-12 for a, b in zip(actual_probs, expected_probs)):
            errors.append("fixed requires source probabilities clean/corrupt/self=0.50/0.25/0.25")
        if not _bool(args.fixed_compute_match_probe):
            errors.append("fixed_compute_match_probe must be true")
        if str(args.fixed_gate_policy) != "all":
            errors.append("fixed requires fixed_gate_policy=all (no CFC eligibility leakage)")
        if str(args.fixed_weight_policy) != "uniform":
            errors.append("fixed requires fixed_weight_policy=uniform (no defect/difficulty leakage)")
    if 128 not in parse_int_list(args.eval_k, []):
        errors.append("eval_k must include the formal Sudoku horizon K=128")
    if errors:
        raise ValueError("Invalid matched-curation-v3 Sudoku profile: " + "; ".join(errors))


def main() -> None:
    p = argparse.ArgumentParser(description="Matched curation v3: explicit five-arm process-state training for Sudoku")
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
    p.add_argument("--max_steps", type=int, default=50000)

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
    p.add_argument("--frontier_start_step", type=int, default=3000)
    p.add_argument("--frontier_prob_start", type=float, default=0.35)
    p.add_argument("--frontier_prob_end", type=float, default=0.65)
    p.add_argument("--frontier_prob_ramp_steps", type=int, default=10000)
    p.add_argument("--frontier_microbatches_per_step", type=int, default=4)
    p.add_argument("--frontier_deterministic_dynamics", type=_bool, default=True)
    p.add_argument("--frontier_probe_k_schedule", default="16;32;64;96;128")
    p.add_argument("--frontier_probe_stage_steps", type=int, default=9000)
    p.add_argument("--frontier_segment_h_schedule", default="4;4;8;8;8")
    p.add_argument("--frontier_start_times", default="0,2,4,8,12,16,24,32,48,64,80,96,112")
    p.add_argument("--frontier_rho", type=float, default=0.985)
    p.add_argument("--frontier_gamma", type=float, default=0.0)
    p.add_argument("--frontier_energy_floor", type=float, default=0.05)
    p.add_argument("--frontier_residual_energy_min", type=float, default=0.0)
    p.add_argument("--frontier_residual_bonus", type=float, default=0.0)
    p.add_argument("--frontier_aux_weight", type=float, default=0.45)
    p.add_argument("--frontier_contraction_weight", type=float, default=0.08)
    p.add_argument("--frontier_wrong_weight", type=float, default=0.0)
    p.add_argument("--frontier_defect_weighting", type=float, default=0.0)
    p.add_argument("--frontier_weight_cap", type=float, default=1.0)
    p.add_argument(
        "--frontier_global_weight_scale",
        type=_bool,
        default=False,
        help=(
            "Multiply the full auxiliary objective by the raw mean selected-state "
            "weight. Without this, normalized per-sample losses make difficulty "
            "weighting vanish whenever only one active example is present."
        ),
    )
    p.add_argument("--frontier_energy_ce_weight", type=float, default=1.0)
    p.add_argument("--frontier_energy_conflict_weight", type=float, default=0.20)
    p.add_argument("--frontier_energy_hard_cell_weight", type=float, default=0.25)
    p.add_argument("--frontier_energy_hard_cell_fraction", type=float, default=0.25)
    p.add_argument(
        "--matched_variant",
        choices=tuple(SUDOKU_MATCHED_VARIANT_CONTRACTS),
        default="cfc",
        help="Frozen causal arm; curator_mode and defect-loss flags must match its contract.",
    )
    p.add_argument("--curator_mode", choices=("cfc", "fixed_mixture", "random_trajectory", "energy_hard", "none"), default="cfc")
    p.add_argument("--frontier_use_contraction_loss", type=_bool, default=True)
    p.add_argument("--defect_regularizer_scope", choices=("cfc_only", "all_trajectory"), default="cfc_only")
    p.add_argument("--fixed_clean_prob", type=float, default=0.50)
    p.add_argument("--fixed_corrupt_prob", type=float, default=0.25)
    p.add_argument("--fixed_self_prob", type=float, default=0.25)
    p.add_argument("--fixed_compute_match_probe", type=_bool, default=True)
    p.add_argument("--fixed_skip_solved", type=_bool, default=True)  # legacy only
    p.add_argument("--fixed_gate_policy", choices=("all", "unresolved"), default="all")
    p.add_argument("--fixed_weight_policy", choices=("uniform", "wrong_fraction"), default="uniform")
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
    p.add_argument("--lr_schedule", choices=("phased", "smooth"), default="smooth")
    p.add_argument("--lr_phase_ends", default="30000,50000,70000")
    p.add_argument("--adapter_lr_phases", default="3e-4,8e-5,2e-5")
    p.add_argument("--lora_lr_phases", default="1e-5,3e-6,1e-6")
    p.add_argument("--lr_phase_warmups", default="500,300,300")
    p.add_argument("--lr_min_ratio", type=float, default=0.15)
    p.add_argument("--lr_knot_steps", default="0,500,8000,16000,24000,36000,50000")
    p.add_argument("--adapter_lr_knots", default="0,3e-4,2.2e-4,1e-4,4e-5,1.5e-5,1.5e-6")
    p.add_argument("--lora_lr_knots", default="0,1e-5,7e-6,3e-6,1.5e-6,7e-7,1e-7")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--adapter_max_grad_norm", type=float, default=2.0)
    p.add_argument("--lora_max_grad_norm", type=float, default=0.50)

    p.add_argument("--resume_checkpoint", default="")
    p.add_argument("--resume_optimizer", type=_bool, default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", type=_bool, default=True)
    p.add_argument("--gradient_checkpointing", type=_bool, default=True)
    p.add_argument("--deterministic_qwen_memory", type=_bool, default=True)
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
    p.add_argument(
        "--verify_aux_gradient",
        type=_bool,
        default=False,
        help=(
            "Smoke-only fail-closed check: on the first realized auxiliary event, "
            "verify the auxiliary objective alone has finite non-zero recurrent-"
            "adapter and LoRA/task-memory gradients."
        ),
    )
    p.add_argument(
        "--force_auxiliary_for_smoke",
        type=_bool,
        default=False,
        help="Force the scheduled auxiliary gate only in <=4-step gradient-contract smoke tests.",
    )
    p.add_argument(
        "--formal_matched_run",
        type=_bool,
        default=False,
        help="Label a fresh confirmatory matched arm; requires model-independent data ordering.",
    )
    p.add_argument(
        "--lock_matched_data_order",
        type=_bool,
        default=False,
        help="Freeze model-dependent task-difficulty updates while retaining deterministic coverage sampling.",
    )
    p.add_argument("--focus_selector", choices=("native", "frontier", "random"), default="native",
                   help="Selector-only pair on the cfc loss path; both explicit selectors retain defect penalty.")
    p.add_argument("--replay_memory_mode", choices=("full", "reset_init"), default="full",
                   help="Auxiliary FOCUS replay only: retain u_t or use the same probe clean u0.")
    args = p.parse_args()
    if args.replay_memory_mode == "reset_init" and args.matched_variant != "cfc":
        raise ValueError("reset_init is defined only for matched_variant=cfc; defect must remain enabled")
    validate_full_cfc_v3_args(args)
    args.matched_shared_args_sha256 = canonical_args_fingerprint(
        vars(args),
        excluded=(
            "output_dir",
            "matched_variant",
            "curator_mode",
            "frontier_use_contraction_loss",
            "replay_memory_mode",
            "focus_selector",
        ),
    )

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
        task=(
            "sudoku_full_cfc_v3"
            if args.matched_variant == "cfc"
            else f"sudoku_matched_curation_v3_{args.matched_variant}"
        ),
    )
    cfg = QTRMExactV7Config(
        hidden_dim=args.hidden_dim,
        qwen_hidden_size=hidden_size,
        num_layers=args.adapter_layers,
        num_heads=args.adapter_heads,
        dropout=args.adapter_dropout,
        beta=args.beta,
        symbol_mode=args.symbol_mode,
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
    resume_info = load_non_qwen_adapter(model, args.resume_checkpoint) if args.resume_checkpoint else {"loaded": False}
    initialization_fingerprint = write_initialization_fingerprint(
        args.output_dir,
        model,
        task="sudoku",
        variant=args.matched_variant,
        seed=args.seed,
    )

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
    train_batcher = CleanFrontierTaskBatcherV7(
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
    reference = reference_execution()
    if not reference:
        val_loader = DeterministicEvalBatchCache(val_loader, pin_memory=device.type == "cuda")
        if perm_loader is not None:
            perm_loader = DeterministicEvalBatchCache(perm_loader, pin_memory=device.type == "cuda")
    teacher = build_teacher(args)

    adapter_params, lora_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (lora_params if name.startswith("qwen.") else adapter_params).append(param)
    aux_gradient_groups = (
        _sudoku_auxiliary_gradient_parameter_groups(model)
        if _bool(args.verify_aux_gradient)
        else None
    )
    initial_adapter_lr = adapter_lr_knots[0] if args.lr_schedule == "smooth" else adapter_peaks[0]
    initial_lora_lr = lora_lr_knots[0] if args.lr_schedule == "smooth" else lora_peaks[0]
    optimizer = torch.optim.AdamW(
        [{"params": adapter_params, "lr": initial_adapter_lr}, {"params": lora_params, "lr": initial_lora_lr}],
        weight_decay=args.weight_decay,
    )
    start_step = infer_checkpoint_step(args.resume_checkpoint)
    input_trace = RollingInputHash()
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
            if "input_trace" in state:
                trace = state["input_trace"]
                input_trace = RollingInputHash(
                    digest=trace["input_rolling_sha256"], batches=trace["input_batches_hashed"],
                )
            start_step = int(state.get("step", start_step))

    clean_schedules = parse_k_schedule(args.clean_k_schedule)
    probe_schedules = parse_k_schedule(args.frontier_probe_k_schedule)
    segment_schedules = parse_k_schedule(args.frontier_segment_h_schedule)
    eval_k = parse_int_list(args.eval_k, [0, 1, 2, 4, 8, 16, 32, 64, 128])
    best_exact = -1.0
    best_k128 = -1.0
    running = {} if reference else OrderedScalarLog()
    running_counts: Dict[str, float] = {}
    selection_audit = SelectionAudit(args, "sudoku")
    aux_gradient_verified = False

    validate_finite_training_state(model.parameters(), optimizer, step=start_step, context="fixed sudoku initialization/resume")
    numerical_norm_fallback_groups = 0
    numerical_audit = numerical_policy_audit()
    numerical_execution = {"task": "sudoku", "numerical_policy": numerical_audit}
    update_json_audit(os.path.join(args.output_dir, "backbone_runtime_manifest.json"), numerical_execution)

    print(json.dumps({
        "event": "train_start_full_cfc_v3",
        "method": (
            "qtrm-sudoku-full-cfc-v3"
            if args.matched_variant == "cfc"
            else f"qtrm-sudoku-matched-v3-{args.matched_variant}"
        ),
        "matched_variant": args.matched_variant,
        "reference_execution": reference,
        "fixed_performance_revision": "fixed-full-v5-20260913",
        "numerical_policy": numerical_audit,
        "performance_pipeline": {
            "batch_transfer": "blocking" if reference else "pinned_nonblocking_cuda",
            "sampler_scores": "two_copies" if reference else "one_packed_copy_same_update_boundary",
            "evaluation_inputs": "repeated_collation" if reference else "deterministic_cpu_cache",
            "scalar_diagnostics": "per_scalar" if reference else "logging_boundary_ordered_python_accumulation",
            "gradient_norm_host_copy": "every_update" if reference else "logging_boundary_last_update",
            "wall_timing": "host_elapsed_no_extra_cuda_sync",
            "final_only_fast_path": False,
        },
        "matched_variant_contract": sudoku_matched_variant_contract(args.matched_variant),
        "matched_shared_args_sha256": args.matched_shared_args_sha256,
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
        "checkpoint_selection_rule": "primary checkpoint is highest eval_k128_exact; earliest step wins ties",
        "frontier_task_memory_receives_gradient": True,
        "force_auxiliary_for_smoke": bool(args.force_auxiliary_for_smoke),
        "formal_matched_run": bool(args.formal_matched_run),
        "lock_matched_data_order": bool(args.lock_matched_data_order),
        "trainable_state_sha256": initialization_fingerprint["sha256"],
        "trainable_tensor_count": initialization_fingerprint["tensor_count"],
        "trainable_numel": initialization_fingerprint["trainable_parameter_count"],
    }, ensure_ascii=False), flush=True)

    model.train()
    # Keep task memory deterministic while still allowing gradients through LoRA.
    # eval() only disables dropout; it does not disable autograd.  The recurrent
    # adapter remains in train mode and therefore matches the clean formal memory
    # used at evaluation more closely.
    if _bool(args.deterministic_qwen_memory) and model.qwen is not None:
        model.qwen.eval()
    # Host wall time includes training, evaluation, checkpoints and logging.
    # No extra CUDA synchronization or RNG consumption is introduced for timing.
    run_started = time.perf_counter()
    for step in range(start_step + 1, args.max_steps + 1):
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

        for _micro in range(args.grad_accum):
            batch = train_batcher.next_batch(step)
            input_trace.update(
                sample_ids=[
                    f"{group}:{row}:{puzzle}" for group, row, puzzle in zip(
                        batch["task_group_id"], batch["task_row_index"], batch["puzzle_str"],
                    )
                ],
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                labels=batch["solution_labels"],
            )
            bd = move_state_batch(batch, device, reference=reference)
            k_clean = choose_stage_value(
                step - 1, clean_schedules, args.clean_k_stage_steps,
                rng=python_rng(args.seed, "sudoku", "clean_k", step, _micro),
            )
            eligible_frontier_micro = _micro < max(int(args.frontier_microbatches_per_step), 0)
            use_frontier = (
                _bool(args.frontier_enabled)
                and str(args.curator_mode) != "none"
                and eligible_frontier_micro
                and (
                    _bool(args.force_auxiliary_for_smoke)
                    or python_rng(args.seed, "sudoku", "aux_gate", step, _micro).random() < ramp_probability(
                        step,
                        args.frontier_start_step,
                        args.frontier_prob_start,
                        args.frontier_prob_end,
                        args.frontier_prob_ramp_steps,
                    )
                )
            )
            frontier = None
            ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" and amp_dtype is not None else nullcontext()
            with ctx:
                # Run the backbone once.  The clean branch uses its ordinary
                # train-mode cell context.  CFC additionally builds one deterministic
                # *gradient-bearing* context and gives a detached numerical copy to
                # the no-gradient probe.  The selected (z_t,u_t) is therefore trained
                # under exactly the same task memory that scored it, while CFC loss
                # can still update LoRA and the memory projection.
                seed_global_torch(args.seed, "sudoku", "context", step, _micro)
                qwen_hidden = model._run_qwen(bd["input_ids"], bd["attention_mask"])
                cell_ctx = model._cell_context(qwen_hidden, bd["attention_mask"], 81)
                frontier_ctx = None
                probe_ctx = None
                if use_frontier:
                    probe_k = choose_stage_value(
                        step - 1, probe_schedules, args.frontier_probe_stage_steps,
                        rng=python_rng(args.seed, "sudoku", "probe_k", step, _micro),
                    )
                    segment_h = choose_stage_value(
                        step - 1, segment_schedules, args.frontier_probe_stage_steps,
                        rng=python_rng(args.seed, "sudoku", "segment_h", step, _micro),
                    )
                    if _bool(args.frontier_deterministic_dynamics):
                        was_training = model.training
                        model.eval()
                        frontier_ctx = model._cell_context(qwen_hidden, bd["attention_mask"], 81)
                        probe_ctx = frontier_ctx.detach()
                        if was_training:
                            model.train()
                        if _bool(args.deterministic_qwen_memory) and model.qwen is not None:
                            model.qwen.eval()
                    else:
                        frontier_ctx = cell_ctx
                        probe_ctx = frontier_ctx.detach()
                    # Every matched arm consumes this exact cached rollout.  In
                    # particular, Fixed must not execute a hidden second probe.
                    trajectory_probe = probe_clean_trajectory_v3(
                        model, probe_ctx, bd, probe_k
                    )
                    if str(args.curator_mode) == "fixed_mixture":
                        frontier = build_fixed_source_aux_v2(
                            args, model, probe_ctx, bd, probe_k, segment_h,
                            source_rng=python_rng(args.seed, "sudoku", "fixed_source", step, _micro),
                            self_time_rng=python_rng(args.seed, "sudoku", "fixed_self_time", step, _micro),
                            corrupt_parameter_rng=python_rng(args.seed, "sudoku", "fixed_corrupt_params", step, _micro),
                            corrupt_generator=torch_generator(device, args.seed, "sudoku", "fixed_corrupt_tensor", step, _micro),
                            trajectory_probe=trajectory_probe,
                        )
                    else:
                        frontier = build_clean_start_frontier_v7(
                            args, model, probe_ctx, bd, probe_k, segment_h,
                            selection_rng=python_rng(args.seed, "sudoku", "candidate_selection", step, _micro),
                            trajectory_probe=trajectory_probe,
                        )
                    if _bool(args.deterministic_qwen_memory) and model.qwen is not None:
                        model.qwen.eval()
                    selection_audit.probe(frontier.get("selection_evidence"), step=step, microbatch=_micro)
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

                seed_global_torch(args.seed, "sudoku", "clean_forward", step, _micro)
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
                    return_history=True,
                )
                total_loss = clean_out["loss"]
                frontier_out = None
                if frontier is not None and frontier["active_indices"].numel() > 0:
                    idx = frontier["active_indices"]
                    selected_logits = _slice_tensor(frontier["selected_logits"], idx)
                    selected_hidden = _slice_tensor(frontier["selected_hidden"], idx)
                    if args.matched_variant == "cfc":
                        selected_logits, selected_hidden, replay_memory_stats = prepare_replay_state(
                            selected_logits, selected_hidden,
                            _slice_tensor(frontier["clean_initial_hidden"], idx),
                            args.replay_memory_mode,
                        )
                        replay_memory_stats["replay_memory_selected_t0_fraction"] = float(
                            (_slice_tensor(frontier["selected_times"], idx) == 0).float().mean().item()
                        )
                        frontier["info"].update(replay_memory_stats)
                        record_first_replay_event(
                            args.output_dir, mode=args.replay_memory_mode, step=step,
                            microbatch=_micro, stats=replay_memory_stats,
                        )
                    # Use the gradient-bearing deterministic context whose detached
                    # value generated the probe state.  Do not fall back to a newly
                    # sampled train-mode memory.
                    sub_ctx = _slice_tensor(frontier_ctx if frontier_ctx is not None else cell_ctx, idx)
                    sub_gm = _slice_tensor(bd["given_mask"], idx)
                    sub_gl = _slice_tensor(bd["given_labels"], idx)
                    sub_labels = _slice_tensor(bd["solution_labels"], idx)
                    sub_weights = _slice_tensor(frontier["frontier_weights"], idx)
                    segment_h = int(round(frontier["info"]["frontier_segment_h"]))
                    frontier_was_training = model.training
                    if _bool(args.frontier_deterministic_dynamics):
                        model.eval()
                    seed_global_torch(args.seed, "sudoku", "aux_forward", step, _micro)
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
                        str(args.matched_variant) == "cfc"
                        and _bool(args.frontier_use_contraction_loss)
                        and float(args.frontier_contraction_weight) > 0.0
                    )
                    frontier_total = frontier_out["loss"] + (float(args.frontier_contraction_weight) * defect_loss if use_defect else 0.0)
                    selection_audit.loss(
                        start_energy=e0.detach(), end_energy=e1, penalty=defect_loss,
                        effective_weight=float(args.frontier_contraction_weight) if use_defect else 0.0,
                        active_samples=int(idx.numel()), replay_batch_size=int(idx.numel()), h=int(segment_h),
                    )
                    raw_weight_scale = (
                        sub_weights.float().mean().clamp_min(0.0)
                        if _bool(args.frontier_global_weight_scale)
                        else sub_weights.new_tensor(1.0)
                    )
                    frontier_total = frontier_total * raw_weight_scale
                    auxiliary_objective = float(args.frontier_aux_weight) * active_frac * frontier_total
                    if _bool(args.verify_aux_gradient) and not aux_gradient_verified:
                        if aux_gradient_groups is None:
                            raise RuntimeError("auxiliary gradient groups were not initialized")
                        aux_gradient_stats = verify_auxiliary_gradient_contract(
                            auxiliary_objective,
                            aux_gradient_groups["recurrent"],
                            aux_gradient_groups["task_memory"],
                            aux_gradient_groups["lora"],
                        )
                        aux_gradient_verified = True
                        gradient_event = {
                            "event": "aux_gradient_contract_pass",
                            "step": step,
                            "microbatch": _micro,
                            "matched_variant": args.matched_variant,
                            **aux_gradient_stats,
                        }
                        print(json.dumps(compact_log(gradient_event), sort_keys=True), flush=True)
                        with open(os.path.join(args.output_dir, "aux_gradient_contract.json"), "w", encoding="utf-8") as f:
                            json.dump(gradient_event, f, indent=2, sort_keys=True)
                    total_loss = total_loss + auxiliary_objective
                    frontier_out["loss_frontier_contraction"] = defect_loss.detach()
                    frontier_out["frontier_train_defect_mean"] = d_train.detach().mean()
                    frontier_out["frontier_raw_weight_scale"] = raw_weight_scale.detach()

                # Task-level curation is updated from the always-on supervised
                # clean branch for every microbatch.  Do not switch to the longer CFC
                # probe score on frontier batches: mixing horizons would make two
                # otherwise identical tasks appear to have different difficulty merely
                # because one happened to be CFC-eligible.
                task_scores, task_defects, task_stats = task_scores_from_output(clean_out, bd)
                if not _bool(args.lock_matched_data_order):
                    update_task_scores(
                        train_batcher,
                        bd["task_group_id"],
                        task_scores,
                        task_defects,
                        reference=reference,
                    )
                loss = total_loss / float(args.grad_accum)
            loss_finiteness.add(loss)
            loss.backward()

            clean_for_log = dict(clean_out)
            clean_for_log["loss"] = total_loss.detach()
            # Keep sampler/selection host reads at their original boundaries.
            # Only detached scalar telemetry is deferred; add_running selects
            # the original diagnostic keys and never retains the trajectory.
            frontier_for_log, task_stats_for_log = frontier_out, task_stats
            add_running(running, running_counts, clean_for_log)
            add_scalar_running(running, running_counts, "clean_k", float(k_clean))
            add_scalar_running(running, running_counts, "frontier_batch_fraction", float(frontier is not None))
            if frontier is not None:
                for k, v in frontier["info"].items():
                    add_scalar_running(running, running_counts, k, v)
            if frontier_out is not None:
                for key in ("loss_final_ce", "loss_deep_ce", "loss_structural", "loss_frontier_contraction", "frontier_train_defect_mean", "frontier_raw_weight_scale"):
                    if key in frontier_for_log:
                        add_scalar_running(running, running_counts, f"frontier_{key}", frontier_for_log[key])
            for k, v in task_stats_for_log.items():
                add_scalar_running(running, running_counts, k, v)
            for source in corpus.source_names():
                sources = list(batch.get("task_source", []))
                add_scalar_running(
                    running,
                    running_counts,
                    f"task_source_{source}_fraction",
                    float(sum(s == source for s in sources) / max(len(sources), 1)),
                )

        clip_report = clip_grad_groups_(
            [GradientGroup("adapter", adapter_params, args.adapter_max_grad_norm),
             GradientGroup("lora", lora_params, args.lora_max_grad_norm)],
            loss_finite=loss_finiteness.flag, step=step,
        )
        if reference:
            grad_norms = pack_host_scalars(clip_report.norms)
        numerical_norm_fallback_groups += len(clip_report.fallback_groups)
        optimizer.step()

        if step % args.logging_steps == 0:
            selection_audit.flush(step)
            # These are last-update diagnostics, not window averages. Keep the
            # finite-gradient guard on EVERY update, but copy the two norms to
            # the host only when they are actually reported.
            if not reference:
                grad_norms = pack_host_scalars(clip_report.norms)
            adapter_grad_norm, lora_grad_norm = grad_norms["adapter"], grad_norms["lora"]
            payload: Dict[str, Any] = {
                "step": step,
                "wall_seconds_this_run": time.perf_counter() - run_started,
                "matched_variant": args.matched_variant,
                "numerical_policy": numerical_audit,
                "numerical_norm_fallback_groups": numerical_norm_fallback_groups,
                "numerical_guarded_updates_this_run": step - start_step,
                "lock_matched_data_order": bool(args.lock_matched_data_order),
                "curator_mode": args.curator_mode,
                "focus_selector": args.focus_selector,
                "frontier_use_contraction_loss": bool(args.frontier_use_contraction_loss),
                "lr_schedule": args.lr_schedule,
                "lr_phase": lr_phase,
                "lr_scale": lr_scale,
                "adapter_lr": adapter_lr,
                "lora_lr": lora_lr,
                "adapter_grad_norm": adapter_grad_norm,
                "lora_grad_norm": lora_grad_norm,
                "frontier_probability_eligible": ramp_probability(
                    step, args.frontier_start_step, args.frontier_prob_start, args.frontier_prob_end, args.frontier_prob_ramp_steps
                ),
                "frontier_probability_effective": ramp_probability(
                    step, args.frontier_start_step, args.frontier_prob_start, args.frontier_prob_end, args.frontier_prob_ramp_steps
                ) * min(max(int(args.frontier_microbatches_per_step), 0), int(args.grad_accum)) / max(int(args.grad_accum), 1),
                "trm_kl_weight_effective": effective_trm_weight(args, step),
            }
            for k, v in sorted(running.items()):
                payload[k] = v / max(running_counts.get(k, 1.0), 1e-8)
            payload.update(train_batcher.diagnostics(step))
            payload.update(input_trace.evidence())
            numerical_execution.update({
                "numerical_norm_fallback_groups": numerical_norm_fallback_groups,
                "numerical_guarded_updates_this_run": step - start_step,
            })
            update_json_audit(os.path.join(args.output_dir, "backbone_runtime_manifest.json"), numerical_execution)
            print(json.dumps(compact_log(payload), sort_keys=True), flush=True)
            with open(os.path.join(args.output_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(compact_log(payload), sort_keys=True) + "\n")
            running = {} if reference else OrderedScalarLog()
            running_counts = {}

        if step % args.eval_steps == 0 or step == args.max_steps:
            eval_started = time.perf_counter()
            metrics = evaluate(model, val_loader, device, eval_k, amp_dtype, prefix="eval_")
            if perm_loader is not None:
                metrics.update(evaluate(model, perm_loader, device, eval_k, amp_dtype, prefix="eval_perm_"))
            metrics["step"] = step
            metrics["eval_wall_seconds"] = time.perf_counter() - eval_started
            metrics["wall_seconds_this_run"] = time.perf_counter() - run_started
            print(json.dumps(compact_log(metrics), sort_keys=True), flush=True)
            with open(os.path.join(args.output_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(compact_log(metrics), sort_keys=True) + "\n")
            raw_exact = max([float(v) for k, v in metrics.items() if k.startswith("eval_k") and k.endswith("_exact")], default=-1.0)
            k128_exact = float(metrics.get("eval_k128_exact", -1.0))
            # The formal Sudoku protocol is K=128.  Do not let a post-hoc shorter
            # horizon choose the primary checkpoint.  ``raw_exact`` is retained only
            # as a diagnostic; both primary aliases are selected by K=128.
            if k128_exact > best_exact:
                best_exact = k128_exact
                save_checkpoint_v7(model, tokenizer, args.output_dir, step, optimizer, "best-exact", train_batcher, input_trace)
                save_checkpoint_v7(model, tokenizer, args.output_dir, step, optimizer, "best-primary-k128", train_batcher, input_trace)
            if k128_exact > best_k128:
                best_k128 = k128_exact
                save_checkpoint_v7(model, tokenizer, args.output_dir, step, optimizer, "best-k128", train_batcher, input_trace)
            with open(os.path.join(args.output_dir, "best_exact.json"), "w", encoding="utf-8") as f:
                json.dump({"step": step, "best_exact": best_exact, "best_k128": best_k128, "diagnostic_max_exact_this_eval": raw_exact}, f, indent=2)
            model.train()
            if _bool(args.deterministic_qwen_memory) and model.qwen is not None:
                model.qwen.eval()

        if step % args.save_steps == 0 or step == args.max_steps:
            save_checkpoint_v7(model, tokenizer, args.output_dir, step, optimizer, "", train_batcher, input_trace)

    selection_audit.flush(args.max_steps)
    if _bool(args.verify_aux_gradient) and not aux_gradient_verified:
        raise RuntimeError(
            "auxiliary gradient contract was requested but no realized active process-state event occurred"
        )


if __name__ == "__main__":
    main()
