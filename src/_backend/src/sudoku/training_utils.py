"""Shared Sudoku training, evaluation, energy, and teacher helpers."""
from __future__ import annotations

import math
import random
from contextlib import nullcontext
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .sudoku_utils import (
    corrupt_answer_state,
    hard_force_given_logits,
    sudoku_metrics_from_logits,
    soft_sudoku_constraint_per_sample,
)


def _bool(x):
    return x if isinstance(x, bool) else str(x).lower() in {"1", "true", "yes", "y", "on"}


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_k_schedule(raw: str) -> List[List[int]]:
    stages = []
    for seg in str(raw).split(";"):
        vals = [max(int(x), 1) for x in seg.replace("|", ",").split(",") if x.strip()]
        if vals:
            stages.append(vals)
    return stages or [[1, 2], [2, 4], [4, 8]]


def parse_int_list(raw: str, default: Sequence[int]) -> List[int]:
    vals = [int(x) for x in str(raw).replace(";", ",").replace("|", ",").split(",") if x.strip()]
    return vals or list(default)


def move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def build_teacher(args):
    if not args.trm_ckpt or args.trm_kl_weight <= 0:
        return None
    from hrm_teacher.online_teacher_logits import OnlineSudokuTeacher
    return OnlineSudokuTeacher(
        checkpoint=args.trm_ckpt,
        device=args.trm_device or ("cuda" if torch.cuda.is_available() else "cpu"),
        teacher_steps=args.trm_steps,
        align_mode=args.trm_align_mode,
        checkpoint_step=args.trm_checkpoint_step,
        verbose=True,
    )


def effective_trm_weight(args, step: int) -> float:
    """Warm up teacher process supervision, then decay it once the student is stronger.

    In the supplied run, the weighted teacher term remained comparable to the final
    answer loss after step 10k.  That is useful for bootstrapping but can cap the late
    exact-match objective.
    """
    target = float(args.trm_kl_weight)
    if target <= 0.0 or step < int(args.trm_kl_start_step):
        return 0.0
    warm = max(int(args.trm_kl_warmup_steps), 1)
    warm_scale = min(1.0, float(step - int(args.trm_kl_start_step) + 1) / float(warm))
    weight = target * warm_scale
    decay_start = int(args.trm_kl_decay_start_step)
    decay_end = max(int(args.trm_kl_decay_end_step), decay_start + 1)
    if step <= decay_start:
        return weight
    frac = min(1.0, max(0.0, float(step - decay_start) / float(decay_end - decay_start)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * frac))
    min_ratio = min(max(float(args.trm_kl_min_ratio), 0.0), 1.0)
    return weight * (min_ratio + (1.0 - min_ratio) * cosine)


def get_teacher_logits(teacher, puzzle_digits: torch.Tensor, k_steps: int):
    if teacher is None:
        return None
    with torch.no_grad():
        return teacher.get_aligned_digit_logits(puzzle_digits.detach().cpu(), student_k_steps=k_steps).detach().cpu()


def random_float(lo: float, hi: float) -> float:
    lo, hi = float(lo), float(hi)
    if hi < lo:
        lo, hi = hi, lo
    return lo + random.random() * (hi - lo)


def build_corrupted_start(args, bd: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    mask_p = random_float(args.corrupt_mask_prob_min, args.corrupt_mask_prob_max)
    flip_p = random_float(args.corrupt_flip_prob_min, args.corrupt_flip_prob_max)
    y, cmask = corrupt_answer_state(
        bd["solution_labels"], bd["given_mask"], bd["given_labels"],
        mask_prob=mask_p, flip_prob=flip_p, confidence=args.corrupt_confidence,
    )
    return y.to(bd["y0"].device, dtype=bd["y0"].dtype), cmask


def logits_from_probs(y: torch.Tensor, given_mask: torch.Tensor, given_labels: torch.Tensor) -> torch.Tensor:
    return hard_force_given_logits(y.clamp_min(1e-6).log(), given_mask, given_labels)


def sudoku_energy_per_sample(
    logits: torch.Tensor,
    labels: torch.Tensor,
    given_mask: torch.Tensor,
    ce_weight: float = 1.0,
    conflict_weight: float = 0.15,
    hard_cell_weight: float = 0.35,
    hard_cell_fraction: float = 0.20,
) -> torch.Tensor:
    """Exact-aligned CFC energy.

    Exact Sudoku success is a conjunction over all unknown cells. Mean CE alone
    underweights the last few wrong cells, so the energy combines non-given mean CE,
    a top-tail cell CE term, and differentiable row/column/box violations.
    """
    B, N, K = logits.shape
    labels = labels.to(logits.device).long().clamp(0, K - 1)
    gm = given_mask.to(logits.device).bool()
    ng = ~gm
    ce_cell = F.cross_entropy(logits.float().reshape(-1, K), labels.reshape(-1), reduction="none").view(B, N)
    mean_ce = (ce_cell * ng.float()).sum(dim=1) / ng.float().sum(dim=1).clamp_min(1.0)
    tail = []
    for b in range(B):
        vals = ce_cell[b][ng[b]]
        if vals.numel() == 0:
            tail.append(mean_ce[b].new_zeros(()))
        else:
            k = max(1, int(round(float(hard_cell_fraction) * vals.numel())))
            tail.append(torch.topk(vals, k=min(k, vals.numel()), largest=True).values.mean())
    tail_ce = torch.stack(tail)
    conflict = soft_sudoku_constraint_per_sample(logits)
    return float(ce_weight) * mean_ce + float(hard_cell_weight) * tail_ce + float(conflict_weight) * conflict


def contraction_defect(
    energy_after: torch.Tensor,
    energy_before: torch.Tensor,
    k_steps: int,
    rho: float,
    energy_floor: float = 0.10,
) -> torch.Tensor:
    """Log contraction defect with a nonzero energy floor.

    The floor prevents near-solved states from having an ill-conditioned ratio where
    a numerically tiny energy increase produces an arbitrarily large defect.
    """
    h = max(int(k_steps), 1)
    rho_h = float(rho) ** float(h)
    floor = float(max(energy_floor, 1e-8))
    return torch.log((energy_after.float() + floor) / (rho_h * (energy_before.float() + floor)).clamp_min(1e-12))


def late_power_weights(length: int, gamma: float, start_frac: float = 0.0) -> List[float]:
    if length <= 0:
        return []
    idx = torch.arange(1, length + 1, dtype=torch.float32)
    if float(gamma) == 0.0:
        w = torch.ones_like(idx)
    elif float(gamma) > 0.0:
        w = idx.pow(float(gamma))
    else:
        w = torch.flip(idx, dims=[0]).pow(abs(float(gamma)))
    start = min(max(int(length * float(start_frac)), 0), length - 1 if length > 1 else 0)
    if start > 0:
        w[:start] = 0.0
    s = float(w.sum().item())
    if s <= 0.0:
        w = torch.ones_like(idx)
    return [float(v) for v in (w / w.sum().clamp_min(1e-8)).tolist()]


def early_power_weights(length: int, gamma: float) -> List[float]:
    if length <= 0:
        return []
    idx = torch.arange(1, length + 1, dtype=torch.float32)
    if float(gamma) <= 0.0:
        w = torch.ones_like(idx)
    else:
        w = 1.0 / idx.pow(float(gamma))
    return [float(v) for v in (w / w.sum().clamp_min(1e-8)).tolist()]


@torch.no_grad()
def evaluate(model, loader, device, k_values: Sequence[int], amp_dtype=None, prefix="eval_") -> Dict[str, float]:
    """Evaluate all horizons from one max-K rollout per batch.

    The v2 evaluator reran Qwen and the recurrent adapter independently for every K.
    A single trajectory is mathematically identical for a tied deterministic update and
    makes raw+EMA evaluation affordable.
    """
    from training_performance import reference_execution, pack_host_scalars
    from .training_performance import move_state_batch, pending_sudoku_metrics, sudoku_metric_context

    reference = reference_execution()
    model.eval()
    ks = sorted(set(int(k) for k in k_values))
    positive = [k for k in ks if k > 0]
    max_k = max(positive) if positive else 0
    accum: Dict[str, float] = {}
    total = 0
    for batch in loader:
        bd = move_state_batch(batch, device, reference=reference)
        out = None
        hist = None
        if max_k > 0:
            ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" and amp_dtype is not None else nullcontext()
            with ctx:
                out = model(
                    input_ids=bd["input_ids"], attention_mask=bd["attention_mask"], y0=bd["y0"],
                    given_mask=bd["given_mask"], given_labels=bd["given_labels"], solution_labels=None,
                    k_steps=max_k, deep_ce_weight=0.0, final_ce_weight=0.0, trm_kl_weight=0.0,
                    improvement_ce_weight=0.0, return_history=True,
                )
            hist = out["logits_history"].float()
        n = len(batch["puzzle_str"])
        total += n
        pending = {}
        metric_context = None if reference or not ks else sudoku_metric_context(
            batch["puzzle_str"], batch["solution_str"], bd["y0"].device,
        )
        # One board-prediction copy for all requested horizons. Prefix-change
        # reductions below retain their original expression and tensor layout.
        history_preds = hist.argmax(dim=-1) if not reference and hist is not None else None
        prediction_horizons = []
        if not reference:
            zero_logits = logits_from_probs(bd["y0"], bd["given_mask"], bd["given_labels"]).float() if 0 in ks else None
            prediction_horizons = [zero_logits.argmax(-1) if K == 0 else history_preds[:, K - 1] for K in ks]
            host_predictions = torch.stack(prediction_horizons, dim=1).cpu() if prediction_horizons else None
        for horizon_index, K in enumerate(ks):
            if K == 0:
                logits = logits_from_probs(bd["y0"], bd["given_mask"], bd["given_labels"]).float() if reference else zero_logits
            else:
                logits = hist[:, K - 1]
            if reference:
                m = sudoku_metrics_from_logits(logits, batch["puzzle_str"], batch["solution_str"], prefix=f"{prefix}k{K}_")
            else:
                # Device preds serve tensor reductions; the exact Python board
                # validator consumes the already-copied integer predictions.
                m = pending_sudoku_metrics(
                    logits, batch["puzzle_str"], batch["solution_str"], prefix=f"{prefix}k{K}_",
                    preds=prediction_horizons[horizon_index], host_preds=host_predictions[:, horizon_index],
                    metric_context=metric_context,
                )
                pending.update(m)
            if reference:
                for k, v in m.items():
                    accum[k] = accum.get(k, 0.0) + float(v) * n
            if K > 1:
                preds = hist[:, :K].argmax(dim=-1) if reference else history_preds[:, :K]
                chg = (preds[:, 1:] != preds[:, :-1]).float().mean()
                if reference:
                    accum[f"{prefix}k{K}_changed_cells_from_prev"] = accum.get(f"{prefix}k{K}_changed_cells_from_prev", 0.0) + chg.item() * n
                else:
                    pending[f"{prefix}k{K}_changed_cells_from_prev"] = chg
        if out is not None:
            if reference:
                accum[f"{prefix}k{max_k}_delta_abs_mean"] = accum.get(f"{prefix}k{max_k}_delta_abs_mean", 0.0) + float(out["delta_abs_mean"].detach().float().cpu()) * n
                accum[f"{prefix}k{max_k}_logit_change_mean"] = accum.get(f"{prefix}k{max_k}_logit_change_mean", 0.0) + float(out["logit_change_mean"].detach().float().cpu()) * n
            else:
                pending[f"{prefix}k{max_k}_delta_abs_mean"] = out["delta_abs_mean"].detach().float()
                pending[f"{prefix}k{max_k}_logit_change_mean"] = out["logit_change_mean"].detach().float()
        if not reference:
            # Values are not GPU-summed across batches: retain the reference's
            # Python float multiply/add sequence and insertion order exactly.
            for key, value in pack_host_scalars(pending).items():
                accum[key] = accum.get(key, 0.0) + value * n
    final = {k: v / float(max(total, 1)) for k, v in accum.items()}
    model.train()
    return final


def _grad_norm(params: Sequence[torch.nn.Parameter], max_norm: float) -> float:
    active = [p for p in params if p.grad is not None]
    if not active:
        return 0.0
    norm = torch.nn.utils.clip_grad_norm_(active, float(max_norm))
    return float(norm.detach().float().cpu() if torch.is_tensor(norm) else norm)


def add_scalar_running(running: Dict[str, float], counts: Dict[str, float], key: str, value: Any, nscale: float = 1.0):
    if not isinstance(running, dict):
        # Legacy dict-only CLI imports must not gain a new package dependency.
        from training_performance import OrderedScalarLog
        if isinstance(running, OrderedScalarLog):
            running.add(key, value, weight=nscale)
            counts[key] = counts.get(key, 0.0) + float(nscale)
            return
    if torch.is_tensor(value):
        value = float(value.detach().float().cpu())
    running[key] = running.get(key, 0.0) + float(value) * float(nscale)
    counts[key] = counts.get(key, 0.0) + float(nscale)


def add_running(running: Dict[str, float], counts: Dict[str, float], out: Dict[str, Any], nscale: float = 1.0):
    keys = [
        "loss", "loss_final_ce", "loss_deep_ce", "loss_trm_kl", "loss_improvement_ce",
        "loss_hard_cell", "loss_puzzle_cvar", "loss_margin", "loss_worst_margin", "loss_logit_l2", "loss_structural",
        "loss_deep_structural", "loss_monotone", "loss_gate_regularization", "loss_fixed_point",
        "delta_abs_mean", "delta_std_mean", "delta_gate_mean", "logit_change_mean",
        "state_nongiven_max_prob", "state_nongiven_entropy", "state_nongiven_logit_std",
        "state_all_max_prob", "state_all_entropy", "step_ce_first", "step_ce_last",
        "loss_cfc_defect", "cfc_train_defect_mean", "cfc_train_energy_before", "cfc_train_energy_after",
        "task_clean_wrong_fraction", "task_clean_exact_fail_rate", "task_clean_structural_score",
        "teacher_gate_mean", "teacher_better_fraction", "teacher_target_prob_mean",
        "teacher_ce_mean", "student_ce_for_teacher_mean", "teacher_effective_weight_mean",
    ]
    for k in keys:
        if k in out:
            add_scalar_running(running, counts, k, out[k], nscale)
