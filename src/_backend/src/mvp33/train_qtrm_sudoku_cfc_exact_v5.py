from __future__ import annotations
from review_logging import compact_log

import argparse
import json
import math
import os
import random
import re
import sys
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from mvp33.qtrm_model_exact_v5 import QTRMExactV5Config, QwenConditionedGridTRMExactV5
from mvp33.sudoku_data_v4 import QTRMSudokuCollatorV4, SudokuJsonlDatasetV4, MultiSourceSudokuCorpus
from mvp33.frontier_task_sampler_v5 import FrontierTaskBatcherV5
from mvp33.sudoku_utils import (
    corrupt_answer_state,
    corrupted_recovery_metrics,
    hard_force_given_logits,
    clamp_given_probs,
    one_hot_answer_from_labels,
    per_sample_state_diagnostics,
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


def parse_float_list(raw: str, default: Sequence[float]) -> List[float]:
    vals = [float(x) for x in str(raw).replace(";", ",").replace("|", ",").split(",") if x.strip()]
    return vals or list(default)


def choose_k(step: int, stages: List[List[int]], stage_steps: int) -> int:
    idx = min(step // max(int(stage_steps), 1), len(stages) - 1)
    return random.choice(stages[idx])


def choose_k_for_mode(step: int, mode: str, schedules: Dict[str, List[List[int]]], stage_steps: int) -> int:
    return choose_k(step, schedules.get(mode, schedules["clean"]), stage_steps)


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


def active_start_probs(args, step: int) -> Tuple[float, float, float]:
    p_corrupt = float(args.start_corrupt_prob) if step >= int(args.corrupt_start_step) else 0.0
    p_self = float(args.start_self_prob) if step >= int(args.self_condition_start_step) else 0.0
    p_clean = max(float(args.start_clean_prob), 0.0)
    total = max(p_clean + p_corrupt + p_self, 1e-8)
    return p_clean / total, p_corrupt / total, p_self / total


def sample_start_mode(args, step: int) -> str:
    p_clean, p_corrupt, p_self = active_start_probs(args, step)
    r = random.random()
    if r < p_clean:
        return "clean"
    if r < p_clean + p_corrupt:
        return "corrupt"
    return "self"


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


def solution_anchor_probs(args, bd: Dict[str, Any]) -> torch.Tensor:
    """Low-entropy inside anchor for CFC boundary synthesis."""
    y = one_hot_answer_from_labels(bd["solution_labels"], confidence=float(args.cfc_inside_confidence)).to(
        device=bd["y0"].device, dtype=bd["y0"].dtype
    )
    return clamp_given_probs(y, bd["given_mask"], bd["given_labels"])


def logits_from_probs(y: torch.Tensor, given_mask: torch.Tensor, given_labels: torch.Tensor) -> torch.Tensor:
    return hard_force_given_logits(y.clamp_min(1e-6).log(), given_mask, given_labels)


def interpolate_start_probs(
    z_plus: torch.Tensor,
    z_minus: torch.Tensor,
    alpha: torch.Tensor,
    given_mask: torch.Tensor,
    given_labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Logit-space interpolation followed by a projection/clamp to givens."""
    while alpha.dim() < z_plus.dim():
        alpha = alpha.unsqueeze(-1)
    z = (1.0 - alpha) * z_plus + alpha * z_minus
    z = hard_force_given_logits(z, given_mask, given_labels)
    temp = float(max(temperature, 1e-4))
    y = torch.softmax(z.float() / temp, dim=-1).to(dtype=z_plus.dtype)
    return clamp_given_probs(y, given_mask, given_labels)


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

def effective_cfc_probability(args, step: int) -> float:
    if not _bool(args.cfc_enabled) or step < int(args.cfc_start_step):
        return 0.0
    ramp = max(int(args.cfc_ramp_steps), 1)
    frac = min(1.0, max(0.0, float(step - int(args.cfc_start_step) + 1) / float(ramp)))
    return float(args.cfc_prob_start) + frac * (float(args.cfc_prob_end) - float(args.cfc_prob_start))


def effective_tcfc_probability(args, step: int) -> float:
    if not _bool(args.tcfc_enabled) or step < int(args.tcfc_start_step):
        return 0.0
    ramp = max(int(args.tcfc_ramp_steps), 1)
    frac = min(1.0, max(0.0, float(step - int(args.tcfc_start_step) + 1) / float(ramp)))
    return float(args.tcfc_prob_start) + frac * (float(args.tcfc_prob_end) - float(args.tcfc_prob_start))


def select_training_mode(args, step: int) -> str:
    """Mix on-policy starts, interpolation CFC, and actual-trajectory CFC.

    TCFC is sampled first because it directly targets hard clean-rollout basins.  The
    probabilities are clipped jointly so clean/on-policy training always remains active.
    """
    p_t = max(0.0, effective_tcfc_probability(args, step))
    p_c = max(0.0, effective_cfc_probability(args, step))
    p_anchor = float(args.solution_anchor_prob) if step >= int(args.solution_anchor_start_step) else 0.0
    total = p_t + p_c + p_anchor
    cap = min(max(float(args.max_special_mode_prob), 0.0), 0.95)
    if total > cap and total > 0.0:
        scale = cap / total
        p_t, p_c, p_anchor = p_t * scale, p_c * scale, p_anchor * scale
    r = random.random()
    if r < p_t:
        return "tcfc"
    if r < p_t + p_c:
        return "cfc"
    if r < p_t + p_c + p_anchor:
        return "anchor"
    return sample_start_mode(args, step)

@torch.no_grad()
def build_cfc_frontier_start(
    args,
    model,
    bd: Dict[str, Any],
    amp_dtype,
    device: torch.device,
    step: int,
    k_steps: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Occupancy-balanced contraction-frontier synthesis for Sudoku.

    Candidate sources are proposals only. For every source, states are constructed
    along a logit interpolation path from a target-like inside anchor. The routine
    looks for the first contraction-defect crossing and falls back to the closest
    boundary state when no crossing exists.
    """
    was_training = model.training
    model.eval()
    B = bd["y0"].shape[0]
    h = max(1, min(int(args.cfc_defect_h), int(k_steps)))
    alpha_grid = sorted(set([0.0] + [min(max(a, 0.0), 1.0) for a in parse_float_list(args.cfc_alpha_grid, [0.25, 0.45, 0.65, 0.82, 1.0])]))

    plus_probs = solution_anchor_probs(args, bd)
    plus_logits = logits_from_probs(plus_probs, bd["given_mask"], bd["given_labels"])

    outside: List[Tuple[str, torch.Tensor]] = []
    if _bool(args.cfc_use_clean):
        outside.append(("clean", bd["y0"].detach()))
    for j in range(max(int(args.cfc_num_corrupt), 0)):
        y_corrupt, _ = build_corrupted_start(args, bd)
        outside.append((f"corrupt{j+1}", y_corrupt.detach()))

    # Add several learner-induced states, including late states near the evaluation
    # operating range. This exposes CFC to basin-entry failures and over-iteration.
    self_steps = sorted(set(k for k in parse_int_list(args.cfc_self_k_choices, [4, 8, 16, 32]) if k > 0))
    if _bool(args.cfc_use_self) and step >= int(args.self_condition_start_step) and self_steps:
        try:
            ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" and amp_dtype is not None else nullcontext()
            with ctx:
                cell_ctx = model.encode_cell_context(bd["input_ids"], bd["attention_mask"], N=bd["y0"].shape[1])
                self_out = model.forward_from_cell_context(
                    cell_ctx=cell_ctx,
                    y0=bd["y0"],
                    given_mask=bd["given_mask"],
                    given_labels=bd["given_labels"],
                    solution_labels=None,
                    k_steps=max(self_steps),
                    deep_ce_weight=0.0,
                    final_ce_weight=0.0,
                    trm_kl_weight=0.0,
                    improvement_ce_weight=0.0,
                    return_history=True,
                )
            hist = self_out["logits_history"]
            for sk in self_steps:
                if sk <= hist.shape[1]:
                    outside.append((f"self{sk}", hist[:, sk - 1].float().softmax(dim=-1).detach().to(dtype=bd["y0"].dtype)))
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(json.dumps({"event": "cfc_self_candidates_failed", "step": step, "error": repr(exc)}), flush=True)
    if not outside:
        outside.append(("clean", bd["y0"].detach()))

    # Build source x alpha candidate tensor.
    y_candidates: List[torch.Tensor] = []
    meta: List[Tuple[int, str, float]] = []
    for sidx, (src, y_minus) in enumerate(outside):
        minus_logits = logits_from_probs(y_minus, bd["given_mask"], bd["given_labels"])
        for a in alpha_grid:
            aa = torch.full((B,), float(a), device=device, dtype=plus_logits.dtype)
            y = interpolate_start_probs(
                plus_logits,
                minus_logits,
                aa,
                bd["given_mask"],
                bd["given_labels"],
                temperature=float(args.cfc_interp_temperature),
            )
            y_candidates.append(y.detach())
            meta.append((sidx, src, float(a)))

    M = len(y_candidates)
    y_flat = torch.cat(y_candidates, dim=0).to(device=device, dtype=bd["y0"].dtype)
    gm_rep = bd["given_mask"].repeat(M, 1)
    gl_rep = bd["given_labels"].repeat(M, 1)
    labels_rep = bd["solution_labels"].repeat(M, 1)
    ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" and amp_dtype is not None else nullcontext()
    with ctx:
        cell_ctx = model.encode_cell_context(bd["input_ids"], bd["attention_mask"], N=bd["y0"].shape[1])
        out = model.forward_from_cell_context(
            cell_ctx=cell_ctx.repeat(M, 1, 1),
            y0=y_flat,
            given_mask=gm_rep,
            given_labels=gl_rep,
            solution_labels=None,
            k_steps=h,
            deep_ce_weight=0.0,
            final_ce_weight=0.0,
            trm_kl_weight=0.0,
            improvement_ce_weight=0.0,
            return_history=False,
        )
    e0 = sudoku_energy_per_sample(
        out["initial_logits"].float(), labels_rep, gm_rep,
        ce_weight=args.cfc_energy_ce_weight,
        conflict_weight=args.cfc_energy_conflict_weight,
        hard_cell_weight=args.cfc_energy_hard_cell_weight,
        hard_cell_fraction=args.cfc_energy_hard_cell_fraction,
    )
    e1 = sudoku_energy_per_sample(
        out["logits"].float(), labels_rep, gm_rep,
        ce_weight=args.cfc_energy_ce_weight,
        conflict_weight=args.cfc_energy_conflict_weight,
        hard_cell_weight=args.cfc_energy_hard_cell_weight,
        hard_cell_fraction=args.cfc_energy_hard_cell_fraction,
    )
    d = contraction_defect(e1, e0, h, args.cfc_rho, args.cfc_energy_floor)
    d_bm = d.view(M, B).transpose(0, 1).contiguous()
    e0_bm = e0.view(M, B).transpose(0, 1).contiguous()
    e1_bm = e1.view(M, B).transpose(0, 1).contiguous()
    gamma = float(args.cfc_gamma)

    # Index candidates by source and alpha order.
    by_source: Dict[int, List[int]] = {}
    for idx, (sidx, _src, _a) in enumerate(meta):
        by_source.setdefault(sidx, []).append(idx)
    for idxs in by_source.values():
        idxs.sort(key=lambda i: meta[i][2])

    chosen_states: List[torch.Tensor] = []
    chosen_source: List[str] = []
    chosen_alpha: List[float] = []
    chosen_d: List[float] = []
    chosen_e0: List[float] = []
    chosen_e1: List[float] = []
    bracketed = 0
    for b in range(B):
        options: List[Tuple[float, int, float]] = []  # distance, source_idx, alpha_star
        for sidx, idxs in by_source.items():
            ds = [float(d_bm[b, i].item()) for i in idxs]
            alphas = [meta[i][2] for i in idxs]
            crossing = None
            for j in range(1, len(idxs)):
                if ds[j - 1] < gamma <= ds[j]:
                    denom = max(ds[j] - ds[j - 1], 1e-8)
                    frac = min(max((gamma - ds[j - 1]) / denom, 0.0), 1.0)
                    crossing = alphas[j - 1] + frac * (alphas[j] - alphas[j - 1])
                    # Prefer a crossing with more nontrivial pre-repair energy.
                    distance = -0.02 * float(e0_bm[b, idxs[j]].item())
                    options.append((distance, sidx, crossing))
                    break
            if crossing is None:
                best_local = min(range(len(idxs)), key=lambda j: abs(ds[j] - gamma))
                options.append((abs(ds[best_local] - gamma) + 1.0, sidx, alphas[best_local]))
        options.sort(key=lambda x: x[0])
        _, sidx, alpha_star = options[0]
        if options[0][0] < 1.0:
            bracketed += 1
        if float(args.cfc_alpha_jitter) > 0.0:
            alpha_star = min(max(alpha_star + random.gauss(0.0, float(args.cfc_alpha_jitter)), 0.0), 1.0)
        src, y_minus = outside[sidx]
        minus_logits = logits_from_probs(y_minus[b:b+1], bd["given_mask"][b:b+1], bd["given_labels"][b:b+1])
        yb = interpolate_start_probs(
            plus_logits[b:b+1], minus_logits,
            torch.tensor([alpha_star], device=device, dtype=plus_logits.dtype),
            bd["given_mask"][b:b+1], bd["given_labels"][b:b+1],
            temperature=float(args.cfc_interp_temperature),
        )[0]
        chosen_states.append(yb)
        chosen_source.append(src)
        chosen_alpha.append(alpha_star)
        # Use nearest evaluated candidate for logging.
        nearest = min(by_source[sidx], key=lambda i: abs(meta[i][2] - alpha_star))
        chosen_d.append(float(d_bm[b, nearest].item()))
        chosen_e0.append(float(e0_bm[b, nearest].item()))
        chosen_e1.append(float(e1_bm[b, nearest].item()))

    chosen = torch.stack(chosen_states, dim=0)
    info: Dict[str, float] = {
        "cfc_defect_h": float(h),
        "cfc_alpha_mean": float(sum(chosen_alpha) / max(len(chosen_alpha), 1)),
        "cfc_defect_mean": float(sum(chosen_d) / max(len(chosen_d), 1)),
        "cfc_energy_before_mean": float(sum(chosen_e0) / max(len(chosen_e0), 1)),
        "cfc_energy_after_mean": float(sum(chosen_e1) / max(len(chosen_e1), 1)),
        "cfc_bracket_rate": float(bracketed / max(B, 1)),
        "cfc_candidate_count": float(M),
    }
    for src in set(chosen_source):
        info[f"cfc_src_{src}_frac"] = float(sum(s == src for s in chosen_source) / max(B, 1))
    if was_training:
        model.train()
    return chosen.detach().to(device=bd["y0"].device, dtype=bd["y0"].dtype), info



@torch.no_grad()
def build_trajectory_cfc_start(
    args,
    model,
    bd: Dict[str, Any],
    amp_dtype,
    device: torch.device,
    step: int,
    train_k: int,
    cell_ctx_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Curate real late-horizon states while preserving the full recurrent state.

    The learned dynamical state is the pair ``(z_t, u_t)``: explicit digit logits and
    the recurrent latent tensor.  V4 replayed only probabilities derived from ``z_t``
    and reinitialised ``u_t``.  The resulting segment was not a state actually visited
    by the model.  V5 probes the clean trajectory near the K=128 operating regime,
    identifies weak-contraction or high-residual segments, and carries both tensors
    into a short truncated-BPTT update.
    """
    was_training = model.training
    model.eval()
    B = bd["y0"].shape[0]
    probe_choices = sorted(set(k for k in parse_int_list(args.tcfc_probe_k_choices, [32, 64, 96]) if k > 0))
    probe_k = random.choice(probe_choices) if probe_choices else 64
    segment_h = max(1, min(int(args.tcfc_segment_h), int(train_k), probe_k))
    candidate_times = sorted(set([0] + [
        t for t in parse_int_list(args.tcfc_start_times, [0, 8, 16, 24, 32, 48, 64, 80]) if t >= 0
    ]))
    candidate_times = [t for t in candidate_times if t + segment_h <= probe_k]
    if not candidate_times:
        candidate_times = [0]

    ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" and amp_dtype is not None else nullcontext()
    with ctx:
        cell_ctx = (
            cell_ctx_override.detach()
            if cell_ctx_override is not None
            else model.encode_cell_context(bd["input_ids"], bd["attention_mask"], N=bd["y0"].shape[1])
        )
        rollout = model.forward_from_cell_context(
            cell_ctx=cell_ctx,
            y0=bd["y0"],
            given_mask=bd["given_mask"],
            given_labels=bd["given_labels"],
            solution_labels=None,
            k_steps=probe_k,
            deep_ce_weight=0.0,
            final_ce_weight=0.0,
            trm_kl_weight=0.0,
            improvement_ce_weight=0.0,
            return_history=True,
            return_hidden_history=True,
        )
    hist = rollout["logits_history"].float()          # [B,probe,81,9]
    hidden_hist = rollout["hidden_history"]           # [B,probe,81,9,D]
    init_logits = rollout["initial_logits"].float()
    init_hidden = rollout["initial_hidden_state"]

    before_logits, after_logits, before_hidden = [], [], []
    for t in candidate_times:
        before_logits.append(init_logits if t == 0 else hist[:, t - 1])
        before_hidden.append(init_hidden if t == 0 else hidden_hist[:, t - 1])
        after_logits.append(hist[:, t + segment_h - 1])
    before = torch.stack(before_logits, dim=1)
    after = torch.stack(after_logits, dim=1)
    hidden_before = torch.stack(before_hidden, dim=1)
    Tn = before.shape[1]

    labels_rep = bd["solution_labels"][:, None, :].expand(B, Tn, -1).reshape(B * Tn, 81)
    gm_rep = bd["given_mask"][:, None, :].expand(B, Tn, -1).reshape(B * Tn, 81)
    e0 = sudoku_energy_per_sample(
        before.reshape(B * Tn, 81, 9), labels_rep, gm_rep,
        ce_weight=args.cfc_energy_ce_weight,
        conflict_weight=args.cfc_energy_conflict_weight,
        hard_cell_weight=args.cfc_energy_hard_cell_weight,
        hard_cell_fraction=args.cfc_energy_hard_cell_fraction,
    ).view(B, Tn)
    e1 = sudoku_energy_per_sample(
        after.reshape(B * Tn, 81, 9), labels_rep, gm_rep,
        ce_weight=args.cfc_energy_ce_weight,
        conflict_weight=args.cfc_energy_conflict_weight,
        hard_cell_weight=args.cfc_energy_hard_cell_weight,
        hard_cell_fraction=args.cfc_energy_hard_cell_fraction,
    ).view(B, Tn)
    defect = contraction_defect(e1, e0, segment_h, args.tcfc_rho, args.cfc_energy_floor)

    labels = bd["solution_labels"].to(hist.device).long()
    before_exact = before.argmax(dim=-1).eq(labels[:, None, :]).all(dim=-1)
    final_logits = hist[:, -1]
    final_exact = final_logits.argmax(dim=-1).eq(labels).all(dim=1)
    final_energy = sudoku_energy_per_sample(
        final_logits, labels, bd["given_mask"],
        ce_weight=args.cfc_energy_ce_weight,
        conflict_weight=args.cfc_energy_conflict_weight,
        hard_cell_weight=args.cfc_energy_hard_cell_weight,
        hard_cell_fraction=args.cfc_energy_hard_cell_fraction,
    )

    gamma = float(args.tcfc_gamma)
    tolerance = max(float(args.tcfc_frontier_tolerance), 0.0)
    hard_cap = float(args.tcfc_hard_cap)
    t_tensor = torch.tensor(candidate_times, device=device, dtype=defect.dtype)
    chosen_idx: List[int] = []
    active_flags: List[float] = []
    frontier_count = 0
    residual_count = 0
    clean_floor_count = 0
    for b in range(B):
        if bool(final_exact[b].item()):
            chosen_idx.append(0)
            active_flags.append(0.0)
            continue
        valid = [j for j in range(Tn) if not bool(before_exact[b, j].item())]
        if not valid:
            chosen_idx.append(0)
            active_flags.append(0.0)
            continue
        if random.random() < float(args.tcfc_clean_start_floor_prob):
            chosen_idx.append(0)
            active_flags.append(1.0)
            clean_floor_count += 1
            continue

        ds = [float(defect[b, j].item()) for j in valid]
        near = [j for j in valid if abs(float(defect[b, j].item()) - gamma) <= tolerance]
        crossing_or_violation = [j for j in valid if float(defect[b, j].item()) >= gamma - tolerance]
        if near or crossing_or_violation:
            pool = near if near else crossing_or_violation
            best_j = min(
                pool,
                key=lambda j: (
                    abs(float(defect[b, j].item()) - gamma)
                    + float(args.tcfc_overhard_penalty) * max(float(defect[b, j].item()) - hard_cap, 0.0)
                    - float(args.tcfc_residual_weight) * math.log1p(max(float(e0[b, j].item()), 0.0))
                    - float(args.tcfc_late_bonus) * float(candidate_times[j]) / float(max(probe_k, 1))
                ),
            )
            chosen_idx.append(best_j)
            active_flags.append(1.0)
            frontier_count += 1
        elif float(final_energy[b].item()) >= float(args.tcfc_residual_energy_min):
            # The trajectory contracts but remains far from the target.  Train the
            # latest non-exact state with reduced weight rather than mislabelling it a
            # contraction frontier.
            best_j = max(valid, key=lambda j: candidate_times[j])
            chosen_idx.append(best_j)
            active_flags.append(float(args.tcfc_residual_only_weight))
            residual_count += 1
        else:
            chosen_idx.append(0)
            active_flags.append(0.0)

    idx = torch.tensor(chosen_idx, device=device, dtype=torch.long)
    bidx = torch.arange(B, device=device)
    selected_logits = before[bidx, idx].detach()
    selected_hidden = hidden_before[bidx, idx].detach()
    selected_probs = clamp_given_probs(
        selected_logits.softmax(dim=-1).to(dtype=bd["y0"].dtype),
        bd["given_mask"], bd["given_labels"],
    )

    active = torch.tensor(active_flags, device=device, dtype=final_energy.dtype)
    if float(active.sum().item()) > 0.0:
        active_energy = final_energy.detach()[active > 0]
        denom = active_energy.median().clamp_min(float(args.cfc_energy_floor))
        rel = (final_energy.detach() / denom).clamp(0.0, float(args.tcfc_hardness_clip))
        weights = active * (1.0 + float(args.tcfc_hard_task_boost) * rel)
        weights = weights * (float(B) / weights.sum().clamp_min(1e-8))
    else:
        weights = torch.zeros_like(final_energy)

    selected_defect = defect[bidx, idx]
    selected_t = t_tensor[idx]
    info = {
        "tcfc_probe_k": float(probe_k),
        "tcfc_segment_h": float(segment_h),
        "tcfc_start_t_mean": float(selected_t.float().mean().item()),
        "tcfc_start_t_max": float(selected_t.float().max().item()),
        "tcfc_selected_defect_mean": float(selected_defect.mean().item()),
        "tcfc_selected_abs_frontier_distance": float((selected_defect - gamma).abs().mean().item()),
        "tcfc_selected_energy_before": float(e0[bidx, idx].mean().item()),
        "tcfc_selected_energy_after": float(e1[bidx, idx].mean().item()),
        "tcfc_probe_exact_rate": float(final_exact.float().mean().item()),
        "tcfc_probe_energy_mean": float(final_energy.mean().item()),
        "tcfc_sample_weight_max": float(weights.max().item()),
        "tcfc_clean_floor_rate": float(clean_floor_count / max(B, 1)),
        "tcfc_active_fraction": float((active > 0).float().mean().item()),
        "tcfc_frontier_fraction": float(frontier_count / max(B, 1)),
        "tcfc_residual_fraction": float(residual_count / max(B, 1)),
        "tcfc_solved_fraction": float(final_exact.float().mean().item()),
    }
    if was_training:
        model.train()
    return selected_probs.detach(), selected_logits, selected_hidden, weights.detach(), info

def _get_mode_weight(args, mode: str, prefix: str, default: float) -> float:
    name = f"{prefix}_{mode}"
    return float(getattr(args, name, default))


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


def build_mode_loss_plan(args, mode: str, k_steps: int) -> Dict[str, Any]:
    final_w = _get_mode_weight(args, mode, "final_ce_weight", 1.0)
    deep_w = _get_mode_weight(args, mode, "deep_ce_weight", 0.5)
    improve_w = _get_mode_weight(args, mode, "improvement_ce_weight", 0.0)
    deep_gamma = _get_mode_weight(args, mode, "deep_gamma", 0.0)
    improve_gamma = _get_mode_weight(args, mode, "improve_gamma", 1.0)
    improve_start_frac = _get_mode_weight(args, mode, "improve_start_frac", 0.0)
    return {
        "final_ce_weight": final_w,
        "deep_ce_weight": deep_w,
        "improvement_ce_weight": improve_w,
        "deep_step_weights": late_power_weights(k_steps, deep_gamma, start_frac=0.0),
        "improvement_step_weights": late_power_weights(k_steps, improve_gamma, start_frac=improve_start_frac),
    }


def teacher_enabled_for_mode(args, mode: str) -> bool:
    modes = {m.strip() for m in str(args.teacher_modes).split(",") if m.strip()}
    return mode in modes


def teacher_plan_for_mode(args, mode: str, k_steps: int) -> Tuple[int, List[float]]:
    if not teacher_enabled_for_mode(args, mode):
        return 0, []
    Tn = min(int(args.trm_align_max_steps), int(k_steps))
    return Tn, early_power_weights(Tn, args.trm_early_gamma)


@torch.no_grad()
def build_self_conditioned_start(args, model, bd: Dict[str, Any], amp_dtype, device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
    k_choices = sorted(set([k for k in parse_int_list(args.self_condition_k_choices, [2, 4]) if k > 0]))
    sc_k = max(k_choices) if k_choices else 4
    was_training = model.training
    model.eval()
    ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" and amp_dtype is not None else nullcontext()
    with ctx:
        out = model(
            input_ids=bd["input_ids"], attention_mask=bd["attention_mask"], y0=bd["y0"],
            given_mask=bd["given_mask"], given_labels=bd["given_labels"], solution_labels=None,
            k_steps=sc_k, deep_ce_weight=0.0, final_ce_weight=0.0, trm_kl_weight=0.0,
            improvement_ce_weight=0.0, return_history=True,
        )
    if was_training:
        model.train()
    hist = out["logits_history"].float()  # [B,T,81,9]
    B = hist.shape[0]
    valid_steps = [k for k in k_choices if 1 <= k <= hist.shape[1]]
    if not valid_steps:
        valid_steps = [hist.shape[1]]
    if _bool(args.self_select_prefer_late):
        valid_steps = list(sorted(valid_steps, reverse=True))
    else:
        valid_steps = list(sorted(valid_steps))

    selected_logits: List[torch.Tensor] = []
    sel_steps: List[float] = []
    sel_conflicts: List[float] = []
    sel_entropy: List[float] = []
    fallback_count = 0.0
    for b in range(B):
        chosen_step = None
        chosen_logits = None
        chosen_stats = None
        for k in valid_steps:
            cand = hist[b : b + 1, k - 1]
            stats = per_sample_state_diagnostics(cand, [bd["puzzle_str"][b]], given_mask=bd["given_mask"][b : b + 1])
            conf = float(stats["conflicts"][0].item())
            ent = float(stats.get("nongiven_entropy", stats["entropy"])[0].item())
            maxp = float(stats.get("nongiven_max_prob", stats["max_prob"])[0].item())
            ok = (
                conf >= float(args.self_filter_conflicts_min)
                and conf <= float(args.self_filter_conflicts_max)
                and ent >= float(args.self_filter_entropy_min)
                and ent <= float(args.self_filter_entropy_max)
                and maxp <= float(args.self_filter_max_prob_max)
            )
            if ok:
                chosen_step = int(k)
                chosen_logits = cand[0]
                chosen_stats = (conf, ent)
                break
        if chosen_logits is None:
            fallback_count += 1.0
            fb = str(args.self_fallback_mode).lower()
            if fb == "mid":
                k = valid_steps[len(valid_steps) // 2]
                chosen_step = int(k)
                chosen_logits = hist[b, k - 1]
                stats = per_sample_state_diagnostics(chosen_logits.unsqueeze(0), [bd["puzzle_str"][b]], given_mask=bd["given_mask"][b : b + 1])
                chosen_stats = (float(stats["conflicts"][0].item()), float(stats.get("nongiven_entropy", stats["entropy"])[0].item()))
            elif fb == "last":
                k = valid_steps[0]
                chosen_step = int(k)
                chosen_logits = hist[b, k - 1]
                stats = per_sample_state_diagnostics(chosen_logits.unsqueeze(0), [bd["puzzle_str"][b]], given_mask=bd["given_mask"][b : b + 1])
                chosen_stats = (float(stats["conflicts"][0].item()), float(stats.get("nongiven_entropy", stats["entropy"])[0].item()))
            else:
                chosen_step = 0
                chosen_logits = hard_force_given_logits(bd["y0"][b].clamp_min(1e-6).log(), bd["given_mask"][b], bd["given_labels"][b])
                chosen_stats = (0.0, float(2.1972246))
        selected_logits.append(chosen_logits)
        sel_steps.append(float(chosen_step))
        sel_conflicts.append(float(chosen_stats[0]))
        sel_entropy.append(float(chosen_stats[1]))
    y_start = torch.stack(selected_logits, dim=0).softmax(dim=-1).detach().to(device=bd["y0"].device, dtype=bd["y0"].dtype)
    info = {
        "self_selected_step_mean": float(sum(sel_steps) / max(len(sel_steps), 1)),
        "self_selected_conflicts_mean": float(sum(sel_conflicts) / max(len(sel_conflicts), 1)),
        "self_selected_entropy_mean": float(sum(sel_entropy) / max(len(sel_entropy), 1)),
        "self_fallback_rate": float(fallback_count / max(float(B), 1.0)),
    }
    return y_start, info


@torch.no_grad()
def evaluate(model, loader, device, k_values: Sequence[int], amp_dtype=None, prefix="eval_") -> Dict[str, float]:
    """Evaluate all horizons from one max-K rollout per batch.

    The v2 evaluator reran Qwen and the recurrent adapter independently for every K.
    A single trajectory is mathematically identical for a tied deterministic update and
    makes raw+EMA evaluation affordable.
    """
    from table2_baselines.performance import reference_execution, pack_host_scalars
    from mvp33.sudoku_training_performance import move_state_batch, pending_sudoku_metrics, sudoku_metric_context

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


@torch.no_grad()
def evaluate_corrupted_recovery(model, loader, device, k_values: Sequence[int], args, amp_dtype=None, prefix="eval_recovery_") -> Dict[str, float]:
    model.eval()
    ks = sorted(set(int(k) for k in k_values))
    positive = [k for k in ks if k > 0]
    max_k = max(positive) if positive else 0
    accum: Dict[str, float] = {}
    total = 0
    for batch in loader:
        bd = move_batch(batch, device)
        y_corrupt, cmask = corrupt_answer_state(
            bd["solution_labels"], bd["given_mask"], bd["given_labels"],
            mask_prob=args.recovery_eval_mask_prob,
            flip_prob=args.recovery_eval_flip_prob,
            confidence=args.corrupt_confidence,
        )
        y_corrupt = y_corrupt.to(device=device, dtype=bd["y0"].dtype)
        cmask = cmask.to(device)
        logits_before = logits_from_probs(y_corrupt, bd["given_mask"], bd["given_labels"]).float()
        hist = None
        if max_k > 0:
            ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" and amp_dtype is not None else nullcontext()
            with ctx:
                out = model(
                    input_ids=bd["input_ids"], attention_mask=bd["attention_mask"], y0=y_corrupt,
                    given_mask=bd["given_mask"], given_labels=bd["given_labels"], solution_labels=None,
                    k_steps=max_k, deep_ce_weight=0.0, final_ce_weight=0.0, trm_kl_weight=0.0,
                    improvement_ce_weight=0.0, return_history=True,
                )
            hist = out["logits_history"].float()
        n = len(batch["puzzle_str"])
        total += n
        for K in ks:
            logits = logits_before if K == 0 else hist[:, K - 1]
            m = sudoku_metrics_from_logits(logits, batch["puzzle_str"], batch["solution_str"], prefix=f"{prefix}k{K}_")
            m.update(corrupted_recovery_metrics(logits_before, logits, cmask, bd["solution_labels"], prefix=f"{prefix}k{K}_"))
            for k, v in m.items():
                accum[k] = accum.get(k, 0.0) + float(v) * n
    final = {k: v / float(max(total, 1)) for k, v in accum.items()}
    model.train()
    return final


class TrainableEMA:
    """EMA over trainable adapter and LoRA tensors only."""

    def __init__(self, model, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self.backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model):
        d = min(max(self.decay, 0.0), 0.9999999)
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name not in self.shadow:
                self.shadow[name] = p.detach().clone()
            else:
                self.shadow[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def apply(self, model):
        self.backup = {}
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.shadow:
                self.backup[name] = p.detach().clone()
                p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def restore(self, model):
        for name, p in model.named_parameters():
            if name in self.backup:
                p.copy_(self.backup[name].to(device=p.device, dtype=p.dtype))
        self.backup = {}

    def state_dict(self):
        return {"decay": self.decay, "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, state):
        self.decay = float(state.get("decay", self.decay))
        shadow = state.get("shadow", {})
        for k, v in shadow.items():
            if k in self.shadow:
                self.shadow[k] = v.to(device=self.shadow[k].device, dtype=self.shadow[k].dtype)

def save_checkpoint(
    model, tokenizer, out_dir: str, step: int, optimizer=None, tag: str = "",
    ema: Optional[TrainableEMA] = None, task_sampler: Optional[FrontierTaskBatcherV5] = None,
):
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
        trainer_state = {"step": step, "optimizer": optimizer.state_dict()}
        if task_sampler is not None:
            trainer_state["task_sampler"] = task_sampler.state_dict()
        torch.save(trainer_state, os.path.join(ckpt, "trainer_state.pt"))
    if ema is not None:
        torch.save(ema.state_dict(), os.path.join(ckpt, "ema_state.pt"))


def _find_adapter_payload(checkpoint_dir: str) -> str:
    if not checkpoint_dir:
        return ""
    for name in (
        "mvp33_qtrm_exact_v5_adapter.pt",
        "mvp33_qtrm_exact_v4_adapter.pt",
        "mvp33_qtrm_exact_v3_adapter.pt",
        "mvp33_qtrm_exact_adapter.pt",
        "mvp33_qtrm_adapter.pt",
    ):
        path = os.path.join(checkpoint_dir, name)
        if os.path.isfile(path):
            return path
    return ""


def infer_checkpoint_step(checkpoint_dir: str) -> int:
    """Infer the global step without deserializing a potentially large optimizer.

    Besides ``checkpoint-N`` directories, exported best-model folders may contain a
    small ``BEST_MODEL_INFO.txt`` or ``best_exact.json`` but intentionally omit the
    300+ MB optimizer state.  Supporting those folders makes a scientific warm start
    reproducible without copying the full checkpoint tree.
    """
    if not checkpoint_dir:
        return 0
    match = re.fullmatch(r"checkpoint-(\d+)", os.path.basename(os.path.normpath(checkpoint_dir)))
    if match:
        return int(match.group(1))
    info_path = os.path.join(checkpoint_dir, "BEST_MODEL_INFO.txt")
    if os.path.isfile(info_path):
        try:
            text = open(info_path, "r", encoding="utf-8", errors="ignore").read()
            for pattern in (r"checkpoint-(\d+)", r"step[ =:]+(\d+)"):
                found = re.findall(pattern, text, flags=re.IGNORECASE)
                if found:
                    return int(found[-1])
        except OSError:
            pass
    for name in ("best_exact.json", "best-exact.json"):
        meta_path = os.path.join(checkpoint_dir, name)
        if os.path.isfile(meta_path):
            try:
                meta = json.load(open(meta_path, "r", encoding="utf-8"))
                for key in ("step", "best_step", "best_exact_step", "best_step_raw"):
                    if int(meta.get(key, 0) or 0) > 0:
                        return int(meta[key])
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
    return 0


def validate_resume_checkpoint(checkpoint_dir: str) -> None:
    """Fail before loading the base model if a requested warm start is incomplete."""
    if not checkpoint_dir:
        return
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"Resume checkpoint directory not found: {checkpoint_dir}")
    lora_config = os.path.join(checkpoint_dir, "qwen_lora", "adapter_config.json")
    if not os.path.isfile(lora_config):
        raise FileNotFoundError(f"Resume checkpoint is missing LoRA config: {lora_config}")
    lora_weights = (
        os.path.join(checkpoint_dir, "qwen_lora", "adapter_model.safetensors"),
        os.path.join(checkpoint_dir, "qwen_lora", "adapter_model.bin"),
    )
    if not any(os.path.isfile(path) for path in lora_weights):
        raise FileNotFoundError(f"Resume checkpoint is missing LoRA weights: {checkpoint_dir}/qwen_lora")
    if not _find_adapter_payload(checkpoint_dir):
        raise FileNotFoundError(f"Resume checkpoint is missing the MVP33 adapter payload: {checkpoint_dir}")


def load_non_qwen_adapter(model, checkpoint_dir: str) -> Dict[str, Any]:
    path = _find_adapter_payload(checkpoint_dir)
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


def _grad_norm(params: Sequence[torch.nn.Parameter], max_norm: float) -> float:
    active = [p for p in params if p.grad is not None]
    if not active:
        return 0.0
    norm = torch.nn.utils.clip_grad_norm_(active, float(max_norm))
    return float(norm.detach().float().cpu() if torch.is_tensor(norm) else norm)


def add_scalar_running(running: Dict[str, float], counts: Dict[str, float], key: str, value: Any, nscale: float = 1.0):
    if not isinstance(running, dict):
        # Legacy dict-only CLI imports must not gain a new package dependency.
        from table2_baselines.performance import OrderedScalarLog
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--train_jsonl", required=True)
    p.add_argument("--synthetic_jsonl", default="", help="optional independent uniquely-solvable task pool")
    p.add_argument("--primary_group_size", type=int, default=101, help="fallback rows per original base puzzle; 71407/101=707")
    p.add_argument("--primary_group_key", default="")
    p.add_argument("--synthetic_group_key", default="")
    p.add_argument("--synthetic_mix_start", type=float, default=0.25)
    p.add_argument("--synthetic_mix_end", type=float, default=0.55)
    p.add_argument("--synthetic_mix_ramp_steps", type=int, default=5000)
    p.add_argument("--task_hard_strength", type=float, default=0.60)
    p.add_argument("--task_uniform_floor", type=float, default=0.35)
    p.add_argument("--task_difficulty_ema", type=float, default=0.95)
    p.add_argument("--task_probability_refresh_steps", type=int, default=50)
    # V5 task-context frontier sampler. The old synthetic_mix/task_hard arguments
    # remain accepted for checkpoint/script compatibility but are not used by V5.
    p.add_argument("--task_source_group_temperature", type=float, default=0.75)
    p.add_argument("--task_source_difficulty_temperature", type=float, default=0.50)
    p.add_argument("--task_primary_source_floor", type=float, default=0.20)
    p.add_argument("--task_source_ramp_steps", type=int, default=3000)
    p.add_argument("--task_source_start_primary", type=float, default=0.35)
    p.add_argument("--task_coverage_strength", type=float, default=0.35)
    p.add_argument("--task_frontier_strength", type=float, default=0.35)
    p.add_argument("--task_hard_tail_strength", type=float, default=0.20)
    p.add_argument("--task_uniform_strength", type=float, default=0.10)
    p.add_argument("--task_frontier_target", type=float, default=0.40)
    p.add_argument("--task_frontier_temperature", type=float, default=0.15)
    p.add_argument("--val_jsonl", required=True)
    p.add_argument("--val_perm_jsonl", default="")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_steps", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_synthetic_samples", type=int, default=0)
    p.add_argument("--max_eval_samples", type=int, default=1000)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--adapter_layers", type=int, default=2)
    p.add_argument("--adapter_heads", type=int, default=4)
    p.add_argument("--adapter_dropout", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--delta_init_std", type=float, default=1e-3)
    p.add_argument("--delta_clip", type=float, default=2.0)
    p.add_argument("--logit_clip", type=float, default=12.0)
    p.add_argument("--use_peer_messages", type=_bool, default=True)
    p.add_argument("--use_recurrent_gate", type=_bool, default=True)
    p.add_argument("--inject_gate_bias", type=float, default=-0.5)
    p.add_argument("--delta_gate_bias", type=float, default=-0.5)
    p.add_argument("--hidden_refresh", type=float, default=0.0)
    p.add_argument("--delta_gate_floor", type=float, default=0.0)
    p.add_argument("--delta_gate_ceiling", type=float, default=1.0)
    p.add_argument("--gate_regularization_weight", type=float, default=0.0)
    p.add_argument("--memory_dropout", type=float, default=0.0)
    p.add_argument("--symbol_mode", default="equivariant")
    p.add_argument("--use_sudoku_diagnostics", type=_bool, default=True)
    p.add_argument("--clean_k_schedule", default="1,2;2,4;4,8;8,16")
    p.add_argument("--corrupt_k_schedule", default="1,2;2,4;2,4;2,4")
    p.add_argument("--self_k_schedule", default="2,4;4,8;8,16;8,16")
    p.add_argument("--k_stage_steps", type=int, default=1000)
    p.add_argument("--eval_k", default="0,1,2,4,8,16")
    p.add_argument("--final_ce_weight_clean", type=float, default=1.0)
    p.add_argument("--final_ce_weight_corrupt", type=float, default=0.6)
    p.add_argument("--final_ce_weight_self", type=float, default=0.9)
    p.add_argument("--deep_ce_weight_clean", type=float, default=0.5)
    p.add_argument("--deep_ce_weight_corrupt", type=float, default=0.25)
    p.add_argument("--deep_ce_weight_self", type=float, default=0.4)
    p.add_argument("--deep_gamma_clean", type=float, default=2.0)
    p.add_argument("--deep_gamma_corrupt", type=float, default=0.0)
    p.add_argument("--deep_gamma_self", type=float, default=1.0)
    p.add_argument("--trm_kl_weight", type=float, default=0.05)
    p.add_argument("--trm_kl_start_step", type=int, default=1000)
    p.add_argument("--trm_kl_warmup_steps", type=int, default=1000)
    p.add_argument("--trm_kl_decay_start_step", type=int, default=1000000000)
    p.add_argument("--trm_kl_decay_end_step", type=int, default=1000000001)
    p.add_argument("--trm_kl_min_ratio", type=float, default=1.0)
    p.add_argument("--trm_temperature", type=float, default=2.0)
    p.add_argument("--teacher_modes", default="clean")
    p.add_argument("--teacher_advantage_gating", type=_bool, default=True)
    p.add_argument("--teacher_advantage_margin", type=float, default=0.02)
    p.add_argument("--teacher_gate_temperature", type=float, default=0.10)
    p.add_argument("--teacher_min_target_prob", type=float, default=0.0)
    p.add_argument("--teacher_gate_floor", type=float, default=0.05)
    p.add_argument("--trm_align_max_steps", type=int, default=4)
    p.add_argument("--trm_early_gamma", type=float, default=1.0)
    p.add_argument("--improvement_ce_weight_clean", type=float, default=0.12)
    p.add_argument("--improvement_ce_weight_corrupt", type=float, default=0.02)
    p.add_argument("--improvement_ce_weight_self", type=float, default=0.08)
    p.add_argument("--improve_gamma_clean", type=float, default=2.0)
    p.add_argument("--improve_gamma_corrupt", type=float, default=0.0)
    p.add_argument("--improve_gamma_self", type=float, default=1.0)
    p.add_argument("--improve_start_frac_clean", type=float, default=0.5)
    p.add_argument("--improve_start_frac_corrupt", type=float, default=0.0)
    p.add_argument("--improve_start_frac_self", type=float, default=0.25)
    p.add_argument("--improvement_margin", type=float, default=0.0)

    # Contraction-Frontier Curation (CFC).  After cfc_start_step, the training
    # state is synthesized at the current repair-basin boundary rather than
    # sampled from fixed clean/corrupt/self proportions.
    p.add_argument("--cfc_enabled", type=_bool, default=True)
    p.add_argument("--cfc_start_step", type=int, default=500)
    p.add_argument("--cfc_prob_start", type=float, default=0.20)
    p.add_argument("--cfc_prob_end", type=float, default=0.30)
    p.add_argument("--cfc_ramp_steps", type=int, default=1200)
    p.add_argument("--cfc_k_schedule", default="2,4;4,8;8,16;8,16")
    p.add_argument("--final_ce_weight_cfc", type=float, default=0.95)
    p.add_argument("--deep_ce_weight_cfc", type=float, default=0.45)
    p.add_argument("--deep_gamma_cfc", type=float, default=1.5)
    p.add_argument("--improvement_ce_weight_cfc", type=float, default=0.10)
    p.add_argument("--improve_gamma_cfc", type=float, default=1.5)
    p.add_argument("--improve_start_frac_cfc", type=float, default=0.35)
    p.add_argument("--cfc_defect_h", type=int, default=4, help="fixed local block used for both frontier scoring and defect loss")
    p.add_argument("--cfc_alpha_grid", default="0.25,0.40,0.55,0.70,0.85,1.00")
    p.add_argument("--cfc_inside_confidence", type=float, default=0.97)
    p.add_argument("--cfc_interp_temperature", type=float, default=1.0)
    p.add_argument("--cfc_use_clean", type=_bool, default=True)
    p.add_argument("--cfc_use_self", type=_bool, default=True)
    p.add_argument("--cfc_num_corrupt", type=int, default=2)
    p.add_argument("--cfc_rho", type=float, default=0.92)
    p.add_argument("--cfc_gamma", type=float, default=0.00)
    p.add_argument("--cfc_eps", type=float, default=1e-6)
    p.add_argument("--cfc_positive_bonus", type=float, default=0.08)
    p.add_argument("--cfc_overhard_penalty", type=float, default=0.20)
    p.add_argument("--cfc_easy_penalty", type=float, default=0.04)
    p.add_argument("--cfc_hard_cap", type=float, default=2.50)
    p.add_argument("--cfc_easy_margin", type=float, default=-1.00)
    p.add_argument("--cfc_defect_weight", type=float, default=0.08)
    p.add_argument("--cfc_defect_margin", type=float, default=0.00)
    p.add_argument("--cfc_energy_floor", type=float, default=0.10)
    p.add_argument("--cfc_alpha_jitter", type=float, default=0.015)
    p.add_argument("--cfc_self_k_choices", default="4,8,16,32")
    p.add_argument("--cfc_energy_ce_weight", type=float, default=1.0)
    p.add_argument("--cfc_energy_conflict_weight", type=float, default=0.15)
    p.add_argument("--cfc_energy_hard_cell_weight", type=float, default=0.35)
    p.add_argument("--cfc_energy_hard_cell_fraction", type=float, default=0.20)

    # Trajectory CFC: truncated-BPTT segments selected from actual clean rollouts.
    p.add_argument("--tcfc_enabled", type=_bool, default=True)
    p.add_argument("--tcfc_start_step", type=int, default=3000)
    p.add_argument("--tcfc_prob_start", type=float, default=0.04)
    p.add_argument("--tcfc_prob_end", type=float, default=0.12)
    p.add_argument("--tcfc_ramp_steps", type=int, default=3000)
    p.add_argument("--tcfc_k_schedule", default="4,8;8,12;8,16;8,16;8,16")
    p.add_argument("--final_ce_weight_tcfc", type=float, default=1.0)
    p.add_argument("--deep_ce_weight_tcfc", type=float, default=0.40)
    p.add_argument("--deep_gamma_tcfc", type=float, default=2.0)
    p.add_argument("--improvement_ce_weight_tcfc", type=float, default=0.08)
    p.add_argument("--improve_gamma_tcfc", type=float, default=2.0)
    p.add_argument("--improve_start_frac_tcfc", type=float, default=0.25)
    p.add_argument("--tcfc_probe_k_choices", default="32,64,96")
    p.add_argument("--tcfc_start_times", default="0,8,16,24,32,48,64,80")
    p.add_argument("--tcfc_segment_h", type=int, default=8)
    p.add_argument("--tcfc_rho", type=float, default=0.96)
    p.add_argument("--tcfc_residual_weight", type=float, default=0.20)
    p.add_argument("--tcfc_late_bonus", type=float, default=0.05)
    p.add_argument("--tcfc_clean_start_floor_prob", type=float, default=0.15)
    p.add_argument("--tcfc_hard_task_boost", type=float, default=0.75)
    p.add_argument("--tcfc_hardness_clip", type=float, default=2.5)
    p.add_argument("--tcfc_solved_weight", type=float, default=0.0)
    p.add_argument("--tcfc_gamma", type=float, default=0.0)
    p.add_argument("--tcfc_frontier_tolerance", type=float, default=0.35)
    p.add_argument("--tcfc_hard_cap", type=float, default=2.5)
    p.add_argument("--tcfc_overhard_penalty", type=float, default=0.20)
    p.add_argument("--tcfc_residual_energy_min", type=float, default=0.15)
    p.add_argument("--tcfc_residual_only_weight", type=float, default=0.50)
    p.add_argument("--max_special_mode_prob", type=float, default=0.40)

    # Small exact-solution anchor batches teach the correct grid to be absorbing.
    p.add_argument("--solution_anchor_prob", type=float, default=0.0)
    p.add_argument("--solution_anchor_start_step", type=int, default=2500)
    p.add_argument("--anchor_k_schedule", default="2,4;4,8;4,8;4,8")
    p.add_argument("--final_ce_weight_anchor", type=float, default=1.0)
    p.add_argument("--deep_ce_weight_anchor", type=float, default=0.25)
    p.add_argument("--deep_gamma_anchor", type=float, default=1.0)
    p.add_argument("--improvement_ce_weight_anchor", type=float, default=0.0)
    p.add_argument("--improve_gamma_anchor", type=float, default=1.0)
    p.add_argument("--improve_start_frac_anchor", type=float, default=0.0)
    p.add_argument("--fixed_point_weight", type=float, default=0.0)

    p.add_argument("--nongiven_only_loss", type=_bool, default=True)
    p.add_argument("--hard_cell_weight", type=float, default=0.30)
    p.add_argument("--hard_cell_fraction", type=float, default=0.20)
    p.add_argument("--puzzle_cvar_weight", type=float, default=0.12)
    p.add_argument("--puzzle_cvar_fraction", type=float, default=0.50)
    p.add_argument("--margin_weight", type=float, default=0.08)
    p.add_argument("--margin_target", type=float, default=1.0)
    p.add_argument("--worst_margin_weight", type=float, default=0.06)
    p.add_argument("--worst_margin_temperature", type=float, default=0.25)
    p.add_argument("--logit_l2_weight", type=float, default=0.0)
    p.add_argument("--structural_weight", type=float, default=0.08)
    p.add_argument("--deep_structural_weight", type=float, default=0.03)
    p.add_argument("--monotone_weight", type=float, default=0.08)
    p.add_argument("--monotone_confidence", type=float, default=0.60)
    p.add_argument("--monotone_margin", type=float, default=0.0)
    p.add_argument("--digit_perm_prob", type=float, default=1.0)
    p.add_argument("--grid_perm_prob", type=float, default=1.0)
    p.add_argument("--transpose_prob", type=float, default=0.5)
    p.add_argument("--lora_lr", type=float, default=1e-5)
    p.add_argument("--adapter_lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)  # legacy fallback
    p.add_argument("--adapter_max_grad_norm", type=float, default=1.0)
    p.add_argument("--lora_max_grad_norm", type=float, default=0.50)
    p.add_argument("--ema_enabled", type=_bool, default=False)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--ema_start_step", type=int, default=1000)
    p.add_argument("--ema_eval", type=_bool, default=False)
    p.add_argument("--eval_raw", type=_bool, default=True)
    p.add_argument("--resume_checkpoint", default="")
    p.add_argument("--resume_step", type=int, default=0, help="Explicit global step for exported best-model folders.")
    p.add_argument("--resume_optimizer", type=_bool, default=True)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--min_lr_ratio", type=float, default=0.10)
    p.add_argument("--restart_lr_schedule_on_resume", type=_bool, default=True)
    p.add_argument("--lr_restart_warmup_steps", type=int, default=300)
    p.add_argument("--logging_steps", type=int, default=20)
    p.add_argument("--eval_steps", type=int, default=100)
    p.add_argument("--eval_at_step1", type=_bool, default=True)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", type=_bool, default=True)
    p.add_argument("--gradient_checkpointing", type=_bool, default=True)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--trust_remote_code", type=_bool, default=True)
    p.add_argument("--start_clean_prob", type=float, default=0.70)
    p.add_argument("--start_corrupt_prob", type=float, default=0.15)
    p.add_argument("--start_self_prob", type=float, default=0.15)
    p.add_argument("--corrupt_start_step", type=int, default=50)
    p.add_argument("--self_condition_start_step", type=int, default=1000)
    p.add_argument("--corrupt_mask_prob_min", type=float, default=0.20)
    p.add_argument("--corrupt_mask_prob_max", type=float, default=0.55)
    p.add_argument("--corrupt_flip_prob_min", type=float, default=0.02)
    p.add_argument("--corrupt_flip_prob_max", type=float, default=0.10)
    p.add_argument("--corrupt_confidence", type=float, default=0.88)
    p.add_argument("--self_condition_k_choices", default="4,8,16,32")
    p.add_argument("--self_filter_conflicts_min", type=float, default=1.0)
    p.add_argument("--self_filter_conflicts_max", type=float, default=35.0)
    p.add_argument("--self_filter_entropy_min", type=float, default=0.15)
    p.add_argument("--self_filter_entropy_max", type=float, default=1.20)
    p.add_argument("--self_filter_max_prob_max", type=float, default=0.995)
    p.add_argument("--self_select_prefer_late", type=_bool, default=True)
    p.add_argument("--self_fallback_mode", default="clean")
    p.add_argument("--recovery_eval", type=_bool, default=True)
    p.add_argument("--recovery_eval_k", default="0,1,2,4,8")
    p.add_argument("--recovery_eval_mask_prob", type=float, default=0.35)
    p.add_argument("--recovery_eval_flip_prob", type=float, default=0.10)
    p.add_argument("--trm_ckpt", default="")
    p.add_argument("--trm_device", default="")
    p.add_argument("--trm_steps", type=int, default=16)
    p.add_argument("--trm_align_mode", default="scaled")
    p.add_argument("--trm_checkpoint_step", type=int, default=None)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    validate_resume_checkpoint(args.resume_checkpoint)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.bf16 and device.type == "cuda" else torch.float32

    from transformers import AutoModelForCausalLM, AutoTokenizer
    # Some Qwen3 tokenizer configs store extra_special_tokens as a list; the
    # cluster transformers build expects a dict, so override it explicitly.
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
        extra_special_tokens={},
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen_base = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=dtype, trust_remote_code=args.trust_remote_code, low_cpu_mem_usage=True
    )
    qwen_base.config.use_cache = False
    if tokenizer.pad_token_id is not None:
        qwen_base.config.pad_token_id = tokenizer.pad_token_id
    if args.gradient_checkpointing and hasattr(qwen_base, "gradient_checkpointing_enable"):
        qwen_base.gradient_checkpointing_enable()
    from peft import LoraConfig, TaskType, get_peft_model, PeftModel
    resume_lora = os.path.join(args.resume_checkpoint, "qwen_lora") if args.resume_checkpoint else ""
    if args.resume_checkpoint:
        qwen = PeftModel.from_pretrained(qwen_base, resume_lora, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=[x.strip() for x in args.lora_target_modules.split(",") if x.strip()],
        )
        qwen = get_peft_model(qwen_base, lora_cfg)
    qwen.print_trainable_parameters()
    hidden_size_value = getattr(qwen.config, "hidden_size", None)
    if hidden_size_value is None:
        base_model = getattr(qwen, "base_model", None)
        base_config = getattr(base_model, "config", None)
        hidden_size_value = getattr(base_config, "hidden_size", 4096)
    hidden_size = int(hidden_size_value)
    cfg = QTRMExactV5Config(
        hidden_dim=args.hidden_dim, qwen_hidden_size=hidden_size, num_layers=args.adapter_layers,
        num_heads=args.adapter_heads, dropout=args.adapter_dropout, beta=args.beta, symbol_mode=args.symbol_mode,
        use_sudoku_diagnostics=args.use_sudoku_diagnostics, delta_init_std=args.delta_init_std, delta_clip=args.delta_clip,
        logit_clip=args.logit_clip, use_peer_messages=args.use_peer_messages, use_recurrent_gate=args.use_recurrent_gate,
        inject_gate_bias=args.inject_gate_bias, delta_gate_bias=args.delta_gate_bias,
        hidden_refresh=args.hidden_refresh, delta_gate_floor=args.delta_gate_floor,
        delta_gate_ceiling=args.delta_gate_ceiling, memory_dropout=args.memory_dropout,
    )
    model = QwenConditionedGridTRMExactV5(qwen, cfg).to(device)
    resume_adapter_info = load_non_qwen_adapter(model, args.resume_checkpoint) if args.resume_checkpoint else {"loaded": False}

    primary_ds = SudokuJsonlDatasetV4(
        args.train_jsonl, args.max_train_samples, source_name="primary",
        group_size=args.primary_group_size, group_key=args.primary_group_key,
    )
    source_datasets = [primary_ds]
    if args.synthetic_jsonl:
        if not os.path.isfile(args.synthetic_jsonl):
            raise FileNotFoundError(f"synthetic_jsonl not found: {args.synthetic_jsonl}")
        synthetic_ds = SudokuJsonlDatasetV4(
            args.synthetic_jsonl, args.max_synthetic_samples, source_name="synthetic",
            group_size=0, group_key=args.synthetic_group_key,
        )
        source_datasets.append(synthetic_ds)
    corpus = MultiSourceSudokuCorpus(source_datasets)
    train_collator = QTRMSudokuCollatorV4(
        tokenizer, args.max_length, args.digit_perm_prob, args.seed,
        grid_perm_prob=args.grid_perm_prob, transpose_prob=args.transpose_prob,
    )
    train_batcher = FrontierTaskBatcherV5(
        corpus=corpus,
        collator=train_collator,
        batch_size=args.batch_size,
        seed=args.seed,
        primary_source="primary",
        source_group_temperature=args.task_source_group_temperature,
        source_difficulty_temperature=args.task_source_difficulty_temperature,
        primary_source_floor=args.task_primary_source_floor,
        source_probability_ramp_steps=args.task_source_ramp_steps,
        source_probability_start_primary=args.task_source_start_primary,
        coverage_strength=args.task_coverage_strength,
        frontier_strength=args.task_frontier_strength,
        hard_strength=args.task_hard_tail_strength,
        uniform_strength=args.task_uniform_strength,
        frontier_target=args.task_frontier_target,
        frontier_temperature=args.task_frontier_temperature,
        difficulty_ema=args.task_difficulty_ema,
        probability_refresh_steps=args.task_probability_refresh_steps,
    )
    val_ds = SudokuJsonlDatasetV4(args.val_jsonl, args.max_eval_samples, source_name="validation")
    perm_ds = SudokuJsonlDatasetV4(args.val_perm_jsonl, args.max_eval_samples, source_name="validation_perm") if args.val_perm_jsonl and os.path.isfile(args.val_perm_jsonl) else None
    val_loader = DataLoader(
        val_ds, batch_size=args.eval_batch_size, shuffle=False,
        collate_fn=QTRMSudokuCollatorV4(tokenizer, args.max_length, 0.0, args.seed),
    )
    perm_loader = DataLoader(
        perm_ds, batch_size=args.eval_batch_size, shuffle=False,
        collate_fn=QTRMSudokuCollatorV4(tokenizer, args.max_length, 0.0, args.seed),
    ) if perm_ds is not None else None
    teacher = build_teacher(args)

    adapter_params, lora_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (lora_params if name.startswith("qwen.") else adapter_params).append(param)
    optim = torch.optim.AdamW([
        {"params": adapter_params, "lr": args.adapter_lr},
        {"params": lora_params, "lr": args.lora_lr},
    ], weight_decay=args.weight_decay)
    inferred_step = infer_checkpoint_step(args.resume_checkpoint)
    start_step = int(args.resume_step) if int(args.resume_step) > 0 else inferred_step
    resume_step_source = "explicit_arg" if int(args.resume_step) > 0 else ("checkpoint_metadata" if start_step > 0 else "none")
    optimizer_resumed = False
    trainer_state_path = os.path.join(args.resume_checkpoint, "trainer_state.pt") if args.resume_checkpoint else ""
    need_trainer_state = bool(
        trainer_state_path
        and os.path.isfile(trainer_state_path)
        and (_bool(args.resume_optimizer) or start_step <= 0)
    )
    if need_trainer_state:
        trainer_state = torch.load(trainer_state_path, map_location="cpu")
        state_step = int(trainer_state.get("step", 0))
        if start_step > 0 and state_step > 0 and state_step != start_step:
            raise ValueError(
                f"Resume step mismatch: directory implies {start_step}, trainer_state.pt contains {state_step}"
            )
        if state_step > 0:
            start_step = state_step
            resume_step_source = "trainer_state"
        if _bool(args.resume_optimizer) and "optimizer" in trainer_state:
            try:
                optim.load_state_dict(trainer_state["optimizer"])
                # Move optimizer tensors to the active device.
                for state in optim.state.values():
                    for key, value in list(state.items()):
                        if torch.is_tensor(value):
                            state[key] = value.to(device)
                optimizer_resumed = True
            except (ValueError, RuntimeError) as exc:
                print(json.dumps({
                    "event": "resume_optimizer_skipped",
                    "checkpoint": args.resume_checkpoint,
                    "reason": str(exc),
                }), flush=True)
        if "task_sampler" in trainer_state:
            try:
                train_batcher.load_state_dict(trainer_state["task_sampler"])
            except Exception as exc:
                print(json.dumps({
                    "event": "resume_task_sampler_skipped",
                    "checkpoint": args.resume_checkpoint,
                    "reason": str(exc),
                }), flush=True)
    if args.resume_checkpoint and start_step <= 0:
        raise ValueError(
            "Could not infer resume step. Use a checkpoint-N directory or provide trainer_state.pt with a positive step."
        )
    ema = TrainableEMA(model, decay=args.ema_decay) if _bool(args.ema_enabled) else None
    ema_path = os.path.join(args.resume_checkpoint, "ema_state.pt") if args.resume_checkpoint else ""
    if ema is not None and ema_path and os.path.isfile(ema_path):
        ema.load_state_dict(torch.load(ema_path, map_location="cpu"))
    schedules = {
        "clean": parse_k_schedule(args.clean_k_schedule),
        "corrupt": parse_k_schedule(args.corrupt_k_schedule),
        "self": parse_k_schedule(args.self_k_schedule),
        "cfc": parse_k_schedule(args.cfc_k_schedule),
        "tcfc": parse_k_schedule(args.tcfc_k_schedule),
        "anchor": parse_k_schedule(args.anchor_k_schedule),
    }
    eval_k = parse_int_list(args.eval_k, [0, 1, 2, 4, 8, 16])
    recovery_eval_k = parse_int_list(args.recovery_eval_k, [0, 1, 2, 4, 8])
    amp_dtype = torch.bfloat16 if args.bf16 and device.type == "cuda" else None

    print(json.dumps({
        "event": "mvp33_cfc_exact_v5_start",
        "train_n": sum(len(ds) for ds in source_datasets),
        "train_corpus": corpus.summary(),
        "task_sampler": {
            "primary_group_size": args.primary_group_size,
            "source_group_temperature": args.task_source_group_temperature,
            "source_difficulty_temperature": args.task_source_difficulty_temperature,
            "primary_source_floor": args.task_primary_source_floor,
            "source_ramp_steps": args.task_source_ramp_steps,
            "source_start_primary": args.task_source_start_primary,
            "strengths": [args.task_uniform_strength, args.task_coverage_strength, args.task_frontier_strength, args.task_hard_tail_strength],
            "frontier_target": args.task_frontier_target,
            "frontier_temperature": args.task_frontier_temperature,
            "difficulty_ema": args.task_difficulty_ema,
        },
        "val_n": len(val_ds), "perm_n": len(perm_ds) if perm_ds else 0,
        "k_schedules": schedules, "eval_k": eval_k, "trm_available": bool(teacher),
        "trm_target_weight": args.trm_kl_weight, "trm_start_step": args.trm_kl_start_step, "trm_warmup": args.trm_kl_warmup_steps,
        "trm_decay": [args.trm_kl_decay_start_step, args.trm_kl_decay_end_step, args.trm_kl_min_ratio],
        "teacher_modes": args.teacher_modes, "trm_align_max_steps": args.trm_align_max_steps,
        "teacher_advantage_gate": {
            "enabled": bool(args.teacher_advantage_gating), "margin": args.teacher_advantage_margin,
            "temperature": args.teacher_gate_temperature, "min_target_prob": args.teacher_min_target_prob,
            "floor": args.teacher_gate_floor,
        },
        "start_probs": {"clean": args.start_clean_prob, "corrupt": args.start_corrupt_prob, "self": args.start_self_prob},
        "cfc": {
            "enabled": bool(args.cfc_enabled), "start_step": args.cfc_start_step, "prob_start": args.cfc_prob_start, "prob_end": args.cfc_prob_end,
            "rho": args.cfc_rho, "gamma": args.cfc_gamma, "defect_h": args.cfc_defect_h,
            "alpha_grid": args.cfc_alpha_grid, "defect_weight": args.cfc_defect_weight,
            "energy_weights": [args.cfc_energy_ce_weight, args.cfc_energy_hard_cell_weight, args.cfc_energy_conflict_weight],
        },
        "tcfc": {
            "enabled": bool(args.tcfc_enabled), "start_step": args.tcfc_start_step,
            "prob_start": args.tcfc_prob_start, "prob_end": args.tcfc_prob_end,
            "probe_k": args.tcfc_probe_k_choices, "segment_h": args.tcfc_segment_h,
            "rho": args.tcfc_rho, "gamma": args.tcfc_gamma,
            "frontier_tolerance": args.tcfc_frontier_tolerance,
            "hard_task_boost": args.tcfc_hard_task_boost,
        },
        "solution_anchor": {"prob": args.solution_anchor_prob, "start_step": args.solution_anchor_start_step, "fixed_point_weight": args.fixed_point_weight},
        "ema": {"enabled": bool(args.ema_enabled), "decay": args.ema_decay, "start_step": args.ema_start_step, "eval": bool(args.ema_eval)},
        "resume": {
            "checkpoint": args.resume_checkpoint,
            "start_step": start_step,
            "step_source": resume_step_source,
            "optimizer_requested": bool(args.resume_optimizer),
            "optimizer_loaded": optimizer_resumed,
            "adapter": resume_adapter_info,
            "restart_lr_schedule": bool(args.restart_lr_schedule_on_resume),
            "lr_restart_warmup_steps": args.lr_restart_warmup_steps,
        },
        "corrupt_start_step": args.corrupt_start_step, "self_condition_start_step": args.self_condition_start_step,
        "self_filter": {
            "conflicts": [args.self_filter_conflicts_min, args.self_filter_conflicts_max],
            "entropy": [args.self_filter_entropy_min, args.self_filter_entropy_max],
            "max_prob_max": args.self_filter_max_prob_max,
            "fallback": args.self_fallback_mode,
        },
        "use_sudoku_diagnostics": args.use_sudoku_diagnostics, "delta_init_std": args.delta_init_std, "beta": args.beta,
        "dynamics": {"hidden_refresh": args.hidden_refresh, "delta_gate_ceiling": args.delta_gate_ceiling, "gate_reg": args.gate_regularization_weight},
        "grad_clips": {"adapter": args.adapter_max_grad_norm, "lora": args.lora_max_grad_norm},
        "adapter_lr": args.adapter_lr, "lora_lr": args.lora_lr,
    }, ensure_ascii=False), flush=True)

    model.train()
    running: Dict[str, float] = {}
    running_counts: Dict[str, float] = {}
    nrun = 0
    mode_counts = {"clean": 0, "corrupt": 0, "self": 0, "cfc": 0, "tcfc": 0, "anchor": 0}
    best_exact_raw = -1.0
    best_exact_ema = -1.0
    previous_best_path = os.path.join(args.output_dir, "best_exact.json")
    if os.path.isfile(previous_best_path):
        try:
            previous_best = json.load(open(previous_best_path, "r", encoding="utf-8"))
            best_exact_raw = float(previous_best.get("best_exact_raw", best_exact_raw))
            best_exact_ema = float(previous_best.get("best_exact_ema", best_exact_ema))
        except Exception:
            pass
    for step in range(start_step + 1, args.max_steps + 1):
        optim.zero_grad(set_to_none=True)
        last_k = 1
        last_mode = "clean"
        trm_w = effective_trm_weight(args, step)
        for _ in range(args.grad_accum):
            batch = train_batcher.next_batch(step)
            bd = move_batch(batch, device)
            mode = select_training_mode(args, step)
            last_mode = mode
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
            last_k = choose_k_for_mode(step - 1, mode, schedules, args.k_stage_steps)
            plan = build_mode_loss_plan(args, mode, last_k)

            self_info = None
            curation_info = None
            sample_weights = None
            fixed_point_w = 0.0
            tlog = None
            train_cell_ctx = None
            initial_logits_override = None
            initial_hidden_state = None

            if mode == "tcfc":
                # Encode Qwen memory once with gradient. TCFC scores the detached
                # context, then the training forward reuses the same graph.
                ctx_mem = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" and amp_dtype is not None else nullcontext()
                with ctx_mem:
                    train_cell_ctx = model.encode_cell_context(
                        bd["input_ids"], bd["attention_mask"], N=bd["y0"].shape[1]
                    )
                y_start, initial_logits_override, initial_hidden_state, sample_weights, curation_info = build_trajectory_cfc_start(
                    args, model, bd, amp_dtype, device, step, last_k, cell_ctx_override=train_cell_ctx
                )
                if float(curation_info.get("tcfc_active_fraction", 0.0)) <= 0.0:
                    # Every clean probe in this minibatch is already exact. Do not spend
                    # a TCFC update on memorised tasks; fall back to on-policy clean
                    # training while reusing the already encoded language-model memory.
                    mode_counts["tcfc"] = max(0, mode_counts.get("tcfc", 0) - 1)
                    mode_counts["clean"] = mode_counts.get("clean", 0) + 1
                    mode = "clean"
                    last_mode = "clean"
                    last_k = choose_k_for_mode(step - 1, "clean", schedules, args.k_stage_steps)
                    plan = build_mode_loss_plan(args, "clean", last_k)
                    y_start = bd["y0"]
                    initial_logits_override = None
                    initial_hidden_state = None
                    sample_weights = None
                    curation_info["tcfc_fallback_clean"] = 1.0
            elif mode == "cfc":
                y_start, curation_info = build_cfc_frontier_start(
                    args, model, bd, amp_dtype, device, step, last_k
                )
            elif mode == "anchor":
                y_start = solution_anchor_probs(args, bd)
                fixed_point_w = float(args.fixed_point_weight)
            elif mode == "corrupt":
                y_start, _ = build_corrupted_start(args, bd)
            elif mode == "self":
                y_start, self_info = build_self_conditioned_start(args, model, bd, amp_dtype, device)
            else:
                y_start = bd["y0"]

            # Teacher trajectories are valid only when their clean-start path is aligned
            # with the student's selected start mode. The default enables clean only.
            align_steps, teacher_step_weights = teacher_plan_for_mode(args, mode, last_k)
            if trm_w > 0.0 and align_steps > 0:
                tlog = get_teacher_logits(teacher, batch["puzzle_digits"], align_steps)
                if tlog is not None:
                    tlog = tlog.to(device)
                    plan["teacher_step_weights"] = teacher_step_weights

            ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" and amp_dtype is not None else nullcontext()
            with ctx:
                forward_kwargs = dict(
                    solution_labels=bd["solution_labels"], k_steps=last_k, teacher_logits=tlog,
                    deep_ce_weight=plan["deep_ce_weight"], final_ce_weight=plan["final_ce_weight"],
                    trm_kl_weight=trm_w if tlog is not None else 0.0,
                    trm_temperature=args.trm_temperature,
                    improvement_ce_weight=plan["improvement_ce_weight"],
                    improvement_margin=args.improvement_margin,
                    deep_step_weights=plan.get("deep_step_weights"),
                    improvement_step_weights=plan.get("improvement_step_weights"),
                    teacher_step_weights=plan.get("teacher_step_weights"),
                    return_history=True,
                    nongiven_only_loss=_bool(args.nongiven_only_loss),
                    hard_cell_weight=args.hard_cell_weight, hard_cell_fraction=args.hard_cell_fraction,
                    puzzle_cvar_weight=args.puzzle_cvar_weight, puzzle_cvar_fraction=args.puzzle_cvar_fraction,
                    margin_weight=args.margin_weight, margin_target=args.margin_target,
                    structural_weight=args.structural_weight, deep_structural_weight=args.deep_structural_weight,
                    monotone_weight=args.monotone_weight, monotone_confidence=args.monotone_confidence,
                    monotone_margin=args.monotone_margin,
                    sample_weights=sample_weights,
                    gate_regularization_weight=args.gate_regularization_weight,
                    fixed_point_weight=fixed_point_w,
                    worst_margin_weight=args.worst_margin_weight,
                    worst_margin_temperature=args.worst_margin_temperature,
                    logit_l2_weight=args.logit_l2_weight,
                    initial_logits_override=initial_logits_override,
                    initial_hidden_state=initial_hidden_state,
                    teacher_advantage_gating=_bool(args.teacher_advantage_gating),
                    teacher_advantage_margin=args.teacher_advantage_margin,
                    teacher_gate_temperature=args.teacher_gate_temperature,
                    teacher_min_target_prob=args.teacher_min_target_prob,
                    teacher_gate_floor=args.teacher_gate_floor,
                )
                if train_cell_ctx is not None:
                    out = model.forward_from_cell_context(
                        cell_ctx=train_cell_ctx, y0=y_start, given_mask=bd["given_mask"],
                        given_labels=bd["given_labels"], **forward_kwargs
                    )
                else:
                    out = model(
                        bd["input_ids"], bd["attention_mask"], y_start, bd["given_mask"],
                        bd["given_labels"], **forward_kwargs
                    )

                # Local contraction regularization uses the same horizon that defines
                # each curation mechanism. TCFC weights hard clean-rollout failures more.
                if mode in {"cfc", "tcfc"} and float(args.cfc_defect_weight) > 0.0:
                    target_h = int(args.cfc_defect_h) if mode == "cfc" else int(args.tcfc_segment_h)
                    defect_h = max(1, min(target_h, out["logits_history"].shape[1]))
                    rho = float(args.cfc_rho) if mode == "cfc" else float(args.tcfc_rho)
                    e0_train = sudoku_energy_per_sample(
                        out["initial_logits"].detach().float(), bd["solution_labels"], bd["given_mask"],
                        ce_weight=args.cfc_energy_ce_weight, conflict_weight=args.cfc_energy_conflict_weight,
                        hard_cell_weight=args.cfc_energy_hard_cell_weight, hard_cell_fraction=args.cfc_energy_hard_cell_fraction,
                    )
                    e1_train = sudoku_energy_per_sample(
                        out["logits_history"][:, defect_h - 1].float(), bd["solution_labels"], bd["given_mask"],
                        ce_weight=args.cfc_energy_ce_weight, conflict_weight=args.cfc_energy_conflict_weight,
                        hard_cell_weight=args.cfc_energy_hard_cell_weight, hard_cell_fraction=args.cfc_energy_hard_cell_fraction,
                    )
                    d_train = contraction_defect(e1_train, e0_train, defect_h, rho, args.cfc_energy_floor)
                    defect_per_sample = F.relu(d_train - float(args.cfc_defect_margin)).pow(2)
                    if sample_weights is not None:
                        sw = sample_weights.to(defect_per_sample.device, defect_per_sample.dtype).clamp_min(0.0)
                        defect_loss = (defect_per_sample * sw).sum() / sw.sum().clamp_min(1e-8)
                    else:
                        defect_loss = defect_per_sample.mean()
                    out["loss"] = out["loss"] + float(args.cfc_defect_weight) * defect_loss
                    out["loss_cfc_defect"] = defect_loss.detach()
                    out["cfc_train_defect_mean"] = d_train.detach().mean()
                    out["cfc_train_energy_before"] = e0_train.detach().mean()
                    out["cfc_train_energy_after"] = e1_train.detach().mean()

                # Update the task-level difficulty model only from formal clean-start
                # trajectories. State-curated starts measure repairability, not task
                # difficulty, and would bias the group sampler.
                if mode == "clean":
                    with torch.no_grad():
                        pred = out["logits"].detach().argmax(dim=-1)
                        labels = bd["solution_labels"].long()
                        ng = (~bd["given_mask"].bool()).float()
                        wrong_mask = (pred != labels) & (~bd["given_mask"].bool())
                        wrong_frac = (wrong_mask.float() * ng).sum(dim=1) / ng.sum(dim=1).clamp_min(1.0)
                        exact_fail = wrong_mask.any(dim=1).float()
                        struct = soft_sudoku_constraint_per_sample(out["logits"].detach()).clamp(0.0, 1.0)
                        # Exact solve is a conjunction. A one-cell failure must remain on
                        # the task frontier even when average cell error is tiny.
                        task_score = (0.55 * wrong_frac + 0.40 * exact_fail + 0.05 * struct).clamp(0.0, 1.0)
                        train_batcher.update(bd["task_group_id"], task_score.cpu().tolist())
                        out["task_clean_wrong_fraction"] = wrong_frac.mean()
                        out["task_clean_exact_fail_rate"] = exact_fail.mean()
                        out["task_clean_structural_score"] = struct.mean()
                loss = out["loss"] / float(args.grad_accum)
            loss.backward()

            add_running(running, running_counts, out, nscale=1.0)
            add_scalar_running(running, running_counts, "k_last", float(last_k))
            for mode_name in ("clean", "corrupt", "self", "cfc", "tcfc", "anchor"):
                add_scalar_running(running, running_counts, f"mode_{mode_name}_fraction", float(mode == mode_name))
            add_scalar_running(running, running_counts, f"mode_{mode}_final_w", float(plan["final_ce_weight"]))
            sources_in_batch = list(batch.get("task_source", []))
            for source_name in corpus.source_names():
                add_scalar_running(
                    running, running_counts, f"task_source_{source_name}_fraction",
                    float(sum(s == source_name for s in sources_in_batch) / max(len(sources_in_batch), 1)),
                )
            if curation_info is not None:
                for k, v in curation_info.items():
                    add_scalar_running(running, running_counts, k, v)
            if self_info is not None:
                for k, v in self_info.items():
                    add_scalar_running(running, running_counts, k, v)
            nrun += 1
        # A continuation that simply extends the old cosine schedule begins near its
        # minimum learning rate.  V4 therefore spent ~20k extra steps at only a few
        # e-6 adapter LR.  V5 can restart a short schedule around the selected plateau
        # checkpoint while leaving the old behaviour available for exact reproduction.
        schedule_origin = start_step if (_bool(args.restart_lr_schedule_on_resume) and start_step > 0) else 0
        local_step = max(1, step - schedule_origin)
        local_total = max(1, args.max_steps - schedule_origin)
        local_warmup = int(args.lr_restart_warmup_steps) if schedule_origin > 0 else int(args.warmup_steps)
        if local_step <= max(local_warmup, 1):
            lr_scale = float(local_step) / float(max(local_warmup, 1))
        else:
            progress = min(1.0, float(local_step - local_warmup) / float(max(local_total - local_warmup, 1)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr_scale = float(args.min_lr_ratio) + (1.0 - float(args.min_lr_ratio)) * cosine
        optim.param_groups[0]["lr"] = args.adapter_lr * lr_scale
        optim.param_groups[1]["lr"] = args.lora_lr * lr_scale
        adapter_grad_norm = _grad_norm(adapter_params, args.adapter_max_grad_norm)
        lora_grad_norm = _grad_norm(lora_params, args.lora_max_grad_norm)
        combined_grad_norm = math.sqrt(adapter_grad_norm ** 2 + lora_grad_norm ** 2)
        optim.step()
        if ema is not None and step >= int(args.ema_start_step):
            ema.update(model)

        if step % args.logging_steps == 0:
            probs = active_start_probs(args, step)
            payload = {
                "step": step, "k_last": last_k, "start_mode_last": last_mode,
                "start_probs_active": {"clean": probs[0], "corrupt": probs[1], "self": probs[2]},
                "cfc_probability_active": effective_cfc_probability(args, step),
                "tcfc_probability_active": effective_tcfc_probability(args, step),
                "anchor_probability_active": float(args.solution_anchor_prob) if step >= int(args.solution_anchor_start_step) else 0.0,
                "mode_counts_since_log": mode_counts,
                "trm_kl_weight_effective": trm_w,
                "grad_norm": combined_grad_norm,
                "adapter_grad_norm": adapter_grad_norm,
                "lora_grad_norm": lora_grad_norm,
                "adapter_lr": optim.param_groups[0]["lr"], "lora_lr": optim.param_groups[1]["lr"],
            }
            for k, v in sorted(running.items()):
                payload[k] = v / float(max(running_counts.get(k, 0.0), 1e-8))
            payload.update(train_batcher.diagnostics(step))
            print(json.dumps(compact_log(payload)), flush=True)
            running, running_counts, nrun = {}, {}, 0
            mode_counts = {"clean": 0, "corrupt": 0, "self": 0, "cfc": 0, "tcfc": 0, "anchor": 0}

        if (args.eval_at_step1 and step == start_step + 1) or step % args.eval_steps == 0:
            print(json.dumps({
                "event": "eval_start",
                "step": step,
                "eval_k": eval_k,
                "eval_raw": bool(args.eval_raw),
                "eval_ema": bool(ema is not None and args.ema_eval and step >= int(args.ema_start_step)),
                "recovery_eval": bool(args.recovery_eval),
                "recovery_eval_k": recovery_eval_k if args.recovery_eval else [],
                "val_n": len(val_ds),
                "perm_n": len(perm_ds) if perm_ds else 0,
            }, ensure_ascii=False), flush=True)
            metrics: Dict[str, float] = {}

            if _bool(args.eval_raw):
                metrics.update(evaluate(model, val_loader, device, eval_k, amp_dtype, prefix="eval_"))
                if args.recovery_eval:
                    metrics.update(evaluate_corrupted_recovery(
                        model, val_loader, device, recovery_eval_k, args, amp_dtype, prefix="eval_recovery_"
                    ))
                if perm_loader is not None:
                    metrics.update(evaluate(model, perm_loader, device, eval_k, amp_dtype, prefix="eval_perm_"))

            evaluate_ema = ema is not None and _bool(args.ema_eval) and step >= int(args.ema_start_step)
            if evaluate_ema:
                ema.apply(model)
                try:
                    metrics.update(evaluate(model, val_loader, device, eval_k, amp_dtype, prefix="ema_eval_"))
                    if perm_loader is not None:
                        metrics.update(evaluate(model, perm_loader, device, eval_k, amp_dtype, prefix="ema_eval_perm_"))
                finally:
                    ema.restore(model)
                    model.train()

            metrics["step"] = step
            metrics["trm_kl_weight_effective"] = trm_w
            print(json.dumps(compact_log(metrics), sort_keys=True), flush=True)
            with open(os.path.join(args.output_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(compact_log(metrics), sort_keys=True) + "\n")

            raw_keys = [k for k in metrics if k.startswith("eval_k") and k.endswith("_exact")]
            raw_best = max((float(metrics[k]) for k in raw_keys), default=-1.0)
            if raw_best > best_exact_raw:
                best_exact_raw = raw_best
                save_checkpoint(model, tokenizer, args.output_dir, step, optim, tag="best-exact-raw", ema=ema, task_sampler=train_batcher)
                if ema is None or not evaluate_ema:
                    save_checkpoint(model, tokenizer, args.output_dir, step, optim, tag="best-exact", ema=ema, task_sampler=train_batcher)

            ema_keys = [k for k in metrics if k.startswith("ema_eval_k") and k.endswith("_exact")]
            ema_best = max((float(metrics[k]) for k in ema_keys), default=-1.0)
            if evaluate_ema and ema_best > best_exact_ema:
                best_exact_ema = ema_best
                ema.apply(model)
                try:
                    save_checkpoint(model, tokenizer, args.output_dir, step, None, tag="best-exact-ema", ema=ema, task_sampler=train_batcher)
                    save_checkpoint(model, tokenizer, args.output_dir, step, None, tag="best-exact", ema=ema, task_sampler=train_batcher)
                finally:
                    ema.restore(model)
                    model.train()

            with open(os.path.join(args.output_dir, "best_exact.json"), "w", encoding="utf-8") as bf:
                json.dump({
                    "step": step,
                    "best_exact_raw": best_exact_raw,
                    "best_exact_ema": best_exact_ema,
                    "raw_keys": {k: metrics[k] for k in raw_keys},
                    "ema_keys": {k: metrics[k] for k in ema_keys},
                }, bf, indent=2)

        if step % args.save_steps == 0 or step == args.max_steps:
            save_checkpoint(model, tokenizer, args.output_dir, step, optim, ema=ema, task_sampler=train_batcher)



if __name__ == "__main__":
    main()
