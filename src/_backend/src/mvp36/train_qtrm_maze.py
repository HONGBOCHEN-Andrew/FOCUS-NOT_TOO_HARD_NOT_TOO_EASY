from __future__ import annotations
from review_logging import compact_log

import argparse
import json
import math
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from .maze_data import MazeCollator, MazeJSONLDataset
from .maze_utils import (
    N_CELLS,
    build_prefix_teacher,
    clamp_fixed_probs,
    corrupt_path_state,
    sparse_anchor_path_state,
    evaluate_predicted_path,
    late_power_weights,
    maze_soft_path_losses,
    parse_k_schedule,
    per_sample_state_diagnostics,
    read_jsonl,
    stage_choice,
    state_stats_from_logits,
)
from .qtrm_maze_model import MazeQTRMConfig, QwenConditionedMazeTRM


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_tokenizer_compat(model_name: str):
    from qtrm_backbone_compat import load_tokenizer_compat as shared_loader

    return shared_loader(model_name, trust_remote_code=True)


def maybe_build_qwen(model_name: str, gradient_checkpointing: bool = True):
    if str(model_name).lower() == 'none':
        return None, None
    tokenizer = load_tokenizer_compat(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    from qtrm_backbone_compat import load_hidden_state_lm

    qwen = load_hidden_state_lm(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    if gradient_checkpointing and hasattr(qwen, 'gradient_checkpointing_enable'):
        qwen.gradient_checkpointing_enable()
    return tokenizer, qwen


def maybe_apply_lora(qwen, args):
    if qwen is None or int(args.lora_rank) <= 0:
        return qwen
    from qtrm_backbone_compat import resolve_lora_target_modules

    requested_modules = [x.strip() for x in str(args.lora_target_modules).split(',') if x.strip()]
    target_modules = resolve_lora_target_modules(qwen, requested_modules)
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(args.lora_rank),
        lora_alpha=int(args.lora_alpha),
        lora_dropout=float(args.lora_dropout),
        target_modules=target_modules,
        bias='none',
    )
    qwen = get_peft_model(qwen, peft_cfg)
    return qwen


def choose_mode(args, step: int, rng: random.Random) -> str:
    probs = [('clean', float(args.start_clean_prob)), ('corrupt', float(args.start_corrupt_prob)), ('self', float(args.start_self_prob))]
    probs = [(m, p) for m, p in probs if p > 0 and (m != 'corrupt' or step >= int(args.corrupt_start_step)) and (m != 'self' or step >= int(args.self_condition_start_step))]
    total = sum(p for _, p in probs)
    if total <= 0:
        return 'clean'
    r = rng.random() * total
    s = 0.0
    for m, p in probs:
        s += p
        if r <= s:
            return m
    return probs[-1][0]


def build_mode_loss_plan(args, mode: str, k_steps: int) -> Dict[str, Any]:
    if mode == 'clean':
        final_w = float(args.final_ce_weight_clean)
        deep_w = float(args.deep_ce_weight_clean)
        gamma = float(args.deep_gamma_clean)
        improve_w = float(args.improvement_ce_weight_clean)
        improve_gamma = float(args.improve_gamma_clean)
        improve_start_frac = float(args.improve_start_frac_clean)
    elif mode == 'corrupt':
        final_w = float(args.final_ce_weight_corrupt)
        deep_w = float(args.deep_ce_weight_corrupt)
        gamma = float(args.deep_gamma_corrupt)
        improve_w = float(args.improvement_ce_weight_corrupt)
        improve_gamma = float(args.improve_gamma_corrupt)
        improve_start_frac = float(args.improve_start_frac_corrupt)
    else:
        final_w = float(args.final_ce_weight_self)
        deep_w = float(args.deep_ce_weight_self)
        gamma = float(args.deep_gamma_self)
        improve_w = float(args.improvement_ce_weight_self)
        improve_gamma = float(args.improve_gamma_self)
        improve_start_frac = float(args.improve_start_frac_self)
    deep_step_weights = late_power_weights(k_steps, gamma, start_frac=0.0) if deep_w > 0 else None
    improvement_step_weights = late_power_weights(k_steps - 1, improve_gamma, start_frac=improve_start_frac) if (improve_w > 0 and k_steps > 1) else None
    return {
        'final_ce_weight': final_w,
        'deep_ce_weight': deep_w,
        'deep_step_weights': deep_step_weights,
        'improvement_ce_weight': improve_w,
        'improvement_step_weights': improvement_step_weights,
    }


def teacher_enabled_for_mode(args, mode: str) -> bool:
    teacher_modes = {x.strip() for x in str(args.teacher_modes).split(',') if x.strip()}
    return mode in teacher_modes and float(args.teacher_kl_weight) > 0


def effective_teacher_weight(args, step: int) -> float:
    target = float(args.teacher_kl_weight)
    if target <= 0:
        return 0.0
    if step < int(args.teacher_kl_start_step):
        return 0.0
    warm = max(int(args.teacher_kl_warmup_steps), 1)
    scale = min(1.0, float(step - int(args.teacher_kl_start_step) + 1) / float(warm))
    return target * scale


def teacher_plan_for_mode(args, mode: str, k_steps: int) -> Optional[List[float]]:
    if not teacher_enabled_for_mode(args, mode):
        return None
    max_steps = min(k_steps, int(args.teacher_align_max_steps))
    if max_steps <= 0:
        return None
    weights = late_power_weights(max_steps, float(args.teacher_early_gamma), 0.0)
    if max_steps < k_steps:
        weights = weights + [0.0] * (k_steps - max_steps)
    return weights


def _self_candidate_score(d: Dict[str, torch.Tensor], args) -> float:
    """Score self-conditioned rollout candidates without using any graph solver.

    Higher is better. The score prefers states whose density/entropy/degree-error fall
    near the configured filter windows. It is only used to choose among model-generated
    self states; it never changes labels or runs BFS/shortest-path decoding.
    """
    density = float(d['path_density'][0].item())
    entropy = float(d['open_entropy'][0].item())
    max_prob = float(d['open_max_prob'][0].item())
    degree_err = float(d['degree_err'][0].item())

    def center(lo, hi):
        return 0.5 * (float(lo) + float(hi))
    d_mid = center(args.self_filter_density_min, args.self_filter_density_max)
    e_mid = center(args.self_filter_entropy_min, args.self_filter_entropy_max)
    g_mid = center(args.self_filter_degree_err_min, args.self_filter_degree_err_max)
    d_span = max(float(args.self_filter_density_max) - float(args.self_filter_density_min), 1e-6)
    e_span = max(float(args.self_filter_entropy_max) - float(args.self_filter_entropy_min), 1e-6)
    g_span = max(float(args.self_filter_degree_err_max) - float(args.self_filter_degree_err_min), 1e-6)
    score = 0.0
    score -= abs(density - d_mid) / d_span
    score -= 0.50 * abs(entropy - e_mid) / e_span
    score -= 0.50 * abs(degree_err - g_mid) / g_span
    score -= max(0.0, max_prob - float(args.self_filter_max_prob_max)) * 2.0
    return float(score)


def select_self_conditioned_start(args, model, batch, device, rng: random.Random) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Build a real self-conditioned start state from model rollouts.

    V2 often had self_fallback_rate=1.0, so self mode effectively became clean mode.
    This version supports a controlled best-candidate fallback: if no rollout passes the
    hard filters, we can still use the least-bad model-generated self state. This keeps
    the training distribution from collapsing to clean+corrupt only while staying within
    the mechanism-transfer setup: no BFS, no shortest-path solver, no constrained graph
    projection.
    """
    k_choices = [int(x) for x in str(args.self_condition_k_choices).split(',') if x.strip()]
    with torch.no_grad():
        out = model(
            input_ids=batch['input_ids'].to(device),
            attention_mask=batch['attention_mask'].to(device),
            y0=batch['y0'].to(device),
            wall_mask=batch['wall_mask'].to(device),
            start_mask=batch['start_mask'].to(device),
            goal_mask=batch['goal_mask'].to(device),
            open_mask=batch['open_mask'].to(device),
            k_steps=max(k_choices),
            return_history=True,
        )
        hist = out['logits_history']
        selected_stats = {
            'self_selected_step_mean': 0.0,
            'self_selected_density_mean': 0.0,
            'self_selected_entropy_mean': 0.0,
            'self_selected_degree_err_mean': 0.0,
            'self_candidate_score_mean': 0.0,
            'self_filter_pass_rate': 0.0,
            'self_used_best_fallback_rate': 0.0,
            'self_clean_blend_alpha': float(args.self_blend_clean_alpha),
            'self_fallback_rate': 1.0,
        }
        passed = []
        all_candidates = []
        for k in k_choices:
            step_idx = k - 1
            if step_idx < 0 or step_idx >= hist.shape[1]:
                continue
            cand = hist[:, step_idx]
            stats = []
            sample_scores = []
            sample_passes = []
            for b in range(cand.shape[0]):
                d = per_sample_state_diagnostics(cand[b:b+1], batch['questions'][b])
                ok = (
                    float(d['path_density'][0].item()) >= float(args.self_filter_density_min) and
                    float(d['path_density'][0].item()) <= float(args.self_filter_density_max) and
                    float(d['open_entropy'][0].item()) >= float(args.self_filter_entropy_min) and
                    float(d['open_entropy'][0].item()) <= float(args.self_filter_entropy_max) and
                    float(d['open_max_prob'][0].item()) <= float(args.self_filter_max_prob_max) and
                    float(d['degree_err'][0].item()) >= float(args.self_filter_degree_err_min) and
                    float(d['degree_err'][0].item()) <= float(args.self_filter_degree_err_max)
                )
                score = _self_candidate_score(d, args)
                stats.append((ok, d, score))
                sample_passes.append(float(ok))
                sample_scores.append(score)
            mean_score = float(sum(sample_scores) / max(len(sample_scores), 1))
            pass_rate = float(sum(sample_passes) / max(len(sample_passes), 1))
            all_candidates.append((mean_score, pass_rate, k, cand, stats))
            if all(x[0] for x in stats):
                passed.append((mean_score, pass_rate, k, cand, stats))

        use_best_fallback = bool(int(getattr(args, 'self_accept_best_fallback', 0)))
        pool = passed if passed else (all_candidates if use_best_fallback else [])
        if pool:
            if int(args.self_select_prefer_late) and passed:
                # Among valid candidates, prefer later rollout depth when requested.
                pool.sort(key=lambda x: (x[2], x[0]), reverse=True)
            else:
                # Otherwise choose the candidate closest to the filter target range.
                pool.sort(key=lambda x: x[0], reverse=True)
            mean_score, pass_rate, k, selected_logits, stats = pool[0]
            selected_probs = selected_logits.softmax(-1)
            alpha = float(getattr(args, 'self_blend_clean_alpha', 0.0))
            if alpha > 0:
                clean = batch['y0'].to(device)
                selected_probs = (1.0 - alpha) * selected_probs + alpha * clean
                selected_probs = selected_probs / selected_probs.sum(-1, keepdim=True).clamp_min(1e-6)
            selected_stats = {
                'self_selected_step_mean': float(k),
                'self_selected_density_mean': float(torch.stack([s[1]['path_density'][0] for s in stats]).mean().item()),
                'self_selected_entropy_mean': float(torch.stack([s[1]['open_entropy'][0] for s in stats]).mean().item()),
                'self_selected_degree_err_mean': float(torch.stack([s[1]['degree_err'][0] for s in stats]).mean().item()),
                'self_candidate_score_mean': float(mean_score),
                'self_filter_pass_rate': float(pass_rate),
                'self_used_best_fallback_rate': 1.0 if (not passed and use_best_fallback) else 0.0,
                'self_clean_blend_alpha': float(alpha),
                'self_fallback_rate': 0.0,
            }
            return selected_probs, selected_stats

        selected = batch['y0'].to(device)
        return selected, selected_stats


def maybe_corrupt_start(args, batch, device, generator) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
    # Mixture of standard near-solution corruption and sparse-anchor bridge starts.
    # The sparse-anchor branch is designed to bridge clean-start inference and
    # near-solution recovery without using any path solver.
    use_bridge = random.random() < float(getattr(args, 'corrupt_bridge_prob', 0.0))
    if use_bridge:
        y0, corrupt_mask = sparse_anchor_path_state(
            labels=batch['path_labels'].to(device),
            wall_mask=batch['wall_mask'].to(device),
            start_mask=batch['start_mask'].to(device),
            goal_mask=batch['goal_mask'].to(device),
            keep_prob=random.uniform(float(args.bridge_keep_prob_min), float(args.bridge_keep_prob_max)),
            false_path_prob=random.uniform(float(args.bridge_false_path_prob_min), float(args.bridge_false_path_prob_max)),
            open_path_prior=float(args.open_path_prior),
            confidence=float(args.corrupt_confidence),
            generator=generator,
        )
        return y0, corrupt_mask, {'corrupt_bridge_fraction': 1.0}
    y0, corrupt_mask = corrupt_path_state(
        labels=batch['path_labels'].to(device),
        wall_mask=batch['wall_mask'].to(device),
        start_mask=batch['start_mask'].to(device),
        goal_mask=batch['goal_mask'].to(device),
        mask_prob=random.uniform(float(args.corrupt_mask_prob_min), float(args.corrupt_mask_prob_max)),
        flip_prob=random.uniform(float(args.corrupt_flip_prob_min), float(args.corrupt_flip_prob_max)),
        confidence=float(args.corrupt_confidence),
        generator=generator,
    )
    return y0, corrupt_mask, {'corrupt_bridge_fraction': 0.0}


def path_mask_from_logits(
    logits: torch.Tensor,
    threshold: float = 0.5,
    decode_mode: str = 'threshold',
    open_mask: Optional[torch.Tensor] = None,
    start_mask: Optional[torch.Tensor] = None,
    goal_mask: Optional[torch.Tensor] = None,
    wall_mask: Optional[torch.Tensor] = None,
    length_ratio_logit: Optional[torch.Tensor] = None,
    length_scale: float = 1.0,
) -> torch.Tensor:
    """Decode a binary path mask without graph-search projection.

    decode_mode='threshold': p(path) >= threshold.
    decode_mode='length_topk': predict an interior path length from the learned length
      head and choose top-L open cells by p(path). This is still a learned decoder, not a
      shortest-path / BFS solver.
    decode_mode='hybrid': use length_topk when length head is available, otherwise threshold.
    """
    probs = logits.softmax(-1)[..., 1]
    mode = str(decode_mode).lower()
    if mode in ('length_topk', 'top_length', 'hybrid') and length_ratio_logit is not None and open_mask is not None:
        B, N = probs.shape
        open_b = open_mask.to(probs.device).bool()
        if open_b.ndim == 1:
            open_b = open_b.unsqueeze(0).expand(B, -1)
        ratio = (length_ratio_logit.float().sigmoid() * float(length_scale)).clamp(0.0, 1.0).to(probs.device)
        pred = torch.zeros((B, N), dtype=torch.long, device=probs.device)
        for b in range(B):
            idx = torch.where(open_b[b])[0]
            n_open = int(idx.numel())
            if n_open > 0:
                L = int(round(float(ratio[b].item()) * n_open))
                L = max(0, min(L, n_open))
                if L > 0:
                    vals = probs[b, idx]
                    top = torch.topk(vals, k=L, largest=True).indices
                    pred[b, idx[top]] = 1
        if start_mask is not None:
            sm = start_mask.to(probs.device).bool()
            if sm.ndim == 1: sm = sm.unsqueeze(0).expand(B, -1)
            pred[sm] = 1
        if goal_mask is not None:
            gm = goal_mask.to(probs.device).bool()
            if gm.ndim == 1: gm = gm.unsqueeze(0).expand(B, -1)
            pred[gm] = 1
        if wall_mask is not None:
            wm = wall_mask.to(probs.device).bool()
            if wm.ndim == 1: wm = wm.unsqueeze(0).expand(B, -1)
            pred[wm] = 0
        return pred
    pred = (probs >= float(threshold)).long()
    if start_mask is not None:
        sm = start_mask.to(probs.device).bool()
        if sm.ndim == 1: sm = sm.unsqueeze(0).expand_as(pred)
        pred[sm] = 1
    if goal_mask is not None:
        gm = goal_mask.to(probs.device).bool()
        if gm.ndim == 1: gm = gm.unsqueeze(0).expand_as(pred)
        pred[gm] = 1
    if wall_mask is not None:
        wm = wall_mask.to(probs.device).bool()
        if wm.ndim == 1: wm = wm.unsqueeze(0).expand_as(pred)
        pred[wm] = 0
    return pred


def _metric_score(m: Dict[str, float]) -> float:
    """Composite model-selection score while exact/valid are still sparse."""
    pred_len = float(m.get('pred_len', 0.0))
    gold_len = max(float(m.get('gold_len', 1.0)), 1.0)
    len_err = abs(pred_len / gold_len - 1.0)
    return (
        10.0 * float(m.get('valid_path', 0.0))
        + float(m.get('path_f1', 0.0))
        - 0.001 * float(m.get('topology_violations', 0.0))
        - 0.30 * len_err
    )


def _threshold_list(args) -> List[float]:
    txt = str(getattr(args, 'decode_thresholds', '') or '').strip()
    if not txt:
        return [float(getattr(args, 'decode_threshold', 0.5))]
    vals = []
    for x in txt.split(','):
        x = x.strip()
        if x:
            vals.append(float(x))
    return vals or [float(getattr(args, 'decode_threshold', 0.5))]


def eval_model(args, model, loader, device, eval_ks: Sequence[int], recovery_eval: bool = True) -> Dict[str, float]:
    model.eval()
    metrics: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    thresholds = _threshold_list(args)
    decode_mode = str(getattr(args, 'decode_mode', 'threshold'))

    def _init_prefix(prefix: str):
        for key in ('exact', 'valid_path', 'optimal_path', 'open_cell_acc', 'path_f1', 'topology_violations', 'pred_len', 'gold_len', 'ce', 'wall_path_count', 'endpoint_degree_error', 'start_degree', 'goal_degree', 'disconnected_count', 'branch_count', 'deadend_count', 'component_count'):
            metrics[prefix + key] = 0.0

    for k in eval_ks:
        _init_prefix(f'eval_k{k}_')
        metrics[f'eval_k{k}_decode_threshold'] = float(getattr(args, 'decode_threshold', 0.5))
        counts[f'eval_k{k}'] = 0
        if len(thresholds) > 1:
            for th in thresholds:
                _init_prefix(f'eval_k{k}_th{th:.3f}_')
                counts[f'eval_k{k}_th{th:.3f}'] = 0
    if recovery_eval:
        for k in [int(x) for x in str(args.recovery_eval_k).split(',') if x.strip()]:
            for key in ('exact', 'valid_path', 'optimal_path', 'open_cell_acc', 'path_f1', 'topology_violations', 'pred_len', 'gold_len', 'wall_path_count', 'endpoint_degree_error', 'start_degree', 'goal_degree', 'disconnected_count', 'branch_count', 'deadend_count', 'component_count', 'wrong_before', 'wrong_after', 'wrong_delta', 'fixed_rate'):
                metrics[f'eval_recovery_k{k}_{key}'] = 0.0
            counts[f'eval_recovery_k{k}'] = 0

    with torch.no_grad():
        for batch in loader:
            B = batch['path_labels'].shape[0]
            questions = batch['questions']
            answers = batch['answers']
            labels = batch['path_labels'].to(device)
            open_mask = batch['open_mask'].to(device)
            wall_mask = batch['wall_mask'].to(device)
            start_mask = batch['start_mask'].to(device)
            goal_mask = batch['goal_mask'].to(device)
            for k in eval_ks:
                length_ratio_logit = None
                if k == 0:
                    logits = batch['y0'].to(device).clamp_min(1e-6).log()
                else:
                    out = model(
                        input_ids=batch['input_ids'].to(device),
                        attention_mask=batch['attention_mask'].to(device),
                        y0=batch['y0'].to(device),
                        wall_mask=wall_mask,
                        start_mask=start_mask,
                        goal_mask=goal_mask,
                        open_mask=open_mask,
                        k_steps=k,
                        return_history=False,
                    )
                    logits = out['logits']
                    length_ratio_logit = out.get('length_ratio_logit', None)
                ce = QwenConditionedMazeTRM.masked_ce(logits, labels, open_mask)
                preds = path_mask_from_logits(
                    logits,
                    threshold=float(getattr(args, 'decode_threshold', 0.5)),
                    decode_mode=decode_mode,
                    open_mask=open_mask,
                    start_mask=start_mask,
                    goal_mask=goal_mask,
                    wall_mask=wall_mask,
                    length_ratio_logit=length_ratio_logit,
                    length_scale=float(getattr(args, 'decode_length_scale', 1.0)),
                )
                key_prefix = f'eval_k{k}_'
                metrics[key_prefix + 'ce'] += float(ce.item()) * B
                for i in range(B):
                    m = evaluate_predicted_path(questions[i], answers[i], preds[i].cpu())
                    for mk, mv in m.items():
                        metrics[key_prefix + mk] += float(mv)
                counts[f'eval_k{k}'] += B

                # Threshold sweep diagnostics, always uses pure probability threshold.
                if len(thresholds) > 1:
                    for th in thresholds:
                        pp = path_mask_from_logits(
                            logits,
                            threshold=th,
                            decode_mode='threshold',
                            open_mask=open_mask,
                            start_mask=start_mask,
                            goal_mask=goal_mask,
                            wall_mask=wall_mask,
                        )
                        pref = f'eval_k{k}_th{th:.3f}_'
                        metrics[pref + 'ce'] += float(ce.item()) * B
                        for i in range(B):
                            m = evaluate_predicted_path(questions[i], answers[i], pp[i].cpu())
                            for mk, mv in m.items():
                                metrics[pref + mk] += float(mv)
                        counts[f'eval_k{k}_th{th:.3f}'] += B

            if recovery_eval:
                rec_ks = [int(x) for x in str(args.recovery_eval_k).split(',') if x.strip()]
                ycorr, corrupt_mask = corrupt_path_state(
                    labels=labels,
                    wall_mask=wall_mask,
                    start_mask=start_mask,
                    goal_mask=goal_mask,
                    mask_prob=float(args.recovery_eval_mask_prob),
                    flip_prob=float(args.recovery_eval_flip_prob),
                    confidence=float(args.corrupt_confidence),
                    generator=None,
                )
                wrong_before = ((ycorr.argmax(-1) != labels) & open_mask).float().sum(-1) / open_mask.float().sum(-1).clamp_min(1.0)
                for k in rec_ks:
                    length_ratio_logit = None
                    if k == 0:
                        logits = ycorr.clamp_min(1e-6).log()
                    else:
                        out = model(
                            input_ids=batch['input_ids'].to(device),
                            attention_mask=batch['attention_mask'].to(device),
                            y0=ycorr,
                            wall_mask=wall_mask,
                            start_mask=start_mask,
                            goal_mask=goal_mask,
                            open_mask=open_mask,
                            k_steps=k,
                            return_history=False,
                        )
                        logits = out['logits']
                        length_ratio_logit = out.get('length_ratio_logit', None)
                    preds = path_mask_from_logits(
                        logits,
                        threshold=float(getattr(args, 'decode_threshold', 0.5)),
                        decode_mode=decode_mode,
                        open_mask=open_mask,
                        start_mask=start_mask,
                        goal_mask=goal_mask,
                        wall_mask=wall_mask,
                        length_ratio_logit=length_ratio_logit,
                        length_scale=float(getattr(args, 'decode_length_scale', 1.0)),
                    )
                    wrong_after = ((preds != labels) & open_mask).float().sum(-1) / open_mask.float().sum(-1).clamp_min(1.0)
                    key_prefix = f'eval_recovery_k{k}_'
                    metrics[key_prefix + 'wrong_before'] += float(wrong_before.sum().item())
                    metrics[key_prefix + 'wrong_after'] += float(wrong_after.sum().item())
                    metrics[key_prefix + 'wrong_delta'] += float((wrong_after - wrong_before).sum().item())
                    fixed_rate = (((ycorr.argmax(-1) != labels) & (preds == labels) & open_mask).float().sum(-1) / (((ycorr.argmax(-1) != labels) & open_mask).float().sum(-1).clamp_min(1.0)))
                    metrics[key_prefix + 'fixed_rate'] += float(fixed_rate.sum().item())
                    for i in range(B):
                        m = evaluate_predicted_path(questions[i], answers[i], preds[i].cpu())
                        for mk in ('exact', 'valid_path', 'optimal_path', 'open_cell_acc', 'path_f1', 'topology_violations', 'pred_len', 'gold_len', 'wall_path_count', 'endpoint_degree_error', 'start_degree', 'goal_degree', 'disconnected_count', 'branch_count', 'deadend_count', 'component_count'):
                            metrics[key_prefix + mk] += float(m[mk])
                    counts[f'eval_recovery_k{k}'] += B

    for k in eval_ks:
        denom = max(counts[f'eval_k{k}'], 1)
        for key in ('exact', 'valid_path', 'optimal_path', 'open_cell_acc', 'path_f1', 'topology_violations', 'pred_len', 'gold_len', 'ce', 'wall_path_count', 'endpoint_degree_error', 'start_degree', 'goal_degree', 'disconnected_count', 'branch_count', 'deadend_count', 'component_count'):
            metrics[f'eval_k{k}_{key}'] /= denom
        main = {key: metrics[f'eval_k{k}_{key}'] for key in ('valid_path', 'path_f1', 'topology_violations', 'pred_len', 'gold_len')}
        metrics[f'eval_k{k}_selection_score'] = _metric_score(main)
        if len(thresholds) > 1:
            best_th, best_score = None, -1e9
            for th in thresholds:
                pref = f'eval_k{k}_th{th:.3f}_'
                denom_th = max(counts[f'eval_k{k}_th{th:.3f}'], 1)
                for key in ('exact', 'valid_path', 'optimal_path', 'open_cell_acc', 'path_f1', 'topology_violations', 'pred_len', 'gold_len', 'ce', 'wall_path_count', 'endpoint_degree_error', 'start_degree', 'goal_degree', 'disconnected_count', 'branch_count', 'deadend_count', 'component_count'):
                    metrics[pref + key] /= denom_th
                m = {key: metrics[pref + key] for key in ('valid_path', 'path_f1', 'topology_violations', 'pred_len', 'gold_len')}
                score = _metric_score(m)
                metrics[pref + 'selection_score'] = score
                if score > best_score:
                    best_score, best_th = score, th
            metrics[f'eval_k{k}_best_threshold'] = float(best_th)
            metrics[f'eval_k{k}_best_threshold_score'] = float(best_score)
    if recovery_eval:
        for k in [int(x) for x in str(args.recovery_eval_k).split(',') if x.strip()]:
            denom = max(counts[f'eval_recovery_k{k}'], 1)
            for key in ('exact', 'valid_path', 'optimal_path', 'open_cell_acc', 'path_f1', 'topology_violations', 'pred_len', 'gold_len', 'wall_path_count', 'endpoint_degree_error', 'start_degree', 'goal_degree', 'disconnected_count', 'branch_count', 'deadend_count', 'component_count', 'wrong_before', 'wrong_after', 'wrong_delta', 'fixed_rate'):
                metrics[f'eval_recovery_k{k}_{key}'] /= denom
    model.train()
    return metrics


def save_checkpoint(model, optimizer, scheduler, args, step: Any, output_dir: str):
    ckpt_dir = Path(output_dir) / f'checkpoint-{step}'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'step': step, 'args': vars(args)}, ckpt_dir / 'trainer_state.pt')
    if hasattr(model, 'save_adapter'):
        try:
            model.save_adapter(str(ckpt_dir))
        except Exception:
            pass
    if getattr(model, 'qwen', None) is not None and hasattr(model.qwen, 'save_pretrained'):
        try:
            model.qwen.save_pretrained(str(ckpt_dir / 'qwen_adapter'))
        except Exception:
            pass
    with open(ckpt_dir / 'args.json', 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_name', required=True)
    ap.add_argument('--train_jsonl', required=True)
    ap.add_argument('--val_jsonl', required=True)
    ap.add_argument('--test_jsonl', default='', help='Optional test JSONL to evaluate during training; no teacher is loaded for this split.')
    ap.add_argument('--teacher_jsonl', default='')
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--max_steps', type=int, default=6000)
    ap.add_argument('--batch_size', type=int, default=1)
    ap.add_argument('--eval_batch_size', type=int, default=1)
    ap.add_argument('--grad_accum', type=int, default=16)
    ap.add_argument('--max_length', type=int, default=4096)
    ap.add_argument('--max_train_samples', type=int, default=0)
    ap.add_argument('--max_eval_samples', type=int, default=0)
    ap.add_argument('--max_test_samples', type=int, default=0)
    ap.add_argument('--hidden_dim', type=int, default=256)
    ap.add_argument('--adapter_layers', type=int, default=2)
    ap.add_argument('--adapter_heads', type=int, default=4)
    ap.add_argument('--adapter_dropout', type=float, default=0.05)
    ap.add_argument('--beta', type=float, default=1.0)
    ap.add_argument('--delta_init_std', type=float, default=1e-3)
    ap.add_argument('--delta_clip', type=float, default=0.0)
    ap.add_argument('--use_local_message_passing', type=int, default=1)
    ap.add_argument('--use_length_head', type=int, default=1)
    ap.add_argument('--symbol_mode', default='semantic')
    ap.add_argument('--use_maze_diagnostics', type=int, default=1)
    ap.add_argument('--open_path_prior', type=float, default=0.20)
    ap.add_argument('--clean_k_schedule', default='1,2;2,4;4,8;8,16;16,32')
    ap.add_argument('--corrupt_k_schedule', default='1,2;2,4;4,8;4,8;4,8')
    ap.add_argument('--self_k_schedule', default='2,4;4,8;8,16;16,32;16,32')
    ap.add_argument('--k_stage_steps', type=int, default=1000)
    ap.add_argument('--eval_k', default='0,1,2,4,8,16,32')
    ap.add_argument('--final_ce_weight_clean', type=float, default=1.0)
    ap.add_argument('--final_ce_weight_corrupt', type=float, default=0.6)
    ap.add_argument('--final_ce_weight_self', type=float, default=0.9)
    ap.add_argument('--deep_ce_weight_clean', type=float, default=0.5)
    ap.add_argument('--deep_ce_weight_corrupt', type=float, default=0.25)
    ap.add_argument('--deep_ce_weight_self', type=float, default=0.4)
    ap.add_argument('--deep_gamma_clean', type=float, default=2.0)
    ap.add_argument('--deep_gamma_corrupt', type=float, default=0.0)
    ap.add_argument('--deep_gamma_self', type=float, default=1.0)
    ap.add_argument('--improvement_ce_weight_clean', type=float, default=0.08)
    ap.add_argument('--improvement_ce_weight_corrupt', type=float, default=0.02)
    ap.add_argument('--improvement_ce_weight_self', type=float, default=0.06)
    ap.add_argument('--improve_gamma_clean', type=float, default=2.0)
    ap.add_argument('--improve_gamma_corrupt', type=float, default=0.0)
    ap.add_argument('--improve_gamma_self', type=float, default=1.0)
    ap.add_argument('--improve_start_frac_clean', type=float, default=0.5)
    ap.add_argument('--improve_start_frac_corrupt', type=float, default=0.0)
    ap.add_argument('--improve_start_frac_self', type=float, default=0.25)
    ap.add_argument('--improvement_margin', type=float, default=0.0)
    ap.add_argument('--dice_weight', type=float, default=0.0)
    ap.add_argument('--length_density_weight', type=float, default=0.0)
    ap.add_argument('--degree_weight', type=float, default=0.0)
    ap.add_argument('--endpoint_weight', type=float, default=0.0)
    ap.add_argument('--edge_weight', type=float, default=0.0)
    ap.add_argument('--branch_weight', type=float, default=0.0)
    ap.add_argument('--dead_weight', type=float, default=0.0)
    ap.add_argument('--wall_weight', type=float, default=0.0)
    ap.add_argument('--topology_deep_weight', type=float, default=0.0)
    ap.add_argument('--length_head_weight', type=float, default=0.0)
    ap.add_argument('--teacher_kl_weight', type=float, default=0.10)
    ap.add_argument('--teacher_kl_start_step', type=int, default=500)
    ap.add_argument('--teacher_kl_warmup_steps', type=int, default=1000)
    ap.add_argument('--teacher_temperature', type=float, default=2.0)
    ap.add_argument('--teacher_modes', default='clean')
    ap.add_argument('--teacher_align_max_steps', type=int, default=8)
    ap.add_argument('--teacher_early_gamma', type=float, default=1.0)
    ap.add_argument('--strict_teacher_cache', type=int, default=0)
    ap.add_argument('--allow_prefix_teacher', type=int, default=0)
    ap.add_argument('--prefix_teacher_steps', type=int, default=8)
    ap.add_argument('--start_clean_prob', type=float, default=0.70)
    ap.add_argument('--start_corrupt_prob', type=float, default=0.15)
    ap.add_argument('--start_self_prob', type=float, default=0.15)
    ap.add_argument('--corrupt_start_step', type=int, default=50)
    ap.add_argument('--self_condition_start_step', type=int, default=1000)
    ap.add_argument('--corrupt_mask_prob_min', type=float, default=0.15)
    ap.add_argument('--corrupt_mask_prob_max', type=float, default=0.45)
    ap.add_argument('--corrupt_flip_prob_min', type=float, default=0.03)
    ap.add_argument('--corrupt_flip_prob_max', type=float, default=0.10)
    ap.add_argument('--corrupt_confidence', type=float, default=0.90)
    ap.add_argument('--corrupt_bridge_prob', type=float, default=0.0)
    ap.add_argument('--bridge_keep_prob_min', type=float, default=0.05)
    ap.add_argument('--bridge_keep_prob_max', type=float, default=0.20)
    ap.add_argument('--bridge_false_path_prob_min', type=float, default=0.00)
    ap.add_argument('--bridge_false_path_prob_max', type=float, default=0.03)
    ap.add_argument('--self_condition_k_choices', default='2,4,8')
    ap.add_argument('--self_filter_density_min', type=float, default=0.03)
    ap.add_argument('--self_filter_density_max', type=float, default=0.45)
    ap.add_argument('--self_filter_entropy_min', type=float, default=0.10)
    ap.add_argument('--self_filter_entropy_max', type=float, default=0.80)
    ap.add_argument('--self_filter_max_prob_max', type=float, default=0.92)
    ap.add_argument('--self_filter_degree_err_min', type=float, default=0.20)
    ap.add_argument('--self_filter_degree_err_max', type=float, default=1.80)
    ap.add_argument('--self_select_prefer_late', type=int, default=1)
    ap.add_argument('--self_fallback_mode', default='clean')
    ap.add_argument('--self_accept_best_fallback', type=int, default=0, help='If no self rollout passes filters, still use the best scored self state instead of falling back to clean.')
    ap.add_argument('--self_blend_clean_alpha', type=float, default=0.0, help='Blend selected self state with clean y0 probabilities: alpha*y0 + (1-alpha)*self.')
    ap.add_argument('--recovery_eval', type=int, default=1)
    ap.add_argument('--recovery_eval_k', default='0,1,2,4,8,16')
    ap.add_argument('--recovery_eval_mask_prob', type=float, default=0.25)
    ap.add_argument('--recovery_eval_flip_prob', type=float, default=0.08)
    ap.add_argument('--d4_prob', type=float, default=0.0)
    ap.add_argument('--decode_mode', default='threshold', choices=['threshold', 'length_topk', 'hybrid'])
    ap.add_argument('--decode_threshold', type=float, default=0.5)
    ap.add_argument('--decode_length_scale', type=float, default=1.0)
    ap.add_argument('--decode_thresholds', default='')
    ap.add_argument('--save_best', type=int, default=1)
    ap.add_argument('--best_eval_k', type=int, default=16)
    ap.add_argument('--lora_lr', type=float, default=1e-5)
    ap.add_argument('--adapter_lr', type=float, default=3e-4)
    ap.add_argument('--weight_decay', type=float, default=0.01)
    ap.add_argument('--warmup_steps', type=int, default=100)
    ap.add_argument('--max_grad_norm', type=float, default=1.0)
    ap.add_argument('--logging_steps', type=int, default=20)
    ap.add_argument('--eval_steps', type=int, default=100)
    ap.add_argument('--eval_at_step1', type=int, default=1)
    ap.add_argument('--eval_test', type=int, default=0, help='Evaluate test_jsonl at every eval_steps; model selection still uses dev only.')
    ap.add_argument('--test_recovery_eval', type=int, default=0, help='Run recovery eval on test split. Off by default to keep 500-step eval affordable.')
    ap.add_argument('--save_steps', type=int, default=500)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--bf16', type=int, default=1)
    ap.add_argument('--gradient_checkpointing', type=int, default=1)
    ap.add_argument('--lora_rank', type=int, default=16)
    ap.add_argument('--lora_alpha', type=int, default=32)
    ap.add_argument('--lora_dropout', type=float, default=0.05)
    ap.add_argument('--lora_target_modules', default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj')
    args = ap.parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.output_dir) / 'args.json', 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = random.Random(args.seed)

    tokenizer, qwen = maybe_build_qwen(args.model_name, gradient_checkpointing=bool(args.gradient_checkpointing))
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')  # cheap tokenizer fallback only for text splitting
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    qwen = maybe_apply_lora(qwen, args)
    from qtrm_backbone_compat import infer_lm_hidden_size

    qwen_hidden_size = 4096 if qwen is None else infer_lm_hidden_size(qwen)
    cfg = MazeQTRMConfig(hidden_dim=args.hidden_dim, qwen_hidden_size=qwen_hidden_size, num_layers=args.adapter_layers, num_heads=args.adapter_heads, dropout=args.adapter_dropout, beta=args.beta, symbol_mode=args.symbol_mode, use_maze_diagnostics=bool(args.use_maze_diagnostics), delta_init_std=args.delta_init_std, delta_clip=args.delta_clip, use_local_message_passing=bool(args.use_local_message_passing), use_length_head=bool(args.use_length_head))
    model = QwenConditionedMazeTRM(qwen, cfg).to(device)

    train_ds = MazeJSONLDataset(args.train_jsonl, split='train', teacher_jsonl=args.teacher_jsonl or None, train_aug=bool(args.d4_prob > 0), seed=args.seed, strict_teacher_cache=bool(args.strict_teacher_cache), allow_prefix_teacher=bool(args.allow_prefix_teacher), prefix_teacher_steps=int(args.prefix_teacher_steps), open_path_prior=float(args.open_path_prior))
    # Dev/test are evaluation-only. No teacher cache is loaded for these splits; this
    # keeps teacher distillation confined to the training distribution.
    val_ds = MazeJSONLDataset(args.val_jsonl, split='dev', teacher_jsonl=None, train_aug=False, seed=args.seed + 1, strict_teacher_cache=False, allow_prefix_teacher=False, prefix_teacher_steps=int(args.prefix_teacher_steps), open_path_prior=float(args.open_path_prior))
    test_ds = None
    if str(args.test_jsonl).strip():
        test_ds = MazeJSONLDataset(args.test_jsonl, split='test', teacher_jsonl=None, train_aug=False, seed=args.seed + 2, strict_teacher_cache=False, allow_prefix_teacher=False, prefix_teacher_steps=int(args.prefix_teacher_steps), open_path_prior=float(args.open_path_prior))
    if args.max_train_samples > 0:
        train_ds.items = train_ds.items[: args.max_train_samples]
    if args.max_eval_samples > 0:
        val_ds.items = val_ds.items[: args.max_eval_samples]
    if test_ds is not None and args.max_test_samples > 0:
        test_ds.items = test_ds.items[: args.max_test_samples]
    collator = MazeCollator(tokenizer, max_length=args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator) if test_ds is not None else None
    train_iter = iter(train_loader)

    decay, no_decay = [], []
    lora_params, adapter_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if 'qwen' in n:
            lora_params.append(p)
        else:
            adapter_params.append(p)
    optimizer = torch.optim.AdamW([
        {'params': adapter_params, 'lr': args.adapter_lr, 'weight_decay': args.weight_decay},
        {'params': lora_params, 'lr': args.lora_lr, 'weight_decay': args.weight_decay},
    ])
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=args.max_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    clean_schedule = parse_k_schedule(args.clean_k_schedule)
    corrupt_schedule = parse_k_schedule(args.corrupt_k_schedule)
    self_schedule = parse_k_schedule(args.self_k_schedule)
    eval_ks = [int(x) for x in str(args.eval_k).split(',') if x.strip()]

    running = {}
    running_counts = {}
    best_score = -1e9
    global_step = 0
    model.train()
    while global_step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            mode = choose_mode(args, global_step, rng)
            if mode == 'clean':
                y0 = batch['y0'].to(device)
                corrupt_mask = None
                self_stats = {}
                k_steps = stage_choice(clean_schedule, global_step, args.k_stage_steps, rng)
            elif mode == 'corrupt':
                gen = torch.Generator(device=device)
                gen.manual_seed(args.seed + global_step)
                y0, corrupt_mask, bridge_stats = maybe_corrupt_start(args, batch, device, gen)
                self_stats = dict(bridge_stats)
                k_steps = stage_choice(corrupt_schedule, global_step, args.k_stage_steps, rng)
            else:
                y0, self_stats = select_self_conditioned_start(args, model, batch, device, rng)
                corrupt_mask = None
                k_steps = stage_choice(self_schedule, global_step, args.k_stage_steps, rng)
            plan = build_mode_loss_plan(args, mode, k_steps)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(device == 'cuda' and bool(args.bf16))):
                out = model(
                    input_ids=batch['input_ids'].to(device),
                    attention_mask=batch['attention_mask'].to(device),
                    y0=y0.to(device),
                    wall_mask=batch['wall_mask'].to(device),
                    start_mask=batch['start_mask'].to(device),
                    goal_mask=batch['goal_mask'].to(device),
                    open_mask=batch['open_mask'].to(device),
                    k_steps=k_steps,
                    return_history=True,
                )
                logits = out['logits']
                hist = out['logits_history']
                labels = batch['path_labels'].to(device)
                open_mask = batch['open_mask'].to(device)
                loss_final = model.masked_ce(logits, labels, open_mask) * float(plan['final_ce_weight'])
                loss = loss_final
                loss_deep = logits.new_tensor(0.0)
                if float(plan['deep_ce_weight']) > 0 and hist is not None:
                    weights = plan['deep_step_weights'] or [1.0 / hist.shape[1]] * hist.shape[1]
                    for t, w in enumerate(weights):
                        if w <= 0:
                            continue
                        loss_deep = loss_deep + float(w) * model.masked_ce(hist[:, t], labels, open_mask)
                    loss = loss + float(plan['deep_ce_weight']) * loss_deep
                loss_improve = logits.new_tensor(0.0)
                if float(plan['improvement_ce_weight']) > 0 and hist.shape[1] > 1:
                    step_losses = [model.masked_ce(hist[:, t], labels, open_mask) for t in range(hist.shape[1])]
                    iw = plan['improvement_step_weights'] or [1.0 / (len(step_losses) - 1)] * (len(step_losses) - 1)
                    for t in range(1, len(step_losses)):
                        w = iw[t - 1] if t - 1 < len(iw) else 0.0
                        if w <= 0:
                            continue
                        loss_improve = loss_improve + float(w) * F.relu(step_losses[t] - step_losses[t - 1] + float(args.improvement_margin))
                    loss = loss + float(plan['improvement_ce_weight']) * loss_improve
                loss_teacher = logits.new_tensor(0.0)
                teacher_weight = effective_teacher_weight(args, global_step)
                if teacher_weight > 0 and teacher_enabled_for_mode(args, mode):
                    tplan = teacher_plan_for_mode(args, mode, k_steps)
                    teacher = batch['teacher_logits'].to(device)
                    teacher_mask = batch.get('teacher_mask', None)
                    teacher_mask = teacher_mask.to(device) if teacher_mask is not None else torch.ones((teacher.shape[0], teacher.shape[1]), dtype=torch.bool, device=device)
                    max_t = min(hist.shape[1], teacher.shape[1])
                    if tplan is None:
                        tplan = [1.0 / max_t] * max_t
                    for t in range(max_t):
                        if t >= len(tplan) or tplan[t] <= 0:
                            continue
                        sample_ok = teacher_mask[:, t].bool()
                        if not bool(sample_ok.any().item()):
                            continue
                        # Mask out samples without real teacher cache entries. This avoids prefix
                        # fallback silently driving KL.
                        kl_open_mask = open_mask & sample_ok.view(-1, 1)
                        loss_teacher = loss_teacher + float(tplan[t]) * model.teacher_kl(hist[:, t], teacher[:, t], kl_open_mask, temperature=float(args.teacher_temperature))
                    loss = loss + float(teacher_weight) * loss_teacher

                wall_mask = batch['wall_mask'].to(device)
                start_mask = batch['start_mask'].to(device)
                goal_mask = batch['goal_mask'].to(device)
                loss_dice = logits.new_tensor(0.0)
                loss_len_density = logits.new_tensor(0.0)
                loss_degree = logits.new_tensor(0.0)
                loss_endpoint = logits.new_tensor(0.0)
                loss_edge = logits.new_tensor(0.0)
                loss_branch = logits.new_tensor(0.0)
                loss_dead = logits.new_tensor(0.0)
                loss_wall = logits.new_tensor(0.0)
                loss_topology_deep = logits.new_tensor(0.0)
                if any(float(getattr(args, name)) > 0.0 for name in ('dice_weight', 'length_density_weight', 'degree_weight', 'endpoint_weight', 'edge_weight', 'branch_weight', 'dead_weight', 'wall_weight')):
                    topo = maze_soft_path_losses(logits, labels, open_mask, start_mask, goal_mask, wall_mask)
                    loss_dice = topo['dice_loss']
                    loss_len_density = topo['length_loss']
                    loss_degree = topo['degree_loss']
                    loss_endpoint = topo.get('endpoint_loss', logits.new_tensor(0.0))
                    loss_edge = topo.get('edge_loss', logits.new_tensor(0.0))
                    loss_branch = topo['branch_loss']
                    loss_dead = topo['dead_loss']
                    loss_wall = topo['wall_loss']
                    loss = loss + float(args.dice_weight) * loss_dice
                    loss = loss + float(args.length_density_weight) * loss_len_density
                    loss = loss + float(args.degree_weight) * loss_degree
                    loss = loss + float(args.endpoint_weight) * loss_endpoint
                    loss = loss + float(args.edge_weight) * loss_edge
                    loss = loss + float(args.branch_weight) * loss_branch
                    loss = loss + float(args.dead_weight) * loss_dead
                    loss = loss + float(args.wall_weight) * loss_wall
                    if float(args.topology_deep_weight) > 0 and hist is not None:
                        weights = late_power_weights(hist.shape[1], gamma=1.0, start_frac=0.5)
                        for t, w in enumerate(weights):
                            if w <= 0:
                                continue
                            td = maze_soft_path_losses(hist[:, t], labels, open_mask, start_mask, goal_mask, wall_mask)
                            loss_topology_deep = loss_topology_deep + float(w) * td['topo_loss_unweighted']
                        loss = loss + float(args.topology_deep_weight) * loss_topology_deep

                loss_length_head = logits.new_tensor(0.0)
                if float(args.length_head_weight) > 0 and out.get('length_ratio_logit', None) is not None:
                    target_ratio = ((labels.float() * open_mask.float()).sum(-1) / open_mask.float().sum(-1).clamp_min(1.0)).clamp(0.0, 1.0)
                    pred_ratio = out['length_ratio_logit'].float().sigmoid()
                    loss_length_head = F.mse_loss(pred_ratio, target_ratio)
                    loss = loss + float(args.length_head_weight) * loss_length_head

                (loss / float(args.grad_accum)).backward()
            # log running
            vals = {
                'loss': float(loss.detach().cpu()),
                'loss_final_ce': float(loss_final.detach().cpu()),
                'loss_deep_ce': float(loss_deep.detach().cpu()),
                'loss_teacher_kl': float(loss_teacher.detach().cpu()),
                'loss_improvement_ce': float(loss_improve.detach().cpu()),
                'loss_dice': float(loss_dice.detach().cpu()),
                'loss_length_density': float(loss_len_density.detach().cpu()),
                'loss_degree': float(loss_degree.detach().cpu()),
                'loss_endpoint': float(loss_endpoint.detach().cpu()),
                'loss_edge': float(loss_edge.detach().cpu()),
                'loss_branch': float(loss_branch.detach().cpu()),
                'loss_dead': float(loss_dead.detach().cpu()),
                'loss_wall': float(loss_wall.detach().cpu()),
                'loss_topology_deep': float(loss_topology_deep.detach().cpu()),
                'loss_length_head': float(loss_length_head.detach().cpu()),
                'delta_abs_mean': float(out.get('delta_abs_mean', 0.0)),
                'delta_std_mean': float(out.get('delta_std_mean', 0.0)),
                'logit_change_mean': float(out.get('logit_change_mean', 0.0)),
                'state_open_path_prob': float(out.get('state_open_path_prob', 0.0)),
                'state_open_entropy': float(out.get('state_open_entropy', 0.0)),
                'state_open_max_prob': float(out.get('state_open_max_prob', 0.0)),
            }
            for k, v in self_stats.items():
                vals[k] = float(v)
            vals['mode_clean_fraction'] = 1.0 if mode == 'clean' else 0.0
            vals['mode_corrupt_fraction'] = 1.0 if mode == 'corrupt' else 0.0
            vals['mode_self_fraction'] = 1.0 if mode == 'self' else 0.0
            for k, v in vals.items():
                running[k] = running.get(k, 0.0) + float(v)
                running_counts[k] = running_counts.get(k, 0) + 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        global_step += 1
        if global_step % args.logging_steps == 0:
            log = {'step': global_step, 'lr': scheduler.get_last_lr()[0]}
            for k, v in running.items():
                log[k] = v / max(float(running_counts.get(k, 1)), 1.0)
            print(json.dumps(log, ensure_ascii=False))
            running = {}
            running_counts = {}
        do_eval = (global_step % args.eval_steps == 0) or (global_step == 1 and bool(args.eval_at_step1))
        if do_eval:
            dev_metrics = eval_model(args, model, val_loader, device, eval_ks, recovery_eval=bool(args.recovery_eval))
            metrics = {'step': global_step, 'eval_splits': 'dev'}
            # Preserve legacy unprefixed dev keys for scripts that parse eval_k*.
            metrics.update(dev_metrics)
            for k, v in dev_metrics.items():
                metrics['dev_' + k] = v
            if bool(args.eval_test) and test_loader is not None:
                test_metrics = eval_model(args, model, test_loader, device, eval_ks, recovery_eval=bool(args.test_recovery_eval))
                metrics['eval_splits'] = 'dev,test'
                for k, v in test_metrics.items():
                    metrics['test_' + k] = v
            print(json.dumps(compact_log(metrics), ensure_ascii=False))
            # Model selection is intentionally dev-only, even if test is printed every
            # eval interval for diagnostic tracking.
            sel_k = int(args.best_eval_k)
            if f'eval_k{sel_k}_selection_score' not in dev_metrics:
                sel_k = max(eval_ks, key=lambda kk: dev_metrics.get(f'eval_k{kk}_selection_score', -1e9))
            score = float(dev_metrics.get(f'eval_k{sel_k}_selection_score', -1e9))
            if bool(args.save_best) and score > best_score:
                best_score = score
                print(json.dumps({'step': global_step, 'best_eval_k': sel_k, 'best_selection_score': best_score, 'event': 'save_best', 'selection_split': 'dev'}, ensure_ascii=False))
                save_checkpoint(model, optimizer, scheduler, args, 'best', args.output_dir)
        if global_step % args.save_steps == 0:
            save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir)
    save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir)


if __name__ == '__main__':
    main()
