"""Shared model setup, state generation, and loss schedules for Maze training."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import LoraConfig, TaskType, get_peft_model

from .utils import (
    corrupt_path_state,
    sparse_anchor_path_state,
    late_power_weights,
    per_sample_state_diagnostics,
)


def load_tokenizer_compat(model_name: str):
    from backbone_compat import load_tokenizer_compat as shared_loader

    return shared_loader(model_name, trust_remote_code=True)


def maybe_build_qwen(model_name: str, gradient_checkpointing: bool = True):
    if str(model_name).lower() == 'none':
        return None, None
    tokenizer = load_tokenizer_compat(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    from backbone_compat import load_hidden_state_lm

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
    from backbone_compat import resolve_lora_target_modules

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
