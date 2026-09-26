from __future__ import annotations
from review_logging import compact_log

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .maze_cfc_v4 import (
    cfc_energy_per_sample,
    contraction_defect,
    parity_length_topk_decode,
    per_sample_open_ce,
    per_sample_topk_boundary_margin,
    select_frontier_time,
)
from .maze_data import MazeCollator, MazeJSONLDataset
from .maze_utils import (
    evaluate_predicted_path,
    late_power_weights,
    maze_soft_path_losses,
    parse_k_schedule,
    stage_choice,
)
from .qtrm_maze_model_cfc_v4 import MazeQTRMCFCV4Config, QwenConditionedMazeTRMCFCV4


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


def _weighted_mean(values: torch.Tensor, weights: Optional[torch.Tensor]) -> torch.Tensor:
    if weights is None:
        return values.mean()
    w = weights.to(values.device, dtype=values.dtype).clamp_min(0.0)
    return (values * w).sum() / w.sum().clamp_min(1e-6)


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


def _load_checkpoint_weights(model: QwenConditionedMazeTRMCFCV4, checkpoint_dir: str) -> Dict[str, Any]:
    if not str(checkpoint_dir).strip():
        return {"loaded": False, "resume_step": 0}
    root = Path(checkpoint_dir)
    if not root.exists():
        raise FileNotFoundError(f"init_checkpoint does not exist: {root}")

    state: Optional[Dict[str, torch.Tensor]] = None
    source = ""
    for name in ("mvp36_qtrm_adapter.pt", "mvp36_qtrm_cfc_v4_adapter.pt"):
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
            f"No mvp36_qtrm_adapter.pt, mvp36_qtrm_cfc_v4_adapter.pt, or trainer_state.pt under {root}"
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
    model: QwenConditionedMazeTRMCFCV4,
    batch: Dict[str, Any],
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    """Select an on-policy state nearest the finite-horizon energy frontier.

    This is deliberately conservative: it probes the same clean-start trajectory used
    by formal evaluation, retains both the explicit logits and recurrent hidden state,
    and skips already solved/stable samples.  No BFS, shortest-path solver, verifier, or
    candidate retry is used.
    """
    was_training = model.training
    model.eval()
    labels = batch["path_labels"].to(device)
    wall = batch["wall_mask"].to(device)
    start = batch["start_mask"].to(device)
    goal = batch["goal_mask"].to(device)
    open_mask = batch["open_mask"].to(device)
    y0 = batch["y0"].to(device)
    candidate_steps = _parse_ints(args.cfc_candidate_steps)
    defect_h = max(int(args.cfc_defect_h), 1)
    candidate_steps = [t for t in candidate_steps if t >= 0]
    if not candidate_steps:
        candidate_steps = [0, 2, 4, 8, 12]
    probe_k = max(int(args.cfc_probe_k), max(candidate_steps) + defect_h)

    context = model.encode_context(
        batch["input_ids"].to(device), batch["attention_mask"].to(device), y0.shape[1]
    )
    probe = model.forward_from_context(
        context,
        y0,
        wall,
        start,
        goal,
        open_mask,
        k_steps=probe_k,
        return_history=False,
        capture_hidden_steps=candidate_steps,
    )
    trajectory = probe["trajectory_logits"]  # [B,K+1,N,2]
    defects: List[torch.Tensor] = []
    energies: List[torch.Tensor] = []
    residuals: List[torch.Tensor] = []
    after_energies: List[torch.Tensor] = []
    for t in candidate_steps:
        if t + defect_h >= trajectory.shape[1]:
            continue
        before = trajectory[:, t]
        after = trajectory[:, t + defect_h]
        e0 = cfc_energy_per_sample(
            before, labels, wall, start, goal, open_mask, rank_weight=float(args.cfc_rank_energy_weight)
        )
        e1 = cfc_energy_per_sample(
            after, labels, wall, start, goal, open_mask, rank_weight=float(args.cfc_rank_energy_weight)
        )
        wrong0 = (((before.argmax(dim=-1) != labels) & open_mask.bool()).float().sum(dim=-1)
                  / open_mask.float().sum(dim=-1).clamp_min(1.0))
        wrong1 = (((after.argmax(dim=-1) != labels) & open_mask.bool()).float().sum(dim=-1)
                  / open_mask.float().sum(dim=-1).clamp_min(1.0))
        # Include a state if it is unsolved now or if an exact state becomes unstable h steps later.
        residual = torch.maximum(wrong0, wrong1)
        defects.append(contraction_defect(
            e0, e1, h=defect_h, rho=float(args.cfc_rho), floor=float(args.cfc_energy_floor)
        ))
        energies.append(e0)
        after_energies.append(e1)
        residuals.append(residual)
    if not defects:
        if was_training:
            model.train()
        return None

    defect_tensor = torch.stack(defects, dim=0)
    energy_tensor = torch.stack(energies, dim=0)
    residual_tensor = torch.stack(residuals, dim=0)
    after_tensor = torch.stack(after_energies, dim=0)
    selected_local = select_frontier_time(
        defect_tensor,
        energy_tensor,
        residual_tensor,
        gamma=float(args.cfc_gamma),
        residual_bonus=float(args.cfc_residual_bonus),
    )
    batch_size = labels.shape[0]
    selected_times: List[int] = []
    selected_logits: List[torch.Tensor] = []
    selected_hidden: List[torch.Tensor] = []
    selected_e0: List[torch.Tensor] = []
    selected_defect: List[torch.Tensor] = []
    selected_residual: List[torch.Tensor] = []
    selected_e1: List[torch.Tensor] = []
    for b in range(batch_size):
        local_idx = int(selected_local[b].item())
        t = candidate_steps[local_idx]
        selected_times.append(t)
        selected_logits.append(trajectory[b, t].detach())
        if t not in probe["hidden_captures"]:
            raise RuntimeError(f"Missing hidden capture for CFC candidate t={t}")
        selected_hidden.append(probe["hidden_captures"][t][b].detach())
        selected_e0.append(energy_tensor[local_idx, b].detach())
        selected_e1.append(after_tensor[local_idx, b].detach())
        selected_defect.append(defect_tensor[local_idx, b].detach())
        selected_residual.append(residual_tensor[local_idx, b].detach())

    residual = torch.stack(selected_residual)
    # If the entire batch is exact and stable, using it as CFC data wastes the rare
    # frontier batch.  Fall back to a clean batch instead.
    if not bool((residual > 0).any().item()):
        if was_training:
            model.train()
        return None
    positive = (residual > 0).float()
    sample_weight = positive * (1.0 + float(args.cfc_failure_weight) * residual)
    sample_weight = sample_weight / sample_weight.mean().clamp_min(1e-6)

    if was_training:
        model.train()
    return {
        "initial_logits": torch.stack(selected_logits, dim=0),
        "initial_hidden": torch.stack(selected_hidden, dim=0),
        "energy_before": torch.stack(selected_e0),
        "probe_energy_after": torch.stack(selected_e1),
        "selected_defect": torch.stack(selected_defect),
        "sample_weight": sample_weight,
        "selected_times": torch.tensor(selected_times, device=device, dtype=torch.float32),
        "probe_exact_rate": float(
            (((trajectory[:, -1].argmax(dim=-1) == labels) | (~open_mask.bool())).all(dim=-1)).float().mean().item()
        ),
    }


def _decode(
    args,
    logits: torch.Tensor,
    open_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    wall_mask: torch.Tensor,
    length_ratio_logit: Optional[torch.Tensor],
) -> torch.Tensor:
    if str(args.decode_mode).lower() in {"length_topk", "hybrid"} and length_ratio_logit is not None:
        return parity_length_topk_decode(
            logits,
            open_mask,
            start_mask,
            goal_mask,
            wall_mask,
            length_ratio_logit,
            length_scale=float(args.decode_length_scale),
            enforce_grid_parity=bool(args.decode_grid_parity),
        )
    probs = logits.float().softmax(dim=-1)[..., 1]
    pred = (probs >= float(args.decode_threshold)).long()
    pred[start_mask.bool()] = 1
    pred[goal_mask.bool()] = 1
    pred[wall_mask.bool()] = 0
    return pred


@torch.no_grad()
def evaluate(
    args,
    model: QwenConditionedMazeTRMCFCV4,
    loader: DataLoader,
    device: torch.device,
    eval_ks: Sequence[int],
) -> Dict[str, float]:
    model.eval()
    max_k = max(eval_ks) if eval_ks else 0
    sums: Dict[str, float] = {}
    count = 0
    for batch in loader:
        labels = batch["path_labels"].to(device)
        wall = batch["wall_mask"].to(device)
        start = batch["start_mask"].to(device)
        goal = batch["goal_mask"].to(device)
        open_mask = batch["open_mask"].to(device)
        y0 = batch["y0"].to(device)
        batch_size = labels.shape[0]
        if max_k > 0:
            context = model.encode_context(
                batch["input_ids"].to(device), batch["attention_mask"].to(device), y0.shape[1]
            )
            out = model.forward_from_context(
                context, y0, wall, start, goal, open_mask, k_steps=max_k, return_history=False
            )
            trajectory = out["trajectory_logits"]
            length_logit = context.get("length_ratio_logit")
        else:
            trajectory = y0.clamp_min(1e-6).log().unsqueeze(1)
            length_logit = None
        for k in eval_ks:
            logits = trajectory[:, k] if k < trajectory.shape[1] else trajectory[:, -1]
            pred = _decode(args, logits, open_mask, start, goal, wall, length_logit if k > 0 else None)
            ce = per_sample_open_ce(logits, labels, open_mask)
            prefix = f"eval_k{k}_"
            sums[prefix + "ce"] = sums.get(prefix + "ce", 0.0) + float(ce.sum().item())
            for b in range(batch_size):
                metrics = evaluate_predicted_path(batch["questions"][b], batch["answers"][b], pred[b].cpu())
                for key, value in metrics.items():
                    sums[prefix + key] = sums.get(prefix + key, 0.0) + float(value)
        count += batch_size
    result = {key: value / max(count, 1) for key, value in sums.items()}
    for k in eval_ks:
        prefix = f"eval_k{k}_"
        exact = result.get(prefix + "exact", 0.0)
        valid = result.get(prefix + "valid_path", 0.0)
        optimal = result.get(prefix + "optimal_path", 0.0)
        f1 = result.get(prefix + "path_f1", 0.0)
        topo = result.get(prefix + "topology_violations", 1e3)
        # Exact-first checkpoint score; valid/optimal/f1 provide a dense tie-breaker.
        result[prefix + "exact_selection_score"] = 100.0 * exact + 10.0 * valid + 2.0 * optimal + f1 - 0.0005 * topo
        result[prefix + "valid_selection_score"] = 100.0 * valid + 10.0 * optimal + f1 - 0.001 * topo
    model.train()
    return result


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
    parser.add_argument("--max_steps", type=int, default=5000, help="Number of new optimizer updates.")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_eval_samples", type=int, default=0)
    parser.add_argument("--max_test_samples", type=int, default=0)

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

    parser.add_argument("--clean_k_schedule", default="4,8;8,16;8,16;8,16")
    parser.add_argument("--corrupt_k_schedule", default="4,8;4,8;4,8;4,8")
    parser.add_argument("--self_k_schedule", default="4,8;8,16;8,16;8,16")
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
    parser.add_argument("--length_head_weight", type=float, default=0.25)
    parser.add_argument("--topk_boundary_weight", type=float, default=0.08)
    parser.add_argument("--topk_boundary_margin", type=float, default=0.35)
    parser.add_argument("--topk_boundary_temperature", type=float, default=0.20)

    parser.add_argument("--teacher_kl_weight", type=float, default=0.005)
    parser.add_argument("--teacher_kl_start_step", type=int, default=500)
    parser.add_argument("--teacher_kl_warmup_steps", type=int, default=1000)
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
    parser.add_argument("--corrupt_start_step", type=int, default=0)
    parser.add_argument("--self_condition_start_step", type=int, default=500)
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
    parser.add_argument("--cfc_start_step", type=int, default=500)
    parser.add_argument("--cfc_prob_start", type=float, default=0.05)
    parser.add_argument("--cfc_prob_end", type=float, default=0.15)
    parser.add_argument("--cfc_ramp_steps", type=int, default=1500)
    parser.add_argument("--cfc_candidate_steps", default="0,2,4,8,12")
    parser.add_argument("--cfc_probe_k", type=int, default=16)
    parser.add_argument("--cfc_defect_h", type=int, default=4)
    parser.add_argument("--cfc_rho", type=float, default=0.96)
    parser.add_argument("--cfc_gamma", type=float, default=0.0)
    parser.add_argument("--cfc_energy_floor", type=float, default=0.10)
    parser.add_argument("--cfc_defect_weight", type=float, default=0.03)
    parser.add_argument("--cfc_failure_weight", type=float, default=1.0)
    parser.add_argument("--cfc_residual_bonus", type=float, default=0.10)
    parser.add_argument("--cfc_rank_energy_weight", type=float, default=0.10)
    parser.add_argument("--cfc_train_h", type=int, default=4)
    parser.add_argument("--cfc_final_ce_weight", type=float, default=1.0)
    parser.add_argument("--cfc_deep_ce_weight", type=float, default=0.25)

    parser.add_argument("--decode_mode", default="length_topk", choices=["threshold", "length_topk", "hybrid"])
    parser.add_argument("--decode_threshold", type=float, default=0.35)
    parser.add_argument("--decode_length_scale", type=float, default=1.0)
    parser.add_argument("--decode_grid_parity", type=int, default=1)
    parser.add_argument("--best_eval_k", type=int, default=16)
    parser.add_argument("--save_best", type=int, default=1)

    parser.add_argument("--adapter_lr", type=float, default=1e-4)
    parser.add_argument("--lora_lr", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--adapter_max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lora_max_grad_norm", type=float, default=0.25)
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--eval_test", type=int, default=0)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", type=int, default=1)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")



def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="MVP36 Maze CFC-v4 recovery trainer")
    _add_arguments(parser)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2)
    metrics_path = output_dir / "metrics.jsonl"

    _set_seed(int(args.seed))
    rng = random.Random(int(args.seed))
    # Reuse the proven MVP36 state generators and loss schedules.
    from .train_qtrm_maze import (
        build_mode_loss_plan, effective_teacher_weight, maybe_corrupt_start,
        select_self_conditioned_start, teacher_enabled_for_mode, teacher_plan_for_mode,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer, qwen = _load_qwen_and_lora(args)
    if tokenizer is None:
        raise RuntimeError("A real tokenizer/model_name is required for training; use unit tests for qwen=None smoke checks.")
    hidden_size = 4096 if qwen is None else int(getattr(qwen.config, "hidden_size", 4096))
    config = MazeQTRMCFCV4Config(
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
    )
    model = QwenConditionedMazeTRMCFCV4(qwen, config).to(device)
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
    )
    val_ds = MazeJSONLDataset(
        args.val_jsonl,
        split="dev",
        teacher_jsonl=None,
        train_aug=False,
        seed=int(args.seed) + 1,
        open_path_prior=float(args.open_path_prior),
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
        )
    if int(args.max_train_samples) > 0:
        train_ds.items = train_ds.items[: int(args.max_train_samples)]
    if int(args.max_eval_samples) > 0:
        val_ds.items = val_ds.items[: int(args.max_eval_samples)]
    if test_ds is not None and int(args.max_test_samples) > 0:
        test_ds.items = test_ds.items[: int(args.max_test_samples)]

    collator = MazeCollator(tokenizer, max_length=int(args.max_length))
    train_loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=int(args.eval_batch_size), shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=int(args.eval_batch_size), shuffle=False, collate_fn=collator) if test_ds else None
    train_iter = iter(train_loader)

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
    best_exact_score = -1e9
    best_valid_score = -1e9
    update_step = 0
    running: Dict[str, float] = {}
    running_count: Dict[str, int] = {}
    model.train()

    while update_step < int(args.max_steps):
        optimizer.zero_grad(set_to_none=True)
        for _micro in range(int(args.grad_accum)):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            cfc_prob = _scheduled_probability(
                update_step,
                int(args.cfc_start_step),
                float(args.cfc_prob_start),
                float(args.cfc_prob_end),
                int(args.cfc_ramp_steps),
            ) if bool(args.cfc_enabled) else 0.0
            requested_cfc = rng.random() < cfc_prob
            cfc_state = _trajectory_cfc_start(args, model, batch, device) if requested_cfc else None
            if requested_cfc and cfc_state is not None:
                mode = "cfc"
                k_steps = int(args.cfc_train_h)
                y0 = batch["y0"].to(device)
                initial_logits = cfc_state["initial_logits"]
                initial_hidden = cfc_state["initial_hidden"]
                sample_weights = cfc_state["sample_weight"]
                self_stats: Dict[str, float] = {}
                plan = {
                    "final_ce_weight": float(args.cfc_final_ce_weight),
                    "deep_ce_weight": float(args.cfc_deep_ce_weight),
                    "deep_step_weights": late_power_weights(k_steps, 1.0, 0.0),
                    "improvement_ce_weight": 0.05,
                    "improvement_step_weights": late_power_weights(max(k_steps - 1, 1), 1.0, 0.0),
                }
            else:
                mode = _base_mode(args, update_step, rng)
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
                    return_history=True,
                    initial_hidden=initial_hidden,
                    initial_logits=initial_logits,
                )
                logits = out["logits"]
                history = out["logits_history"]
                loss_final = _weighted_open_ce(logits, labels, open_mask, sample_weights)
                loss = float(plan["final_ce_weight"]) * loss_final

                loss_deep = logits.new_tensor(0.0)
                if float(plan["deep_ce_weight"]) > 0:
                    weights = plan["deep_step_weights"] or [1.0 / history.shape[1]] * history.shape[1]
                    for t, weight in enumerate(weights):
                        if t < history.shape[1] and weight > 0:
                            loss_deep = loss_deep + float(weight) * _weighted_open_ce(
                                history[:, t], labels, open_mask, sample_weights
                            )
                    loss = loss + float(plan["deep_ce_weight"]) * loss_deep

                loss_improve = logits.new_tensor(0.0)
                if float(plan["improvement_ce_weight"]) > 0 and history.shape[1] > 1:
                    ce_steps = [per_sample_open_ce(history[:, t], labels, open_mask) for t in range(history.shape[1])]
                    weights = plan["improvement_step_weights"] or [1.0 / (history.shape[1] - 1)] * (history.shape[1] - 1)
                    for t in range(1, history.shape[1]):
                        weight = weights[t - 1] if t - 1 < len(weights) else 0.0
                        if weight > 0:
                            violation = F.relu(ce_steps[t] - ce_steps[t - 1] + float(args.improvement_margin))
                            loss_improve = loss_improve + float(weight) * _weighted_mean(violation, sample_weights)
                    loss = loss + float(plan["improvement_ce_weight"]) * loss_improve

                loss_teacher = logits.new_tensor(0.0)
                teacher_weight = effective_teacher_weight(args, update_step)
                if mode != "cfc" and teacher_weight > 0 and teacher_enabled_for_mode(args, mode):
                    tplan = teacher_plan_for_mode(args, mode, k_steps)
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

                topo = maze_soft_path_losses(logits, labels, open_mask, start, goal, wall)
                loss = loss + float(args.dice_weight) * topo["dice_loss"]
                loss = loss + float(args.length_density_weight) * topo["length_loss"]
                loss = loss + float(args.degree_weight) * topo["degree_loss"]
                loss = loss + float(args.endpoint_weight) * topo["endpoint_loss"]
                loss = loss + float(args.edge_weight) * topo["edge_loss"]
                loss = loss + float(args.branch_weight) * topo["branch_loss"]
                loss = loss + float(args.dead_weight) * topo["dead_loss"]
                loss = loss + float(args.wall_weight) * topo["wall_loss"]

                loss_topology_deep = logits.new_tensor(0.0)
                if float(args.topology_deep_weight) > 0:
                    deep_weights = late_power_weights(history.shape[1], gamma=1.0, start_frac=0.5)
                    for t, weight in enumerate(deep_weights):
                        if weight > 0:
                            td = maze_soft_path_losses(history[:, t], labels, open_mask, start, goal, wall)
                            loss_topology_deep = loss_topology_deep + float(weight) * td["topo_loss_unweighted"]
                    loss = loss + float(args.topology_deep_weight) * loss_topology_deep

                loss_length_head = logits.new_tensor(0.0)
                if float(args.length_head_weight) > 0 and out.get("length_ratio_logit") is not None:
                    target_ratio = ((labels.float() * open_mask.float()).sum(dim=-1)
                                    / open_mask.float().sum(dim=-1).clamp_min(1.0)).clamp(0.0, 1.0)
                    pred_ratio = out["length_ratio_logit"].float().sigmoid()
                    per_sample_length = (pred_ratio - target_ratio).pow(2)
                    loss_length_head = _weighted_mean(per_sample_length, sample_weights)
                    loss = loss + float(args.length_head_weight) * loss_length_head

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
                loss = loss + float(args.topk_boundary_weight) * loss_rank

                loss_cfc = logits.new_tensor(0.0)
                cfc_train_defect = logits.new_tensor(0.0)
                if mode == "cfc":
                    e_after = cfc_energy_per_sample(
                        logits, labels, wall, start, goal, open_mask,
                        rank_weight=float(args.cfc_rank_energy_weight),
                    )
                    defect = contraction_defect(
                        cfc_state["energy_before"],
                        e_after,
                        h=k_steps,
                        rho=float(args.cfc_rho),
                        floor=float(args.cfc_energy_floor),
                    )
                    cfc_train_defect = _weighted_mean(defect, sample_weights)
                    loss_cfc = _weighted_mean(F.relu(defect - float(args.cfc_gamma)).pow(2), sample_weights)
                    loss = loss + float(args.cfc_defect_weight) * loss_cfc

                (loss / float(args.grad_accum)).backward()

            values = {
                "loss": float(loss.detach().cpu()),
                "loss_final_ce": float(loss_final.detach().cpu()),
                "loss_deep_ce": float(loss_deep.detach().cpu()),
                "loss_improvement_ce": float(loss_improve.detach().cpu()),
                "loss_teacher_kl": float(loss_teacher.detach().cpu()),
                "loss_dice": float(topo["dice_loss"].detach().cpu()),
                "loss_length_density": float(topo["length_loss"].detach().cpu()),
                "loss_degree": float(topo["degree_loss"].detach().cpu()),
                "loss_endpoint": float(topo["endpoint_loss"].detach().cpu()),
                "loss_edge": float(topo["edge_loss"].detach().cpu()),
                "loss_branch": float(topo["branch_loss"].detach().cpu()),
                "loss_dead": float(topo["dead_loss"].detach().cpu()),
                "loss_topology_deep": float(loss_topology_deep.detach().cpu()),
                "loss_length_head": float(loss_length_head.detach().cpu()),
                "loss_topk_boundary": float(loss_rank.detach().cpu()),
                "loss_cfc_defect": float(loss_cfc.detach().cpu()),
                "cfc_train_defect_mean": float(cfc_train_defect.detach().cpu()),
                "state_open_path_prob": float(out.get("state_open_path_prob", 0.0)),
                "mode_clean_fraction": float(mode == "clean"),
                "mode_corrupt_fraction": float(mode == "corrupt"),
                "mode_self_fraction": float(mode == "self"),
                "mode_cfc_fraction": float(mode == "cfc"),
                "cfc_probability_active": float(cfc_prob),
            }
            if mode == "cfc":
                values.update({
                    "cfc_selected_t_mean": float(cfc_state["selected_times"].mean().item()),
                    "cfc_selected_defect_mean": float(cfc_state["selected_defect"].mean().item()),
                    "cfc_selected_residual_mean": float((cfc_state["sample_weight"] > 0).float().mean().item()),
                    "cfc_probe_exact_rate": float(cfc_state["probe_exact_rate"]),
                })
            values.update({key: float(value) for key, value in self_stats.items()})
            for key, value in values.items():
                running[key] = running.get(key, 0.0) + value
                running_count[key] = running_count.get(key, 0) + 1

        adapter_norm = float(torch.nn.utils.clip_grad_norm_(adapter_params, float(args.adapter_max_grad_norm)).item()) if adapter_params else 0.0
        lora_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, float(args.lora_max_grad_norm)).item()) if lora_params else 0.0
        optimizer.step()
        scheduler.step()
        update_step += 1
        global_step = resume_step + update_step

        if update_step % int(args.logging_steps) == 0:
            payload: Dict[str, Any] = {
                "step": global_step,
                "finetune_step": update_step,
                "lr_adapter": optimizer.param_groups[0]["lr"],
                "lr_lora": optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else 0.0,
                "adapter_grad_norm": adapter_norm,
                "lora_grad_norm": lora_norm,
            }
            for key, value in running.items():
                payload[key] = value / max(running_count.get(key, 1), 1)
            print(json.dumps(compact_log(payload), ensure_ascii=False))
            _write_jsonl(metrics_path, payload)
            running.clear()
            running_count.clear()

        if update_step % int(args.eval_steps) == 0 or update_step == int(args.max_steps):
            dev = evaluate(args, model, val_loader, device, eval_ks)
            payload = {"step": global_step, "finetune_step": update_step, "split": "dev", **dev}
            print(json.dumps(compact_log(payload), ensure_ascii=False))
            _write_jsonl(metrics_path, payload)
            selected_k = int(args.best_eval_k)
            exact_score = dev.get(f"eval_k{selected_k}_exact_selection_score", -1e9)
            valid_score = dev.get(f"eval_k{selected_k}_valid_selection_score", -1e9)
            if bool(args.save_best) and exact_score > best_exact_score:
                best_exact_score = exact_score
                _save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir, "best-exact")
                event = {"step": global_step, "event": "save_best_exact", "k": selected_k, "score": exact_score}
                print(json.dumps(compact_log(event))); _write_jsonl(metrics_path, event)
            if bool(args.save_best) and valid_score > best_valid_score:
                best_valid_score = valid_score
                _save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir, "best-valid")
                event = {"step": global_step, "event": "save_best_valid", "k": selected_k, "score": valid_score}
                print(json.dumps(compact_log(event))); _write_jsonl(metrics_path, event)
            if bool(args.eval_test) and test_loader is not None:
                test = evaluate(args, model, test_loader, device, eval_ks)
                payload = {"step": global_step, "finetune_step": update_step, "split": "test", **test}
                print(json.dumps(compact_log(payload), ensure_ascii=False))
                _write_jsonl(metrics_path, payload)

        if update_step % int(args.save_steps) == 0:
            _save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir, str(global_step))

    _save_checkpoint(model, optimizer, scheduler, args, resume_step + update_step, args.output_dir, "last")


if __name__ == "__main__":
    main()
