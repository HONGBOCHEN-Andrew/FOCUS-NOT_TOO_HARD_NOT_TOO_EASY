from __future__ import annotations
from review_logging import compact_log

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from table2_baselines.numerics import (
    GradientGroup, LossFiniteAccumulator, clip_grad_groups_,
    validate_finite_training_state,
)
import torch.nn.functional as F
from torch.utils.data import DataLoader
from table2_baselines.performance import (
    RollingInputHash, execution_audit, pack_host_scalars, reference_execution,
    update_json_audit,
)

from deterministic_rng import python_rng, seed_global_torch, stable_seed, torch_generator
from experiment_fingerprint import canonical_args_fingerprint, write_initialization_fingerprint
from reset_replay_memory import prepare_replay_state, record_first_replay_event
from focus_selection import (
    SelectionAudit, enabled as selector_experiment_enabled, selector_mode,
    selection_packet, validate_selector_contract,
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


MAZE_MATCHED_VARIANTS = ("fixed", "random", "energy_hard", "frontier_only", "cfc")


def _host_diagnostic_scalars(values: Dict[str, Any], reference: bool) -> Dict[str, float]:
    """Materialize telemetry at its original boundary without changing reductions."""
    if reference:
        return {
            key: float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
            for key, value in values.items()
        }
    return pack_host_scalars(values)


def _matched_variant_policy(variant: str) -> Tuple[str, str, bool]:
    """Resolve the single experimental axis for the matched Maze study.

    Returns ``(selection_mode, fixed_control_mode, defect_regularizer_enabled)``.
    Every other training component remains on the shared Full-CFC-v3 path.
    """
    policies = {
        "fixed": ("cfc", "true_fixed", False),
        "random": ("random", "none", False),
        "energy_hard": ("energy_hard", "none", False),
        "frontier_only": ("cfc", "none", False),
        "cfc": ("cfc", "none", True),
    }
    key = str(variant).strip().lower()
    if key not in policies:
        raise ValueError(
            f"unsupported matched_variant={variant!r}; expected one of {MAZE_MATCHED_VARIANTS}"
        )
    return policies[key]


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


def _select_cfc_candidate_baseline(
    mode: str,
    defect_tensor: torch.Tensor,
    energy_tensor: torch.Tensor,
    eligible_tensor: torch.Tensor,
    residual_tensor: torch.Tensor,
    gamma: float,
    residual_bonus: float,
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select from one shared candidate pool without outside-only bias.

    The original Maze helper discarded all inside candidates whenever any
    positive-defect candidate existed.  That is not the paper's nearest-frontier
    rule and can choose a far, unrepairable state over a near-inside state.
    """
    mode = str(mode).strip().lower()
    _, batch = eligible_tensor.shape
    selected = torch.zeros((batch,), dtype=torch.long, device=eligible_tensor.device)
    valid = eligible_tensor.any(dim=0)
    chooser = rng if rng is not None else random
    for b in range(batch):
        inds = torch.nonzero(eligible_tensor[:, b], as_tuple=False).flatten()
        if inds.numel() == 0:
            continue
        if mode == "cfc":
            cost = (
                (defect_tensor.index_select(0, inds)[:, b] - float(gamma)).abs()
                - float(residual_bonus) * residual_tensor.index_select(0, inds)[:, b]
            )
            selected[b] = inds[int(cost.argmin().item())]
        elif mode == "energy_hard":
            values = energy_tensor.index_select(0, inds)[:, b]
            selected[b] = inds[int(values.argmax().item())]
        elif mode == "random":
            selected[b] = inds[chooser.randrange(int(inds.numel()))]
        else:
            raise ValueError(f"unsupported cfc_selection_mode={mode}")
    return selected, valid


def _auxiliary_decision(
    requested: bool,
    fixed_control_mode: str,
    cfc_enabled: bool,
    cfc_state: Optional[Dict[str, Any]],
) -> Tuple[bool, bool, bool, bool]:
    """Return (auxiliary, true_fixed, cfc_gated_fixed, selected_curator)."""
    has_selected = bool(cfc_state is not None and cfc_state.get("has_selected", False))
    true_fixed = bool(requested and fixed_control_mode == "true_fixed")
    cfc_gated = bool(requested and fixed_control_mode == "cfc_gated" and has_selected)
    selected = bool(requested and fixed_control_mode == "none" and cfc_enabled and has_selected)
    return bool(true_fixed or cfc_gated or selected), true_fixed, cfc_gated, selected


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


def _fixed_aux_source(args, rng: random.Random) -> str:
    """Draw the Fixed arm's source from the frozen, schedule-independent mix."""
    choices = (
        ("clean", float(args.start_clean_prob)),
        ("corrupt", float(args.start_corrupt_prob)),
        ("self", float(args.start_self_prob)),
    )
    total = sum(max(weight, 0.0) for _, weight in choices)
    if total <= 0.0:
        raise ValueError("fixed auxiliary source probabilities must sum to a positive value")
    value = rng.random() * total
    cumulative = 0.0
    for mode, weight in choices:
        cumulative += max(weight, 0.0)
        if value <= cumulative:
            return mode
    return choices[-1][0]


def _call_with_isolated_python_rng(
    rng: random.Random,
    function: Callable[..., Any],
    *args,
    **kwargs,
) -> Any:
    """Run a legacy global-random helper without perturbing shared RNG state."""
    shared_state = random.getstate()
    random.setstate(rng.getstate())
    try:
        return function(*args, **kwargs)
    finally:
        random.setstate(shared_state)


def _teacher_mode_for_update(state_mode: str, auxiliary_update: bool) -> Optional[str]:
    """Teacher trajectories supervise only the shared, time-aligned base branch."""
    return None if bool(auxiliary_update) else str(state_mode)


def _effective_cfc_dynamics_weights(args) -> Tuple[float, float]:
    """Enable the contraction package only for the full CFC matched arm."""
    _, _, defect_enabled = _matched_variant_policy(args.matched_variant)
    if not defect_enabled:
        return 0.0, 0.0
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


def _weighted_mean(values: torch.Tensor, weights: Optional[torch.Tensor]) -> torch.Tensor:
    if weights is None:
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


def _verify_auxiliary_gradient_contract(
    loss: torch.Tensor,
    model: torch.nn.Module,
) -> Dict[str, float]:
    """Check gradients from this auxiliary objective, independent of ``.grad``.

    This smoke-only check uses ``autograd.grad`` on the current realized
    process-state loss. It therefore cannot be satisfied by gradients accumulated
    by an earlier base/clean microbatch.
    """
    recurrent_tokens = (
        "symbol_embed",
        "input_proj",
        "state_inject",
        "blocks.",
        "local_blocks.",
        "delta_head",
    )
    task_memory_tokens = (
        "memory_proj",
        "cell_queries",
        "pos_embed",
        "cell_cross_attn",
        "cell_norm",
    )
    grouped: Dict[str, List[torch.nn.Parameter]] = {
        "recurrent": [],
        "task_memory": [],
        "lora": [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lower = name.lower()
        if "lora_" in lower:
            grouped["lora"].append(parameter)
        elif any(token in lower for token in task_memory_tokens):
            grouped["task_memory"].append(parameter)
        elif any(token in lower for token in recurrent_tokens):
            grouped["recurrent"].append(parameter)

    missing = [name for name, params in grouped.items() if not params]
    if missing:
        raise RuntimeError(f"auxiliary gradient contract found no parameters for groups: {missing}")

    ordered: List[torch.nn.Parameter] = []
    slices: Dict[str, Tuple[int, int]] = {}
    for name in ("recurrent", "task_memory", "lora"):
        start = len(ordered)
        ordered.extend(grouped[name])
        slices[name] = (start, len(ordered))
    gradients = torch.autograd.grad(
        loss,
        ordered,
        retain_graph=True,
        allow_unused=True,
    )
    norms: Dict[str, float] = {}
    for name, (start, end) in slices.items():
        squared_norm = 0.0
        used = 0
        for gradient in gradients[start:end]:
            if gradient is None:
                continue
            finite = torch.isfinite(gradient).all()
            if not bool(finite.item()):
                raise RuntimeError(f"non-finite {name} gradient from auxiliary loss")
            squared_norm += float(gradient.detach().float().pow(2).sum().cpu())
            used += 1
        norm = math.sqrt(squared_norm)
        if used == 0 or not math.isfinite(norm) or norm <= 0.0:
            raise RuntimeError(
                f"zero or missing {name} gradient from auxiliary loss: used={used}, norm={norm}"
            )
        norms[name] = norm
    return norms


def _load_qwen_and_lora(args):
    # Heavy training dependencies are imported lazily so mathematical/unit tests can
    # import the CFC helpers in a lightweight environment.
    from .train_qtrm_maze import maybe_apply_lora, maybe_build_qwen
    tokenizer, qwen = maybe_build_qwen(
        args.model_name,
        gradient_checkpointing=bool(
            getattr(args, "gradient_checkpointing_effective", args.gradient_checkpointing)
        ),
    )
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


def _detach_context(context: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: (value.detach() if torch.is_tensor(value) else value)
        for key, value in context.items()
    }


def _batch_bool(mask: torch.Tensor, batch: int, device: torch.device) -> torch.Tensor:
    value = mask.to(device=device).bool()
    if value.ndim == 1:
        return value.unsqueeze(0).expand(batch, -1)
    if value.ndim == 2 and value.shape[0] == 1 and batch != 1:
        return value.expand(batch, -1)
    return value


def _per_sample_canonical_energy(
    model: QwenConditionedMazeTRMCFCV5,
    hidden: torch.Tensor,
    cell_ctx: torch.Tensor,
    batch: Dict[str, Any],
    device: torch.device,
    args,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Energy aligned with the canonical-parent decoder used for formal accuracy."""
    heads = model.canonical_heads_from_hidden(hidden, cell_ctx)
    parent_logits = heads.get("canonical_parent_logits")
    distance_pred = heads.get("canonical_distance_pred")
    B = hidden.shape[0]
    if (
        parent_logits is None
        or distance_pred is None
        or "canonical_parent" not in batch
        or "canonical_distance" not in batch
        or "canonical_reachable" not in batch
    ):
        return hidden.new_zeros((B,), dtype=torch.float32), parent_logits, distance_pred

    parent_target = batch["canonical_parent"].to(device).long()
    distance_target = batch["canonical_distance"].to(device).float()
    reachable = _batch_bool(batch["canonical_reachable"], B, device)
    path = batch["path_labels"].to(device).long() == 1
    start = _batch_bool(batch["start_mask"], B, device)

    ce = F.cross_entropy(
        parent_logits.float().reshape(-1, parent_logits.shape[-1]),
        parent_target.reshape(-1),
        reduction="none",
    ).view_as(parent_target)
    reachf = reachable.float()
    parent = (ce * reachf).sum(dim=-1) / reachf.sum(dim=-1).clamp_min(1.0)
    path_mask = (reachable & path & ~start).float()
    parent_path = (ce * path_mask).sum(dim=-1) / path_mask.sum(dim=-1).clamp_min(1.0)

    target_norm = (distance_target / float(args.canonical_distance_max)).clamp_min(0.0)
    dist = F.smooth_l1_loss(distance_pred.float(), target_norm, reduction="none", beta=0.02)
    distance = (dist * reachf).sum(dim=-1) / reachf.sum(dim=-1).clamp_min(1.0)
    energy = (
        float(args.cfc_canonical_parent_energy_weight) * parent
        + float(args.cfc_canonical_path_parent_energy_weight) * parent_path
        + float(args.cfc_canonical_distance_energy_weight) * distance
    )
    return energy, parent_logits, distance_pred


def _decode_probe_state(
    args,
    model: QwenConditionedMazeTRMCFCV5,
    logits: torch.Tensor,
    hidden: torch.Tensor,
    context: Dict[str, Any],
    batch: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode a candidate with the same decoder family used by formal evaluation."""
    requested = str(args.cfc_selection_decoder).strip().lower()
    decoder = str(args.decode_mode).strip().lower() if requested == "formal" else requested
    if abs(float(args.cfc_canonical_energy_weight)) <= 1e-12:
        heads = model.canonical_heads_from_hidden(hidden, context["cell_ctx"])
        parent_logits = heads.get("canonical_parent_logits")
        distance_pred = heads.get("canonical_distance_pred")
        canonical_energy = hidden.new_zeros((hidden.shape[0],), dtype=torch.float32)
    else:
        canonical_energy, parent_logits, distance_pred = _per_sample_canonical_energy(
            model=model,
            hidden=hidden,
            cell_ctx=context["cell_ctx"],
            batch=batch,
            device=device,
            args=args,
        )
    wall = batch["wall_mask"].to(device)
    start = batch["start_mask"].to(device)
    goal = batch["goal_mask"].to(device)
    open_mask = batch["open_mask"].to(device)
    if decoder == "canonical_parent":
        if parent_logits is None or distance_pred is None:
            raise RuntimeError(
                "Full CFC v3 requires canonical-parent heads for frontier selection; "
                "refusing to fall back to threshold decoding."
            )
        pred = canonical_parent_decode(
            parent_logits,
            distance_pred,
            wall,
            start,
            goal,
            parent_weight=float(args.canonical_decode_parent_weight),
            distance_weight=float(args.canonical_decode_distance_weight),
            max_distance=float(args.canonical_distance_max),
            max_steps=int(args.canonical_decode_max_steps),
            tie_order=str(args.canonical_order),
        )
    elif decoder in {"length_topk", "hybrid"} and context.get("length_ratio_logit") is not None:
        pred = length_topk_decode(
            logits,
            open_mask,
            start,
            goal,
            wall,
            context.get("length_ratio_logit"),
            length_residual_logits=context.get("length_residual_logits"),
            residual_radius=int(args.length_residual_radius),
            length_scale=float(args.decode_length_scale),
            enforce_grid_parity=bool(args.decode_grid_parity),
        )
    else:
        probs = logits.float().softmax(dim=-1)[..., 1]
        pred = (probs >= float(args.decode_threshold)).long()
        pred[start.bool()] = 1
        pred[goal.bool()] = 1
        pred[wall.bool()] = 0
    return pred, canonical_energy


@torch.no_grad()
def _trajectory_cfc_start(
    args,
    model: QwenConditionedMazeTRMCFCV5,
    batch: Dict[str, Any],
    device: torch.device,
    selection_rng: Optional[random.Random] = None,
    probe_context: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Probe one deterministic clean trajectory and select a formal-decoder frontier.

    The returned context is the exact detached context used to create the saved
    recurrent state.  Auxiliary training must resume with this same context;
    recomputing task memory in train mode would pair ``u_t`` with a different
    memory and invalidate the finite-horizon defect.
    """
    was_training = model.training
    model.eval()
    labels = batch["path_labels"].to(device)
    wall = batch["wall_mask"].to(device)
    start_mask = batch["start_mask"].to(device)
    goal = batch["goal_mask"].to(device)
    open_mask = batch["open_mask"].to(device)
    y0 = batch["y0"].to(device)

    candidate_steps = _parse_ints(args.cfc_candidate_steps) or [2, 4, 8, 12, 16]
    candidate_steps = [t for t in candidate_steps if t >= 0]
    defect_h = max(int(args.cfc_defect_h), 1)
    probe_k = max(int(args.cfc_probe_k), max(candidate_steps) + defect_h)
    capture_steps = sorted(set([0] + candidate_steps + [t + defect_h for t in candidate_steps] + [probe_k]))

    if probe_context is None:
        context = _detach_context(
            model.encode_context(
                batch["input_ids"].to(device), batch["attention_mask"].to(device), y0.shape[1]
            )
        )
    else:
        # ``probe_context`` may carry an autograd graph owned by the caller.
        # The probe receives an exact detached view; the caller retains the same
        # numerical context for the gradient-tracked auxiliary window.
        context = _detach_context(probe_context)
    probe = model.forward_from_context(
        context,
        y0,
        wall,
        start_mask,
        goal,
        open_mask,
        k_steps=probe_k,
        return_history=False,
        capture_hidden_steps=capture_steps,
    )
    trajectory = probe["trajectory_logits"]

    defects: List[torch.Tensor] = []
    energies: List[torch.Tensor] = []
    after_energies: List[torch.Tensor] = []
    residuals: List[torch.Tensor] = []
    strict_eligibilities: List[torch.Tensor] = []
    unresolved_eligibilities: List[torch.Tensor] = []
    f1_values: List[torch.Tensor] = []
    length_errors: List[torch.Tensor] = []
    degree_errors: List[torch.Tensor] = []
    component_counts: List[torch.Tensor] = []
    unreachable_fractions: List[torch.Tensor] = []
    goal_connected_values: List[torch.Tensor] = []
    usable_steps: List[int] = []

    for t in candidate_steps:
        if (
            t + defect_h >= trajectory.shape[1]
            or t not in probe["hidden_captures"]
            or t + defect_h not in probe["hidden_captures"]
        ):
            continue
        before = trajectory[:, t]
        after = trajectory[:, t + defect_h]
        hidden_before = probe["hidden_captures"][t]
        hidden_after = probe["hidden_captures"][t + defect_h]

        path_e0 = cfc_energy_per_sample(
            before, labels, wall, start_mask, goal, open_mask,
            rank_weight=float(args.cfc_rank_energy_weight),
            decoder_weight=float(args.cfc_decoder_energy_weight),
        )
        path_e1 = cfc_energy_per_sample(
            after, labels, wall, start_mask, goal, open_mask,
            rank_weight=float(args.cfc_rank_energy_weight),
            decoder_weight=float(args.cfc_decoder_energy_weight),
        )
        pred0, canonical_e0 = _decode_probe_state(
            args, model, before, hidden_before, context, batch, device
        )
        pred1, canonical_e1 = _decode_probe_state(
            args, model, after, hidden_after, context, batch, device
        )
        e0 = path_e0 + float(args.cfc_canonical_energy_weight) * canonical_e0
        e1 = path_e1 + float(args.cfc_canonical_energy_weight) * canonical_e1

        s0 = per_sample_hard_decode_stats(pred0, labels, open_mask, start_mask, goal)
        s1 = per_sample_hard_decode_stats(pred1, labels, open_mask, start_mask, goal)
        residual = torch.maximum(s0["wrong_fraction"], s1["wrong_fraction"])
        components0 = per_sample_hard_component_stats(pred0, start_mask, goal, wall)
        unstable_exact = (s0["exact"] > 0.5) & (s1["exact"] < 0.5)
        unresolved = (s0["exact"] < 0.5) | unstable_exact
        strict = (
            unresolved
            & (s0["f1"] >= float(args.cfc_min_f1))
            & (s0["wrong_fraction"] <= float(args.cfc_max_wrong_fraction))
            & (s0["length_rel_error"] <= float(args.cfc_max_length_rel_error))
            & (s0["degree_violation_rate"] <= float(args.cfc_max_degree_violation))
            & (components0["component_count"] <= float(args.cfc_max_components))
            & (components0["unreachable_fraction"] <= float(args.cfc_max_unreachable_fraction))
        )

        usable_steps.append(t)
        energies.append(e0)
        after_energies.append(e1)
        residuals.append(residual)
        strict_eligibilities.append(strict)
        unresolved_eligibilities.append(unresolved)
        f1_values.append(s0["f1"])
        length_errors.append(s0["length_rel_error"])
        degree_errors.append(s0["degree_violation_rate"])
        component_counts.append(components0["component_count"])
        unreachable_fractions.append(components0["unreachable_fraction"])
        goal_connected_values.append(components0["goal_connected"])
        defects.append(
            contraction_defect(
                e0, e1, h=defect_h,
                rho=float(args.cfc_rho), floor=float(args.cfc_energy_floor),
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
    strict_tensor = torch.stack(strict_eligibilities, dim=0)
    unresolved_tensor = torch.stack(unresolved_eligibilities, dim=0)
    pool_policy = str(args.cfc_candidate_pool_policy).strip().lower()
    if pool_policy == "strict":
        eligible_tensor = strict_tensor
    elif pool_policy == "all_unresolved":
        eligible_tensor = unresolved_tensor
    elif pool_policy == "strict_or_unresolved":
        eligible_tensor = strict_tensor.clone()
        missing = ~strict_tensor.any(dim=0)
        eligible_tensor[:, missing] = unresolved_tensor[:, missing]
    elif pool_policy == "all_states":
        eligible_tensor = torch.ones_like(strict_tensor, dtype=torch.bool)
    else:
        raise ValueError(f"unsupported cfc_candidate_pool_policy={args.cfc_candidate_pool_policy!r}")

    f1_tensor = torch.stack(f1_values, dim=0)
    length_tensor = torch.stack(length_errors, dim=0)
    degree_tensor = torch.stack(degree_errors, dim=0)
    component_tensor = torch.stack(component_counts, dim=0)
    unreachable_tensor = torch.stack(unreachable_fractions, dim=0)
    goal_connected_tensor = torch.stack(goal_connected_values, dim=0)
    matched_selection_mode, _, _ = _matched_variant_policy(args.matched_variant)
    matched_selection_mode = selector_mode(args, "maze", matched_selection_mode)
    selected_local, valid_sample = _select_cfc_candidate_baseline(
        matched_selection_mode,
        defect_tensor,
        energy_tensor,
        eligible_tensor,
        residual_tensor,
        gamma=float(args.cfc_gamma),
        residual_bonus=float(args.cfc_residual_bonus),
        rng=selection_rng,
    )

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
    sample_weight = sample_weight.clamp(0.0, float(args.cfc_sample_weight_cap))
    if str(args.cfc_sample_weight_normalization).strip().lower() == "batch_mean" and float(sample_weight.sum().item()) > 0:
        sample_weight = sample_weight / (
            sample_weight.sum() / validf.sum().clamp_min(1.0)
        ).clamp_min(1e-6)

    final_pred, _ = _decode_probe_state(
        args, model, trajectory[:, -1], probe["final_hidden"], context, batch, device
    )
    final_stats = per_sample_hard_decode_stats(final_pred, labels, open_mask, start_mask, goal)

    if was_training:
        model.train()
    selection_evidence = None
    if selector_experiment_enabled(args):
        selection_evidence = selection_packet(
            selector=args.focus_selector, times=usable_steps, eligible=eligible_tensor.T,
            selected=selected_local, energy=energy_tensor.T, defects=defect_tensor.T,
            probe_k=probe_k, h=defect_h,
        )
    return {
        "selection_evidence": selection_evidence,
        "has_selected": bool(valid_sample.any().item()),
        "initial_logits": torch.stack(selected_logits, dim=0),
        "initial_hidden": torch.stack(selected_hidden, dim=0),
        "clean_initial_hidden": probe["hidden_captures"][0].detach(),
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
        "probe_final_exact": final_stats["exact"].detach(),
        "eligible_rate": float(eligible_tensor.float().mean().item()),
        "strict_eligible_rate": float(strict_tensor.float().mean().item()),
        "fallback_to_unresolved_rate": float((~strict_tensor.any(dim=0) & unresolved_tensor.any(dim=0)).float().mean().item()),
        "frontier_positive_rate": float((torch.stack(selected_defect) >= float(args.cfc_gamma)).float().mean().item()),
        "selection_mode_cfc": float(matched_selection_mode == "cfc"),
        "selection_mode_energy_hard": float(matched_selection_mode == "energy_hard"),
        "selection_mode_random": float(matched_selection_mode == "random"),
        "candidate_times": torch.tensor(usable_steps, device=device, dtype=torch.long),
        "candidate_logits": torch.stack([trajectory[:, t].detach() for t in usable_steps], dim=1),
        "candidate_hidden": torch.stack([probe["hidden_captures"][t].detach() for t in usable_steps], dim=1),
        "probe_context": context,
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
    if mode == "canonical_parent":
        if canonical_parent_logits is None or canonical_distance_pred is None:
            if bool(getattr(args, "formal_matched_run", False)):
                raise RuntimeError(
                    "formal matched canonical-parent decoding requires both canonical heads; "
                    "refusing to fall back to threshold decoding"
                )
        else:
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


def _canonical_zero_step_state(
    model: QwenConditionedMazeTRMCFCV5,
    context: Dict[str, torch.Tensor],
    y0: torch.Tensor,
    wall: torch.Tensor,
    start: torch.Tensor,
    goal: torch.Tensor,
    open_mask: torch.Tensor,
    *,
    reference: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exactly the recurrent core's initial state, without a recurrent step.

    Keep this initialization aligned with CFC-v4 ``forward_from_context``.
    Calling that method with k_steps=0 is not equivalent: its legacy loop runs
    at least once.  K=0 canonical decoding uses the learned heads on the initial
    hidden state, not a threshold fallback or the hidden state after one step.
    """
    from .maze_utils import hard_force_fixed_logits

    cell_ctx = context["cell_ctx"]
    wall = wall.to(cell_ctx.device).bool()
    start = start.to(cell_ctx.device).bool()
    goal = goal.to(cell_ctx.device).bool()
    open_mask = open_mask.to(cell_ctx.device).bool()
    logits = y0.clamp_min(1e-6).log().to(cell_ctx.device, dtype=cell_ctx.dtype)
    logits = hard_force_fixed_logits(logits, wall, start, goal)
    if model.config.center_logits:
        logits = logits - logits.mean(dim=-1, keepdim=True)
        logits = hard_force_fixed_logits(logits, wall, start, goal)
    metadata = (
        None if reference
        else model._feature_metadata(logits, wall, start, goal, open_mask)
    )
    hidden = model._make_symbol_state(
        cell_ctx, logits.softmax(-1), wall, start, goal, open_mask, metadata
    )
    return logits, hidden.detach()


@torch.no_grad()
def evaluate(
    args,
    model: QwenConditionedMazeTRMCFCV5,
    loader: DataLoader,
    device: torch.device,
    eval_ks: Sequence[int],
) -> Dict[str, float]:
    model.eval()
    reference = reference_execution()
    max_k = max(eval_ks) if eval_ks else 0
    sums: Dict[str, float] = {}
    count = 0
    canonical_zero = 0 in eval_ks and str(args.decode_mode).lower() == "canonical_parent"
    capture_steps = sorted(
        {int(k) for k in eval_ks if int(k) > 0} | ({0} if canonical_zero else set())
    )
    for batch in loader:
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
        elif canonical_zero:
            context = model.encode_context(
                batch["input_ids"].to(device), batch["attention_mask"].to(device), y0.shape[1]
            )
            initial_logits, initial_hidden = _canonical_zero_step_state(
                model, context, y0, wall, start_mask, goal, open_mask,
                reference=reference,
            )
            out = {"hidden_captures": {0: initial_hidden}}
            trajectory = initial_logits.unsqueeze(1)
            length_logit = None
            length_residual_logits = None
        else:
            context = None
            out = None
            trajectory = y0.clamp_min(1e-6).log().unsqueeze(1)
            length_logit = None
            length_residual_logits = None

        # Keep Python metric accumulation in the original k/sample order. Only
        # the device-to-host boundary changes: one copy per prediction batch and
        # one packed copy for CE/count diagnostics per input batch.
        batch_scalar_sums: List[Tuple[str, torch.Tensor]] = []
        for k in eval_ks:
            logits = trajectory[:, k] if k < trajectory.shape[1] else trajectory[:, -1]
            parent_logits = None
            distance_pred = None
            if (k > 0 or canonical_zero) and out is not None and context is not None:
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
            if reference:
                sums[prefix + "ce"] = sums.get(prefix + "ce", 0.0) + float(ce.sum().item())
            else:
                sums.setdefault(prefix + "ce", 0.0)
                batch_scalar_sums.append((prefix + "ce", ce.sum()))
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
                count_error = (pred_count - target_count).abs().sum()
                if reference:
                    sums[prefix + "length_count_mae"] = sums.get(prefix + "length_count_mae", 0.0) + float(count_error.item())
                else:
                    sums.setdefault(prefix + "length_count_mae", 0.0)
                    batch_scalar_sums.append((prefix + "length_count_mae", count_error))

            pred_host = pred if reference else pred.cpu()
            for b in range(batch_size):
                metrics = evaluate_predicted_path(batch["questions"][b], batch["answers"][b], pred_host[b].cpu() if reference else pred_host[b])
                for key, value in metrics.items():
                    sums[prefix + key] = sums.get(prefix + key, 0.0) + float(value)

            # Decoder-specific diagnostics. Checkpoint selection still uses the fixed
            # --decode_mode chosen on dev, never a per-example oracle.
            if k > 0 and length_logit is not None:
                if not reference and str(args.decode_mode).lower() in {"length_topk", "hybrid"}:
                    length_pred = pred_host
                else:
                    length_pred = _decode(
                        args, logits, open_mask, start_mask, goal, wall,
                        length_logit, length_residual_logits, None, None,
                        mode_override="length_topk",
                    )
                    if not reference:
                        length_pred = length_pred.cpu()
                for b in range(batch_size):
                    metrics = evaluate_predicted_path(batch["questions"][b], batch["answers"][b], length_pred[b].cpu() if reference else length_pred[b])
                    for key in ("exact", "valid_path", "optimal_path", "path_f1", "topology_violations"):
                        sums[prefix + "length_" + key] = sums.get(prefix + "length_" + key, 0.0) + float(metrics[key])
            if k > 0 and parent_logits is not None and distance_pred is not None:
                if not reference and str(args.decode_mode).lower() == "canonical_parent":
                    parent_pred = pred_host
                else:
                    parent_pred = _decode(
                        args, logits, open_mask, start_mask, goal, wall,
                        length_logit, length_residual_logits, parent_logits, distance_pred,
                        mode_override="canonical_parent",
                    )
                    if not reference:
                        parent_pred = parent_pred.cpu()
                for b in range(batch_size):
                    metrics = evaluate_predicted_path(batch["questions"][b], batch["answers"][b], parent_pred[b].cpu() if reference else parent_pred[b])
                    for key in ("exact", "valid_path", "optimal_path", "path_f1", "topology_violations"):
                        sums[prefix + "parent_" + key] = sums.get(prefix + "parent_" + key, 0.0) + float(metrics[key])
        if not reference:
            packed_scalars = pack_host_scalars({str(i): value for i, (_, value) in enumerate(batch_scalar_sums)})
            for (key, _), value in zip(batch_scalar_sums, packed_scalars.values()):
                sums[key] = sums.get(key, 0.0) + value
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
    parser.add_argument("--focus_selector", choices=("native", "frontier", "random"), default="native",
                        help="Selector-only pair on the cfc loss path, with defect penalty in both arms.")
    parser.add_argument("--replay_memory_mode", choices=("full", "reset_init"), default="full",
                        help="Auxiliary FOCUS replay only: retain u_t or use the same probe clean u0.")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--train_jsonl", required=True)
    parser.add_argument("--val_jsonl", required=True)
    parser.add_argument("--test_jsonl", default="")
    parser.add_argument("--teacher_jsonl", default="")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--init_checkpoint", default="")
    parser.add_argument("--resume_optimizer", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=16000, help="Number of new optimizer updates.")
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

    parser.add_argument(
        "--matched_variant",
        choices=MAZE_MATCHED_VARIANTS,
        default="cfc",
        help=(
            "Matched curation arm. This is the only experimental switch: fixed uses "
            "the frozen clean/corrupt/self mixture; random and energy_hard replace "
            "only candidate selection; frontier_only keeps CFC selection without "
            "the contraction regularizer; cfc enables both."
        ),
    )
    parser.add_argument("--cfc_enabled", type=int, default=1)
    parser.add_argument(
        "--matched_fixed_override",
        type=int,
        default=0,
        help="Run the same scheduled probe/auxiliary update as CFC, but draw the answer state from the fixed clean/corrupt/self mixture.",
    )
    parser.add_argument("--cfc_selection_mode", choices=("cfc", "energy_hard", "random"), default="cfc")
    parser.add_argument("--fixed_control_mode", choices=("none", "true_fixed", "cfc_gated"), default="none")
    parser.add_argument("--fixed_gate_policy", choices=("all", "unresolved"), default="all")
    parser.add_argument("--cfc_selection_decoder", choices=("formal", "canonical_parent", "length_topk", "threshold"), default="formal")
    parser.add_argument("--cfc_candidate_pool_policy", choices=("strict", "strict_or_unresolved", "all_unresolved", "all_states"), default="all_unresolved")
    parser.add_argument("--aux_deterministic_dynamics", type=int, default=1)
    parser.add_argument("--cfc_start_step", type=int, default=3000)
    parser.add_argument("--cfc_prob_start", type=float, default=0.12)
    parser.add_argument("--cfc_prob_end", type=float, default=0.30)
    parser.add_argument("--cfc_ramp_steps", type=int, default=4500)
    parser.add_argument("--cfc_candidate_steps", default="0,2,4,6,8,10,12")
    parser.add_argument("--cfc_probe_k", type=int, default=16)
    parser.add_argument("--cfc_defect_h", type=int, default=4)
    parser.add_argument("--cfc_rho", type=float, default=0.985)
    parser.add_argument("--cfc_gamma", type=float, default=0.0)
    parser.add_argument("--cfc_energy_floor", type=float, default=0.05)
    parser.add_argument("--cfc_defect_weight", type=float, default=0.05)
    parser.add_argument("--cfc_failure_weight", type=float, default=0.0)
    parser.add_argument("--cfc_residual_bonus", type=float, default=0.0)
    parser.add_argument("--cfc_rank_energy_weight", type=float, default=0.04)
    parser.add_argument("--cfc_decoder_energy_weight", type=float, default=0.10)
    parser.add_argument("--cfc_canonical_energy_weight", type=float, default=0.0)
    parser.add_argument("--cfc_canonical_parent_energy_weight", type=float, default=1.0)
    parser.add_argument("--cfc_canonical_path_parent_energy_weight", type=float, default=1.0)
    parser.add_argument("--cfc_canonical_distance_energy_weight", type=float, default=0.25)
    parser.add_argument("--cfc_sample_weight_normalization", choices=("none", "batch_mean"), default="none")
    parser.add_argument("--cfc_sample_weight_cap", type=float, default=3.0)
    parser.add_argument("--cfc_min_f1", type=float, default=0.90)
    parser.add_argument("--cfc_max_wrong_fraction", type=float, default=0.15)
    parser.add_argument("--cfc_max_length_rel_error", type=float, default=0.06)
    parser.add_argument("--cfc_max_degree_violation", type=float, default=0.15)
    parser.add_argument("--cfc_max_components", type=float, default=3.0)
    parser.add_argument("--cfc_max_unreachable_fraction", type=float, default=0.20)
    parser.add_argument("--cfc_train_h", type=int, default=4)
    parser.add_argument("--cfc_rebound_weight", type=float, default=0.0)
    parser.add_argument("--cfc_rebound_margin", type=float, default=0.0)
    parser.add_argument("--cfc_final_ce_weight", type=float, default=1.0)
    parser.add_argument("--cfc_deep_ce_weight", type=float, default=0.35)

    parser.add_argument("--decode_mode", default="canonical_parent", choices=["threshold", "length_topk", "hybrid", "canonical_parent"])
    parser.add_argument("--decode_threshold", type=float, default=0.35)
    parser.add_argument("--decode_length_scale", type=float, default=1.0)
    parser.add_argument("--decode_grid_parity", type=int, default=0)
    parser.add_argument("--best_eval_k", type=int, default=16)
    parser.add_argument("--selection_ks", default="16")
    parser.add_argument("--selection_decoders", default="canonical_parent")
    parser.add_argument("--early_stop_patience", type=int, default=0, help="Number of evaluations without dev exact improvement; 0 disables.")
    parser.add_argument("--early_stop_min_step", type=int, default=6000)
    parser.add_argument("--save_best", type=int, default=1)
    parser.add_argument("--resume_semantics", choices=("warm_start", "continue"), default="warm_start")
    parser.add_argument(
        "--formal_matched_run",
        type=int,
        default=1,
        help=(
            "Require scratch initialization and forbid optimizer/step resume. Set "
            "to 0 only for a separately labelled diagnostic run."
        ),
    )
    parser.add_argument(
        "--verify_aux_gradients",
        type=int,
        default=0,
        help=(
            "Smoke-only fail-closed check on the first realized process-state "
            "auxiliary loss. Formal runs should leave this at 0."
        ),
    )
    parser.add_argument(
        "--force_auxiliary_for_smoke",
        type=int,
        default=0,
        help=(
            "Force the auxiliary gate only in a <=4-step gradient-verification "
            "smoke run; rejected for formal training."
        ),
    )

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
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")



def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def validate_full_cfc_v3_args(args) -> None:
    """Enforce the five-arm matched Full-CFC contract used by the Maze rerun.

    The matched variant is the only experimental axis. Model construction, the
    auxiliary gate, candidate pool, task losses, data, optimizer, formal decoder,
    and horizon are shared. Extra candidate heuristics, canonical target energy,
    failure reweighting, and rebound penalties remain disabled in every arm.
    """
    validate_selector_contract(args, "maze")
    errors: List[str] = []
    try:
        _matched_variant_policy(args.matched_variant)
    except ValueError as exc:
        errors.append(str(exc))
    if not bool(args.cfc_enabled):
        errors.append("cfc_enabled must be 1")
    if str(args.fixed_control_mode) != "none":
        errors.append("fixed_control_mode must be none")
    if bool(args.matched_fixed_override):
        errors.append("matched_fixed_override must be 0")
    if str(args.cfc_selection_mode) != "cfc":
        errors.append("legacy cfc_selection_mode must stay cfc; matched_variant controls selection")
    if str(args.fixed_gate_policy) != "all":
        errors.append("fixed_gate_policy must be all; the shared gate cannot depend on probe outcomes")
    if str(args.cfc_selection_decoder) != "formal":
        errors.append("cfc_selection_decoder must be formal")
    if str(args.cfc_candidate_pool_policy) != "all_unresolved":
        errors.append("cfc_candidate_pool_policy must be all_unresolved")
    if abs(float(args.cfc_canonical_energy_weight)) > 1e-12:
        errors.append("cfc_canonical_energy_weight must be 0")
    if abs(float(args.cfc_failure_weight)) > 1e-12:
        errors.append("cfc_failure_weight must be 0")
    if abs(float(args.cfc_residual_bonus)) > 1e-12:
        errors.append("cfc_residual_bonus must be 0")
    if abs(float(args.cfc_rebound_weight)) > 1e-12:
        errors.append("cfc_rebound_weight must be 0")
    if str(args.cfc_sample_weight_normalization) != "none":
        errors.append("cfc_sample_weight_normalization must be none")
    if not bool(args.aux_deterministic_dynamics):
        errors.append("aux_deterministic_dynamics must be 1")
    if str(args.decode_mode) != "canonical_parent":
        errors.append("decode_mode must be canonical_parent")
    if int(args.best_eval_k) != 16:
        errors.append("best_eval_k must be 16")
    selection_ks = _parse_ints(args.selection_ks) or [int(args.best_eval_k)]
    if selection_ks != [16]:
        errors.append("selection_ks must be exactly 16")
    selection_decoders = [x.strip().lower() for x in str(args.selection_decoders).split(",") if x.strip()]
    if selection_decoders != ["canonical_parent"]:
        errors.append("selection_decoders must be exactly canonical_parent")
    candidate_steps = _parse_ints(args.cfc_candidate_steps)
    if candidate_steps != [0, 2, 4, 6, 8, 10, 12]:
        errors.append("cfc_candidate_steps must be exactly 0,2,4,6,8,10,12")
    if candidate_steps and max(candidate_steps) + int(args.cfc_defect_h) > int(args.best_eval_k):
        errors.append("every candidate must satisfy t + cfc_defect_h <= formal K=16")
    if int(args.cfc_probe_k) != int(args.best_eval_k):
        errors.append("cfc_probe_k must equal formal K=16")
    if int(args.cfc_train_h) != int(args.cfc_defect_h):
        errors.append("cfc_train_h must equal cfc_defect_h")
    if not (0.0 < float(args.cfc_rho) < 1.0):
        errors.append("cfc_rho must be in (0,1)")
    if float(args.cfc_prob_end) >= 0.50:
        errors.append("cfc_prob_end must stay below 0.50 to preserve clean occupancy")
    if int(args.verify_aux_gradients) not in (0, 1):
        errors.append("verify_aux_gradients must be 0 or 1")
    if int(args.force_auxiliary_for_smoke) not in (0, 1):
        errors.append("force_auxiliary_for_smoke must be 0 or 1")
    if bool(args.force_auxiliary_for_smoke) and (
        not bool(args.verify_aux_gradients) or int(args.max_steps) > 4
    ):
        errors.append(
            "force_auxiliary_for_smoke requires verify_aux_gradients=1 and max_steps<=4"
        )
    if int(args.formal_matched_run) not in (0, 1):
        errors.append("formal_matched_run must be 0 or 1")
    if bool(args.formal_matched_run):
        if not bool(args.use_canonical_heads):
            errors.append("formal_matched_run requires use_canonical_heads=1")
        if str(args.init_checkpoint).strip():
            errors.append("formal_matched_run requires scratch initialization (empty init_checkpoint)")
        if bool(args.resume_optimizer):
            errors.append("formal_matched_run forbids optimizer restore")
        if str(args.resume_semantics) != "warm_start":
            errors.append("formal_matched_run forbids step resume; resume_semantics must be warm_start")
        if str(args.test_jsonl).strip():
            errors.append("formal_matched_run must not open test_jsonl during training or checkpoint selection")
        if int(args.batch_size) != 1:
            errors.append("formal_matched_run requires batch_size=1 for the frozen Maze objective")
    fixed_ratios = (
        float(args.start_clean_prob),
        float(args.start_corrupt_prob),
        float(args.start_self_prob),
    )
    if any(abs(actual - expected) > 1e-12 for actual, expected in zip(fixed_ratios, (0.45, 0.35, 0.20))):
        errors.append("matched fixed-source probabilities must be exactly 0.45/0.35/0.20")
    if int(args.corrupt_start_step) > int(args.cfc_start_step):
        errors.append("corrupt_start_step must not exceed cfc_start_step")
    if int(args.self_condition_start_step) > int(args.cfc_start_step):
        errors.append("self_condition_start_step must not exceed cfc_start_step")
    if errors:
        raise ValueError("Invalid full-CFC-v3 Maze profile: " + "; ".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched Full-CFC v3 curation study for Maze-Hard")
    _add_arguments(parser)
    args = parser.parse_args()
    if args.replay_memory_mode == "reset_init":
        if args.matched_variant != "cfc":
            raise ValueError("reset_init is defined only for matched_variant=cfc")
        if float(args.cfc_canonical_energy_weight) != 0.0:
            raise ValueError("Reset-memory protocol retains the matched path-only energy; canonical energy must be zero")
    reference = reference_execution()
    performance_audit = {
        **execution_audit(task="maze"),
        "fixed_performance_revision": "fixed-full-v5-20260913",
        "telemetry_sync_mode": "per_scalar" if reference else "packed_at_microbatch_boundary",
        "eval_prediction_copy_mode": "per_sample" if reference else "per_batch_reuse_same_decoder",
        "teacher_availability_mode": "device_per_time" if reference else "cpu_input_mask",
    }
    validate_full_cfc_v3_args(args)
    args.matched_shared_args_sha256 = canonical_args_fingerprint(
        vars(args),
        excluded=("output_dir", "matched_variant", "replay_memory_mode", "focus_selector"),
    )
    matched_selection_mode, matched_fixed_control_mode, matched_defect_enabled = (
        _matched_variant_policy(args.matched_variant)
    )
    matched_selection_mode = selector_mode(args, "maze", matched_selection_mode)
    args.matched_selection_mode_effective = matched_selection_mode
    args.matched_fixed_control_mode_effective = matched_fixed_control_mode
    args.matched_defect_regularizer_enabled = matched_defect_enabled
    # Re-entrant activation checkpointing is incompatible with autograd.grad.
    # Disable it whenever isolated autograd.grad checks are requested. The
    # paired launcher requests these checks for both smoke AND formal arms;
    # gradient_checkpointing_effective records the inherited runtime behavior.
    args.gradient_checkpointing_effective = int(
        bool(args.gradient_checkpointing) and not bool(args.verify_aux_gradients)
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2)
    metrics_path = output_dir / "metrics.jsonl"

    _set_seed(int(args.seed))
    protocol_report = _validate_protocol(args)
    print(json.dumps({"event": "protocol_check", **protocol_report}, ensure_ascii=False))
    # Reuse the proven MVP36 state generators and loss schedules.
    from .train_qtrm_maze import (
        build_mode_loss_plan, effective_teacher_weight, maybe_corrupt_start,
        select_self_conditioned_start, teacher_enabled_for_mode, teacher_plan_for_mode,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        task="maze_full_cfc_v3",
    )
    update_json_audit(output_dir / "backbone_runtime_manifest.json", performance_audit)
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
    load_info = _load_checkpoint_weights(model, args.init_checkpoint)
    resume_step = int(load_info.get("resume_step", 0))
    initialization_fingerprint = write_initialization_fingerprint(
        output_dir,
        model,
        task="maze",
        variant=args.matched_variant,
        seed=args.seed,
    )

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
        )
    if int(args.max_train_samples) > 0:
        train_ds.items = train_ds.items[: int(args.max_train_samples)]
    if int(args.max_eval_samples) > 0:
        val_ds.items = val_ds.items[: int(args.max_eval_samples)]
    if test_ds is not None and int(args.max_test_samples) > 0:
        test_ds.items = test_ds.items[: int(args.max_test_samples)]

    collator = MazeCollator(tokenizer, max_length=int(args.max_length))
    train_order_generator = torch.Generator(device="cpu")
    train_order_generator.manual_seed(stable_seed(args.seed, "maze", "dataloader_order"))
    train_loader = DataLoader(
        train_ds, batch_size=int(args.batch_size), shuffle=True, collate_fn=collator,
        generator=train_order_generator,
    )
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
    selection_audit = SelectionAudit(args, "maze")
    aux_gradient_contract_verified = False
    update_step = 0
    target_update_steps = int(args.max_steps)
    if str(args.resume_semantics) == "continue":
        target_update_steps = max(int(args.max_steps) - resume_step, 0)
    running: Dict[str, float] = {}
    running_count: Dict[str, int] = {}
    input_trace = RollingInputHash()
    validate_finite_training_state(model.parameters(), optimizer, step=resume_step, context="fixed maze initialization/resume")
    numerical_norm_fallback_groups = 0
    train_start_event = {
        "event": "train_start_matched_curation_v3",
        "task": "maze",
        "matched_variant": args.matched_variant,
        "focus_selector": args.focus_selector,
        "matched_selection_mode": matched_selection_mode,
        "matched_fixed_control_mode": matched_fixed_control_mode,
        "matched_defect_regularizer_enabled": bool(matched_defect_enabled),
        "matched_shared_args_sha256": args.matched_shared_args_sha256,
        "trainable_state_sha256": initialization_fingerprint["sha256"],
        "trainable_tensor_count": initialization_fingerprint["tensor_count"],
        "trainable_numel": initialization_fingerprint["trainable_parameter_count"],
        "formal_matched_run": bool(args.formal_matched_run),
        "start_step": int(resume_step),
        "max_steps": int(args.max_steps),
        **performance_audit,
        **input_trace.evidence(),
    }
    print(json.dumps(compact_log(train_start_event), ensure_ascii=False, sort_keys=True), flush=True)
    _write_jsonl(metrics_path, train_start_event)
    model.train()

    while update_step < target_update_steps:
        optimizer.zero_grad(set_to_none=True)
        loss_finiteness = LossFiniteAccumulator()
        for _micro in range(int(args.grad_accum)):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            # Audit the realized CPU batch before any device transfer. This
            # consumes no RNG and does not alter the loader/sampler sequence.
            input_trace.update(
                sample_ids=batch["sample_ids"], input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"], labels=batch["path_labels"],
            )
            schedule_step = (
                resume_step + update_step
                if str(args.resume_semantics) == "continue"
                else update_step
            )
            # The explicit matched policy is the only experimental branch. Legacy
            # ablation flags are validated as neutral and never drive this path.
            fixed_control_mode = matched_fixed_control_mode
            curator_enabled = bool(args.cfc_enabled) or fixed_control_mode != "none"
            cfc_prob = _scheduled_probability(
                schedule_step,
                int(args.cfc_start_step),
                float(args.cfc_prob_start),
                float(args.cfc_prob_end),
                int(args.cfc_ramp_steps),
            ) if curator_enabled else 0.0
            scheduled_auxiliary = (
                python_rng(args.seed, "maze", "aux_gate", schedule_step, _micro).random() < cfc_prob
            )
            requested_auxiliary = bool(
                scheduled_auxiliary or bool(args.force_auxiliary_for_smoke)
            )
            cfc_train_context = None
            if requested_auxiliary:
                # Build task memory once in deterministic eval mode *with* an
                # autograd graph.  Its detached numerical view drives the probe,
                # and the same graph-bearing context drives the selected CFC
                # window.  This fixes the old bottleneck where CFC updates did not
                # train LoRA or the task-memory projection.
                context_was_training = model.training
                model.eval()
                seed_global_torch(args.seed, "maze", "cfc_context", schedule_step, _micro)
                cfc_train_context = model.encode_context(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["y0"].shape[1],
                )
                if context_was_training:
                    model.train()
                cfc_state = _trajectory_cfc_start(
                    args,
                    model,
                    batch,
                    device,
                    selection_rng=python_rng(
                        args.seed, "maze", "candidate_selection", schedule_step, _micro
                    ),
                    probe_context=cfc_train_context,
                )
                selection_audit.probe(cfc_state.get("selection_evidence") if cfc_state else None,
                                      step=schedule_step, microbatch=_micro)
            else:
                cfc_state = None

            auxiliary_update, is_true_fixed, is_cfc_gated_fixed, _ = _auxiliary_decision(
                requested_auxiliary,
                fixed_control_mode,
                bool(args.cfc_enabled),
                cfc_state,
            )
            probe_context = cfc_state.get("probe_context") if cfc_state is not None else None
            aux_context = (
                cfc_train_context
                if auxiliary_update and cfc_train_context is not None
                else probe_context
            )
            cfc_context_max_abs_diff = 0.0
            if auxiliary_update and aux_context is not None and probe_context is not None:
                with torch.no_grad():
                    cfc_context_max_abs_diff = float(
                        (aux_context["cell_ctx"].detach() - probe_context["cell_ctx"])
                        .abs().max().item()
                    )
                if cfc_context_max_abs_diff > 1e-5:
                    raise RuntimeError(
                        "CFC probe/training task-memory mismatch: "
                        f"max_abs_diff={cfc_context_max_abs_diff:.3e}"
                    )

            if auxiliary_update:
                k_steps = int(args.cfc_train_h)
                fixed_auxiliary = bool(is_true_fixed or is_cfc_gated_fixed)
                if fixed_auxiliary:
                    fixed_source = _fixed_aux_source(
                        args,
                        python_rng(args.seed, "maze", "fixed_source", schedule_step, _micro),
                    )
                    mode = "fixed_aux"
                    objective_mode = fixed_source
                    initial_logits = None
                    initial_hidden = None
                    self_stats = {
                        "fixed_aux_clean_fraction": float(fixed_source == "clean"),
                        "fixed_aux_corrupt_fraction": float(fixed_source == "corrupt"),
                        "fixed_aux_self_fraction": float(fixed_source == "self"),
                        "fixed_true_control_fraction": float(is_true_fixed),
                        "fixed_cfc_gated_control_fraction": float(is_cfc_gated_fixed),
                    }
                    if fixed_source == "clean":
                        y0 = batch["y0"].to(device)
                    elif fixed_source == "corrupt":
                        generator = torch_generator(
                            device, args.seed, "maze", "fixed_corruption", schedule_step, _micro
                        )
                        y0, _, corrupt_stats = _call_with_isolated_python_rng(
                            python_rng(
                                args.seed,
                                "maze",
                                "fixed_corruption_python",
                                schedule_step,
                                _micro,
                            ),
                            maybe_corrupt_start,
                            args,
                            batch,
                            device,
                            generator,
                        )
                        self_stats.update(corrupt_stats)
                    else:
                        y0 = batch["y0"].to(device)
                        if cfc_state is not None and int(cfc_state["candidate_times"].numel()) > 0:
                            self_rng = python_rng(
                                args.seed, "maze", "fixed_self_time", schedule_step, _micro
                            )
                            candidate_count = int(cfc_state["candidate_times"].numel())
                            candidate_idx = self_rng.randrange(candidate_count)
                            initial_logits = cfc_state["candidate_logits"][:, candidate_idx]
                            initial_hidden = cfc_state["candidate_hidden"][:, candidate_idx]
                            self_stats["fixed_aux_self_step_mean"] = float(
                                cfc_state["candidate_times"][candidate_idx].item()
                            )
                        else:
                            raise RuntimeError(
                                "Fixed sampled its self source, but the shared candidate probe "
                                "returned no candidate state; refusing to alter the frozen "
                                "45/35/20 source mixture via fallback"
                            )
                    if is_true_fixed:
                        sample_weights = torch.ones(
                            (batch["path_labels"].shape[0],), device=device, dtype=torch.float32
                        )
                    else:
                        # Retained only as a diagnostic reproduction of the old,
                        # CFC-contaminated Fixed control.
                        sample_weights = cfc_state["sample_weight"]
                else:
                    mode = "cfc"
                    objective_mode = "cfc"
                    y0 = batch["y0"].to(device)
                    initial_logits = cfc_state["initial_logits"]
                    initial_hidden = cfc_state["initial_hidden"]
                    sample_weights = cfc_state["sample_weight"]
                    self_stats = {}
                    if args.matched_variant == "cfc":
                        initial_logits, initial_hidden, self_stats = prepare_replay_state(
                            initial_logits, initial_hidden, cfc_state["clean_initial_hidden"],
                            args.replay_memory_mode,
                        )
                        self_stats["replay_memory_selected_t0_fraction"] = float(
                            (cfc_state["selected_times"] == 0).float().mean().item()
                        )
                        record_first_replay_event(
                            args.output_dir, mode=args.replay_memory_mode, step=schedule_step,
                            microbatch=_micro, stats=self_stats,
                        )
                plan = {
                    "final_ce_weight": float(args.cfc_final_ce_weight),
                    "deep_ce_weight": float(args.cfc_deep_ce_weight),
                    "deep_step_weights": late_power_weights(k_steps, 1.0, 0.0),
                    "improvement_ce_weight": 0.05,
                    "improvement_step_weights": late_power_weights(max(k_steps - 1, 1), 1.0, 0.0),
                }
            else:
                mode_rng = python_rng(args.seed, "maze", "base_mode", schedule_step, _micro)
                mode = _base_mode(args, schedule_step, mode_rng)
                objective_mode = mode
                initial_logits = None
                initial_hidden = None
                sample_weights = None
                aux_context = None
                if mode == "clean":
                    y0 = batch["y0"].to(device)
                    self_stats = {}
                elif mode == "corrupt":
                    generator = torch_generator(
                        device, args.seed, "maze", "base_corruption", schedule_step, _micro
                    )
                    y0, _, self_stats = _call_with_isolated_python_rng(
                        python_rng(
                            args.seed,
                            "maze",
                            "base_corruption_python",
                            schedule_step,
                            _micro,
                        ),
                        maybe_corrupt_start,
                        args,
                        batch,
                        device,
                        generator,
                    )
                else:
                    seed_global_torch(
                        args.seed,
                        "maze",
                        "base_self_probe",
                        schedule_step,
                        _micro,
                    )
                    y0, self_stats = select_self_conditioned_start(
                        args,
                        model,
                        batch,
                        device,
                        python_rng(args.seed, "maze", "base_self", schedule_step, _micro),
                    )
                k_steps = stage_choice(
                    schedules[mode],
                    schedule_step,
                    int(args.k_stage_steps),
                    python_rng(args.seed, "maze", "base_k", schedule_step, _micro),
                )
                plan = build_mode_loss_plan(args, mode, k_steps)

            labels = batch["path_labels"].to(device)
            wall = batch["wall_mask"].to(device)
            start = batch["start_mask"].to(device)
            goal = batch["goal_mask"].to(device)
            open_mask = batch["open_mask"].to(device)
            seed_global_torch(
                args.seed,
                "maze",
                "aux_forward" if auxiliary_update else "base_forward",
                schedule_step,
                _micro,
            )
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda" and bool(args.bf16)),
            ):
                if auxiliary_update and aux_context is not None:
                    was_training_for_aux = model.training
                    if bool(args.aux_deterministic_dynamics):
                        model.eval()
                    capture_steps = sorted({
                        max(1, min(int(args.cfc_defect_h), k_steps)),
                        int(k_steps),
                    })
                    out = model.forward_from_context(
                        aux_context,
                        y0,
                        wall,
                        start,
                        goal,
                        open_mask,
                        k_steps=k_steps,
                        return_history=True,
                        initial_hidden=initial_hidden,
                        initial_logits=initial_logits,
                        capture_hidden_steps=capture_steps,
                    )
                    if was_training_for_aux:
                        model.train()
                else:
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
                teacher_weight = effective_teacher_weight(args, schedule_step)
                teacher_mode = _teacher_mode_for_update(objective_mode, auxiliary_update)
                if teacher_weight > 0 and teacher_mode is not None and teacher_enabled_for_mode(args, teacher_mode):
                    tplan = teacher_plan_for_mode(args, teacher_mode, k_steps)
                    teacher = batch["teacher_logits"].to(device)
                    teacher_mask = batch["teacher_mask"].to(device)
                    # Availability is input metadata, not a model-dependent
                    # decision. Read the loader's CPU mask once, retaining every
                    # original teacher_kl call and its per-time loss weighting.
                    teacher_available = (
                        None if reference else batch["teacher_mask"].bool().any(dim=0).cpu().tolist()
                    )
                    max_t = min(history.shape[1], teacher.shape[1])
                    for t in range(max_t):
                        weight = (tplan[t] if tplan and t < len(tplan) else 1.0 / max(max_t, 1))
                        if weight <= 0:
                            continue
                        available = teacher_mask[:, t].bool()
                        if not (bool(available.any().item()) if reference else teacher_available[t]):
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

                connectivity_scale = _scheduled_probability(
                    schedule_step, int(args.connectivity_start_step), 0.0, 1.0, int(args.connectivity_ramp_steps)
                )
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
                    schedule_step, int(args.canonical_start_step), 0.0, 1.0, int(args.canonical_ramp_steps)
                )
                loss_canonical_parent = logits.new_tensor(0.0)
                loss_canonical_path_parent = logits.new_tensor(0.0)
                loss_canonical_distance = logits.new_tensor(0.0)
                loss_canonical_consistency = logits.new_tensor(0.0)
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

                loss_length_ratio = logits.new_tensor(0.0)
                loss_length_count = logits.new_tensor(0.0)
                loss_length_residual = logits.new_tensor(0.0)
                length_count_mae = logits.new_tensor(0.0)
                residual_abs_mean = logits.new_tensor(0.0)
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
                        schedule_step,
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
                            schedule_step,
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
                    schedule_step,
                    int(args.topk_boundary_start_step),
                    0.0,
                    float(args.topk_boundary_weight),
                    int(args.topk_boundary_ramp_steps),
                )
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
                    schedule_step,
                    int(args.decoder_aligned_start_step),
                    0.0,
                    float(args.decoder_aligned_weight),
                    int(args.decoder_aligned_ramp_steps),
                )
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

                loss_cfc = logits.new_tensor(0.0)
                loss_cfc_rebound = logits.new_tensor(0.0)
                cfc_train_defect = logits.new_tensor(0.0)
                if mode == "cfc":
                    effective_defect_weight, effective_rebound_weight = _effective_cfc_dynamics_weights(args)
                    defect_h = max(1, min(int(args.cfc_defect_h), history.shape[1]))
                    mid_logits = history[:, defect_h - 1]
                    path_e_mid = cfc_energy_per_sample(
                        mid_logits,
                        labels,
                        wall,
                        start,
                        goal,
                        open_mask,
                        rank_weight=float(args.cfc_rank_energy_weight),
                        decoder_weight=float(args.cfc_decoder_energy_weight),
                    )
                    mid_hidden = out.get("hidden_captures", {}).get(defect_h)
                    if (
                        abs(float(args.cfc_canonical_energy_weight)) > 1e-12
                        and mid_hidden is not None
                        and aux_context is not None
                    ):
                        canonical_e_mid, _, _ = _per_sample_canonical_energy(
                            model, mid_hidden, aux_context["cell_ctx"], batch, device, args
                        )
                    else:
                        canonical_e_mid = path_e_mid.new_zeros(path_e_mid.shape)
                    e_mid = path_e_mid + float(args.cfc_canonical_energy_weight) * canonical_e_mid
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
                    selection_audit.loss(
                        start_energy=cfc_state["energy_before"], end_energy=e_mid, penalty=loss_cfc,
                        effective_weight=effective_defect_weight,
                        active_samples=int(cfc_state["valid_sample"].sum().item()),
                        replay_batch_size=int(labels.shape[0]), h=int(defect_h),
                    )

                    if history.shape[1] > defect_h and effective_rebound_weight > 0:
                        path_e_late = cfc_energy_per_sample(
                            history[:, -1],
                            labels,
                            wall,
                            start,
                            goal,
                            open_mask,
                            rank_weight=float(args.cfc_rank_energy_weight),
                            decoder_weight=float(args.cfc_decoder_energy_weight),
                        )
                        final_hidden = out.get("final_hidden")
                        if (
                            abs(float(args.cfc_canonical_energy_weight)) > 1e-12
                            and final_hidden is not None
                            and aux_context is not None
                        ):
                            canonical_e_late, _, _ = _per_sample_canonical_energy(
                                model, final_hidden, aux_context["cell_ctx"], batch, device, args
                            )
                        else:
                            canonical_e_late = path_e_late.new_zeros(path_e_late.shape)
                        e_late = path_e_late + float(args.cfc_canonical_energy_weight) * canonical_e_late
                        rebound = F.relu(e_late - e_mid + float(args.cfc_rebound_margin)).pow(2)
                        loss_cfc_rebound = _weighted_mean(rebound, sample_weights)
                        loss = loss + effective_rebound_weight * loss_cfc_rebound

                aux_sample_scale = logits.new_tensor(1.0)
                if (
                    mode == "cfc"
                    and sample_weights is not None
                    and float(args.cfc_failure_weight) > 0.0
                    and str(args.cfc_sample_weight_normalization) == "none"
                ):
                    # With batch_size=1, a normalized weighted mean cancels the
                    # failure weight. Scaling the complete auxiliary objective makes
                    # the intended cross-microbatch prioritization real.
                    aux_sample_scale = sample_weights.float().mean().clamp_min(0.0)
                    loss = loss * aux_sample_scale
                micro_objective = loss / float(args.grad_accum)
                if (
                    bool(args.verify_aux_gradients)
                    and auxiliary_update
                    and not aux_gradient_contract_verified
                ):
                    gradient_norms = _verify_auxiliary_gradient_contract(
                        micro_objective,
                        model,
                    )
                    adapter_norm = math.sqrt(
                        gradient_norms["recurrent"] ** 2
                        + gradient_norms["task_memory"] ** 2
                    )
                    event = {
                        "step": schedule_step,
                        "event": "aux_gradient_contract_pass",
                        "matched_variant": args.matched_variant,
                        "aux_gradient_recurrent_norm": gradient_norms["recurrent"],
                        "aux_gradient_task_memory_norm": gradient_norms["task_memory"],
                        "aux_gradient_adapter_norm": adapter_norm,
                        "aux_gradient_lora_norm": gradient_norms["lora"],
                    }
                    print(json.dumps(compact_log(event), ensure_ascii=False))
                    _write_jsonl(metrics_path, event)
                    with (output_dir / "aux_gradient_contract.json").open(
                        "w", encoding="utf-8"
                    ) as handle:
                        json.dump(event, handle, ensure_ascii=False, indent=2, sort_keys=True)
                    aux_gradient_contract_verified = True
                loss_finiteness.add(micro_objective)
                micro_objective.backward()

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
                "aux_sample_scale": aux_sample_scale,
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
                "cfc_context_max_abs_diff": float(cfc_context_max_abs_diff),
                "cfc_task_memory_gradient_enabled": float(auxiliary_update and cfc_train_context is not None),
                "curator_auxiliary_requested_fraction": float(requested_auxiliary),
                "curator_auxiliary_realized_fraction": float(auxiliary_update),
                "auxiliary_forced_for_smoke_fraction": float(
                    bool(args.force_auxiliary_for_smoke)
                ),
                "matched_variant_fixed_fraction": float(args.matched_variant == "fixed"),
                "matched_variant_random_fraction": float(args.matched_variant == "random"),
                "matched_variant_energy_hard_fraction": float(args.matched_variant == "energy_hard"),
                "matched_variant_frontier_only_fraction": float(args.matched_variant == "frontier_only"),
                "matched_variant_cfc_fraction": float(args.matched_variant == "cfc"),
            }
            if cfc_state is not None:
                values.update({
                    "cfc_probe_has_selected_fraction": float(cfc_state.get("has_selected", False)),
                    "cfc_eligible_rate": float(cfc_state.get("eligible_rate", 0.0)),
                    "cfc_strict_eligible_rate": float(cfc_state.get("strict_eligible_rate", 0.0)),
                    "cfc_fallback_to_unresolved_rate": float(cfc_state.get("fallback_to_unresolved_rate", 0.0)),
                    "cfc_probe_exact_rate": float(cfc_state.get("probe_exact_rate", 0.0)),
                })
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
                    "cfc_frontier_positive_rate": float(cfc_state["frontier_positive_rate"]),
                })
            values.update(self_stats)
            for key, value in _host_diagnostic_scalars(values, reference).items():
                running[key] = running.get(key, 0.0) + value
                running_count[key] = running_count.get(key, 0) + 1

        clip_report = clip_grad_groups_(
            [GradientGroup("adapter", adapter_params, float(args.adapter_max_grad_norm)),
             GradientGroup("lora", lora_params, float(args.lora_max_grad_norm))],
            loss_finite=loss_finiteness.flag,
            step=(resume_step if str(args.resume_semantics) == "continue" else 0) + update_step + 1,
        )
        numerical_norm_fallback_groups += len(clip_report.fallback_groups)
        performance_audit["numerical_norm_fallback_groups"] = numerical_norm_fallback_groups
        performance_audit["numerical_guarded_updates_this_run"] = update_step + 1
        adapter_norm_tensor = clip_report.norms["adapter"]
        adapter_norm = float(adapter_norm_tensor) if reference else adapter_norm_tensor
        lora_norm_tensor = clip_report.norms["lora"]
        lora_norm = float(lora_norm_tensor) if reference else lora_norm_tensor
        if not reference:
            grad_norms = pack_host_scalars({"adapter": adapter_norm, "lora": lora_norm})
            adapter_norm, lora_norm = grad_norms["adapter"], grad_norms["lora"]
        optimizer.step()
        scheduler.step()
        update_step += 1
        global_step = (
            resume_step + update_step
            if str(args.resume_semantics) == "continue"
            else update_step
        )

        if update_step % int(args.logging_steps) == 0:
            selection_audit.flush(global_step)
            payload: Dict[str, Any] = {
                "step": global_step,
                "finetune_step": update_step,
                "focus_selector": args.focus_selector,
                "lr_adapter": optimizer.param_groups[0]["lr"],
                "lr_lora": optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else 0.0,
                "adapter_grad_norm": adapter_norm,
                "lora_grad_norm": lora_norm,
                **performance_audit,
                **input_trace.evidence(),
            }
            for key, value in running.items():
                payload[key] = value / max(running_count.get(key, 1), 1)
            print(json.dumps(compact_log(payload), ensure_ascii=False))
            _write_jsonl(metrics_path, payload)
            running.clear()
            running_count.clear()

        if update_step % int(args.eval_steps) == 0 or update_step == target_update_steps:
            dev = evaluate(args, model, val_loader, device, eval_ks)
            payload = {"step": global_step, "finetune_step": update_step, "split": "dev", **dev}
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
                payload = {"step": global_step, "finetune_step": update_step, "split": "test", **test}
                print(json.dumps(compact_log(payload), ensure_ascii=False))
                _write_jsonl(metrics_path, payload)

        if update_step % int(args.save_steps) == 0:
            _save_checkpoint(model, optimizer, scheduler, args, global_step, args.output_dir, str(global_step))
        if stop_requested:
            break

    if bool(args.verify_aux_gradients) and not aux_gradient_contract_verified:
        raise RuntimeError(
            "verify_aux_gradients=1 but training ended before any process-state "
            "auxiliary update was realized"
        )

    final_global_step = (
        resume_step + update_step
        if str(args.resume_semantics) == "continue"
        else update_step
    )
    selection_audit.flush(final_global_step)
    update_json_audit(
        output_dir / "backbone_runtime_manifest.json",
        {**performance_audit, **input_trace.evidence()},
    )
    _save_checkpoint(model, optimizer, scheduler, args, final_global_step, args.output_dir, "last")


if __name__ == "__main__":
    main()
