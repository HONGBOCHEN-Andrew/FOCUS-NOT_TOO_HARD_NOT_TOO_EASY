from __future__ import annotations

import json
import os
import shlex
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

from .contracts import ContractError, validate_variant
from .protocols import evaluation_protocol
from .registry import VariantSpec, get_variant


BACKEND_ROOT = Path(__file__).resolve().parents[2]


def _flag(name: str, value: object) -> List[str]:
    return [f"--{name}", str(value)]


def _bool(value: bool) -> str:
    return "true" if value else "false"


def _setting(args, name: str, default):
    value = getattr(args, name, None)
    return default if value is None else value


def _boolean(value) -> bool:
    if isinstance(value, bool):
        return value
    if str(value).lower() in {"0", "false", "1", "true"}:
        return str(value).lower() in {"1", "true"}
    raise ContractError(f"Expected boolean or 0/1, got {value!r}")


def _max_steps(args, default: int) -> int:
    value = int(_setting(args, "max_steps", default))
    if value <= 0:
        raise ContractError("max_steps must be positive")
    return value


def _reference_execution_requested() -> bool:
    """Return the explicit Figure-1 equivalence/reference execution switch.

    The optimized implementation is the default.  Keeping this as an environment
    switch (rather than a training-hyperparameter default) lets the parity gate run
    the historical computation graph without changing any data or optimization
    setting.
    """
    raw = str(os.environ.get("FIG1_REFERENCE_EXECUTION", "0")).strip()
    if raw not in {"0", "1"}:
        raise ContractError("FIG1_REFERENCE_EXECUTION must be exactly 0 or 1")
    return raw == "1"


def _load_defaults(task: str) -> Mapping[str, object]:
    path = Path(__file__).resolve().parents[2] / "configs" / "task_defaults.json"
    return json.loads(path.read_text(encoding="utf-8"))[task]


def _required(args, name: str) -> str:
    value = str(getattr(args, name, "") or "").strip()
    if not value:
        raise ContractError(f"--{name} is required for {args.variant}/{args.task}")
    return value


def _sudoku_lr_profile(max_steps: int, defaults: Mapping[str, object]) -> tuple[str, str, str]:
    if int(max_steps) == int(defaults["max_steps"]):
        return (str(defaults["lr_knot_steps"]), str(defaults["adapter_lr_knots"]), str(defaults["lora_lr_knots"]))
    # Smoke tests and deliberate shorter budgets still need a valid schedule whose
    # final knot equals max_steps.  This is not used for confirmatory runs.
    return (f"0,{int(max_steps)}", "0,1.5e-5", "0,5e-7")


def _sudoku_common(args) -> List[str]:
    defaults = _load_defaults("sudoku")
    max_steps = _max_steps(args, defaults["max_steps"])
    lr_steps, adapter_knots, lora_knots = _sudoku_lr_profile(max_steps, defaults)
    command = [
        sys.executable,
        "-m",
        "sudoku.train_baselines",
        *_flag("model_name", _required(args, "model_name")),
        *_flag("train_jsonl", _required(args, "train_jsonl")),
        *_flag("synthetic_jsonl", str(args.synthetic_jsonl or "")),
        *_flag("val_jsonl", _required(args, "eval_jsonl")),
        *_flag("val_perm_jsonl", str(args.val_perm_jsonl or "")),
        *_flag("output_dir", _required(args, "output_dir")),
        *_flag("max_steps", max_steps),
        *_flag("batch_size", _setting(args, "batch_size", defaults["batch_size"])),
        *_flag("eval_batch_size", _setting(args, "eval_batch_size", defaults["eval_batch_size"])),
        *_flag("grad_accum", _setting(args, "grad_accum", defaults["grad_accum"])),
        *_flag("max_length", _setting(args, "max_length", defaults["max_length"])),
        *_flag("max_train_samples", args.max_train_samples),
        *_flag("max_synthetic_samples", args.max_synthetic_samples),
        *_flag("max_eval_samples", args.max_eval_samples),
        *_flag("lr_schedule", defaults["lr_schedule"]),
        *_flag("lr_knot_steps", lr_steps),
        *_flag("adapter_lr_knots", adapter_knots),
        *_flag("lora_lr_knots", lora_knots),
        *_flag("eval_k", "0,1,2,4,8,16,32,64,128"),
        *_flag("eval_steps", _setting(args, "eval_steps", defaults["eval_steps"])),
        *_flag("save_steps", _setting(args, "save_steps", defaults["save_steps"])),
        *_flag("logging_steps", args.logging_steps),
        *_flag("seed", args.seed),
        *_flag("lora_rank", args.lora_rank),
        *_flag("lora_alpha", args.lora_alpha),
        *_flag("lora_dropout", args.lora_dropout),
        *_flag("lora_target_modules", args.lora_target_modules),
        *_flag("digit_perm_prob", 1.0),
        *_flag("grid_perm_prob", 1.0),
        *_flag("transpose_prob", 0.5),
        *_flag("task_primary_prob_start", 0.15),
        *_flag("task_primary_prob_end", 0.45),
        *_flag("task_source_ramp_steps", 45000),
        *_flag("task_uniform_strength", 0.30),
        *_flag("task_coverage_strength", 0.35),
        *_flag("task_frontier_strength", 0.30),
        *_flag("task_hard_strength", 0.05),
        *_flag("task_frontier_quantile", 0.55),
        *_flag("task_frontier_temperature", 0.18),
        *_flag("bf16", _bool(_boolean(args.bf16))),
        *_flag("gradient_checkpointing", _bool(_boolean(args.gradient_checkpointing))),
        *_flag("deterministic_qwen_memory", _bool(True)),
    ]
    return command


def _sudoku_final_only(args, k: int) -> List[str]:
    command = _sudoku_common(args)
    fast_path = not _reference_execution_requested()
    command += [
        *_flag("final_only_fast_path", int(fast_path)),
        *_flag("clean_k_schedule", k),
        *_flag("eval_k", k),
        *_flag("clean_k_stage_steps", _max_steps(args, 50000)),
        *_flag("curator_mode", "none"),
        *_flag("frontier_enabled", _bool(False)),
        *_flag("frontier_use_contraction_loss", _bool(False)),
        *_flag("frontier_contraction_weight", 0.0),
        *_flag("frontier_defect_weighting", 0.0),
        *_flag("clean_solved_weight", 1.0),
        *_flag("clean_failure_boost", 0.0),
        *_flag("clean_weight_cap", 1.0),
        *_flag("final_ce_weight", 1.0),
        *_flag("deep_ce_weight", 0.0),
        *_flag("improvement_ce_weight", 0.0),
        *_flag("hard_cell_weight", 0.0),
        *_flag("puzzle_cvar_weight", 0.0),
        *_flag("margin_weight", 0.0),
        *_flag("worst_margin_weight", 0.0),
        *_flag("logit_l2_weight", 0.0),
        *_flag("structural_weight", 0.0),
        *_flag("deep_structural_weight", 0.0),
        *_flag("monotone_weight", 0.0),
        *_flag("trm_kl_weight", 0.0),
    ]
    return command


def _maze_common(args) -> List[str]:
    defaults = _load_defaults("maze")
    max_steps = _max_steps(args, defaults["max_steps"])
    command = [
        sys.executable,
        "-m",
        "maze.train_baselines",
        *_flag("model_name", _required(args, "model_name")),
        *_flag("train_jsonl", _required(args, "train_jsonl")),
        *_flag("val_jsonl", _required(args, "eval_jsonl")),
        # Training is development-only. Keep the parser field explicitly empty
        # so the upstream trainer never opens the locked Maze test set.
        *_flag("test_jsonl", ""),
        *_flag("output_dir", _required(args, "output_dir")),
        *_flag("max_steps", max_steps),
        *_flag("batch_size", _setting(args, "batch_size", defaults["batch_size"])),
        *_flag("eval_batch_size", _setting(args, "eval_batch_size", defaults["eval_batch_size"])),
        *_flag("grad_accum", _setting(args, "grad_accum", defaults["grad_accum"])),
        *_flag("max_length", _setting(args, "max_length", defaults["max_length"])),
        *_flag("max_train_samples", args.max_train_samples),
        *_flag("max_eval_samples", args.max_eval_samples),
        *_flag("eval_steps", _setting(args, "eval_steps", defaults["eval_steps"])),
        *_flag("save_steps", _setting(args, "save_steps", defaults["save_steps"])),
        *_flag("logging_steps", args.logging_steps),
        *_flag("seed", args.seed),
        *_flag("lora_rank", args.lora_rank),
        *_flag("lora_alpha", args.lora_alpha),
        *_flag("lora_dropout", args.lora_dropout),
        *_flag("lora_target_modules", args.lora_target_modules),
        *_flag("bf16", int(_boolean(args.bf16))),
        *_flag("gradient_checkpointing", int(_boolean(args.gradient_checkpointing))),
        *_flag("require_protocol_check", int(_boolean(args.require_protocol_check))),
        *_flag("allow_val_test_same", 0),
        *_flag("eval_test", 0),
        *_flag("early_stop_patience", 0),
        *_flag("use_canonical_targets", 1),
        *_flag("canonical_relabel_answer", 1),
        *_flag("canonical_order", "DLRU"),
    ]
    return command


def _maze_final_only(args, k: int) -> List[str]:
    command = _maze_common(args)
    fast_path = not _reference_execution_requested()
    zero_flags = (
        "deep_ce_weight_clean",
        "deep_ce_weight_corrupt",
        "deep_ce_weight_self",
        "improvement_ce_weight_clean",
        "improvement_ce_weight_corrupt",
        "improvement_ce_weight_self",
        "dice_weight",
        "length_density_weight",
        "degree_weight",
        "endpoint_weight",
        "edge_weight",
        "branch_weight",
        "dead_weight",
        "wall_weight",
        "topology_deep_weight",
        "length_head_weight",
        "length_count_weight",
        "length_residual_weight",
        "topk_boundary_weight",
        "decoder_aligned_weight",
        "connectivity_goal_weight",
        "connectivity_component_weight",
        "connectivity_gold_weight",
        "canonical_parent_weight",
        "canonical_path_parent_weight",
        "canonical_distance_weight",
        "canonical_consistency_weight",
        "teacher_kl_weight",
        "cfc_defect_weight",
        "cfc_rebound_weight",
    )
    command += [
        *_flag("final_only_fast_path", int(fast_path)),
        *_flag("clean_k_schedule", k),
        *_flag("corrupt_k_schedule", k),
        *_flag("self_k_schedule", k),
        *_flag("k_stage_steps", _max_steps(args, 16000)),
        *_flag("final_ce_weight_clean", 1.0),
        *_flag("final_ce_weight_corrupt", 0.0),
        *_flag("final_ce_weight_self", 0.0),
        *_flag("start_clean_prob", 1.0),
        *_flag("start_corrupt_prob", 0.0),
        *_flag("start_self_prob", 0.0),
        *_flag("use_length_head", 0),
        *_flag("use_canonical_heads", 0),
        *_flag("cfc_enabled", 0),
        *_flag("matched_fixed_override", 0),
        *_flag("decode_mode", "threshold"),
        *_flag("selection_decoders", "threshold"),
        *_flag("selection_ks", k),
        *_flag("best_eval_k", k),
        *_flag("eval_k", k),
        *_flag("decode_threshold", 0.5),
    ]
    for name in zero_flags:
        command += _flag(name, 0.0)
    return command


def build_state_command(args) -> Tuple[List[str], Dict[str, str], Dict[str, object]]:
    spec = get_variant(args.variant)
    validate_variant(spec)
    if spec.engine != "state":
        raise ContractError(f"{args.variant} is not a state-engine variant")
    env: Dict[str, str] = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(BACKEND_ROOT / "common"),
            str(BACKEND_ROOT / "src"),
            str(BACKEND_ROOT),
            env.get("PYTHONPATH", ""),
        ]
    )
    env["TOKENIZERS_PARALLELISM"] = "false"

    if args.variant == "one_step_state_sft":
        protocol = evaluation_protocol(args.task, args.variant, args.locked_k)
        command = _sudoku_final_only(args, 1) if args.task == "sudoku" else _maze_final_only(args, 1)
        fast_path = not _reference_execution_requested()
        profile = {
            "decoder": protocol.decoder,
            "locked_k": protocol.locked_k,
            "teacher_artifact": None,
            "execution_mode": "final_only_fast_path" if fast_path else "reference",
            "final_only_fast_path": fast_path,
        }
    elif args.variant == "recurrent_final_only":
        protocol = evaluation_protocol(args.task, args.variant, args.locked_k)
        k = int(protocol.locked_k)
        command = _sudoku_final_only(args, k) if args.task == "sudoku" else _maze_final_only(args, k)
        fast_path = not _reference_execution_requested()
        profile = {
            "decoder": protocol.decoder,
            "locked_k": k,
            "teacher_artifact": None,
            "execution_mode": "final_only_fast_path" if fast_path else "reference",
            "final_only_fast_path": fast_path,
        }
    elif args.variant in {"fixed_qtrm", "full_cfc_qtrm"}:
        raise ContractError(
            f"{args.variant} is evaluation-only in this baseline dispatcher. "
            "Use scripts/train.py --method fixed-mix or --method focus for these methods."
        )
    else:
        raise ContractError(f"Unsupported state variant: {args.variant}")

    return command, env, profile


def shell_join(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(x)) for x in command)
