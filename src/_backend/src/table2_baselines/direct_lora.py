from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple

from .contracts import validate_variant
from .performance import (
    DeferredScalarAccumulator,
    RollingInputHash,
    execution_audit,
    pin_cpu_batch,
    reference_execution,
    update_json_audit,
)
from .registry import get_variant
from .serialization import DirectExample, direct_example, read_jsonl, score_prediction


def _lazy_imports():
    try:
        import torch
        import torch.nn.functional as F
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    except ImportError as exc:  # pragma: no cover - depends on cluster env
        raise RuntimeError(
            "Direct LoRA SFT requires torch, transformers, peft, and accelerate. "
            "Install table2_baselines/requirements.txt."
        ) from exc
    return torch, F, LoraConfig, PeftModel, get_peft_model, AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def _load_compatible_tokenizer(source, *, trust_remote_code: bool):
    """Use the same audited tokenizer loader as the recurrent trainers.

    In particular, this handles the locally repaired Qwen tokenizer metadata;
    using raw AutoTokenizer here would make the Direct control fail even when
    the shared model preflight passes.
    """

    from qtrm_backbone_compat import load_tokenizer_compat

    return load_tokenizer_compat(
        str(source), trust_remote_code=trust_remote_code
    )


def _set_seed(seed: int, torch_module=None) -> None:
    random.seed(seed)
    if torch_module is not None:
        torch_module.manual_seed(seed)
        if torch_module.cuda.is_available():
            torch_module.cuda.manual_seed_all(seed)


def _count_trainable(model) -> Tuple[int, int]:
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    total = sum(int(p.numel()) for p in model.parameters())
    return trainable, total


def _resolve_lora_targets(model, requested: Sequence[str]) -> Tuple[List[str], Dict[str, int]]:
    """Resolve the actual PEFT leaf-module surface before constructing LoRA.

    PEFT accepts leaf names and performs its own matching.  Resolving them here
    prevents a cross-backbone run from recording the requested list as though it
    were the effective list when an architecture silently lacks a target.
    """

    requested_clean = list(
        dict.fromkeys(str(item).strip() for item in requested if str(item).strip())
    )
    counts = Counter(name.rsplit(".", 1)[-1] for name, _ in model.named_modules() if name)
    selected = [name for name in requested_clean if counts.get(name, 0) > 0]
    if not selected:
        raise ValueError(
            "None of the requested LoRA targets exist in the loaded model: "
            f"requested={requested_clean}"
        )
    return selected, {name: int(counts[name]) for name in selected}


@contextlib.contextmanager
def _generation_cache_enabled(model) -> Iterator[None]:
    """Enable the inference KV cache temporarily without changing training state."""
    config = getattr(model, "config", None)
    had_use_cache = config is not None and hasattr(config, "use_cache")
    old_use_cache = getattr(config, "use_cache", None) if had_use_cache else None
    if had_use_cache:
        config.use_cache = True
    try:
        yield
    finally:
        if had_use_cache:
            config.use_cache = old_use_cache


def _load_torch_checkpoint(torch_module, path: Path) -> Mapping[str, Any]:
    """Load our trusted trainer state across PyTorch's weights_only default change."""
    try:
        return torch_module.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # pragma: no cover - older torch without weights_only
        return torch_module.load(path, map_location="cpu")


def _resolve_resume_checkpoint(output: Path, value: str) -> Optional[Path]:
    requested = str(value or "").strip()
    if not requested:
        return None
    if requested == "auto":
        candidates = []
        for path in output.glob("checkpoint-*"):
            try:
                step = int(path.name.rsplit("-", 1)[1])
            except (IndexError, ValueError):
                continue
            if (path / "lora_adapter" / "adapter_config.json").is_file() and (
                path / "trainer_state.pt"
            ).is_file():
                candidates.append((step, path))
        if not candidates:
            return None
        return max(candidates, key=lambda item: item[0])[1]
    path = Path(requested).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"Resume checkpoint is not a directory: {path}")
    if not (path / "lora_adapter" / "adapter_config.json").is_file():
        raise ValueError(f"Resume checkpoint has no LoRA adapter: {path}")
    if not (path / "trainer_state.pt").is_file():
        raise ValueError(f"Resume checkpoint has no trainer_state.pt: {path}")
    return path


def _atomic_torch_save(torch_module, payload: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch_module.save(dict(payload), temporary)
    os.replace(temporary, path)


def _apply_chat_template(tokenizer, messages, *, add_generation_prompt: bool) -> str:
    """Apply the model-native template while explicitly disabling native thinking when supported."""
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        # Non-Qwen tokenizers may not expose the Qwen-specific switch.
        return tokenizer.apply_chat_template(messages, **kwargs)


def _render_text(tokenizer, prompt: str, target: Optional[str] = None) -> str:
    """Use the checkpoint's own chat template without changing prompt semantics."""
    if getattr(tokenizer, "chat_template", None):
        if target is None:
            return _apply_chat_template(
                tokenizer,
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
            )
        return _apply_chat_template(
            tokenizer,
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
            add_generation_prompt=False,
        )
    if target is None:
        return f"User:\n{prompt}\nAssistant:\n"
    return f"User:\n{prompt}\nAssistant:\n{target}"


def _encode_training_batch(
    tokenizer,
    examples: Sequence[DirectExample],
    max_length: int,
    torch_module,
    encoded_cache: Optional[MutableMapping[Tuple[str, str, str], Tuple[List[int], List[int]]]] = None,
):
    prompt_ids: List[List[int]] = []
    full_ids: List[List[int]] = []
    for ex in examples:
        cache_key = (str(ex.example_id), ex.prompt, ex.target)
        cached = encoded_cache.get(cache_key) if encoded_cache is not None else None
        if cached is None:
            prompt_text = _render_text(tokenizer, ex.prompt, None)
            full_text = _render_text(tokenizer, ex.prompt, ex.target)
            pids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            fids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        else:
            pids, fids = cached
        if fids[: len(pids)] != pids:
            # Some templates insert a different terminal token when an assistant
            # message is present.  Find the longest exact common prefix and mask it.
            common = 0
            for a, b in zip(pids, fids):
                if a != b:
                    break
                common += 1
            pids = fids[:common]
        if encoded_cache is not None and cached is None:
            # Lists are copied on read below, so cached tokenization remains
            # immutable even when a caller later changes the assembled batch.
            encoded_cache[cache_key] = (list(pids), list(fids))
        if len(fids) > max_length:
            raise ValueError(
                f"Example {ex.example_id} requires {len(fids)} tokens, exceeding max_length={max_length}. "
                "Increase max_length; the controlled baseline never silently truncates prompts or targets."
            )
        prompt_ids.append(pids)
        full_ids.append(fids)

    pad_id = tokenizer.pad_token_id
    max_len = max(len(x) for x in full_ids)
    input_ids = torch_module.full((len(examples), max_len), pad_id, dtype=torch_module.long)
    attention_mask = torch_module.zeros((len(examples), max_len), dtype=torch_module.long)
    labels = torch_module.full((len(examples), max_len), -100, dtype=torch_module.long)
    for i, (pids, fids) in enumerate(zip(prompt_ids, full_ids)):
        n = len(fids)
        input_ids[i, :n] = torch_module.tensor(fids, dtype=torch_module.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = input_ids[i, :n]
        labels[i, : min(len(pids), n)] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _per_example_nll(logits, labels, F):
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    token_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(shift_labels.shape)
    mask = shift_labels.ne(-100)
    return (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def _deferred_group_scores(per_example_losses: Sequence[Any], torch_module) -> List[float]:
    """Transfer an optimizer step's sampler losses without changing their math.

    These are already-computed detached per-example NLLs, in microbatch order.
    Only their host transfer is deferred: in particular, division and clipping
    stay in Python float arithmetic, exactly as in the reference trainer.
    """
    if not per_example_losses:
        return []
    host_losses = torch_module.cat(per_example_losses, dim=0).cpu().tolist()
    return [min(max(float(value) / 8.0, 0.0), 1.0) for value in host_losses]


def _load_direct_rows(task: str, path: str, max_samples: int = 0) -> List[DirectExample]:
    rows = read_jsonl(path)
    if max_samples:
        rows = rows[: int(max_samples)]
    return [direct_example(row, task, i) for i, row in enumerate(rows)]


def _load_sudoku_sampler(args, tokenizer):
    """Reuse the audited V7 task-group sampler and online symmetries."""
    repo_root = Path(__file__).resolve().parents[3]
    msrc = repo_root / "matched_curation_ablation" / "src"
    if str(msrc) not in sys.path:
        sys.path.insert(0, str(msrc))
    from mvp33.frontier_task_sampler_v7 import CleanFrontierTaskBatcherV7
    from mvp33.sudoku_data_v4 import MultiSourceSudokuCorpus, QTRMSudokuCollatorV4, SudokuJsonlDatasetV4

    datasets = [
        SudokuJsonlDatasetV4(
            args.train_jsonl,
            max_samples=args.max_train_samples,
            source_name="primary",
            group_size=args.primary_group_size,
            group_key=args.primary_group_key,
        )
    ]
    if args.synthetic_jsonl:
        datasets.append(
            SudokuJsonlDatasetV4(
                args.synthetic_jsonl,
                max_samples=args.max_synthetic_samples,
                source_name="synthetic",
                group_size=0,
                group_key=args.synthetic_group_key,
            )
        )
    corpus = MultiSourceSudokuCorpus(datasets)
    state_collator = QTRMSudokuCollatorV4(
        tokenizer,
        max_length=args.max_length,
        digit_perm_prob=args.digit_perm_prob,
        grid_perm_prob=args.grid_perm_prob,
        transpose_prob=args.transpose_prob,
        seed=args.seed,
    )
    batcher = CleanFrontierTaskBatcherV7(
        corpus=corpus,
        collator=state_collator,
        batch_size=args.batch_size,
        seed=args.seed,
        primary_source="primary",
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
    return batcher, corpus.summary()


def _next_sudoku_examples(batcher, step: int) -> Tuple[List[DirectExample], Sequence[str]]:
    state_batch = batcher.next_batch(step)
    out: List[DirectExample] = []
    for i, (puzzle, solution) in enumerate(zip(state_batch["puzzle_str"], state_batch["solution_str"])):
        row = {
            "id": f"{state_batch['task_group_id'][i]}:{state_batch['task_row_index'][i]}",
            "puzzle": puzzle,
            "solution": solution,
        }
        out.append(direct_example(row, "sudoku", i))
    return out, state_batch["task_group_id"]


def _load_maze_dataset(args):
    repo_root = Path(__file__).resolve().parents[3]
    msrc = repo_root / "matched_curation_ablation" / "src"
    if str(msrc) not in sys.path:
        sys.path.insert(0, str(msrc))
    from mvp36.maze_data import MazeJSONLDataset

    return MazeJSONLDataset(
        args.train_jsonl,
        split="train",
        teacher_jsonl=None,
        train_aug=False,
        seed=args.seed,
        strict_teacher_cache=False,
        allow_prefix_teacher=False,
        use_canonical_targets=True,
        canonical_order=args.canonical_order,
        verify_canonical_reference=False,
        canonical_relabel_answer=True,
        canonical_teacher_aug0_only=True,
    )


def _next_maze_examples(
    dataset,
    rng: random.Random,
    batch_size: int,
    example_cache: Optional[MutableMapping[int, DirectExample]] = None,
) -> List[DirectExample]:
    out = []
    for _ in range(batch_size):
        idx = rng.randrange(len(dataset))
        cached = example_cache.get(idx) if example_cache is not None else None
        if cached is None:
            item = dataset[idx]
            cached = direct_example(
                {"sample_id": item["sample_id"], "question": item["question"], "answer": item["answer"]},
                "maze",
                idx,
            )
            if example_cache is not None:
                example_cache[idx] = cached
        out.append(cached)
    return out


def _move(batch: Mapping[str, Any], device, torch_module, *, non_blocking: bool = False):
    return {
        key: value.to(device, non_blocking=bool(non_blocking))
        if torch_module.is_tensor(value)
        else value
        for key, value in batch.items()
    }


def _evaluate_loaded_model_reference(model, tokenizer, examples: Sequence[DirectExample], args, torch_module) -> Dict[str, Any]:
    was_training = bool(model.training)
    model.eval()
    predictions_path = Path(args.output_dir) / "predictions.jsonl"
    correct = parse_failures = truncated = total_tokens = 0
    max_new = args.max_new_tokens_sudoku if args.task == "sudoku" else args.max_new_tokens_maze
    old_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        with (
            predictions_path.open("w", encoding="utf-8") as out,
            torch_module.inference_mode(),
            _generation_cache_enabled(model),
        ):
            for start in range(0, len(examples), args.eval_batch_size):
                chunk = examples[start : start + args.eval_batch_size]
                texts = [_render_text(tokenizer, ex.prompt, None) for ex in chunk]
                tokenized_lengths = [
                    len(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts
                ]
                overlong = [
                    (ex.example_id, length)
                    for ex, length in zip(chunk, tokenized_lengths)
                    if length > args.max_length
                ]
                if overlong:
                    raise ValueError(
                        f"Evaluation prompts exceed max_length={args.max_length}: {overlong[:5]}. "
                        "Increase max_length; locked evaluation does not silently truncate inputs."
                    )
                enc = tokenizer(
                    texts,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                )
                enc = _move(enc, model.device, torch_module)
                generated = model.generate(
                    **enc,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
                for i, ex in enumerate(chunk):
                    # Left padding means the generated suffix starts after the padded input width.
                    suffix = generated[i, enc["input_ids"].shape[1] :]
                    raw = tokenizer.decode(suffix, skip_special_tokens=True)
                    result = score_prediction(raw, ex.target, ex.task)
                    n_tokens = int(suffix.numel())
                    was_truncated = n_tokens >= max_new and (tokenizer.eos_token_id not in suffix.tolist())
                    correct += int(result["correct"])
                    parse_failures += int(result["parse_failure"])
                    truncated += int(was_truncated)
                    total_tokens += n_tokens
                    record = {
                        "example_id": ex.example_id,
                        "task": ex.task,
                        "raw_output": raw,
                        "target": ex.target,
                        **result,
                        "truncated": bool(was_truncated),
                        "completion_tokens": n_tokens,
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        tokenizer.padding_side = old_padding
        if was_training:
            model.train()
    n = len(examples)
    return {
        "task": args.task,
        "n": n,
        "correct": correct,
        "exact_accuracy": correct / max(n, 1),
        "parse_failures": parse_failures,
        "parse_failure_rate": parse_failures / max(n, 1),
        "truncated": truncated,
        "truncation_rate": truncated / max(n, 1),
        "mean_completion_tokens": total_tokens / max(n, 1),
        "predictions_path": str(predictions_path),
    }


def _evaluate_loaded_model(model, tokenizer, examples: Sequence[DirectExample], args, torch_module) -> Dict[str, Any]:
    """Keep frozen batch boundaries; larger batches are benchmark-only candidates.

    The cache lives with this run's argument object, not in a global registry or
    the model state dict. It contains CPU prompt tensors, never model outputs.
    FIG1_REFERENCE_EXECUTION=1 retains the original evaluator for comparison.
    """
    if reference_execution():
        return _evaluate_loaded_model_reference(model, tokenizer, examples, args, torch_module)
    from .direct_eval import PromptTokenCache, evaluate_loaded_model

    cache = getattr(args, "_direct_eval_prompt_cache", None)
    if cache is None:
        cache = PromptTokenCache()
        args._direct_eval_prompt_cache = cache
    return evaluate_loaded_model(
        model, tokenizer, examples, args, torch_module,
        render_text=_render_text,
        move_batch=_move,
        score_prediction=score_prediction,
        prompt_cache=cache,
    )


def train(args) -> None:
    spec = get_variant("direct_lora_sft")
    validate_variant(spec)
    torch, F, LoraConfig, PeftModel, get_peft_model, AutoModelForCausalLM, AutoTokenizer, get_scheduler = _lazy_imports()
    from .numerics import (
        GradientGroup, LossFiniteAccumulator, clip_grad_groups_,
        validate_finite_training_state,
    )
    _set_seed(args.seed, torch)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    resume_checkpoint = _resolve_resume_checkpoint(output, args.resume_from_checkpoint)

    tokenizer = _load_compatible_tokenizer(
        args.model_name, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    dtype = torch.bfloat16 if args.bf16 and torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
    requested_target_modules = [
        x.strip() for x in args.lora_target_modules.split(",") if x.strip()
    ]
    target_modules, target_module_counts = _resolve_lora_targets(
        model, requested_target_modules
    )
    print(
        json.dumps(
            {
                "event": "lora_target_resolution",
                "requested": requested_target_modules,
                "selected": target_modules,
                "missing": [
                    name for name in requested_target_modules if name not in target_modules
                ],
                "matched_module_counts": target_module_counts,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    if resume_checkpoint is None:
        model = get_peft_model(model, lora_cfg)
    else:
        model = PeftModel.from_pretrained(
            model,
            resume_checkpoint / "lora_adapter",
            is_trainable=True,
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    trainable, total = _count_trainable(model)

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.lora_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_scheduler(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )
    resume_state = None
    if resume_checkpoint is not None:
        resume_state = _load_torch_checkpoint(torch, resume_checkpoint / "trainer_state.pt")
        saved_step = int(resume_state.get("step", -1))
        directory_step = int(resume_checkpoint.name.rsplit("-", 1)[1])
        if saved_step != directory_step:
            raise ValueError(
                f"Resume state step={saved_step} does not match {resume_checkpoint.name}"
            )
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])

    validate_finite_training_state(model.parameters(), optimizer, context="direct initialization/resume")
    numerical_norm_fallback_groups = 0

    sudoku_batcher = None
    corpus_summary = None
    maze_dataset = None
    rng = random.Random(args.seed + 17)
    reference_mode = reference_execution()
    maze_example_cache: Optional[MutableMapping[int, DirectExample]] = (
        None if reference_mode or args.task != "maze" else {}
    )
    maze_encoding_cache: Optional[
        MutableMapping[Tuple[str, str, str], Tuple[List[int], List[int]]]
    ] = None if reference_mode or args.task != "maze" else {}
    if args.task == "sudoku":
        sudoku_batcher, corpus_summary = _load_sudoku_sampler(args, tokenizer)
    else:
        maze_dataset = _load_maze_dataset(args)

    eval_examples = _load_direct_rows(args.task, args.eval_jsonl, args.max_eval_samples)
    runtime_path = output / "runtime_manifest.json"
    runtime = {
        "variant": spec.key,
        "task": args.task,
        "seed": args.seed,
        "model_name": args.model_name,
        "output_interface": spec.output_interface,
        "recurrence_horizon": spec.recurrence_horizon,
        "process_supervision": spec.process_supervision,
        "teacher_usage": spec.teacher_usage,
        "cfc_probe_selection": spec.cfc_probe_selection,
        "defect_regularizer": spec.defect_regularizer,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "parameter_count_scope": "language_model_with_lora",
        "requested_lora_targets": requested_target_modules,
        "selected_lora_targets": target_modules,
        "lora_target_modules": target_modules,
        "matched_lora_module_counts": target_module_counts,
        "native_thinking": False,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "sample_budget": {
            "optimizer_steps": args.max_steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "examples_per_optimizer_step": args.batch_size * args.grad_accum,
            "total_train_examples": args.max_steps * args.batch_size * args.grad_accum,
        },
        "corpus_summary": corpus_summary,
        "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else "",
        "command": " ".join(sys.argv),
    }
    direct_audit = execution_audit(
        task=args.task,
        pipeline={
            "maze_example_cache": bool(maze_example_cache is not None),
            "maze_token_cache": bool(maze_encoding_cache is not None),
            "pin_memory": bool(not reference_mode and device.type == "cuda"),
            "non_blocking_h2d": bool(not reference_mode and device.type == "cuda"),
            "prefetch": False,
            "sampler_score_transfer": "per_microbatch" if reference_mode else "once_per_optimizer_step",
            "token_counter_device": device.type if reference_mode else "cpu",
            "direct_performance_revision": "h200-direct-v2-20260911",
            "eval_prompt_cache": not reference_mode,
            "eval_output_transfer": "per_example" if reference_mode else "once_per_batch",
            "eval_batch_size": args.eval_batch_size,
            "eval_batch_shape_changed": False,
        },
    )
    runtime["figure1_execution"] = direct_audit
    runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    tokenizer.save_pretrained(output / "tokenizer")

    if args.dry_run:
        print(json.dumps(runtime, indent=2))
        return

    metrics_path = output / "metrics.jsonl"
    best_acc = float(resume_state.get("best_acc", -1.0)) if resume_state else -1.0
    best_step = int(resume_state.get("best_step", -1)) if resume_state else -1
    optimizer.zero_grad(set_to_none=True)
    token_count = int(resume_state.get("token_count", 0)) if resume_state else 0
    lm_forwards = int(resume_state.get("lm_forwards", 0)) if resume_state else 0
    elapsed_before_resume = float(resume_state.get("wall_seconds", 0.0)) if resume_state else 0.0
    started = time.time() - elapsed_before_resume
    start_step = int(resume_state.get("step", 0)) + 1 if resume_state else 1
    input_hash = RollingInputHash(
        str(resume_state.get("input_rolling_sha256", "")) if resume_state else "",
        int(resume_state.get("input_batches_hashed", 0)) if resume_state else 0,
    )
    if resume_state:
        if "python_random_state" in resume_state:
            random.setstate(resume_state["python_random_state"])
        if "torch_rng_state" in resume_state:
            torch.set_rng_state(resume_state["torch_rng_state"])
        if torch.cuda.is_available() and "cuda_rng_state_all" in resume_state:
            torch.cuda.set_rng_state_all(resume_state["cuda_rng_state_all"])
        if maze_dataset is not None and "maze_rng_state" in resume_state:
            rng.setstate(resume_state["maze_rng_state"])
        if sudoku_batcher is not None:
            if "sudoku_batcher_state" in resume_state:
                sudoku_batcher.load_state_dict(resume_state["sudoku_batcher_state"])
            collator_rng = getattr(getattr(sudoku_batcher, "collator", None), "rng", None)
            if collator_rng is not None and "sudoku_collator_rng_state" in resume_state:
                collator_rng.setstate(resume_state["sudoku_collator_rng_state"])
        print(
            json.dumps(
                {
                    "resume_checkpoint": str(resume_checkpoint),
                    "resume_step": start_step - 1,
                    "tokens_seen": token_count,
                    "lm_forwards": lm_forwards,
                    "wall_seconds": elapsed_before_resume,
                }
            ),
            flush=True,
        )
    model.train()
    for step in range(start_step, args.max_steps + 1):
        loss_finiteness = LossFiniteAccumulator()
        aggregate_group_ids: List[str] = []
        aggregate_group_scores: List[float] = []
        pending_group_losses: List[Any] = []
        should_log = step % args.logging_steps == 0
        telemetry = DeferredScalarAccumulator()
        logging_loss: Any = 0.0 if reference_mode else torch.zeros((), device=device)
        for micro in range(args.grad_accum):
            if args.task == "sudoku":
                examples, group_ids = _next_sudoku_examples(sudoku_batcher, step)
            else:
                examples = _next_maze_examples(
                    maze_dataset,
                    rng,
                    args.batch_size,
                    maze_example_cache,
                )
                group_ids = []
            batch = _encode_training_batch(
                tokenizer,
                examples,
                args.max_length,
                torch,
                maze_encoding_cache,
            )
            input_hash.update(
                sample_ids=[example.example_id for example in examples],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            if not reference_mode:
                # Count the unchanged CPU mask before H2D.  A Python integer
                # also keeps large logging windows and resumed totals exact.
                token_count += int(batch["attention_mask"].sum().item())
            batch = pin_cpu_batch(
                batch,
                enabled=bool(not reference_mode and device.type == "cuda"),
            )
            batch = _move(
                batch,
                device,
                torch,
                non_blocking=bool(not reference_mode and device.type == "cuda"),
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bool(args.bf16 and torch.cuda.is_available())):
                outputs = model(**batch)
                loss = outputs.loss / args.grad_accum
            loss_finiteness.add(loss)
            loss.backward()
            lm_forwards += 1
            if reference_mode:
                token_count += int(batch["attention_mask"].sum().item())
                if should_log:
                    logging_loss += float(loss.detach().item())
            else:
                if should_log:
                    logging_loss = logging_loss + loss.detach()
            if group_ids:
                per_ex = _per_example_nll(outputs.logits.detach(), batch["labels"], F)
                aggregate_group_ids.extend(group_ids)
                if reference_mode:
                    aggregate_group_scores.extend([min(max(float(x) / 8.0, 0.0), 1.0) for x in per_ex.cpu().tolist()])
                else:
                    pending_group_losses.append(per_ex)
        clip_report = clip_grad_groups_(
            [GradientGroup("lora", trainable_parameters, args.max_grad_norm)],
            loss_finite=loss_finiteness.flag, step=step,
        )
        numerical_norm_fallback_groups += len(clip_report.fallback_groups)
        direct_audit["numerical_norm_fallback_groups"] = numerical_norm_fallback_groups
        direct_audit["numerical_guarded_updates_this_run"] = step - start_step + 1
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if sudoku_batcher is not None and aggregate_group_ids:
            if not reference_mode:
                aggregate_group_scores = _deferred_group_scores(pending_group_losses, torch)
            sudoku_batcher.update(aggregate_group_ids, aggregate_group_scores)

        if should_log:
            telemetry.add("train_loss", logging_loss)
        synchronized = telemetry.averages(clear=False) if should_log else {}

        if should_log:
            row = {
                "step": step,
                "train_loss": float(synchronized.get("train_loss", 0.0)),
                "lr": scheduler.get_last_lr()[0],
                "tokens_seen": token_count,
                "lm_forwards": lm_forwards,
                "wall_seconds": time.time() - started,
                **direct_audit,
                **input_hash.evidence(),
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            update_json_audit(runtime_path, {**direct_audit, **input_hash.evidence()})

        if step % args.eval_steps == 0 or step == args.max_steps:
            eval_started = time.perf_counter()
            result = _evaluate_loaded_model(model, tokenizer, eval_examples, args, torch)
            result.update(
                {
                    "step": step,
                    "eval_wall_seconds": time.perf_counter() - eval_started,
                    "eval_timing_scope": "host_wall_including_tokenization_generation_decode_and_prediction_io",
                    "tokens_seen": token_count,
                    "lm_forwards": lm_forwards,
                    **direct_audit,
                    **input_hash.evidence(),
                }
            )
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result) + "\n")
            acc = float(result["exact_accuracy"])
            if acc > best_acc:
                best_acc, best_step = acc, step
                best_dir = output / "best-exact"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_dir / "lora_adapter")
                tokenizer.save_pretrained(best_dir / "tokenizer")
                (best_dir / "selection.json").write_text(
                    json.dumps({"checkpoint_step": step, "metric": "dev_exact", "value": acc}, indent=2),
                    encoding="utf-8",
                )
            model.train()

        if step % args.save_steps == 0:
            ckpt = output / f"checkpoint-{step}"
            ckpt.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt / "lora_adapter")
            trainer_state: Dict[str, Any] = {
                "schema": "table2-direct-lora-trainer-state-v2",
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "token_count": token_count,
                "lm_forwards": lm_forwards,
                "best_acc": best_acc,
                "best_step": best_step,
                "wall_seconds": time.time() - started,
                **input_hash.evidence(),
                "python_random_state": random.getstate(),
                "torch_rng_state": torch.get_rng_state(),
            }
            if torch.cuda.is_available():
                trainer_state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
            if maze_dataset is not None:
                trainer_state["maze_rng_state"] = rng.getstate()
            if sudoku_batcher is not None:
                trainer_state["sudoku_batcher_state"] = sudoku_batcher.state_dict()
                collator_rng = getattr(getattr(sudoku_batcher, "collator", None), "rng", None)
                if collator_rng is not None:
                    trainer_state["sudoku_collator_rng_state"] = collator_rng.getstate()
            _atomic_torch_save(torch, trainer_state, ckpt / "trainer_state.pt")

    summary = {
        "variant": spec.key,
        "task": args.task,
        "seed": args.seed,
        "best_dev_exact": best_acc,
        "best_step": best_step,
        "tokens_seen": token_count,
        "lm_forwards": lm_forwards,
        "wall_seconds": time.time() - started,
        **direct_audit,
        **input_hash.evidence(),
    }
    (output / "best_exact.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    update_json_audit(runtime_path, {**direct_audit, **input_hash.evidence()})


def evaluate(args) -> None:
    key = "unadapted" if not args.adapter_dir else "direct_lora_sft"
    spec = get_variant(key)
    validate_variant(spec)
    torch, _, _, PeftModel, _, AutoModelForCausalLM, AutoTokenizer, _ = _lazy_imports()
    _set_seed(args.seed, torch)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer_source = Path(args.adapter_dir) / "tokenizer" if args.adapter_dir and (Path(args.adapter_dir) / "tokenizer").exists() else args.model_name
    tokenizer = _load_compatible_tokenizer(
        tokenizer_source, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if args.bf16 and torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    if args.adapter_dir:
        adapter_path = Path(args.adapter_dir)
        if (adapter_path / "lora_adapter").exists():
            adapter_path = adapter_path / "lora_adapter"
        model = PeftModel.from_pretrained(model, str(adapter_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    trainable, total = _count_trainable(model)
    examples = _load_direct_rows(args.task, args.eval_jsonl, args.max_eval_samples)
    runtime = {
        "variant": key,
        "task": args.task,
        "seed": args.seed,
        "model_name": args.model_name,
        "output_interface": spec.output_interface,
        "recurrence_horizon": spec.recurrence_horizon,
        "process_supervision": spec.process_supervision,
        "teacher_usage": spec.teacher_usage,
        "cfc_probe_selection": spec.cfc_probe_selection,
        "defect_regularizer": spec.defect_regularizer,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "adapter_dir": args.adapter_dir,
        "native_thinking": False,
        "command": " ".join(sys.argv),
    }
    (output / "runtime_manifest.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    if args.dry_run:
        print(json.dumps(runtime, indent=2))
        return
    result = _evaluate_loaded_model(model, tokenizer, examples, args, torch)
    result.update({"variant": key, "seed": args.seed, "model_name": args.model_name})
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", choices=("sudoku", "maze"), required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--eval_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--max_eval_samples", type=int, default=0)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--max_new_tokens_sudoku", type=int, default=128)
    parser.add_argument("--max_new_tokens_maze", type=int, default=1100)
    parser.add_argument("--bf16", type=int, default=1)
    parser.add_argument("--trust_remote_code", type=int, default=1)
    parser.add_argument("--dry_run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Direct-output baselines for Table 2")
    sub = parser.add_subparsers(dest="mode", required=True)
    train_p = sub.add_parser("train", help="Train Direct LoRA SFT")
    _common(train_p)
    train_p.add_argument("--train_jsonl", required=True)
    train_p.add_argument("--synthetic_jsonl", default="")
    train_p.add_argument("--max_train_samples", type=int, default=0)
    train_p.add_argument("--max_synthetic_samples", type=int, default=0)
    train_p.add_argument("--primary_group_size", type=int, default=101)
    train_p.add_argument("--primary_group_key", default="")
    train_p.add_argument("--synthetic_group_key", default="")
    train_p.add_argument("--batch_size", type=int, default=1)
    train_p.add_argument("--grad_accum", type=int, default=16)
    train_p.add_argument("--max_steps", type=int, default=50000)
    train_p.add_argument("--lora_lr", type=float, default=1e-5)
    train_p.add_argument("--weight_decay", type=float, default=0.01)
    train_p.add_argument("--warmup_steps", type=int, default=500)
    train_p.add_argument("--max_grad_norm", type=float, default=0.5)
    train_p.add_argument("--logging_steps", type=int, default=20)
    train_p.add_argument("--eval_steps", type=int, default=500)
    train_p.add_argument("--save_steps", type=int, default=1000)
    train_p.add_argument("--gradient_checkpointing", type=int, default=1)
    train_p.add_argument(
        "--resume_from_checkpoint",
        default="",
        help="Checkpoint directory to resume, or 'auto' for the latest complete checkpoint in output_dir.",
    )
    train_p.add_argument("--lora_rank", type=int, default=16)
    train_p.add_argument("--lora_alpha", type=int, default=32)
    train_p.add_argument("--lora_dropout", type=float, default=0.05)
    train_p.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    train_p.add_argument("--digit_perm_prob", type=float, default=1.0)
    train_p.add_argument("--grid_perm_prob", type=float, default=1.0)
    train_p.add_argument("--transpose_prob", type=float, default=0.5)
    train_p.add_argument("--task_primary_prob_start", type=float, default=0.15)
    train_p.add_argument("--task_primary_prob_end", type=float, default=0.45)
    train_p.add_argument("--task_source_ramp_steps", type=int, default=45000)
    train_p.add_argument("--task_uniform_strength", type=float, default=0.30)
    train_p.add_argument("--task_coverage_strength", type=float, default=0.35)
    train_p.add_argument("--task_frontier_strength", type=float, default=0.30)
    train_p.add_argument("--task_hard_strength", type=float, default=0.05)
    train_p.add_argument("--task_frontier_quantile", type=float, default=0.55)
    train_p.add_argument("--task_frontier_temperature", type=float, default=0.18)
    train_p.add_argument("--task_frontier_min_temperature", type=float, default=0.06)
    train_p.add_argument("--task_hard_power", type=float, default=1.5)
    train_p.add_argument("--task_difficulty_ema", type=float, default=0.97)
    train_p.add_argument("--task_probability_refresh_steps", type=int, default=50)
    train_p.add_argument("--canonical_order", default="DLRU")

    eval_p = sub.add_parser("eval", help="Evaluate unadapted or Direct LoRA SFT")
    _common(eval_p)
    eval_p.add_argument("--adapter_dir", default="")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
