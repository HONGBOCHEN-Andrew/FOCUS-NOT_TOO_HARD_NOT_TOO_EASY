"""Exact-input Direct LoRA evaluation helpers, independent of the trainer.

The default path keeps the reference batch boundaries and tokenizer calls.  A
cache stores native *batch* encodings rather than rebuilding them from single
prompt IDs: some tokenizers add special tokens only in the former call.  Reuse
one ``PromptTokenCache`` across evaluations of a fixed tokenizer and renderer.

Larger batches are an explicit, review-required experiment.  Greedy decoding
does not guarantee bitwise-identical outputs when floating-point batch shapes
change.  ``compare_generation_audits`` checks the complete observed outputs;
it cannot certify equivalence for other checkpoints or hardware.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, MutableSequence, Optional, Sequence


def _tokenizer_fingerprint(tokenizer) -> str:
    attributes = (
        "chat_template", "special_tokens_map", "added_tokens_decoder",
        "pad_token_id", "eos_token_id", "bos_token_id", "unk_token_id",
        "model_input_names", "model_max_length", "padding_side", "truncation_side",
        "add_bos_token", "add_eos_token", "clean_up_tokenization_spaces",
        "split_special_tokens", "init_kwargs",
    )
    state = {name: getattr(tokenizer, name, None) for name in attributes}
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if callable(getattr(backend, "to_str", None)):
        backend_state = json.loads(backend.to_str())
        # Fast tokenizers mutate these transient fields during each batch call.
        # This evaluator fixes both at the call site, not from backend defaults.
        backend_state.pop("padding", None)
        backend_state.pop("truncation", None)
        state["backend"] = backend_state
    elif callable(getattr(tokenizer, "get_vocab", None)):
        state["vocab"] = tokenizer.get_vocab()
    serialized = json.dumps(state, sort_keys=True, ensure_ascii=False, default=repr)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _copy_encoding(encoding: Mapping[str, Any], torch_module) -> Dict[str, Any]:
    return {
        key: value.detach().cpu().clone()
        if torch_module.is_tensor(value)
        else copy.deepcopy(value)
        for key, value in encoding.items()
    }


class PromptTokenCache:
    """CPU-only cache of rendered prompts, length checks, and native batches.

    Tokenizer object, renderer identity, template, special-token configuration,
    and vocabulary/backend changes invalidate the cache.  For a custom renderer
    with mutable closure state, or a tokenizer with other custom mutable state,
    call ``clear()`` after a change.  Instances are not thread-safe.  Cached
    tensors are copied on return so a model/mover cannot corrupt future runs.
    """

    def __init__(self) -> None:
        self._tokenizer = None
        self._renderer = None
        self._fingerprint = None
        self._prompts: Dict[str, tuple[str, int]] = {}
        self._batches: Dict[tuple[str, ...], Dict[str, Any]] = {}
        self.batch_hits = 0
        self.batch_misses = 0

    def clear(self) -> None:
        self._tokenizer = self._renderer = self._fingerprint = None
        self._prompts.clear()
        self._batches.clear()
        self.batch_hits = self.batch_misses = 0

    def prepare(self, tokenizer, render_text: Callable) -> None:
        fingerprint = _tokenizer_fingerprint(tokenizer)
        if (
            self._tokenizer is not tokenizer
            or self._renderer is not render_text
            or self._fingerprint != fingerprint
        ):
            self.clear()
            self._tokenizer = tokenizer
            self._renderer = render_text
            self._fingerprint = fingerprint

    def encoded_batch(self, examples: Sequence, *, max_length: int, torch_module):
        if self._tokenizer is None or self._renderer is None:
            raise RuntimeError("Call PromptTokenCache.prepare before encoded_batch")
        tokenizer = self._tokenizer
        prompts = tuple(ex.prompt for ex in examples)
        for prompt in prompts:
            if prompt not in self._prompts:
                text = self._renderer(tokenizer, prompt, None)
                length = len(tokenizer(text, add_special_tokens=False)["input_ids"])
                self._prompts[prompt] = (text, length)
        texts = [self._prompts[prompt][0] for prompt in prompts]
        lengths = [self._prompts[prompt][1] for prompt in prompts]
        _check_lengths(examples, lengths, max_length)
        if prompts not in self._batches:
            # Deliberately retain the reference call's default special-token
            # behavior, extra model inputs, order, and exact padding boundaries.
            encoding = tokenizer(
                texts, padding=True, truncation=False, return_tensors="pt"
            )
            self._batches[prompts] = _copy_encoding(encoding, torch_module)
            self.batch_misses += 1
        else:
            self.batch_hits += 1
        return _copy_encoding(self._batches[prompts], torch_module)

    def stats(self) -> Dict[str, int]:
        return {
            "prompts": len(self._prompts),
            "batches": len(self._batches),
            "batch_hits": self.batch_hits,
            "batch_misses": self.batch_misses,
        }


def _check_lengths(examples: Sequence, lengths: Sequence[int], max_length: int) -> None:
    overlong = [
        (ex.example_id, length)
        for ex, length in zip(examples, lengths)
        if length > max_length
    ]
    if overlong:
        raise ValueError(
            f"Evaluation prompts exceed max_length={max_length}: {overlong[:5]}. "
            "Increase max_length; locked evaluation does not silently truncate inputs."
        )


@contextlib.contextmanager
def _evaluation_state(model, tokenizer):
    was_training = bool(model.training)
    old_padding = tokenizer.padding_side
    config = getattr(model, "config", None)
    has_cache = config is not None and hasattr(config, "use_cache")
    old_cache = getattr(config, "use_cache", None)
    try:
        model.eval()
        tokenizer.padding_side = "left"
        if has_cache:
            config.use_cache = True
        yield
    finally:
        tokenizer.padding_side = old_padding
        if has_cache:
            config.use_cache = old_cache
        if was_training:
            model.train()


def evaluate_loaded_model(
    model,
    tokenizer,
    examples: Sequence,
    args,
    torch_module,
    *,
    render_text: Callable,
    move_batch: Callable,
    score_prediction: Callable,
    prompt_cache: Optional[PromptTokenCache] = None,
    eval_batch_size_override: Optional[int] = None,
    generation_audit: Optional[MutableSequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Write reference-compatible predictions and return unchanged metric keys.

    ``render_text(tokenizer, prompt, None)``, ``move_batch(enc, device, torch)``
    and ``score_prediction(raw, target, task)`` are trainer-provided callbacks.
    No cache is attached to the model implicitly.  The optional audit list is
    appended to with complete CPU suffix IDs, including EOS and batch padding.
    ``completion_tokens`` intentionally counts that padding, as the old loop
    does.  Increasing batch size can therefore change this metric even when all
    decoded answers agree; the evaluator does not silently redefine it.
    """
    batch_size = args.eval_batch_size if eval_batch_size_override is None else eval_batch_size_override
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Evaluation batch size must be a positive integer")
    if eval_batch_size_override is not None and batch_size != args.eval_batch_size:
        warnings.warn(
            "Direct evaluation batch shape changed explicitly; floating-point greedy "
            "outputs are not guaranteed bitwise identical. Compare full generation "
            "audits and review the protocol before using these results.",
            UserWarning,
            stacklevel=2,
        )
    predictions_path = Path(args.output_dir) / "predictions.jsonl"
    correct = parse_failures = truncated = total_tokens = 0
    max_new = args.max_new_tokens_sudoku if args.task == "sudoku" else args.max_new_tokens_maze
    with _evaluation_state(model, tokenizer):
        if prompt_cache is not None:
            prompt_cache.prepare(tokenizer, render_text)
        with predictions_path.open("w", encoding="utf-8") as out, torch_module.inference_mode():
            for start in range(0, len(examples), batch_size):
                chunk = examples[start : start + batch_size]
                if prompt_cache is None:
                    texts = [render_text(tokenizer, ex.prompt, None) for ex in chunk]
                    lengths = [
                        len(tokenizer(text, add_special_tokens=False)["input_ids"])
                        for text in texts
                    ]
                    _check_lengths(chunk, lengths, args.max_length)
                    enc = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
                else:
                    enc = prompt_cache.encoded_batch(
                        chunk, max_length=args.max_length, torch_module=torch_module
                    )
                enc = move_batch(enc, model.device, torch_module)
                generated = model.generate(
                    **enc,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
                # One batch D2H transfer, followed only by CPU decode/list work.
                # Keep the entire padded suffix, exactly as the reference loop.
                suffixes = generated[:, enc["input_ids"].shape[1] :].detach().cpu()
                for i, ex in enumerate(chunk):
                    suffix = suffixes[i]
                    raw = tokenizer.decode(suffix, skip_special_tokens=True)
                    result = score_prediction(raw, ex.target, ex.task)
                    token_ids = suffix.tolist()
                    n_tokens = int(suffix.numel())
                    was_truncated = n_tokens >= max_new and tokenizer.eos_token_id not in token_ids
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
                    if generation_audit is not None:
                        generation_audit.append({
                            "example_id": ex.example_id,
                            "task": ex.task,
                            "target": ex.target,
                            "raw_output": raw,
                            "completion_token_ids": token_ids,
                            "score": copy.deepcopy(result),
                            "truncated": bool(was_truncated),
                            "completion_tokens": n_tokens,
                        })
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


def compare_generation_audits(
    reference: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    *,
    reference_batch_size: Optional[int] = None,
    candidate_batch_size: Optional[int] = None,
    reference_metrics: Optional[Mapping[str, Any]] = None,
    candidate_metrics: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare full records in order, with no prefix sampling or text normalization.

    Token equality includes batch padding; differing batch shapes can change
    token records while raw outputs and scores remain equal.  Mismatch entries
    retain both complete records so an audit never hides an omitted suffix.
    Only the output-location metric is excluded from metric comparison.
    """
    fields = ("raw_output", "completion_token_ids", "score")
    equal = {field: len(reference) == len(candidate) for field in fields}
    mismatches = []
    for index in range(max(len(reference), len(candidate))):
        left = reference[index] if index < len(reference) else None
        right = candidate[index] if index < len(candidate) else None
        for field in fields:
            equal[field] = equal[field] and left is not None and right is not None and left[field] == right[field]
        if left != right:
            mismatches.append({"index": index, "reference": left, "candidate": right})
    identity = lambda row: (row["example_id"], row["task"], row["target"])
    shapes_known = reference_batch_size is not None and candidate_batch_size is not None
    shape_change = reference_batch_size != candidate_batch_size if shapes_known else None
    comparable_metrics = reference_metrics is not None and candidate_metrics is not None
    clean_metrics = lambda metrics: {key: value for key, value in metrics.items() if key != "predictions_path"}
    return {
        "reference_count": len(reference),
        "candidate_count": len(candidate),
        "same_example_order": [identity(row) for row in reference] == [identity(row) for row in candidate],
        "raw_output_equal": equal["raw_output"],
        "completion_token_ids_equal": equal["completion_token_ids"],
        "score_equal": equal["score"],
        "records_equal": not mismatches,
        "metrics_equal": clean_metrics(reference_metrics) == clean_metrics(candidate_metrics) if comparable_metrics else None,
        "batch_shape_changed": shape_change,
        "protocol_review_required": shape_change is not False,
        "mismatches": mismatches,
    }
