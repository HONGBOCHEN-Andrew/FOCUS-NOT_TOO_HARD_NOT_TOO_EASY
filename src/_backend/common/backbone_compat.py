"""Backbone loading and tokenizer compatibility helpers for FOCUS.

The source-task solvers only need token-level hidden states from a causal language
model.  This module keeps model-family handling out of the Sudoku and Maze
algorithms so the scientific variable is the backbone, not a forked trainer.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


REFERENCE_EXECUTION_ENV = "FIG1_REFERENCE_EXECUTION"
OPTIMIZED_EXECUTION_MODE = "optimized"
REFERENCE_EXECUTION_MODE = "reference"
OPTIMIZED_HIDDEN_FORWARD_MODE = "transformer_body_last_hidden_state"
REFERENCE_HIDDEN_FORWARD_MODE = "causal_lm_full_logits_all_hidden_states"


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name, default)
    except Exception:
        return default


def _positive_int(value: Any) -> Optional[int]:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _module_width(module: Any) -> Optional[int]:
    if module is None:
        return None
    for field in ("in_features", "embedding_dim", "hidden_size"):
        width = _positive_int(_safe_getattr(module, field))
        if width is not None:
            return width
    weight = _safe_getattr(module, "weight")
    shape = _safe_getattr(weight, "shape")
    if shape is not None and len(shape) >= 2:
        return _positive_int(shape[-1])
    return None


def _iter_configs(model: Any) -> Iterable[Any]:
    roots = [model]
    for field in ("base_model", "model", "language_model", "module"):
        child = _safe_getattr(model, field)
        if child is not None:
            roots.append(child)

    queue: List[Any] = []
    for root in roots:
        config = _safe_getattr(root, "config")
        if config is not None:
            queue.append(config)

    seen = set()
    while queue:
        config = queue.pop(0)
        if id(config) in seen:
            continue
        seen.add(id(config))
        yield config

        get_text_config = _safe_getattr(config, "get_text_config")
        if callable(get_text_config):
            try:
                text_config = get_text_config()
            except Exception:
                text_config = None
            if text_config is not None:
                queue.append(text_config)
        for field in ("text_config", "llm_config", "language_config", "decoder_config"):
            child = _safe_getattr(config, field)
            if child is not None:
                queue.append(child)


def infer_lm_hidden_size(model: Any, default: int = 4096) -> int:
    """Infer the width of the actual token hidden states.

    Gemma 3 stores this value under ``text_config`` while PEFT adds wrapper
    layers.  Looking at embeddings first avoids accidentally reading the vision
    tower width.
    """

    for getter_name in ("get_output_embeddings", "get_input_embeddings"):
        getter = _safe_getattr(model, getter_name)
        if callable(getter):
            try:
                width = _module_width(getter())
            except Exception:
                width = None
            if width is not None:
                return width

    for config in _iter_configs(model):
        for field in ("hidden_size", "n_embd", "d_model", "model_dim"):
            width = _positive_int(_safe_getattr(config, field))
            if width is not None:
                return width
    return int(default)


def load_tokenizer_compat(model_name: str, trust_remote_code: bool = True):
    """Load a text tokenizer, including the legacy Qwen list/dict workaround."""

    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            extra_special_tokens={},
        )
    except (AttributeError, TypeError) as error:
        model_path = Path(model_name)
        tokenizer_config = model_path / "tokenizer_config.json"
        if "keys" not in str(error) or not tokenizer_config.is_file():
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        else:
            payload = json.loads(tokenizer_config.read_text(encoding="utf-8"))
            if not isinstance(payload.get("extra_special_tokens"), list):
                raise
            scratch = Path(tempfile.mkdtemp(prefix="focus_tokenizer_compat_"))
            atexit.register(shutil.rmtree, scratch, ignore_errors=True)
            payload["extra_special_tokens"] = {}
            for source in model_path.iterdir():
                target = scratch / source.name
                if source.name == "tokenizer_config.json":
                    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                else:
                    os.symlink(source, target, target_is_directory=source.is_dir())
            tokenizer = AutoTokenizer.from_pretrained(str(scratch), trust_remote_code=trust_remote_code)

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"Tokenizer for {model_name!r} has neither pad_token nor eos_token")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_hidden_state_lm(
    model_name: str,
    *,
    torch_dtype: Any,
    trust_remote_code: bool = True,
    low_cpu_mem_usage: bool = True,
):
    """Load the LM that supplies the recurrent solver's task representation.

    Current Transformers maps Gemma3Config to Gemma3ForConditionalGeneration
    even through AutoModelForCausalLM.  The explicit fallback keeps the code
    usable with earlier compatible Transformers releases.
    """

    from transformers import AutoModelForCausalLM

    kwargs = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": low_cpu_mem_usage,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except ValueError as error:
        if "gemma3" not in str(error).lower():
            raise
        from transformers import Gemma3ForConditionalGeneration

        model = Gemma3ForConditionalGeneration.from_pretrained(model_name, **kwargs)

    configure_hidden_state_lm(model)
    return model


def configure_hidden_state_lm(model: Any) -> None:
    """Disable KV caching on both top-level and nested text configs."""

    for config in _iter_configs(model):
        if hasattr(config, "use_cache"):
            config.use_cache = False


def reference_execution_enabled(environ: Optional[Dict[str, str]] = None) -> bool:
    """Return whether the Figure-1 parity/reference execution path is requested.

    The switch is deliberately strict. A misspelled value must not silently
    select a different numerical implementation for a formal run.
    """

    source = os.environ if environ is None else environ
    raw = str(source.get(REFERENCE_EXECUTION_ENV, "0")).strip()
    if raw in {"", "0"}:
        return False
    if raw == "1":
        return True
    raise ValueError(f"{REFERENCE_EXECUTION_ENV} must be 0 or 1, got {raw!r}")


def execution_mode(environ: Optional[Dict[str, str]] = None) -> str:
    return REFERENCE_EXECUTION_MODE if reference_execution_enabled(environ) else OPTIMIZED_EXECUTION_MODE


def hidden_forward_mode(environ: Optional[Dict[str, str]] = None) -> str:
    return (
        REFERENCE_HIDDEN_FORWARD_MODE
        if reference_execution_enabled(environ)
        else OPTIMIZED_HIDDEN_FORWARD_MODE
    )


def _unwrap_lora_causal_lm(model: Any) -> Any:
    """Resolve a PEFT LoRA wrapper to its adapter-injected causal LM."""

    current = model
    seen = set()
    for _ in range(8):
        if id(current) in seen:
            break
        seen.add(id(current))
        getter = _safe_getattr(current, "get_base_model")
        if not callable(getter):
            break
        try:
            candidate = getter()
        except Exception:
            break
        if candidate is None or candidate is current:
            break
        current = candidate
    return current


def resolve_hidden_state_backbone(model: Any) -> Any:
    """Return the decoder body for Qwen, Llama, Granite, or compatible LMs.

    The Figure-1 families expose the decoder as ``ForCausalLM.model``. The
    additional paths support compatible remote-code wrappers without silently
    falling back to the expensive vocabulary-head forward.
    """

    causal_lm = _unwrap_lora_causal_lm(model)
    decoder_getter = _safe_getattr(causal_lm, "get_decoder")
    if callable(decoder_getter):
        try:
            decoder = decoder_getter()
        except Exception:
            decoder = None
        if decoder is not None and decoder is not causal_lm and callable(decoder):
            return decoder

    candidates = (
        ("model",),
        ("transformer",),
        ("language_model", "model"),
        ("language_model",),
    )
    for path in candidates:
        candidate = causal_lm
        for field in path:
            candidate = _safe_getattr(candidate, field)
            if candidate is None:
                break
        if candidate is not None and candidate is not causal_lm and callable(candidate):
            return candidate

    raise RuntimeError(
        "Cannot resolve a hidden-state-only transformer body for "
        f"{type(causal_lm).__module__}.{type(causal_lm).__name__}. "
        f"Set {REFERENCE_EXECUTION_ENV}=1 only for the explicit parity/reference run."
    )


def forward_last_hidden_state(
    model: Any,
    *,
    input_ids: Any,
    attention_mask: Any,
    reference: Optional[bool] = None,
) -> Any:
    """Return final token states without logits or an all-layer state tuple.

    Optimized execution calls the adapter-injected transformer body directly.
    Reference execution reproduces the previous causal-LM call and exists only
    for the numerical parity gate.
    """

    use_reference = reference_execution_enabled() if reference is None else bool(reference)
    if use_reference:
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        states = _safe_getattr(output, "hidden_states")
        if states is not None and len(states) > 0:
            return states[-1]
        final = _safe_getattr(output, "last_hidden_state")
        if final is not None:
            return final
        raise RuntimeError("Reference causal-LM output does not expose hidden states")

    decoder = resolve_hidden_state_backbone(model)
    output = decoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=False,
        use_cache=False,
        return_dict=True,
    )
    final = _safe_getattr(output, "last_hidden_state")
    if final is not None:
        return final
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise RuntimeError("Hidden-state-only transformer output does not expose last_hidden_state")


def resolve_lora_target_modules(model: Any, requested: Sequence[str]) -> List[str]:
    """Return requested LoRA leaf modules that exist in this architecture."""

    requested_clean = list(dict.fromkeys(str(item).strip() for item in requested if str(item).strip()))
    leaf_counts = Counter(name.rsplit(".", 1)[-1] for name, _ in model.named_modules() if name)
    selected = [name for name in requested_clean if leaf_counts.get(name, 0) > 0]
    if not selected:
        raise ValueError(
            "None of the requested LoRA targets exist in the loaded model: "
            f"requested={requested_clean}"
        )
    event = {
        "event": "lora_target_resolution",
        "requested": requested_clean,
        "selected": selected,
        "missing": [name for name in requested_clean if name not in selected],
        "matched_module_counts": {name: int(leaf_counts[name]) for name in selected},
    }
    print(json.dumps(event, sort_keys=True), flush=True)
    return selected


def parameter_counts(model: Any) -> Dict[str, int]:
    total = 0
    trainable = 0
    for parameter in model.parameters():
        count = int(parameter.numel())
        total += count
        if parameter.requires_grad:
            trainable += count
    return {"total_parameters": total, "trainable_parameters": trainable}


def write_runtime_manifest(
    output_dir: str,
    *,
    model_name: str,
    model: Any,
    requested_targets: Sequence[str],
    selected_targets: Sequence[str],
    task: str,
) -> str:
    """Record the effective adapter surface for a paper-auditable comparison."""

    config = _safe_getattr(model, "config")
    mode = execution_mode()
    forward_module = model if mode == REFERENCE_EXECUTION_MODE else resolve_hidden_state_backbone(model)
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "task": str(task),
        "model_name": str(model_name),
        "execution_mode": mode,
        "hidden_forward_mode": hidden_forward_mode(),
        "hidden_forward_module": (
            f"{type(forward_module).__module__}.{type(forward_module).__name__}"
        ),
        "reference_execution_env": REFERENCE_EXECUTION_ENV,
        "model_type": str(_safe_getattr(config, "model_type", "MISSING")),
        "architectures": list(_safe_getattr(config, "architectures", []) or []),
        "hidden_size": infer_lm_hidden_size(model),
        "requested_lora_targets": list(requested_targets),
        "selected_lora_targets": list(selected_targets),
        **parameter_counts(model),
    }
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "backbone_runtime_manifest.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps({"event": "backbone_runtime_manifest", "path": path, **payload}, sort_keys=True), flush=True)
    return path


def update_runtime_parameter_counts(output_dir: str, model: Any) -> str:
    """Replace LM-only counts with counts for the complete recurrent solver."""

    path = os.path.join(output_dir, "backbone_runtime_manifest.json")
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    lm_counts = {
        "language_model_total_parameters": payload.get("total_parameters"),
        "language_model_trainable_parameters": payload.get("trainable_parameters"),
    }
    payload.update(lm_counts)
    payload.update(parameter_counts(model))
    payload["parameter_count_scope"] = "complete_recurrent_solver"
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(temporary, path)
    print(
        json.dumps(
            {"event": "complete_solver_parameter_counts", "path": path, **parameter_counts(model)},
            sort_keys=True,
        ),
        flush=True,
    )
    return path
