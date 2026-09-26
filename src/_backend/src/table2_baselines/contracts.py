from __future__ import annotations

from dataclasses import asdict
from typing import Dict, Iterable, Mapping

from .registry import VariantSpec, get_variant, list_variants


class ContractError(ValueError):
    pass


def validate_variant(spec: VariantSpec) -> None:
    """Fail fast when a baseline accidentally enables a forbidden mechanism."""
    if not spec.trains and any(
        [spec.final_supervision, spec.process_supervision, spec.state_module, spec.cfc_probe_selection]
    ):
        raise ContractError(f"{spec.key}: untrained variant enables training/state mechanisms")
    if spec.engine == "direct" and spec.state_module:
        raise ContractError(f"{spec.key}: direct-output variant may not enable the state module")
    if spec.engine == "direct" and any(
        [spec.process_supervision, spec.corruption, spec.self_rollout, spec.cfc_probe_selection, spec.defect_regularizer]
    ):
        raise ContractError(f"{spec.key}: direct-output variant leaks a recurrent/state-curation mechanism")
    if spec.key == "one_step_state_sft":
        if spec.recurrence_horizon != "1":
            raise ContractError("one_step_state_sft must use K=1")
        if any([spec.process_supervision, spec.corruption, spec.self_rollout, spec.cfc_probe_selection, spec.defect_regularizer]):
            raise ContractError("one_step_state_sft must be clean-start final-only")
    if spec.key == "recurrent_final_only":
        if spec.recurrence_horizon != "task-locked K*":
            raise ContractError("recurrent_final_only must use task-locked K*")
        if any([spec.process_supervision, spec.corruption, spec.self_rollout, spec.cfc_probe_selection, spec.defect_regularizer]):
            raise ContractError("recurrent_final_only must remain clean-start final-only")
    if spec.key == "fixed_qtrm":
        if spec.cfc_probe_selection or spec.defect_regularizer:
            raise ContractError("fixed_qtrm may not use frontier selection or a defect regularizer")
        if not (spec.process_supervision and spec.corruption and spec.self_rollout):
            raise ContractError("fixed_qtrm must retain the full fixed-state QTRM recipe")
    if spec.key == "full_cfc_qtrm":
        if not (spec.cfc_probe_selection and spec.defect_regularizer and spec.process_supervision):
            raise ContractError("full_cfc_qtrm requires frontier selection, defect regularization, and process supervision")


def validate_registry() -> None:
    seen = set()
    for spec in list_variants():
        if spec.key in seen:
            raise ContractError(f"Duplicate variant key: {spec.key}")
        seen.add(spec.key)
        validate_variant(spec)


def validate_runtime_manifest(variant_key: str, manifest: Mapping[str, object]) -> None:
    spec = get_variant(variant_key)
    required = {
        "variant",
        "task",
        "seed",
        "model_name",
        "output_interface",
        "recurrence_horizon",
        "process_supervision",
        "teacher_usage",
        "cfc_probe_selection",
        "defect_regularizer",
        "trainable_parameters",
        "training_protocol_id",
        "training_protocol_status",
        "command",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise ContractError(f"Runtime manifest for {variant_key} is missing {missing}")
    if manifest["variant"] != variant_key:
        raise ContractError(f"Manifest variant={manifest['variant']!r}, expected {variant_key!r}")
    for field in (
        "output_interface",
        "recurrence_horizon",
        "process_supervision",
        "teacher_usage",
        "cfc_probe_selection",
        "defect_regularizer",
    ):
        expected = asdict(spec)[field]
        if manifest[field] != expected:
            raise ContractError(f"{variant_key}: manifest {field}={manifest[field]!r}, expected {expected!r}")
