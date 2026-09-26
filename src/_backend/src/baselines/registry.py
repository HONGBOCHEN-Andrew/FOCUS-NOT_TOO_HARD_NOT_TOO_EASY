from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Literal, Mapping

Task = Literal["sudoku", "maze"]
Engine = Literal["direct", "state"]


@dataclass(frozen=True)
class VariantSpec:
    """Scientific contract for one source-task comparison method.

    The registry is intentionally explicit.  A run manifest records every field,
    so a result cannot be admitted to a comparison merely because a configuration has
    the right display name.
    """

    key: str
    display_name: str
    engine: Engine
    trains: bool
    output_interface: str
    recurrence_horizon: str
    final_supervision: bool
    process_supervision: bool
    state_source: str
    teacher_usage: str
    corruption: bool
    self_rollout: bool
    cfc_probe_selection: bool
    defect_regularizer: bool
    lora_target: str
    state_module: bool
    unique_change: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# Machine-readable variant keys remain stable for existing run manifests.
# Display names follow the paper rather than historical experiment names.
_VARIANTS: Mapping[str, VariantSpec] = {
    "unadapted": VariantSpec(
        key="unadapted",
        display_name="Unadapted backbone",
        engine="direct",
        trains=False,
        output_interface="canonical serialized text",
        recurrence_horizon="none",
        final_supervision=False,
        process_supervision=False,
        state_source="none",
        teacher_usage="none",
        corruption=False,
        self_rollout=False,
        cfc_probe_selection=False,
        defect_regularizer=False,
        lora_target="none",
        state_module=False,
        unique_change="No source-task adaptation; direct generation only.",
    ),
    "direct_lora_sft": VariantSpec(
        key="direct_lora_sft",
        display_name="Direct LoRA SFT",
        engine="direct",
        trains=True,
        output_interface="canonical serialized text",
        recurrence_horizon="none",
        final_supervision=True,
        process_supervision=False,
        state_source="none",
        teacher_usage="final-answer teacher forcing only",
        corruption=False,
        self_rollout=False,
        cfc_probe_selection=False,
        defect_regularizer=False,
        lora_target="language-model attention and MLP projections",
        state_module=False,
        unique_change="Adds ordinary final-answer LoRA SFT to the unadapted parent.",
    ),
    "one_step_state_sft": VariantSpec(
        key="one_step_state_sft",
        display_name="One-step State-SFT",
        engine="state",
        trains=True,
        output_interface="explicit answer state",
        recurrence_horizon="1",
        final_supervision=True,
        process_supervision=False,
        state_source="clean prior only",
        teacher_usage="none",
        corruption=False,
        self_rollout=False,
        cfc_probe_selection=False,
        defect_regularizer=False,
        lora_target="same LM LoRA as FOCUS plus state module",
        state_module=True,
        unique_change="Introduces the explicit-state interface with exactly one update.",
    ),
    "recurrent_final_only": VariantSpec(
        key="recurrent_final_only",
        display_name="Recurrent final-only",
        engine="state",
        trains=True,
        output_interface="explicit answer state",
        recurrence_horizon="task-locked K*",
        final_supervision=True,
        process_supervision=False,
        state_source="clean prior only",
        teacher_usage="none",
        corruption=False,
        self_rollout=False,
        cfc_probe_selection=False,
        defect_regularizer=False,
        lora_target="same LM LoRA as FOCUS plus state module",
        state_module=True,
        unique_change="Changes only the number of tied updates relative to One-step State-SFT.",
    ),
    "fixed_qtrm": VariantSpec(
        key="fixed_qtrm",
        display_name="Fixed Mix",
        engine="state",
        trains=True,
        output_interface="explicit answer state",
        recurrence_horizon="task-locked K*",
        final_supervision=True,
        process_supervision=True,
        state_source="pre-specified clean/corrupt/self schedule",
        teacher_usage="aligned process supervision on compatible clean trajectories",
        corruption=True,
        self_rollout=True,
        cfc_probe_selection=False,
        defect_regularizer=False,
        lora_target="same LM LoRA and state module as FOCUS",
        state_module=True,
        unique_change="Uses the recurrent solver with model-independent state scheduling.",
    ),
    "full_cfc_qtrm": VariantSpec(
        key="full_cfc_qtrm",
        display_name="FOCUS",
        engine="state",
        trains=True,
        output_interface="explicit answer state",
        recurrence_horizon="task-locked K*",
        final_supervision=True,
        process_supervision=True,
        state_source="model-dependent frontier states plus clean occupancy floor",
        teacher_usage="aligned process supervision on compatible clean trajectories",
        corruption=False,
        self_rollout=True,
        cfc_probe_selection=True,
        defect_regularizer=True,
        lora_target="same LM LoRA and state module as Fixed Mix",
        state_module=True,
        unique_change="Replaces fixed state scheduling with frontier selection and its defect regularizer.",
    ),
}


def list_variants() -> Iterable[VariantSpec]:
    return tuple(_VARIANTS.values())


def get_variant(key: str) -> VariantSpec:
    try:
        return _VARIANTS[key]
    except KeyError as exc:
        raise KeyError(f"Unknown source-task variant {key!r}; choose from {sorted(_VARIANTS)}") from exc
