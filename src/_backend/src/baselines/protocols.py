from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from typing import Optional

from .contracts import ContractError


@dataclass(frozen=True)
class EvaluationProtocol:
    task: str
    variant: str
    locked_k: Optional[int]
    decoder: str

    def identifier(self, n: int, dataset_sha256: str = "") -> str:
        # Keep the historical identifier stable for saved evaluation manifests.
        k = "none" if self.locked_k is None else str(self.locked_k)
        digest = dataset_sha256 or str(locked_dataset_contract(self.task)["sha256"])
        return (
            f"table2-v2:{self.task}:{self.variant}:k={k}:decoder={self.decoder}:"
            f"n={int(n)}:sha256={digest}"
        )


def locked_dataset_contract(task: str) -> Mapping[str, object]:
    task = str(task).lower()
    path = Path(__file__).resolve().parents[2] / "configs" / "task_defaults.json"
    defaults = json.loads(path.read_text(encoding="utf-8"))
    if task not in defaults:
        raise ContractError(f"Unknown task {task!r}")
    row = defaults[task]
    n = int(row["official_test_n"])
    digest = str(row["official_test_sha256"])
    if n <= 0 or len(digest) != 64:
        raise ContractError(f"Invalid locked dataset contract for {task}")
    return {"n": n, "sha256": digest}


def evaluation_protocol(
    task: str,
    variant: str,
    requested_k: int = 0,
    requested_decoder: str = "",
) -> EvaluationProtocol:
    """Return the pre-specified evaluation protocol and reject overrides."""
    task = str(task).lower()
    variant = str(variant)
    if task not in {"sudoku", "maze"}:
        raise ContractError(f"Unknown task {task!r}")

    if variant in {"unadapted", "direct_lora_sft"}:
        protocol = EvaluationProtocol(task, variant, None, "strict_canonical_text")
    elif task == "sudoku":
        k = 1 if variant == "one_step_state_sft" else 128
        protocol = EvaluationProtocol(task, variant, k, "raw_argmax")
    elif variant in {"one_step_state_sft", "recurrent_final_only"}:
        k = 1 if variant == "one_step_state_sft" else 16
        protocol = EvaluationProtocol(task, variant, k, "threshold")
    elif variant in {"fixed_qtrm", "full_cfc_qtrm"}:
        protocol = EvaluationProtocol(task, variant, 16, "canonical_parent")
    else:
        raise ContractError(f"No locked evaluation protocol for {task}/{variant}")

    if requested_k:
        if protocol.locked_k is None or int(requested_k) != protocol.locked_k:
            raise ContractError(
                f"{task}/{variant} is locked to K={protocol.locked_k}, got --locked_k={requested_k}"
            )
    if requested_decoder and str(requested_decoder) != protocol.decoder:
        raise ContractError(
            f"{task}/{variant} is locked to decoder={protocol.decoder!r}, "
            f"got --decoder={requested_decoder!r}"
        )
    return protocol
