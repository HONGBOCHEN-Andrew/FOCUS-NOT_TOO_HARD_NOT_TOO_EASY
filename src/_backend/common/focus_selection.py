"""Selector-only FOCUS experiment contracts and observational evidence.

The old matched_variant='random' is intentionally NOT repurposed. It denotes
Random *without* defect regularization in the inherited experiment. The new
launcher runs matched_variant='cfc', replay_memory_mode='full' for both arms,
and passes focus_selector='frontier' or 'random'. No model or loss is added.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ARM_SELECTORS = {"full": "frontier", "random_penalty": "random"}
SELECTORS = ("native", "frontier", "random")


def enabled(args: Any) -> bool:
    return getattr(args, "focus_selector", "native") != "native"


def selector_mode(args: Any, task: str, native_mode: str) -> str:
    selector = getattr(args, "focus_selector", "native")
    if selector not in SELECTORS:
        raise ValueError(f"Unknown focus_selector={selector!r}")
    if selector == "native":
        return native_mode
    if task not in ("sudoku", "maze"):
        raise ValueError(f"Unknown task={task!r}")
    return "cfc" if selector == "frontier" else ("random_trajectory" if task == "sudoku" else "random")


def validate_selector_contract(args: Any, task: str) -> None:
    selector_mode(args, task, "cfc")
    if not enabled(args):
        return
    if getattr(args, "matched_variant", None) != "cfc":
        raise ValueError("focus_selector requires matched_variant=cfc; legacy random disables penalty")
    if getattr(args, "replay_memory_mode", "full") != "full":
        raise ValueError("The selector-only comparison requires full replay memory in BOTH arms")
    if task == "sudoku":
        if not bool(args.frontier_use_contraction_loss):
            raise ValueError("Both selectors require frontier_use_contraction_loss=true")
        if not math.isclose(float(args.frontier_contraction_weight), .08, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Frozen Sudoku defect weight must remain 0.08")
        if not math.isclose(float(args.frontier_aux_weight), .45, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Frozen Sudoku auxiliary weight must remain 0.45")
        if not bool(args.lock_matched_data_order):
            raise ValueError("Both selectors require lock_matched_data_order=true")
        if getattr(args, "resume_checkpoint", ""):
            raise ValueError("Selector pair must train from the same scratch initialization")
    elif task == "maze":
        if not math.isclose(float(args.cfc_defect_weight), .05, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Frozen Maze defect weight must remain 0.05")
        if float(args.cfc_rebound_weight) != 0:
            raise ValueError("Frozen Maze rebound weight must remain zero")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def selection_packet(*, selector: str, times: list[int], eligible: torch.Tensor,
                     selected: torch.Tensor, energy: torch.Tensor,
                     defects: torch.Tensor, probe_k: int, h: int) -> dict[str, Any]:
    """Record the ACTUAL pool/selection, not a separately recreated trajectory.

    Tensors use [batch, candidate]. Invalid examples have no selected candidate
    in the evidence (the trainer's inert gather index is not treated as replay).
    This function draws no random numbers and retains no autograd graph.
    """
    if selector not in ("frontier", "random"):
        raise ValueError("Evidence requires an explicit experimental selector")
    if eligible.ndim != 2 or eligible.dtype != torch.bool:
        raise ValueError("eligible must be a [batch, candidates] boolean tensor")
    b, c = eligible.shape
    if c != len(times) or c == 0 or energy.shape != (b, c) or defects.shape != (b, c):
        raise ValueError("Candidate pool shape mismatch")
    if selected.shape != (b,) or selected.dtype != torch.long:
        raise ValueError("selected must be a [batch] int64 index tensor")
    if len(set(times)) != c or times != sorted(times) or any(t < 0 or t + h > probe_k for t in times) or h <= 0:
        raise ValueError("Candidate times must be distinct, sorted and satisfy 0<=t, t+h<=probe_k")
    if not bool(torch.isfinite(energy).all()) or not bool(torch.isfinite(defects).all()):
        raise FloatingPointError("Nonfinite candidate energy/defect; refusing a silently truncated pool")
    masks = eligible.detach().cpu().tolist()
    es = energy.detach().double().cpu().tolist()
    ds = defects.detach().double().cpu().tolist()
    inds = selected.detach().cpu().tolist()
    items = []
    for mask, row_e, row_d, index in zip(masks, es, ds, inds):
        n = sum(mask)
        if n and (not 0 <= index < c or not mask[index]):
            raise ValueError("Selector chose an ineligible candidate")
        items.append({"eligible_count": n, "selected_index": index if n else None,
                      "selected_time": times[index] if n else None,
                      "selected_energy": row_e[index] if n else None,
                      "selected_defect": row_d[index] if n else None})
    pool = {"times": times, "eligible": masks, "energy": es, "defect": ds,
            "probe_k": int(probe_k), "h": int(h)}
    return {"selector": selector, "probe_k": int(probe_k), "h": int(h),
            "candidate_times": times, "items": items,
            "pool_sha256": hashlib.sha256(_json_bytes(pool)).hexdigest()}


def _publish(path: Path, payload: dict[str, Any], *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(_json_bytes(payload) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        if exclusive:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class SelectionAudit:
    """Cumulative exposure and effective-loss evidence; never changes sampling.

    No positivity requirement is imposed on observed training penalties: an
    already-satisfied one-sided objective may correctly be zero. Unit tests
    separately exercise positive penalties and their gradients.
    """
    def __init__(self, args: Any, task: str):
        validate_selector_contract(args, task)
        self.active = enabled(args)
        self.task = task
        self.selector = getattr(args, "focus_selector", "native")
        self.output = Path(args.output_dir)
        self.weight = .08 if task == "sudoku" else .05
        self.aux_weight = .45 if task == "sudoku" else 1.0
        self.counts: Counter[str] = Counter()
        self.selected_times: Counter[str] = Counter()
        self.selected_h: Counter[str] = Counter()
        self.loss_sum = 0.0
        self.loss_max = 0.0
        self.first_written = False
        self.last_probe: dict[str, Any] | None = None

    def probe(self, packet: dict[str, Any] | None, *, step: int, microbatch: int) -> None:
        if not self.active:
            return
        if self.last_probe is not None and any(i["eligible_count"] for i in self.last_probe["items"]):
            raise RuntimeError("An active probe was not followed by its auxiliary loss")
        if packet is None or packet.get("selector") != self.selector:
            raise RuntimeError("Missing/wrong actual selector evidence")
        self.last_probe = {"step": int(step), "microbatch": int(microbatch), **packet}
        self.counts["probe_events"] += 1
        self.counts["probe_examples"] += len(packet["items"])
        self.counts["probe_sample_transitions"] += len(packet["items"]) * packet["probe_k"]
        active = 0
        for item in packet["items"]:
            self.counts["eligible_candidates"] += item["eligible_count"]
            if item["eligible_count"]:
                active += 1
                t = item["selected_time"]
                self.selected_times[str(t)] += 1
                self.selected_h[str(packet["h"])] += 1
                self.counts["selected_t0"] += int(t == 0)
                self.counts["multiple_eligible_examples"] += int(item["eligible_count"] > 1)
        self.counts["active_examples"] += active
        self.counts["no_active_probe_events"] += int(active == 0)
        if active and not self.first_written:
            _publish(self.output / "selector_first_event.json", {
                "schema": "focus-selector-event-v1", "task": self.task,
                "replay_memory_mode": "full", "penalty_enabled": True,
                "defect_weight": self.weight, **self.last_probe,
            }, exclusive=True)
            self.first_written = True

    def loss(self, *, start_energy: torch.Tensor, end_energy: torch.Tensor,
             penalty: torch.Tensor, effective_weight: float,
             active_samples: int, replay_batch_size: int, h: int) -> None:
        if not self.active:
            return
        if self.last_probe is None:
            raise RuntimeError("Auxiliary loss has no associated recorded probe")
        expected_active = sum(i["eligible_count"] > 0 for i in self.last_probe["items"])
        if active_samples != expected_active or active_samples <= 0 or active_samples > replay_batch_size:
            raise RuntimeError("Actual replay occupancy does not match candidate eligibility")
        if h != self.last_probe["h"]:
            raise RuntimeError("Probe and gradient replay use different local windows")
        if not math.isclose(float(effective_weight), self.weight, rel_tol=0, abs_tol=1e-12):
            raise RuntimeError("Defect penalty was disabled or changed in the effective loss path")
        if start_energy.requires_grad or start_energy.grad_fn is not None:
            raise RuntimeError("Selected start energy must be stop-gradient")
        if not end_energy.requires_grad or not penalty.requires_grad or penalty.grad_fn is None:
            raise RuntimeError("Defect penalty must remain connected to the local replay graph")
        if penalty.numel() != 1 or not bool(torch.isfinite(penalty)):
            raise FloatingPointError("Nonfinite/non-scalar effective penalty")
        value = float(penalty.detach().cpu())
        if value < 0:
            raise ValueError("A squared positive-part penalty must be nonnegative")
        self.counts["penalty_events"] += 1
        self.counts["penalty_positive_events"] += int(value > 0)
        self.counts["replayed_active_examples"] += int(active_samples)
        self.counts["local_sample_transitions_executed"] += int(replay_batch_size) * int(h)
        self.loss_sum += value
        self.loss_max = max(self.loss_max, value)
        # Prevent a second loss from being incorrectly credited to this probe.
        self.last_probe = None

    def flush(self, terminal_step: int) -> None:
        if not self.active:
            return
        total = self.counts["active_examples"]
        count_names = ("probe_events", "probe_examples", "probe_sample_transitions", "eligible_candidates",
                       "active_examples", "selected_t0", "multiple_eligible_examples", "no_active_probe_events",
                       "penalty_events", "penalty_positive_events", "replayed_active_examples",
                       "local_sample_transitions_executed")
        payload = {"schema": "focus-selector-cumulative-v1", "task": self.task,
                   "selector": self.selector, "step": int(terminal_step), "replay_memory_mode": "full",
                   "penalty_enabled": True, "defect_weight": self.weight, "auxiliary_weight": self.aux_weight,
                   "counts": {name: self.counts[name] for name in count_names},
                   "selected_time_counts": dict(self.selected_times), "selected_h_counts": dict(self.selected_h),
                   "selected_t0_fraction": self.counts["selected_t0"] / total if total else None,
                   "penalty_mean_per_replay_event": self.loss_sum / self.counts["penalty_events"] if self.counts["penalty_events"] else None,
                   "penalty_max": self.loss_max,
                   "scope": "Cumulative over ALL realized probes/replays, not a maximum of sampled activity fractions. Transition counts are not measured FLOPs."}
        _publish(self.output / "selector_audit.json", payload)
