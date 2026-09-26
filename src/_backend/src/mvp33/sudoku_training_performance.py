"""Execution-only helpers for the corrected matched Full-v3 Sudoku trainer.

No training batch is prefetched or cached and no sampler update is deferred.
Every loss, recurrent trajectory and Python metric accumulation stays unchanged.
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, Sequence

import torch
import torch.nn.functional as F

from table2_baselines.performance import move_batch, pin_cpu_batch, pack_host_scalars

from .sudoku_utils import count_conflicts, tensor_preds_to_boards, validate_sudoku


def move_state_batch(batch, device, *, reference: bool):
    if reference:
        return {key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()}
    cuda = device.type == "cuda"
    return move_batch(pin_cpu_batch(batch, enabled=cuda), device, non_blocking=cuda)


def update_task_scores(batcher, group_ids, scores, defects, *, reference: bool):
    """Copy the two vectors together at the original pre-backward boundary."""
    if reference:
        batcher.update(group_ids, scores.cpu().tolist(), defects.cpu().tolist())
    else:
        if scores.dtype != defects.dtype or scores.shape != defects.shape:
            raise ValueError("Task scores and defects must have matching dtype/shape")
        host_scores, host_defects = torch.stack((scores.detach(), defects.detach())).cpu().tolist()
        batcher.update(group_ids, host_scores, host_defects)


def packed_training_diagnostics(*mappings, reference: bool):
    """Pack scalar logs only; keep each original float32 cast and Python order.

    The returned dictionaries retain histories and non-scalars unchanged. They
    are for logging after backward, never substituted into the training loss.
    """
    if reference:
        return mappings
    pending = {
        f"{index}:{key}": value.detach().float()
        for index, mapping in enumerate(mappings) if mapping is not None
        for key, value in mapping.items()
        if torch.is_tensor(value) and value.numel() == 1
    }
    host = pack_host_scalars(pending)
    return tuple(
        None if mapping is None else {
            key: host.get(f"{index}:{key}", value) for key, value in mapping.items()
        }
        for index, mapping in enumerate(mappings)
    )


class DeterministicEvalBatchCache:
    """Lazy CPU cache for immutable, augmentation-free validation batches.

    Construct iter(loader) even on cache hits: DataLoader draws a base seed
    there, which must remain at the original evaluation boundary. The dedicated
    collator has augmentation disabled; training data is never cached.
    """

    def __init__(self, loader, *, pin_memory: bool = False):
        from torch.utils.data import SequentialSampler
        from .sudoku_data_v4 import QTRMSudokuCollatorV4
        if loader.num_workers != 0:
            raise ValueError("Deterministic eval cache requires num_workers=0")
        if not isinstance(loader.sampler, SequentialSampler):
            raise ValueError("Deterministic eval cache requires sequential sampling")
        collator = loader.collate_fn
        if type(collator) is not QTRMSudokuCollatorV4 or (
            collator.digit_perm_prob != 0.0 or collator.grid_perm_prob != 0.0
        ):
            raise ValueError("Only the augmentation-free Sudoku eval collator is cacheable")
        self.loader = loader
        self.pin_memory = bool(pin_memory)
        self._batches = []
        self._complete = False

    def __len__(self):
        return len(self.loader)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        source = iter(self.loader)
        if self._complete:
            yield from self._batches
            return
        self._batches = []
        for batch in source:
            batch = pin_cpu_batch(batch, enabled=self.pin_memory)
            self._batches.append(batch)
            yield batch
        self._complete = True


def sudoku_metric_context(puzzles: Sequence[str], solutions: Sequence[str], device):
    """Batch-local, trajectory-independent metric inputs; no RNG or host reads.

    Boolean CUDA indexing internally discovers the output size with nonzero.
    Derive the same row-major gather indices from the immutable CPU strings
    once, retaining every original reduction and its input ordering.
    """
    flags = [[ch != "0" for ch in puzzle] for puzzle in puzzles]
    flat_flags = [flag for row in flags for flag in row]
    given_mask = torch.tensor(flags, device=device, dtype=torch.bool)
    nongiven_mask = ~given_mask
    return {
        "labels": torch.tensor([[int(ch) - 1 for ch in sol] for sol in solutions],
                               device=device, dtype=torch.long),
        "given_mask": given_mask,
        "nongiven_mask": nongiven_mask,
        "given_count": given_mask.float().sum().clamp_min(1.0),
        "nongiven_count": nongiven_mask.float().sum().clamp_min(1.0),
        "given_indices": torch.tensor([i for i, flag in enumerate(flat_flags) if flag],
                                      device=device, dtype=torch.long),
        "nongiven_indices": torch.tensor([i for i, flag in enumerate(flat_flags) if not flag],
                                         device=device, dtype=torch.long),
    }


@torch.no_grad()
def pending_sudoku_metrics(logits, puzzles: Sequence[str], solutions: Sequence[str], *, prefix="", preds=None, host_preds=None, metric_context=None):
    """Original reductions and board-validation loop, without scalar host reads."""
    if preds is None:
        preds = logits.argmax(dim=-1)
    boards = (
        tensor_preds_to_boards(preds) if host_preds is None
        else ["".join(str(int(x) + 1) for x in row) for row in host_preds.tolist()]
    )
    if metric_context is None:
        labels = torch.tensor([[int(ch) - 1 for ch in sol] for sol in solutions], device=preds.device, dtype=torch.long)
        given_mask = torch.tensor([[ch != "0" for ch in p] for p in puzzles], device=preds.device, dtype=torch.bool)
        nongiven_mask = ~given_mask
        given_count = given_mask.float().sum().clamp_min(1.0)
        nongiven_count = nongiven_mask.float().sum().clamp_min(1.0)
    else:
        labels = metric_context["labels"]
        given_mask = metric_context["given_mask"]
        nongiven_mask = metric_context["nongiven_mask"]
        given_count = metric_context["given_count"]
        nongiven_count = metric_context["nongiven_count"]
    exact = valid = 0
    conflicts = given_viol = 0.0
    for puzzle, solution, board in zip(puzzles, solutions, boards):
        exact += int(board == solution)
        ok, _ = validate_sudoku(puzzle, board)
        valid += int(ok)
        conflicts += float(count_conflicts(puzzle, board))
        given_viol += float(sum(1 for i, ch in enumerate(puzzle) if ch != "0" and board[i] != ch))
    denom = float(max(len(boards), 1))
    probs = logits.float().softmax(dim=-1)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
    maxp = probs.max(dim=-1).values
    metrics = {
        f"{prefix}exact": exact / denom,
        f"{prefix}valid": valid / denom,
        f"{prefix}cell_acc": (preds == labels).float().mean(),
        f"{prefix}given_cell_acc": ((preds == labels) & given_mask).float().sum() / given_count,
        f"{prefix}nongiven_cell_acc": ((preds == labels) & nongiven_mask).float().sum() / nongiven_count,
        f"{prefix}avg_conflicts": conflicts / denom,
        f"{prefix}given_violations": given_viol / denom,
        f"{prefix}ce": F.cross_entropy(logits.reshape(-1, 9).float(), labels.reshape(-1), reduction="mean"),
        f"{prefix}entropy": entropy.mean(),
    }
    wrong_per_puzzle = ((preds != labels) & nongiven_mask).sum(dim=1)
    for threshold in (1, 3, 5):
        metrics[f"{prefix}near_exact_le{threshold}"] = (wrong_per_puzzle <= threshold).float().mean()
    metrics[f"{prefix}wrong_cells_mean"] = wrong_per_puzzle.float().mean()
    if metric_context is None:
        nongiven_logits = logits.float()[nongiven_mask]
        nongiven_maxp = maxp[nongiven_mask]
        nongiven_entropy = entropy[nongiven_mask]
        given_maxp = maxp[given_mask]
    else:
        nongiven_indices = metric_context["nongiven_indices"]
        given_indices = metric_context["given_indices"]
        nongiven_logits = logits.float().reshape(-1, 9).index_select(0, nongiven_indices)
        nongiven_maxp = maxp.reshape(-1).index_select(0, nongiven_indices)
        nongiven_entropy = entropy.reshape(-1).index_select(0, nongiven_indices)
        given_maxp = maxp.reshape(-1).index_select(0, given_indices)
    metrics.update({
        f"{prefix}nongiven_max_prob": nongiven_maxp.sum() / nongiven_count,
        f"{prefix}nongiven_entropy": nongiven_entropy.sum() / nongiven_count,
        f"{prefix}given_max_prob": given_maxp.sum() / given_count,
        f"{prefix}all_max_prob": maxp.mean(),
        f"{prefix}all_entropy": entropy.mean(),
        f"{prefix}nongiven_logit_std": nongiven_logits.std() if nongiven_logits.numel() else 0.0,
    })
    return metrics
