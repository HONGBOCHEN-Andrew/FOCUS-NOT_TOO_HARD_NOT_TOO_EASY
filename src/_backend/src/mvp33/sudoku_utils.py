from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def digits81_from_text(text: str) -> str:
    digits = []
    for ch in str(text):
        if ch.isdigit():
            digits.append(ch)
        elif ch == ".":
            digits.append("0")
    if len(digits) != 81:
        raise ValueError(f"Expected 81 Sudoku digits, got {len(digits)} from {str(text)[:120]!r}")
    return "".join(digits)


def extract_puzzle81(ex: Dict[str, Any]) -> str:
    for key in ("puzzle", "puzzle81", "input", "question"):
        if key in ex and ex[key] is not None:
            try:
                return digits81_from_text(str(ex[key]))
            except ValueError:
                pass
    prompt = str(ex.get("prompt", ""))
    if "P=" in prompt:
        return digits81_from_text(prompt.split("P=", 1)[1].split("\n", 1)[0])
    return digits81_from_text(prompt)


def extract_solution81(ex: Dict[str, Any]) -> str:
    for key in ("solution", "solution81", "target", "answer", "completion"):
        if key in ex and ex[key] is not None:
            try:
                s = digits81_from_text(str(ex[key]))
                if all(ch in "123456789" for ch in s):
                    return s
            except ValueError:
                pass
    raise ValueError(f"Could not parse solution from keys={list(ex.keys())}")


def build_qtrm_sudoku_prompt(puzzle81: str) -> str:
    rows = []
    for r in range(9):
        row = puzzle81[r * 9 : (r + 1) * 9]
        rows.append(" ".join("." if ch == "0" else ch for ch in row))
    return (
        "Task: solve the 9x9 Sudoku.\n"
        "Digits 1-9 must appear once in every row, column, and 3x3 box.\n"
        "Puzzle grid, where . means empty:\n"
        + "\n".join(rows)
        + "\nWe will refine an explicit 81-cell answer state recurrently.\n"
    )


def random_digit_permutation(rng: random.Random) -> Dict[str, str]:
    vals = list("123456789")
    perm = vals[:]
    rng.shuffle(perm)
    mp = {"0": "0", ".": "."}
    mp.update({a: b for a, b in zip(vals, perm)})
    return mp


def apply_digit_permutation(board81: str, mapping: Dict[str, str]) -> str:
    return "".join(mapping.get(ch, ch) for ch in board81)


def apply_sudoku_automorphism(board81: str, rng: random.Random, transpose_prob: float = 0.5) -> str:
    """Apply a uniformly randomized Sudoku-preserving row/column automorphism.

    The transformation permutes bands, rows within bands, stacks, and columns
    within stacks, with an optional transpose. It preserves every Sudoku solution
    and clue relation exactly and creates fresh online task contexts without a
    solver or new labels.
    """
    if len(board81) != 81:
        raise ValueError(f"Expected 81 cells, got {len(board81)}")
    grid = [list(board81[r * 9 : (r + 1) * 9]) for r in range(9)]

    bands = [0, 1, 2]
    rng.shuffle(bands)
    row_order: List[int] = []
    for b in bands:
        inside = [0, 1, 2]
        rng.shuffle(inside)
        row_order.extend([3 * b + i for i in inside])

    stacks = [0, 1, 2]
    rng.shuffle(stacks)
    col_order: List[int] = []
    for s in stacks:
        inside = [0, 1, 2]
        rng.shuffle(inside)
        col_order.extend([3 * s + i for i in inside])

    out = [[grid[r][c] for c in col_order] for r in row_order]
    if rng.random() < float(transpose_prob):
        out = [list(row) for row in zip(*out)]
    return "".join(ch for row in out for ch in row)


def soft_sudoku_constraint_per_sample(logits: torch.Tensor) -> torch.Tensor:
    """Differentiable all-different violation for rows, columns, and 3x3 boxes."""
    B, N, K = logits.shape
    if N != 81 or K != 9:
        return logits.new_zeros((B,), dtype=torch.float32)
    probs = logits.float().softmax(dim=-1)
    grid = probs.view(B, 9, 9, 9)
    row_mass = grid.sum(dim=2)
    col_mass = grid.sum(dim=1)
    box_mass = grid.view(B, 3, 3, 3, 3, 9).sum(dim=(2, 4)).reshape(B, 9, 9)
    return ((row_mass - 1.0).pow(2).mean(dim=(1, 2))
            + (col_mass - 1.0).pow(2).mean(dim=(1, 2))
            + (box_mass - 1.0).pow(2).mean(dim=(1, 2))) / 3.0


def correct_logit_margin(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Correct-class logit minus the strongest competing logit, per cell."""
    labels = labels.to(logits.device).long().clamp(0, logits.shape[-1] - 1)
    correct = logits.float().gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    masked = logits.float().scatter(-1, labels.unsqueeze(-1), float("-inf"))
    other = masked.max(dim=-1).values
    return correct - other


def sudoku_units() -> List[List[int]]:
    units = []
    for r in range(9):
        units.append([r * 9 + c for c in range(9)])
    for c in range(9):
        units.append([r * 9 + c for r in range(9)])
    for br in range(3):
        for bc in range(3):
            units.append([rr * 9 + cc for rr in range(br * 3, (br + 1) * 3) for cc in range(bc * 3, (bc + 1) * 3)])
    return units


_UNITS = sudoku_units()


def count_conflicts(puzzle81: str, board81: str) -> int:
    conflicts = 0
    for unit in _UNITS:
        counts = {}
        for i in unit:
            d = board81[i]
            if d == "0":
                continue
            counts[d] = counts.get(d, 0) + 1
        conflicts += sum(max(v - 1, 0) for v in counts.values())
    return int(conflicts)


def validate_sudoku(puzzle81: str, board81: str) -> Tuple[bool, str]:
    if len(board81) != 81 or any(ch not in "123456789" for ch in board81):
        return False, "incomplete_or_invalid_digit"
    for i, ch in enumerate(puzzle81):
        if ch != "0" and board81[i] != ch:
            return False, "given_mismatch"
    target = set("123456789")
    for unit in _UNITS:
        if {board81[i] for i in unit} != target:
            return False, "unit_invalid"
    return True, "ok"


def make_y0_from_puzzle(puzzle81: str):
    y0 = torch.full((81, 9), 1.0 / 9.0, dtype=torch.float32)
    given = torch.zeros(81, dtype=torch.bool)
    labels = torch.zeros(81, dtype=torch.long)
    for i, ch in enumerate(puzzle81):
        d = int(ch)
        if d > 0:
            given[i] = True
            labels[i] = d - 1
            y0[i].zero_()
            y0[i, d - 1] = 1.0
    return y0, given, labels


def labels_from_solution(solution81: str) -> torch.Tensor:
    return torch.tensor([int(ch) - 1 for ch in solution81], dtype=torch.long)


def digits0_from_puzzle(puzzle81: str) -> torch.Tensor:
    return torch.tensor([int(ch) for ch in puzzle81], dtype=torch.long)


def one_hot_answer_from_labels(labels: torch.Tensor, confidence: float = 1.0) -> torch.Tensor:
    K = 9
    labels = labels.long().clamp(0, K - 1)
    y = F.one_hot(labels, num_classes=K).float()
    conf = float(max(min(confidence, 1.0), 1.0 / K))
    if conf < 1.0:
        y = y * conf + (1.0 - y) * ((1.0 - conf) / float(K - 1))
    return y


def uniform_answer_like(labels: torch.Tensor) -> torch.Tensor:
    return torch.full((*labels.shape, 9), 1.0 / 9.0, dtype=torch.float32, device=labels.device)


def clamp_given_probs(y: torch.Tensor, given_mask: torch.Tensor, given_labels: torch.Tensor) -> torch.Tensor:
    forced = F.one_hot(given_labels.long().clamp(0, 8), num_classes=9).to(device=y.device, dtype=y.dtype)
    return torch.where(given_mask.unsqueeze(-1).to(device=y.device).bool(), forced, y)


def hard_force_given_logits(logits: torch.Tensor, given_mask: torch.Tensor, given_labels: torch.Tensor, high: float = 20.0) -> torch.Tensor:
    forced = logits.new_full(logits.shape, -high)
    forced.scatter_(-1, given_labels.clamp(0, 8).unsqueeze(-1), high)
    return torch.where(given_mask.unsqueeze(-1).bool(), forced, logits)


def corrupt_answer_state(
    solution_labels: torch.Tensor,
    given_mask: torch.Tensor,
    given_labels: torch.Tensor,
    mask_prob: float = 0.35,
    flip_prob: float = 0.08,
    confidence: float = 0.88,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = solution_labels.device
    labels = solution_labels.long().clamp(0, 8)
    B, N = labels.shape
    y = one_hot_answer_from_labels(labels, confidence=confidence).to(device=device)
    non_given = ~given_mask.bool().to(device)

    rand = torch.rand((B, N), device=device, generator=generator)
    mask_cells = (rand < float(mask_prob)) & non_given
    if mask_cells.any():
        y = torch.where(mask_cells.unsqueeze(-1), torch.full_like(y, 1.0 / 9.0), y)

    rand2 = torch.rand((B, N), device=device, generator=generator)
    flip_cells = (rand2 < float(flip_prob)) & non_given
    if flip_cells.any():
        offsets = torch.randint(1, 9, (B, N), device=device, generator=generator)
        wrong = (labels + offsets) % 9
        y_wrong = one_hot_answer_from_labels(wrong, confidence=confidence).to(device=device)
        y = torch.where(flip_cells.unsqueeze(-1), y_wrong, y)

    y = clamp_given_probs(y, given_mask.to(device), given_labels.to(device))
    corrupt_mask = mask_cells | flip_cells
    return y, corrupt_mask


def tensor_preds_to_boards(preds_0_to_8: torch.Tensor) -> List[str]:
    return ["".join(str(int(v) + 1) for v in row) for row in preds_0_to_8.detach().cpu().long().tolist()]


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = logits.softmax(dim=-1)
    return -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)


@torch.no_grad()
def prepare_sudoku_diagnostic_metadata(reference: torch.Tensor, given_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """Build fixed mask/index data for one forward, never across forwards.

    Probability-dependent diagnostics remain live and are recomputed each step.
    """
    B, N, K = reference.shape
    row_idx = torch.arange(81, device=reference.device) // 9
    col_idx = torch.arange(81, device=reference.device) % 9
    editable = (
        (~given_mask.bool()).to(dtype=torch.float32, device=reference.device).view(B, N, 1).expand(B, N, K)
        if given_mask is not None else reference.new_ones((B, N, K), dtype=torch.float32)
    )
    return {
        "row_idx": row_idx,
        "col_idx": col_idx,
        "box_r": row_idx // 3,
        "box_c": col_idx // 3,
        "editable": editable,
    }


def sudoku_diagnostics_from_probs(
    y_probs: torch.Tensor, given_mask: Optional[torch.Tensor] = None,
    metadata: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    B, N, K = y_probs.shape
    if N != 81 or K != 9:
        return y_probs.new_zeros((B, N, K, 8))
    y = y_probs.float()
    grid = y.view(B, 9, 9, 9)
    row_mass_rk = grid.sum(dim=2)
    col_mass_ck = grid.sum(dim=1)
    box = grid.view(B, 3, 3, 3, 3, 9).sum(dim=(2, 4))

    if metadata is None:
        row_idx = torch.arange(81, device=y.device) // 9
        col_idx = torch.arange(81, device=y.device) % 9
        box_r = row_idx // 3
        box_c = col_idx // 3
    else:
        row_idx, col_idx = metadata["row_idx"], metadata["col_idx"]
        box_r, box_c = metadata["box_r"], metadata["box_c"]
    row_mass = row_mass_rk[:, row_idx, :]
    col_mass = col_mass_ck[:, col_idx, :]
    box_mass = box[:, box_r, box_c, :]
    row_over = (row_mass - 1.0).clamp_min(0.0)
    col_over = (col_mass - 1.0).clamp_min(0.0)
    box_over = (box_mass - 1.0).clamp_min(0.0)
    entropy = -(y * y.clamp_min(1e-8).log()).sum(dim=-1, keepdim=True).expand(B, N, K)
    max_prob = y.max(dim=-1, keepdim=True).values.expand(B, N, K)
    peer_over = (row_mass + col_mass + box_mass - 3.0).clamp_min(0.0)
    if metadata is not None:
        editable = metadata["editable"]
    elif given_mask is not None:
        editable = (~given_mask.bool()).to(dtype=y.dtype, device=y.device).view(B, N, 1).expand(B, N, K)
    else:
        editable = y.new_ones((B, N, K))
    feats = torch.stack([row_mass, col_mass, box_mass, row_over, col_over, box_over, entropy, max_prob, peer_over, editable], dim=-1)
    return feats.to(dtype=y_probs.dtype)


@torch.no_grad()
def state_stats_from_logits(logits: torch.Tensor, given_mask: torch.Tensor, prefix: str = "") -> Dict[str, float]:
    probs = logits.float().softmax(dim=-1)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
    maxp = probs.max(dim=-1).values
    gm = given_mask.to(device=logits.device).bool()
    ng = ~gm
    ng_count = ng.float().sum().clamp_min(1.0)
    g_count = gm.float().sum().clamp_min(1.0)
    nongiven_logits = logits.float()[ng]
    if nongiven_logits.numel() == 0:
        nongiven_logit_std = 0.0
    else:
        nongiven_logit_std = float(nongiven_logits.std().item())
    return {
        f"{prefix}nongiven_max_prob": float((maxp[ng].sum() / ng_count).item()),
        f"{prefix}nongiven_entropy": float((entropy[ng].sum() / ng_count).item()),
        f"{prefix}given_max_prob": float((maxp[gm].sum() / g_count).item()),
        f"{prefix}all_max_prob": float(maxp.mean().item()),
        f"{prefix}all_entropy": float(entropy.mean().item()),
        f"{prefix}nongiven_logit_std": nongiven_logit_std,
    }


@torch.no_grad()
def per_sample_state_diagnostics(logits: torch.Tensor, puzzles: Sequence[str], given_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    probs = logits.float().softmax(dim=-1)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
    maxp = probs.max(dim=-1).values
    B = logits.shape[0]
    conflicts = torch.tensor([float(count_conflicts(p, b)) for p, b in zip(puzzles, tensor_preds_to_boards(logits.argmax(dim=-1)))], device=logits.device)
    out: Dict[str, torch.Tensor] = {
        "conflicts": conflicts,
        "entropy": entropy.mean(dim=-1),
        "max_prob": maxp.mean(dim=-1),
    }
    if given_mask is not None:
        gm = given_mask.to(device=logits.device).bool()
        ng = ~gm
        ng_count = ng.float().sum(dim=1).clamp_min(1.0)
        out["nongiven_entropy"] = (entropy * ng.float()).sum(dim=1) / ng_count
        out["nongiven_max_prob"] = (maxp * ng.float()).sum(dim=1) / ng_count
    return out


@torch.no_grad()
def sudoku_metrics_from_logits(logits: torch.Tensor, puzzles: Sequence[str], solutions: Sequence[str], prefix: str = "") -> Dict[str, float]:
    preds = logits.argmax(dim=-1)
    boards = tensor_preds_to_boards(preds)
    labels = torch.tensor([[int(ch) - 1 for ch in sol] for sol in solutions], device=preds.device, dtype=torch.long)
    given_mask = torch.tensor([[ch != "0" for ch in p] for p in puzzles], device=preds.device, dtype=torch.bool)
    nongiven_mask = ~given_mask
    exact = valid = 0
    conflicts = 0.0
    given_viol = 0.0
    for p, sol, b in zip(puzzles, solutions, boards):
        exact += int(b == sol)
        ok, _ = validate_sudoku(p, b)
        valid += int(ok)
        conflicts += float(count_conflicts(p, b))
        given_viol += float(sum(1 for i, ch in enumerate(p) if ch != "0" and b[i] != ch))
    denom = float(max(len(boards), 1))
    given_count = given_mask.float().sum().clamp_min(1.0)
    nongiven_count = nongiven_mask.float().sum().clamp_min(1.0)
    metrics = {
        f"{prefix}exact": exact / denom,
        f"{prefix}valid": valid / denom,
        f"{prefix}cell_acc": float((preds == labels).float().mean().item()),
        f"{prefix}given_cell_acc": float((((preds == labels) & given_mask).float().sum() / given_count).item()),
        f"{prefix}nongiven_cell_acc": float((((preds == labels) & nongiven_mask).float().sum() / nongiven_count).item()),
        f"{prefix}avg_conflicts": conflicts / denom,
        f"{prefix}given_violations": given_viol / denom,
        f"{prefix}ce": float(F.cross_entropy(logits.reshape(-1, 9).float(), labels.reshape(-1), reduction="mean").item()),
        f"{prefix}entropy": float(entropy_from_logits(logits.float()).mean().item()),
    }
    wrong_per_puzzle = ((preds != labels) & nongiven_mask).sum(dim=1)
    metrics[f"{prefix}near_exact_le1"] = float((wrong_per_puzzle <= 1).float().mean().item())
    metrics[f"{prefix}near_exact_le3"] = float((wrong_per_puzzle <= 3).float().mean().item())
    metrics[f"{prefix}near_exact_le5"] = float((wrong_per_puzzle <= 5).float().mean().item())
    metrics[f"{prefix}wrong_cells_mean"] = float(wrong_per_puzzle.float().mean().item())
    metrics.update(state_stats_from_logits(logits.float(), given_mask, prefix=prefix))
    return metrics


@torch.no_grad()
def corrupted_recovery_metrics(
    logits_before: torch.Tensor,
    logits_after: torch.Tensor,
    corrupt_mask: torch.Tensor,
    solution_labels: torch.Tensor,
    prefix: str = "",
) -> Dict[str, float]:
    before = logits_before.argmax(dim=-1)
    after = logits_after.argmax(dim=-1)
    labels = solution_labels.to(after.device).long()
    cmask = corrupt_mask.to(after.device).bool()
    denom = cmask.float().sum().clamp_min(1.0)
    wrong_before = ((before != labels) & cmask).float().sum() / denom
    wrong_after = ((after != labels) & cmask).float().sum() / denom
    fixed = ((before != labels) & (after == labels) & cmask).float().sum() / denom
    damaged = ((before == labels) & (after != labels) & cmask).float().sum() / denom
    delta = (logits_after - logits_before).float().norm(dim=-1)
    rates = []
    for b in range(delta.shape[0]):
        k = max(1, int(cmask[b].sum().item()))
        idx = torch.topk(delta[b], k=min(k, delta.shape[1]), largest=True).indices
        rates.append(cmask[b, idx].float().mean())
    top_delta_rate = torch.stack(rates).mean() if rates else delta.new_tensor(0.0)
    return {
        f"{prefix}corrupt_wrong_before": float(wrong_before.item()),
        f"{prefix}corrupt_wrong_after": float(wrong_after.item()),
        f"{prefix}corrupt_wrong_delta": float((wrong_after - wrong_before).item()),
        f"{prefix}corrupt_fixed_rate": float(fixed.item()),
        f"{prefix}corrupt_damaged_rate": float(damaged.item()),
        f"{prefix}top_delta_on_corrupt_rate": float(top_delta_rate.item()),
    }
