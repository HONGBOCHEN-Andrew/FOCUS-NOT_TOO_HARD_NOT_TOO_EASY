from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .maze_utils import GRID, N_CELLS, question_to_string

# Parent class means: from the current cell, move in this direction to reach its
# canonical BFS predecessor. Class 0 is ROOT/UNREACHABLE.
ROOT, UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3, 4
DIR_TO_CLASS = {"U": UP, "D": DOWN, "L": LEFT, "R": RIGHT}
CLASS_TO_DELTA = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
}
DELTA_TO_CLASS = {value: key for key, value in CLASS_TO_DELTA.items()}
DEFAULT_CANONICAL_ORDER = "DLRU"


def _normalise_order(order: str) -> str:
    text = "".join(ch for ch in str(order).upper() if ch in "UDLR")
    if len(text) != 4 or set(text) != set("UDLR"):
        raise ValueError(f"canonical_order must be a permutation of UDLR, got {order!r}")
    return text


def transform_canonical_order(order: str, aug_idx: int) -> str:
    """Transform a neighbour-order policy under the repository's D4 transform."""
    order = _normalise_order(order)
    k = int(aug_idx) % 4
    maps = [
        {"U": "U", "D": "D", "L": "L", "R": "R"},
        {"U": "L", "D": "R", "L": "D", "R": "U"},
        {"U": "D", "D": "U", "L": "R", "R": "L"},
        {"U": "R", "D": "L", "L": "U", "R": "D"},
    ]
    mapped = "".join(maps[k][ch] for ch in order)
    if int(aug_idx) >= 4:
        mapped = "".join({"L": "R", "R": "L"}.get(ch, ch) for ch in mapped)
    return _normalise_order(mapped)


def canonical_answer_from_question(question: str, order: str = DEFAULT_CANONICAL_ORDER) -> str:
    """Return the deterministic canonical shortest-path answer string."""
    q = question_to_string(question)
    targets = canonical_bfs_targets(q, order=order)
    path = canonical_path_from_targets(targets).bool()
    chars = list(q)
    for i in range(N_CELLS):
        if chars[i] in "SG#":
            continue
        chars[i] = "o" if bool(path[i].item()) else " "
    return "".join(chars)


def canonical_bfs_targets(question: str, order: str = DEFAULT_CANONICAL_ORDER) -> Dict[str, torch.Tensor]:
    """Dense canonical BFS process targets for a 30x30 maze.

    These are training-only targets. Model inference never runs BFS.  Every
    traversable cell receives a shortest-distance target and a parent direction in
    the deterministic BFS discovery tree. Following parents from G to S exactly
    reproduces the benchmark's canonical reference path when the data uses the
    requested neighbour order.
    """
    order = _normalise_order(order)
    q = question_to_string(question)
    start = q.index("S")
    goal = q.index("G")
    deltas = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}

    distance = torch.full((N_CELLS,), -1, dtype=torch.long)
    parent = torch.full((N_CELLS,), ROOT, dtype=torch.long)
    reachable = torch.zeros((N_CELLS,), dtype=torch.bool)
    queue: deque[int] = deque([start])
    distance[start] = 0
    reachable[start] = True

    while queue:
        u = queue.popleft()
        ur, uc = divmod(u, GRID)
        for symbol in order:
            dr, dc = deltas[symbol]
            vr, vc = ur + dr, uc + dc
            if not (0 <= vr < GRID and 0 <= vc < GRID):
                continue
            v = vr * GRID + vc
            if q[v] == "#" or distance[v] >= 0:
                continue
            distance[v] = distance[u] + 1
            reachable[v] = True
            # Parent direction points from child v back to predecessor u.
            back = (ur - vr, uc - vc)
            parent[v] = DELTA_TO_CLASS[back]
            queue.append(v)

    return {
        "canonical_parent": parent,
        "canonical_distance": distance.float(),
        "canonical_reachable": reachable,
        "canonical_start_index": torch.tensor(start, dtype=torch.long),
        "canonical_goal_index": torch.tensor(goal, dtype=torch.long),
    }


def canonical_path_from_targets(targets: Dict[str, torch.Tensor]) -> torch.Tensor:
    parent = targets["canonical_parent"].long()
    start = int(targets["canonical_start_index"].item())
    goal = int(targets["canonical_goal_index"].item())
    path = torch.zeros((N_CELLS,), dtype=torch.long)
    current = goal
    visited = set()
    for _ in range(N_CELLS):
        if current in visited:
            break
        visited.add(current)
        path[current] = 1
        if current == start:
            return path
        cls = int(parent[current].item())
        if cls not in CLASS_TO_DELTA:
            break
        r, c = divmod(current, GRID)
        dr, dc = CLASS_TO_DELTA[cls]
        rr, cc = r + dr, c + dc
        if not (0 <= rr < GRID and 0 <= cc < GRID):
            break
        current = rr * GRID + cc
    return path


def verify_reference_canonical(question: str, answer_labels: torch.Tensor, order: str = DEFAULT_CANONICAL_ORDER) -> bool:
    targets = canonical_bfs_targets(question, order=order)
    path = canonical_path_from_targets(targets)
    return bool(torch.equal(path.long(), answer_labels.long().cpu()))


def _batch_mask(mask: torch.Tensor, batch: int, device: torch.device) -> torch.Tensor:
    mask = mask.to(device=device).bool()
    if mask.ndim == 1:
        return mask.unsqueeze(0).expand(batch, -1)
    if mask.ndim == 2 and mask.shape[0] == 1 and batch != 1:
        return mask.expand(batch, -1)
    return mask


def canonical_parent_distance_losses(
    parent_logits: Optional[torch.Tensor],
    distance_pred: Optional[torch.Tensor],
    parent_target: torch.Tensor,
    distance_target: torch.Tensor,
    reachable_mask: torch.Tensor,
    path_labels: torch.Tensor,
    start_mask: torch.Tensor,
    max_distance: float = 256.0,
    path_parent_boost: float = 2.0,
) -> Dict[str, torch.Tensor]:
    if parent_logits is None or distance_pred is None:
        zero = path_labels.float().sum() * 0.0
        return {"parent": zero, "parent_path": zero, "distance": zero, "consistency": zero}

    batch, n_cells, _ = parent_logits.shape
    device = parent_logits.device
    parent_target = parent_target.to(device).long()
    distance_target = distance_target.to(device).float()
    reach = _batch_mask(reachable_mask, batch, device)
    start = _batch_mask(start_mask, batch, device)
    path = path_labels.to(device).long() == 1

    ce = F.cross_entropy(parent_logits.float().reshape(-1, 5), parent_target.reshape(-1), reduction="none").view(batch, n_cells)
    dense_mask = reach.float()
    parent_loss = (ce * dense_mask).sum() / dense_mask.sum().clamp_min(1.0)
    path_mask = (reach & path & ~start).float()
    parent_path = (ce * path_mask).sum() / path_mask.sum().clamp_min(1.0)

    target_norm = (distance_target / float(max_distance)).clamp_min(0.0)
    dist = F.smooth_l1_loss(distance_pred.float(), target_norm, reduction="none", beta=0.02)
    distance_loss = (dist * dense_mask).sum() / dense_mask.sum().clamp_min(1.0)

    # Dense local consistency: the expected parent distance should be one less.
    pred_dist = distance_pred.float() * float(max_distance)
    grid = pred_dist.view(batch, GRID, GRID)
    big = pred_dist.new_full((batch, GRID, GRID), float(max_distance))
    up = torch.cat([big[:, :1], grid[:, :-1]], dim=1).reshape(batch, n_cells)
    down = torch.cat([grid[:, 1:], big[:, :1]], dim=1).reshape(batch, n_cells)
    left = torch.cat([big[:, :, :1], grid[:, :, :-1]], dim=2).reshape(batch, n_cells)
    right = torch.cat([grid[:, :, 1:], big[:, :, :1]], dim=2).reshape(batch, n_cells)
    candidates = torch.stack([pred_dist, up, down, left, right], dim=-1)
    probs = parent_logits.float().softmax(dim=-1)
    expected_parent_dist = (probs * candidates).sum(dim=-1)
    consistency = F.smooth_l1_loss(pred_dist, expected_parent_dist + 1.0, reduction="none", beta=1.0)
    consistency_mask = (reach & ~start).float()
    consistency_loss = (consistency * consistency_mask).sum() / consistency_mask.sum().clamp_min(1.0)

    return {
        "parent": parent_loss,
        "parent_path": parent_path * float(path_parent_boost),
        "distance": distance_loss,
        "consistency": consistency_loss,
    }


@torch.no_grad()
def canonical_parent_decode(
    parent_logits: torch.Tensor,
    distance_pred: torch.Tensor,
    wall_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    parent_weight: float = 1.0,
    distance_weight: float = 0.35,
    max_distance: float = 256.0,
    max_steps: int = 256,
    tie_order: str = DEFAULT_CANONICAL_ORDER,
) -> torch.Tensor:
    """Deterministic learned-parent decoder; no graph search or retry.

    The decoder follows a single local decision at every cell. Parent logits carry
    the canonical BFS policy, while the dense distance head discourages loops and
    non-monotone moves.
    """
    tie_order = _normalise_order(tie_order)
    batch = parent_logits.shape[0]
    device = parent_logits.device
    wall = _batch_mask(wall_mask, batch, device)
    start = _batch_mask(start_mask, batch, device)
    goal = _batch_mask(goal_mask, batch, device)
    logp = parent_logits.float().log_softmax(dim=-1)
    dist = distance_pred.float() * float(max_distance)
    pred = torch.zeros((batch, N_CELLS), dtype=torch.long, device=device)
    class_to_symbol = {UP: "U", DOWN: "D", LEFT: "L", RIGHT: "R"}
    tie_rank = {symbol: i for i, symbol in enumerate(tie_order)}

    for b in range(batch):
        s = int(torch.nonzero(start[b], as_tuple=False)[0, 0].item())
        g = int(torch.nonzero(goal[b], as_tuple=False)[0, 0].item())
        current = g
        visited = set()
        pred[b, current] = 1
        for _ in range(max(int(max_steps), 1)):
            if current == s:
                break
            if current in visited:
                break
            visited.add(current)
            r, c = divmod(current, GRID)
            options: List[Tuple[float, int, int]] = []
            for cls, (dr, dc) in CLASS_TO_DELTA.items():
                rr, cc = r + dr, c + dc
                if not (0 <= rr < GRID and 0 <= cc < GRID):
                    continue
                nxt = rr * GRID + cc
                if bool(wall[b, nxt].item()):
                    continue
                monotone_error = abs(float(dist[b, current].item() - dist[b, nxt].item()) - 1.0)
                score = float(parent_weight) * float(logp[b, current, cls].item()) - float(distance_weight) * monotone_error
                if nxt in visited:
                    score -= 20.0
                symbol = class_to_symbol[cls]
                options.append((score, -tie_rank[symbol], nxt))
            if not options:
                break
            options.sort(reverse=True)
            nxt = options[0][2]
            pred[b, nxt] = 1
            current = nxt
        if current != s:
            # Invalid partial paths remain partial; no verifier-guided repair is run.
            pass
    pred[start] = 1
    pred[goal] = 1
    pred[wall] = 0
    return pred


__all__ = [
    "DEFAULT_CANONICAL_ORDER",
    "canonical_bfs_targets",
    "canonical_answer_from_question",
    "transform_canonical_order",
    "canonical_path_from_targets",
    "verify_reference_canonical",
    "canonical_parent_distance_losses",
    "canonical_parent_decode",
]
