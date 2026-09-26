from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

CHARSET = "# SGo"
CHAR2ID = {ch: i + 1 for i, ch in enumerate(CHARSET)}  # pad=0
ID2CHAR = {i + 1: ch for i, ch in enumerate(CHARSET)}
GRID = 30
N_CELLS = GRID * GRID
PATH_PRIOR_DEFAULT = 0.20


def question_to_string(x: Any) -> str:
    if isinstance(x, list):
        if x and isinstance(x[0], list):
            return ''.join(''.join(map(str, row)) for row in x)
        return ''.join(map(str, x))
    s = str(x)
    s = s.replace('\n', '')
    if len(s) != N_CELLS:
        raise ValueError(f"Expected {N_CELLS} chars, got {len(s)}")
    return s


def grid30_from_string(s: str) -> List[str]:
    s = question_to_string(s)
    return [s[r * GRID:(r + 1) * GRID] for r in range(GRID)]


def build_maze_prompt(question: str) -> str:
    rows = grid30_from_string(question)
    return (
        "Task: find one shortest path in the 30x30 maze.\n"
        "Symbols: # wall, space open cell, S start, G goal.\n"
        "The answer state is a binary path mask over the grid and will be recursively refined.\n"
        "Maze:\n"
        + "\n".join(rows)
        + "\n"
    )


def maze_from_csv_rows(rows: Iterable[Sequence[str]], split: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        source, question, answer, rating = row
        q = question_to_string(question)
        a = question_to_string(answer)
        out.append({
            "sample_id": f"{split}__{idx}",
            "split": split,
            "source": source,
            "rating": rating,
            "question": q,
            "answer": a,
        })
    return out


def write_jsonl(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def flat_to_tensor_ids(s: str) -> torch.Tensor:
    s = question_to_string(s)
    return torch.tensor([CHAR2ID[ch] for ch in s], dtype=torch.long)


def parse_fixed_masks(question: str) -> Dict[str, torch.Tensor]:
    s = question_to_string(question)
    wall = torch.tensor([ch == '#' for ch in s], dtype=torch.bool)
    start = torch.tensor([ch == 'S' for ch in s], dtype=torch.bool)
    goal = torch.tensor([ch == 'G' for ch in s], dtype=torch.bool)
    open_mask = ~(wall | start | goal)
    fixed_mask = wall | start | goal
    return {
        'wall_mask': wall,
        'start_mask': start,
        'goal_mask': goal,
        'open_mask': open_mask,
        'fixed_mask': fixed_mask,
    }


def path_labels_from_answer(answer: str) -> torch.Tensor:
    s = question_to_string(answer)
    # Path includes endpoints for the latent binary state.
    return torch.tensor([1 if ch in ('o', 'S', 'G') else 0 for ch in s], dtype=torch.long)


def init_y0_from_question(question: str, open_path_prior: float = PATH_PRIOR_DEFAULT) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    masks = parse_fixed_masks(question)
    p = float(min(max(open_path_prior, 1e-4), 1.0 - 1e-4))
    y0 = torch.empty((N_CELLS, 2), dtype=torch.float32)
    y0[:, 0] = 1.0 - p
    y0[:, 1] = p
    y0[masks['wall_mask'], 0] = 1.0
    y0[masks['wall_mask'], 1] = 0.0
    y0[masks['start_mask'], 0] = 0.0
    y0[masks['start_mask'], 1] = 1.0
    y0[masks['goal_mask'], 0] = 0.0
    y0[masks['goal_mask'], 1] = 1.0
    return y0, masks


def clamp_fixed_probs(y: torch.Tensor, wall_mask: torch.Tensor, start_mask: torch.Tensor, goal_mask: torch.Tensor) -> torch.Tensor:
    out = y.clone()
    out[wall_mask] = torch.tensor([1.0, 0.0], device=y.device, dtype=y.dtype)
    out[start_mask] = torch.tensor([0.0, 1.0], device=y.device, dtype=y.dtype)
    out[goal_mask] = torch.tensor([0.0, 1.0], device=y.device, dtype=y.dtype)
    return out


def hard_force_fixed_logits(logits: torch.Tensor, wall_mask: torch.Tensor, start_mask: torch.Tensor, goal_mask: torch.Tensor, high: float = 20.0) -> torch.Tensor:
    logits = logits.clone()
    logits[..., 0][wall_mask] = high
    logits[..., 1][wall_mask] = -high
    logits[..., 0][start_mask] = -high
    logits[..., 1][start_mask] = high
    logits[..., 0][goal_mask] = -high
    logits[..., 1][goal_mask] = high
    return logits


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = logits.softmax(-1)
    return -(probs * probs.clamp_min(1e-8).log()).sum(-1)


def neighbors4_indices() -> List[List[int]]:
    nb = [[] for _ in range(N_CELLS)]
    for r in range(GRID):
        for c in range(GRID):
            i = r * GRID + c
            if r > 0:
                nb[i].append((r - 1) * GRID + c)
            if r + 1 < GRID:
                nb[i].append((r + 1) * GRID + c)
            if c > 0:
                nb[i].append(r * GRID + (c - 1))
            if c + 1 < GRID:
                nb[i].append(r * GRID + (c + 1))
    return nb


NEIGHBORS4 = neighbors4_indices()


def _neighbor_sum(path_prob: torch.Tensor) -> torch.Tensor:
    # path_prob: [B,N]
    B, N = path_prob.shape
    grid = path_prob.view(B, GRID, GRID)
    up = F.pad(grid[:, :-1, :], (0, 0, 1, 0))
    down = F.pad(grid[:, 1:, :], (0, 0, 0, 1))
    left = F.pad(grid[:, :, :-1], (1, 0, 0, 0))
    right = F.pad(grid[:, :, 1:], (0, 1, 0, 0))
    return (up + down + left + right).view(B, N)





def _edge_tensors(path_prob: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return horizontal/vertical adjacent edge probabilities and masks in grid layout.

    This is used only as a differentiable structural supervision signal. It is not a
    graph search or constrained decoder.
    """
    B, N = path_prob.shape
    g = path_prob.view(B, GRID, GRID)
    edge_h = g[:, :, :-1] * g[:, :, 1:]
    edge_v = g[:, :-1, :] * g[:, 1:, :]
    return edge_h, edge_v, g[:, :, :-1], g[:, :-1, :]


def _component_count(nodes: set[int]) -> int:
    """Count 4-neighbor connected components among selected path nodes."""
    rem = set(nodes)
    count = 0
    while rem:
        start = next(iter(rem))
        comp = _connected_component(start, rem)
        rem -= comp
        count += 1
    return count


def maze_soft_path_losses(
    logits: torch.Tensor,
    labels: torch.Tensor,
    open_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    wall_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Differentiable topology-aware auxiliary losses for a 30x30 binary path state.

    This is intentionally *not* a graph solver or constrained decoder. It only adds soft
    training penalties that make the learned recurrent update field prefer simple,
    connected-looking S->G path masks.

    Args:
        logits: [B, 900, 2], class 1 is path.
        labels: [B, 900], gold binary path labels; endpoints are path.
        open_mask: [B, 900] or [900], editable open cells, excluding walls/start/goal.
        start_mask/goal_mask: [B, 900] or [900].
        wall_mask: optional [B, 900] or [900]. Walls should remain non-path.
    Returns:
        A dict with dice_loss, length_loss, degree_loss, branch_loss, dead_loss,
        wall_loss, endpoint_loss, edge_loss, and topo_loss_unweighted.
    """
    labels = labels.long().clamp(0, 1).to(logits.device)
    probs = logits.float().softmax(-1)
    p = probs[..., 1]
    y = labels.float()
    B, N = p.shape

    def _bm(mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(logits.device).bool()
        if mask.ndim == 1:
            return mask.unsqueeze(0).expand(B, -1)
        if mask.ndim == 2 and mask.shape[0] == 1 and B != 1:
            return mask.expand(B, -1)
        return mask

    open_b = _bm(open_mask)
    start_b = _bm(start_mask)
    goal_b = _bm(goal_mask)
    endpoint_b = start_b | goal_b
    wall_b = _bm(wall_mask) if wall_mask is not None else torch.zeros_like(open_b)

    openf = open_b.float()
    endpointf = endpoint_b.float()
    wallf = wall_b.float()

    # Dice/F1 loss over editable cells. This combats the severe path/non-path imbalance.
    inter = (p * y * openf).sum(-1)
    pred_mass = (p * openf).sum(-1)
    gold_mass = (y * openf).sum(-1).clamp_min(eps)
    dice = (2.0 * inter + eps) / (pred_mass + gold_mass + eps)
    dice_loss = 1.0 - dice.mean()

    # Length/density calibration. Prevents overpainting large path blobs at high K.
    length_denom = gold_mass.clamp_min(1.0)
    length_loss = (((pred_mass - gold_mass) / length_denom) ** 2).mean()

    # Soft degree losses. A valid simple path has endpoint degree 1 and internal degree 2.
    nbr = _neighbor_sum(p)
    internal_gold = (labels == 1) & open_b
    degree_mask = endpoint_b | internal_gold
    degree_target = torch.zeros_like(p)
    degree_target = torch.where(endpoint_b, torch.ones_like(degree_target), degree_target)
    degree_target = torch.where(internal_gold, torch.full_like(degree_target, 2.0), degree_target)
    degree_loss = (((nbr - degree_target) ** 2) * degree_mask.float()).sum() / degree_mask.float().sum().clamp_min(1.0)

    selected = ((open_b | endpoint_b).float() * p).sum().clamp_min(1.0)
    # Branches: any selected cell with soft degree > 2 is discouraged.
    branch_loss = (p * F.relu(nbr - 2.0).pow(2) * (open_b | endpoint_b).float()).sum() / selected
    # Dead/isolated selected cells: degree < 1 is discouraged. Endpoints with degree 1 are OK.
    dead_loss = (p * F.relu(1.0 - nbr).pow(2) * (open_b | endpoint_b).float()).sum() / selected
    # Walls should not receive path probability. Usually hard clamping already enforces this.
    wall_loss = (p * wallf).sum() / wallf.sum().clamp_min(1.0)

    # Endpoint degree is separated from general degree loss because valid paths fail
    # immediately when S/G are not attached to exactly one path neighbor.
    endpoint_loss = (((nbr - 1.0) ** 2) * endpointf).sum() / endpointf.sum().clamp_min(1.0)

    # Edge-dice supervision over adjacent path edges. This encourages continuity of the
    # learned mask without using a graph-search decoder. A simple path is not just a set
    # of correct cells; adjacent path-cell pairs must also match the gold trajectory.
    p_grid = p.view(B, GRID, GRID)
    y_grid = y.view(B, GRID, GRID)
    wall_grid = wall_b.view(B, GRID, GRID)
    pred_eh = p_grid[:, :, :-1] * p_grid[:, :, 1:]
    pred_ev = p_grid[:, :-1, :] * p_grid[:, 1:, :]
    gold_eh = y_grid[:, :, :-1] * y_grid[:, :, 1:]
    gold_ev = y_grid[:, :-1, :] * y_grid[:, 1:, :]
    valid_eh = (~wall_grid[:, :, :-1] & ~wall_grid[:, :, 1:]).float()
    valid_ev = (~wall_grid[:, :-1, :] & ~wall_grid[:, 1:, :]).float()
    edge_inter = (pred_eh * gold_eh * valid_eh).sum(dim=(1, 2)) + (pred_ev * gold_ev * valid_ev).sum(dim=(1, 2))
    edge_pred = (pred_eh * valid_eh).sum(dim=(1, 2)) + (pred_ev * valid_ev).sum(dim=(1, 2))
    edge_gold = (gold_eh * valid_eh).sum(dim=(1, 2)) + (gold_ev * valid_ev).sum(dim=(1, 2))
    edge_dice = (2.0 * edge_inter + eps) / (edge_pred + edge_gold + eps)
    edge_loss = 1.0 - edge_dice.mean()

    topo_unweighted = dice_loss + length_loss + degree_loss + endpoint_loss + edge_loss + branch_loss + dead_loss + wall_loss
    return {
        'dice_loss': dice_loss,
        'length_loss': length_loss,
        'degree_loss': degree_loss,
        'endpoint_loss': endpoint_loss,
        'edge_loss': edge_loss,
        'branch_loss': branch_loss,
        'dead_loss': dead_loss,
        'wall_loss': wall_loss,
        'topo_loss_unweighted': topo_unweighted,
    }


def manhattan_features(start_idx: int, goal_idx: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sr, sc = divmod(int(start_idx), GRID)
    gr, gc = divmod(int(goal_idx), GRID)
    coords = torch.arange(N_CELLS, device=device)
    rr = coords // GRID
    cc = coords % GRID
    d_s = (rr - sr).abs() + (cc - sc).abs()
    d_g = (rr - gr).abs() + (cc - gc).abs()
    d0 = abs(sr - gr) + abs(sc - gc)
    d_s = d_s.float() / max(GRID - 1, 1)
    d_g = d_g.float() / max(GRID - 1, 1)
    slack = ((rr - sr).abs() + (cc - sc).abs() + (rr - gr).abs() + (cc - gc).abs() - d0).float() / max(2 * GRID, 1)
    return d_s, d_g, slack


@torch.no_grad()
def prepare_maze_diagnostic_metadata(
    reference: torch.Tensor,
    wall_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    open_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Cache fixed geometry for one forward, never across examples/forwards.

    Preserve first-nonzero endpoint selection and its error on empty masks.
    Only move fixed device-to-host reads and Manhattan geometry out of the loop.
    """
    B = reference.shape[0]

    def _as_batch_mask(mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(device=reference.device)
        if mask.ndim == 1:
            return mask.unsqueeze(0).expand(B, -1)
        if mask.ndim == 2:
            if mask.shape[0] == 1 and B != 1:
                return mask.expand(B, -1)
            return mask
        raise ValueError(f'Unexpected maze mask shape: {tuple(mask.shape)}')

    wall_b, start_b, goal_b, open_b = map(_as_batch_mask, (wall_mask, start_mask, goal_mask, open_mask))
    d_s, d_g, slack = [], [], []
    for b in range(B):
        sidx = int(torch.nonzero(start_b[b], as_tuple=False)[0, 0].item())
        gidx = int(torch.nonzero(goal_b[b], as_tuple=False)[0, 0].item())
        ds, dg, sl = manhattan_features(sidx, gidx, reference.device)
        d_s.append(ds)
        d_g.append(dg)
        slack.append(sl)
    return {
        "wall": wall_b.to(reference.dtype),
        "start": start_b.to(reference.dtype),
        "goal": goal_b.to(reference.dtype),
        "openv": open_b.to(reference.dtype),
        "ds": torch.stack(d_s, dim=0),
        "dg": torch.stack(d_g, dim=0),
        "sl": torch.stack(slack, dim=0),
    }


def maze_diagnostics_from_probs(
    y_probs: torch.Tensor,
    wall_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    open_mask: torch.Tensor,
    metadata: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    # y_probs: [B,N,2], class 0 nonpath, 1 path
    B, N, K = y_probs.shape
    assert N == N_CELLS and K == 2
    path_prob = y_probs[..., 1]
    ent = -(y_probs * y_probs.clamp_min(1e-8).log()).sum(-1)
    maxp = y_probs.max(dim=-1).values
    nbr_sum = _neighbor_sum(path_prob)
    branch = (nbr_sum - 2.0).clamp_min(0.0)
    isolated = (1.0 - nbr_sum).clamp_min(0.0)
    endpoint_err = (nbr_sum - 1.0).abs()
    mid_err = (nbr_sum - 2.0).abs()
    def _as_batch_mask(mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(device=y_probs.device)
        if mask.ndim == 1:
            return mask.unsqueeze(0).expand(B, -1)
        if mask.ndim == 2:
            if mask.shape[0] == 1 and B != 1:
                return mask.expand(B, -1)
            return mask
        raise ValueError(f'Unexpected maze mask shape: {tuple(mask.shape)}')

    if metadata is None:
        wall_b = _as_batch_mask(wall_mask)
        start_b = _as_batch_mask(start_mask)
        goal_b = _as_batch_mask(goal_mask)
        open_b = _as_batch_mask(open_mask)
        wall = wall_b.to(y_probs.dtype)
        start = start_b.to(y_probs.dtype)
        goal = goal_b.to(y_probs.dtype)
        openv = open_b.to(y_probs.dtype)
        d_s = []
        d_g = []
        slack = []
        for b in range(B):
            sidx = int(torch.nonzero(start_b[b], as_tuple=False)[0, 0].item())
            gidx = int(torch.nonzero(goal_b[b], as_tuple=False)[0, 0].item())
            ds, dg, sl = manhattan_features(sidx, gidx, y_probs.device)
            d_s.append(ds)
            d_g.append(dg)
            slack.append(sl)
        ds = torch.stack(d_s, dim=0)
        dg = torch.stack(d_g, dim=0)
        sl = torch.stack(slack, dim=0)
    else:
        wall, start, goal, openv = (metadata[key].to(y_probs.dtype) for key in ("wall", "start", "goal", "openv"))
        ds, dg, sl = (metadata[key] for key in ("ds", "dg", "sl"))
    feats = torch.stack([
        path_prob,
        ent,
        maxp,
        nbr_sum / 4.0,
        branch,
        isolated,
        endpoint_err,
        mid_err,
        wall,
        start,
        goal,
        openv,
        ds,
        dg,
        sl,
    ], dim=-1)
    return feats.to(dtype=y_probs.dtype)


def apply_dihedral_to_grid_str(s: str, aug_idx: int) -> str:
    grid = torch.tensor([CHAR2ID[ch] for ch in question_to_string(s)], dtype=torch.long).view(GRID, GRID)
    if aug_idx % 4:
        grid = torch.rot90(grid, aug_idx % 4, dims=(0, 1))
    if aug_idx >= 4:
        grid = torch.flip(grid, dims=(1,))
    return ''.join(ID2CHAR[int(v)] for v in grid.reshape(-1).tolist())


def apply_dihedral_to_binary_grid(x: torch.Tensor, aug_idx: int) -> torch.Tensor:
    # [H,W] or [T,H,W]
    if x.ndim == 2:
        grid = x
        if aug_idx % 4:
            grid = torch.rot90(grid, aug_idx % 4, dims=(0, 1))
        if aug_idx >= 4:
            grid = torch.flip(grid, dims=(1,))
        return grid
    if x.ndim == 3:
        grid = x
        if aug_idx % 4:
            grid = torch.rot90(grid, aug_idx % 4, dims=(1, 2))
        if aug_idx >= 4:
            grid = torch.flip(grid, dims=(2,))
        return grid
    raise ValueError(f'Unsupported ndim={x.ndim}')


def corrupt_path_state(
    labels: torch.Tensor,
    wall_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    mask_prob: float = 0.25,
    flip_prob: float = 0.06,
    confidence: float = 0.90,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    labels = labels.long().clamp(0, 1)
    B, N = labels.shape
    p = float(min(max(confidence, 0.51), 0.999))
    y = F.one_hot(labels, num_classes=2).float()
    y = y * p + (1.0 - y) * (1.0 - p)
    fixed = wall_mask | start_mask | goal_mask
    open_mask = ~fixed
    rand = torch.rand((B, N), generator=generator, device=labels.device)
    mask_cells = (rand < mask_prob) & open_mask
    if mask_cells.any():
        y = torch.where(mask_cells.unsqueeze(-1), torch.full_like(y, 0.5), y)
    rand2 = torch.rand((B, N), generator=generator, device=labels.device)
    flip_cells = (rand2 < flip_prob) & open_mask
    if flip_cells.any():
        flipped = 1 - labels
        yf = F.one_hot(flipped, num_classes=2).float()
        yf = yf * p + (1.0 - yf) * (1.0 - p)
        y = torch.where(flip_cells.unsqueeze(-1), yf, y)
    y = clamp_fixed_probs(y, wall_mask, start_mask, goal_mask)
    return y, (mask_cells | flip_cells)



def sparse_anchor_path_state(
    labels: torch.Tensor,
    wall_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    keep_prob: float = 0.10,
    false_path_prob: float = 0.02,
    open_path_prior: float = PATH_PRIOR_DEFAULT,
    confidence: float = 0.90,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bridge start state between clean and near-solution recovery.

    Keeps only a sparse subset of gold path cells as confident anchors, resets other
    editable cells to a clean prior, and optionally inserts a few false path anchors.
    This is supervised start-state curriculum, not a solver: no BFS/shortest-path
    projection is used at train or eval time.
    """
    labels = labels.long().clamp(0, 1)
    B, N = labels.shape
    device = labels.device
    p = float(min(max(confidence, 0.51), 0.999))
    prior = float(min(max(open_path_prior, 1e-4), 1.0 - 1e-4))
    y = torch.empty((B, N, 2), dtype=torch.float32, device=device)
    y[..., 0] = 1.0 - prior
    y[..., 1] = prior

    fixed = wall_mask | start_mask | goal_mask
    open_cells = ~fixed
    gold_path_open = (labels == 1) & open_cells
    nonpath_open = (labels == 0) & open_cells

    keep = (torch.rand((B, N), generator=generator, device=device) < float(keep_prob)) & gold_path_open
    if keep.any():
        hot = F.one_hot(labels, num_classes=2).float()
        hot = hot * p + (1.0 - hot) * (1.0 - p)
        y = torch.where(keep.unsqueeze(-1), hot, y)

    false_keep = (torch.rand((B, N), generator=generator, device=device) < float(false_path_prob)) & nonpath_open
    if false_keep.any():
        fp = torch.zeros_like(y)
        fp[..., 0] = 1.0 - p
        fp[..., 1] = p
        y = torch.where(false_keep.unsqueeze(-1), fp, y)

    y = clamp_fixed_probs(y, wall_mask, start_mask, goal_mask)
    return y, (keep | false_keep)


def reconstruct_answer_from_binary(pred_path: torch.Tensor, question: str) -> str:
    q = question_to_string(question)
    out = []
    for i, ch in enumerate(q):
        if ch == '#':
            out.append('#')
        elif ch == 'S':
            out.append('S')
        elif ch == 'G':
            out.append('G')
        else:
            out.append('o' if int(pred_path[i]) == 1 else ' ')
    return ''.join(out)


def gold_path_length(answer: str) -> int:
    a = question_to_string(answer)
    return sum(1 for ch in a if ch in ('o', 'S', 'G'))


def _binary_labels_from_answer(answer: str) -> torch.Tensor:
    return path_labels_from_answer(answer)


def _connected_component(start: int, nodes: set[int]) -> set[int]:
    stack = [start]
    seen = {start}
    while stack:
        u = stack.pop()
        for v in NEIGHBORS4[u]:
            if v in nodes and v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def evaluate_predicted_path(question: str, answer: str, pred_path: torch.Tensor) -> Dict[str, float]:
    q = question_to_string(question)
    a = question_to_string(answer)
    pred = pred_path.detach().cpu().long().reshape(-1)
    gold = _binary_labels_from_answer(answer)
    fixed = parse_fixed_masks(question)
    open_mask = fixed['open_mask']
    exact = float(torch.equal(pred, gold))
    open_acc = float((pred[open_mask] == gold[open_mask]).float().mean().item()) if open_mask.any() else 1.0
    tp = float(((pred == 1) & (gold == 1) & open_mask).sum().item())
    fp = float(((pred == 1) & (gold == 0) & open_mask).sum().item())
    fn = float(((pred == 0) & (gold == 1) & open_mask).sum().item())
    path_f1 = 2 * tp / max(2 * tp + fp + fn, 1.0)

    wall_pos = {i for i, ch in enumerate(q) if ch == '#'}
    start_idx = q.index('S')
    goal_idx = q.index('G')
    path_nodes = {i for i, v in enumerate(pred.tolist()) if v == 1}
    path_nodes.add(start_idx)
    path_nodes.add(goal_idx)
    invalid_on_walls = len(path_nodes & wall_pos)
    degrees = {i: sum((j in path_nodes) for j in NEIGHBORS4[i]) for i in path_nodes}
    start_deg = degrees.get(start_idx, 0)
    goal_deg = degrees.get(goal_idx, 0)
    comps = _connected_component(start_idx, path_nodes) if start_idx in path_nodes else set()
    disconnected = len(path_nodes - comps)
    branch_nodes = sum(1 for i, d in degrees.items() if i not in (start_idx, goal_idx) and d > 2)
    dead_nodes = sum(1 for i, d in degrees.items() if i not in (start_idx, goal_idx) and d < 2)
    valid = (
        invalid_on_walls == 0
        and start_idx in path_nodes and goal_idx in path_nodes
        and start_deg == 1 and goal_deg == 1
        and disconnected == 0
        and branch_nodes == 0 and dead_nodes == 0
    )
    pred_len = len(path_nodes)
    gold_len = gold_path_length(answer)
    optimal = valid and (pred_len == gold_len)
    endpoint_degree_error = abs(start_deg - 1) + abs(goal_deg - 1)
    component_count = _component_count(path_nodes) if path_nodes else 0
    topology_viol = float(invalid_on_walls + endpoint_degree_error + disconnected + branch_nodes + dead_nodes)
    return {
        'exact': exact,
        'valid_path': float(valid),
        'optimal_path': float(optimal),
        'open_cell_acc': open_acc,
        'path_f1': path_f1,
        'pred_len': float(pred_len),
        'gold_len': float(gold_len),
        'topology_violations': topology_viol,
        'wall_path_count': float(invalid_on_walls),
        'endpoint_degree_error': float(endpoint_degree_error),
        'start_degree': float(start_deg),
        'goal_degree': float(goal_deg),
        'disconnected_count': float(disconnected),
        'branch_count': float(branch_nodes),
        'deadend_count': float(dead_nodes),
        'component_count': float(component_count),
    }


def state_stats_from_logits(logits: torch.Tensor, open_mask: torch.Tensor, prefix: str = '') -> Dict[str, float]:
    probs = logits.softmax(-1)
    path = probs[..., 1]
    ent = -(probs * probs.clamp_min(1e-8).log()).sum(-1)
    maxp = probs.max(dim=-1).values
    openv = open_mask.to(logits.device).bool()
    if openv.ndim == 1:
        openv = openv.unsqueeze(0).expand(logits.shape[0], -1)
    elif openv.ndim == 2 and openv.shape[0] == 1 and logits.shape[0] != 1:
        openv = openv.expand(logits.shape[0], -1)
    denom = openv.float().sum().clamp_min(1.0)
    return {
        f'{prefix}open_path_prob': float(((path * openv).sum() / denom).item()),
        f'{prefix}open_entropy': float(((ent * openv).sum() / denom).item()),
        f'{prefix}open_max_prob': float(((maxp * openv).sum() / denom).item()),
        f'{prefix}open_logit_std': float(logits.masked_select(openv.unsqueeze(-1)).float().std().item()) if openv.any() else 0.0,
    }


def per_sample_state_diagnostics(logits: torch.Tensor, question: str) -> Dict[str, torch.Tensor]:
    probs = logits.softmax(-1)
    path = probs[..., 1]
    fixed = parse_fixed_masks(question)
    open_mask = fixed['open_mask'].to(logits.device)
    nbr = _neighbor_sum(path)
    ent = entropy_from_logits(logits)
    openv = open_mask.unsqueeze(0)
    path_density = (path * openv).sum(-1) / openv.float().sum(-1).clamp_min(1.0)
    mean_ent = (ent * openv).sum(-1) / openv.float().sum(-1).clamp_min(1.0)
    degree_err = (((nbr - 2.0).abs()) * openv).sum(-1) / openv.float().sum(-1).clamp_min(1.0)
    max_prob = (probs.max(dim=-1).values * openv).sum(-1) / openv.float().sum(-1).clamp_min(1.0)
    return {
        'path_density': path_density.detach(),
        'open_entropy': mean_ent.detach(),
        'degree_err': degree_err.detach(),
        'open_max_prob': max_prob.detach(),
    }


def parse_k_schedule(text: str) -> List[List[int]]:
    stages = []
    for block in str(text).split(';'):
        block = block.strip()
        if not block:
            continue
        ks = [int(x) for x in block.split(',') if x.strip()]
        if ks:
            stages.append(ks)
    return stages


def stage_choice(schedule: Sequence[Sequence[int]], step: int, stage_steps: int, rng: random.Random) -> int:
    if not schedule:
        return 1
    idx = min(max(step // max(stage_steps, 1), 0), len(schedule) - 1)
    choices = list(schedule[idx])
    return int(rng.choice(choices))


def late_power_weights(k_steps: int, gamma: float, start_frac: float = 0.0) -> List[float]:
    if k_steps <= 0:
        return []
    if gamma <= 0:
        return [1.0 / k_steps] * k_steps
    start_idx = int(math.floor(float(start_frac) * float(k_steps)))
    vals = []
    for i in range(k_steps):
        if i < start_idx:
            vals.append(0.0)
        else:
            vals.append(float((i - start_idx + 1) ** gamma))
    s = sum(vals)
    if s <= 0:
        return [1.0 / k_steps] * k_steps
    return [v / s for v in vals]


def extract_gold_path_order(answer: str) -> List[int]:
    a = question_to_string(answer)
    start = a.index('S')
    goal = a.index('G')
    path_nodes = {i for i, ch in enumerate(a) if ch in ('o', 'S', 'G')}
    order = [start]
    prev = None
    cur = start
    while cur != goal:
        nxts = [j for j in NEIGHBORS4[cur] if j in path_nodes and j != prev]
        if len(nxts) != 1:
            raise ValueError('Gold maze path is not a simple unique path; cannot build prefix teacher')
        nxt = nxts[0]
        order.append(nxt)
        prev, cur = cur, nxt
        if len(order) > len(path_nodes) + 2:
            raise RuntimeError('Loop while extracting path order')
    return order


def build_prefix_teacher(answer: str, steps: int, high: float = 6.0, low: float = -2.0) -> torch.Tensor:
    order = extract_gold_path_order(answer)
    gold = _binary_labels_from_answer(answer).view(GRID, GRID)
    traj = []
    for t in range(max(steps, 1)):
        frac = float(t + 1) / float(max(steps, 1))
        keep = max(2, int(math.ceil(frac * len(order))))
        canvas = torch.zeros((GRID, GRID), dtype=torch.long)
        for idx in order[:keep]:
            r, c = divmod(idx, GRID)
            canvas[r, c] = 1
        logits = torch.full((GRID, GRID, 2), low, dtype=torch.float32)
        logits[..., 0] = high
        logits[..., 1] = low
        mask = canvas == 1
        logits[..., 0][mask] = low
        logits[..., 1][mask] = high
        # keep final teacher equal to full gold path
        if t == steps - 1:
            logits = torch.full((GRID, GRID, 2), low, dtype=torch.float32)
            logits[..., 0] = high
            logits[..., 1] = low
            gold_mask = gold == 1
            logits[..., 0][gold_mask] = low
            logits[..., 1][gold_mask] = high
        traj.append(logits.reshape(N_CELLS, 2))
    return torch.stack(traj, dim=0)


def load_teacher_cache(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not path:
        return {}
    rows = read_jsonl(path)
    out = {}
    for r in rows:
        sid = r['sample_id']
        out[sid] = r
    return out


def teacher_binary_logits_from_entry(entry: Dict[str, Any], aug_idx: int = 0) -> Optional[torch.Tensor]:
    if entry is None:
        return None
    if 'teacher_binary_logits' in entry:
        t = torch.tensor(entry['teacher_binary_logits'], dtype=torch.float32)
        if t.ndim == 3 and t.shape[-1] == 2:
            return apply_teacher_aug_binary_logits(t, aug_idx)
    if 'teacher_path_probs' in entry:
        p = torch.tensor(entry['teacher_path_probs'], dtype=torch.float32)
        if p.ndim == 3:
            p = apply_dihedral_to_binary_grid(p, aug_idx)
            p = p.reshape(p.shape[0], N_CELLS)
            logits = torch.stack([(1.0 - p).clamp_min(1e-4).log(), p.clamp_min(1e-4).log()], dim=-1)
            return logits
    if 'teacher_grids' in entry:
        grids = []
        for g in entry['teacher_grids']:
            if isinstance(g, list):
                s = ''.join(''.join(row) for row in g)
            else:
                s = question_to_string(g)
            s = apply_dihedral_to_grid_str(s, aug_idx)
            labels = _binary_labels_from_answer(s).reshape(GRID, GRID)
            logits = torch.full((GRID, GRID, 2), -2.0, dtype=torch.float32)
            logits[..., 0] = 6.0
            logits[labels == 1, 0] = -2.0
            logits[labels == 1, 1] = 6.0
            grids.append(logits.reshape(N_CELLS, 2))
        return torch.stack(grids, dim=0)
    return None


def apply_teacher_aug_binary_logits(t: torch.Tensor, aug_idx: int) -> torch.Tensor:
    # t: [T,N,2] or [T,H,W,2]
    if t.ndim == 4 and t.shape[-1] == 2:
        out = []
        for step in t:
            path = step[..., 1]
            path = apply_dihedral_to_binary_grid(path, aug_idx)
            logits = torch.stack([torch.zeros_like(path), torch.zeros_like(path)], dim=-1)
            logits[..., 0] = step[..., 0]
            logits[..., 1] = step[..., 1]
            # simplest safe option: rotate both channels together
            grid = apply_dihedral_to_binary_grid(step.permute(2,0,1), aug_idx).permute(1,2,0)
            out.append(grid.reshape(N_CELLS, 2))
        return torch.stack(out, dim=0)
    if t.ndim == 3 and t.shape[-1] == 2:
        out = []
        for step in t:
            grid = step.reshape(GRID, GRID, 2).permute(2, 0, 1)
            grid = apply_dihedral_to_binary_grid(grid, aug_idx).permute(1, 2, 0)
            out.append(grid.reshape(N_CELLS, 2))
        return torch.stack(out, dim=0)
    raise ValueError(f'Unsupported teacher logits shape: {tuple(t.shape)}')
