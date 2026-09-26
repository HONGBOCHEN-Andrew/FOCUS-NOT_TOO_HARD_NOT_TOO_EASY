from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .maze_utils import GRID, _neighbor_sum


def _batch_mask(mask: torch.Tensor, batch: int, device: torch.device) -> torch.Tensor:
    mask = mask.to(device=device).bool()
    if mask.ndim == 1:
        return mask.unsqueeze(0).expand(batch, -1)
    if mask.ndim == 2 and mask.shape[0] == 1 and batch != 1:
        return mask.expand(batch, -1)
    return mask


def per_sample_open_ce(logits: torch.Tensor, labels: torch.Tensor, open_mask: torch.Tensor) -> torch.Tensor:
    batch, n_cells, n_classes = logits.shape
    labels = labels.to(logits.device).long()
    mask = _batch_mask(open_mask, batch, logits.device)
    ce = F.cross_entropy(
        logits.float().reshape(-1, n_classes), labels.reshape(-1), reduction="none"
    ).view(batch, n_cells)
    maskf = mask.float()
    return (ce * maskf).sum(dim=-1) / maskf.sum(dim=-1).clamp_min(1.0)


def per_sample_dice(logits: torch.Tensor, labels: torch.Tensor, open_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    batch = logits.shape[0]
    mask = _batch_mask(open_mask, batch, logits.device).float()
    target = labels.to(logits.device).float()
    path = logits.float().softmax(dim=-1)[..., 1]
    inter = (path * target * mask).sum(dim=-1)
    pred_mass = (path * mask).sum(dim=-1)
    gold_mass = (target * mask).sum(dim=-1)
    return 1.0 - (2.0 * inter + eps) / (pred_mass + gold_mass + eps)


def per_sample_topk_boundary_margin(
    logits: torch.Tensor,
    labels: torch.Tensor,
    open_mask: torch.Tensor,
    margin: float = 0.35,
    temperature: float = 0.20,
) -> torch.Tensor:
    """Smooth exact-decoder alignment for learned length-topK decoding.

    If the length head is correct, exact topK decoding requires every gold interior
    path score to exceed every non-path open-cell score.  Cellwise CE and Dice do not
    enforce this set-separation condition.  This loss approximates

        max(nonpath score) + margin <= min(path score)

    with smooth max/min operators per puzzle.
    """
    batch = logits.shape[0]
    labels = labels.to(logits.device).long()
    open_b = _batch_mask(open_mask, batch, logits.device)
    score = logits.float()[..., 1] - logits.float()[..., 0]
    tau = max(float(temperature), 1e-4)
    out = []
    for b in range(batch):
        pos = score[b][open_b[b] & (labels[b] == 1)]
        neg = score[b][open_b[b] & (labels[b] == 0)]
        if pos.numel() == 0 or neg.numel() == 0:
            out.append(score[b].new_tensor(0.0))
            continue
        smooth_min_pos = -tau * torch.logsumexp(-pos / tau, dim=0)
        smooth_max_neg = tau * torch.logsumexp(neg / tau, dim=0)
        out.append(F.softplus((smooth_max_neg - smooth_min_pos + float(margin)) / tau) * tau)
    return torch.stack(out)


def _edge_dice_per_sample(path: torch.Tensor, target: torch.Tensor, wall: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    batch = path.shape[0]
    pg = path.view(batch, GRID, GRID)
    yg = target.view(batch, GRID, GRID)
    wg = wall.view(batch, GRID, GRID)
    pred_h = pg[:, :, :-1] * pg[:, :, 1:]
    pred_v = pg[:, :-1, :] * pg[:, 1:, :]
    gold_h = yg[:, :, :-1] * yg[:, :, 1:]
    gold_v = yg[:, :-1, :] * yg[:, 1:, :]
    valid_h = (~wg[:, :, :-1] & ~wg[:, :, 1:]).float()
    valid_v = (~wg[:, :-1, :] & ~wg[:, 1:, :]).float()
    inter = (pred_h * gold_h * valid_h).sum(dim=(1, 2)) + (pred_v * gold_v * valid_v).sum(dim=(1, 2))
    pred_mass = (pred_h * valid_h).sum(dim=(1, 2)) + (pred_v * valid_v).sum(dim=(1, 2))
    gold_mass = (gold_h * valid_h).sum(dim=(1, 2)) + (gold_v * valid_v).sum(dim=(1, 2))
    return 1.0 - (2.0 * inter + eps) / (pred_mass + gold_mass + eps)


def per_sample_topology_energy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    wall_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    open_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    batch = logits.shape[0]
    labels = labels.to(logits.device).long()
    wall = _batch_mask(wall_mask, batch, logits.device)
    start = _batch_mask(start_mask, batch, logits.device)
    goal = _batch_mask(goal_mask, batch, logits.device)
    open_b = _batch_mask(open_mask, batch, logits.device)
    endpoint = start | goal
    target = labels.float()
    path = logits.float().softmax(dim=-1)[..., 1]

    openf = open_b.float()
    gold_mass = (target * openf).sum(dim=-1).clamp_min(1.0)
    pred_mass = (path * openf).sum(dim=-1)
    length = ((pred_mass - gold_mass) / gold_mass).pow(2)

    nbr = _neighbor_sum(path)
    internal = open_b & (labels == 1)
    endpoint_loss = ((nbr - 1.0).pow(2) * endpoint.float()).sum(dim=-1) / endpoint.float().sum(dim=-1).clamp_min(1.0)
    internal_loss = ((nbr - 2.0).pow(2) * internal.float()).sum(dim=-1) / internal.float().sum(dim=-1).clamp_min(1.0)

    selectable = open_b | endpoint
    selected_mass = (path * selectable.float()).sum(dim=-1).clamp_min(1.0)
    branch = (path * F.relu(nbr - 2.0).pow(2) * selectable.float()).sum(dim=-1) / selected_mass
    dead = (path * F.relu(1.0 - nbr).pow(2) * selectable.float()).sum(dim=-1) / selected_mass
    edge = _edge_dice_per_sample(path, target, wall)
    return {
        "length": length,
        "endpoint": endpoint_loss,
        "internal": internal_loss,
        "branch": branch,
        "dead": dead,
        "edge": edge,
    }


def cfc_energy_per_sample(
    logits: torch.Tensor,
    labels: torch.Tensor,
    wall_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    open_mask: torch.Tensor,
    rank_weight: float = 0.10,
) -> torch.Tensor:
    """Low-cost task energy aligned with the successful length-topK solver."""
    ce = per_sample_open_ce(logits, labels, open_mask)
    dice = per_sample_dice(logits, labels, open_mask)
    rank = per_sample_topk_boundary_margin(logits, labels, open_mask)
    topo = per_sample_topology_energy(logits, labels, wall_mask, start_mask, goal_mask, open_mask)
    return (
        ce
        + 0.45 * dice
        + float(rank_weight) * rank
        + 0.20 * topo["length"]
        + 0.30 * topo["edge"]
        + 0.10 * topo["endpoint"]
        + 0.12 * topo["internal"]
        + 0.10 * topo["branch"]
        + 0.05 * topo["dead"]
    )


def contraction_defect(
    energy_before: torch.Tensor,
    energy_after: torch.Tensor,
    h: int,
    rho: float = 0.96,
    floor: float = 0.10,
) -> torch.Tensor:
    return torch.log(
        (energy_after.float() + float(floor))
        / ((float(rho) ** max(int(h), 1)) * (energy_before.float() + float(floor))).clamp_min(1e-12)
    )


def select_frontier_time(
    defects: torch.Tensor,
    energies: torch.Tensor,
    wrong_fraction: torch.Tensor,
    gamma: float = 0.0,
    residual_bonus: float = 0.10,
) -> torch.Tensor:
    """Select the nearest unsolved contraction frontier per sample.

    The failed V4 run selected the *largest* defect, which is hard-state mining rather
    than frontier curation.  Here positive defects are selected by minimum distance to
    ``gamma``.  If no positive defect exists, the closest negative defect is used.
    A small residual-error bonus avoids spending budget on nearly solved states.
    """
    if defects.ndim != 2:
        raise ValueError("defects must be [T,B]")
    time_count, batch = defects.shape
    out = torch.zeros((batch,), dtype=torch.long, device=defects.device)
    eps = 1e-6
    for b in range(batch):
        unsolved = wrong_fraction[:, b] > 0.0
        if not bool(unsolved.any().item()):
            out[b] = 0
            continue
        positive = unsolved & (defects[:, b] >= float(gamma))
        if bool(positive.any().item()):
            idxs = torch.where(positive)[0]
            residual = wrong_fraction[idxs, b]
            cost = (defects[idxs, b] - float(gamma)).abs() - float(residual_bonus) * residual
            out[b] = idxs[cost.argmin()]
        else:
            idxs = torch.where(unsolved)[0]
            # Largest negative defect is closest to the frontier from inside.
            score = defects[idxs, b] + float(residual_bonus) * wrong_fraction[idxs, b] + eps * energies[idxs, b]
            out[b] = idxs[score.argmax()]
    return out


def _nearest_parity_integer(raw_value: float, low: int, high: int, parity: int) -> int:
    candidates = [x for x in range(max(low, 0), max(high, -1) + 1) if x % 2 == parity]
    if not candidates:
        return max(low, min(high, int(round(raw_value))))
    return min(candidates, key=lambda x: (abs(float(x) - raw_value), x))


@torch.no_grad()
def parity_length_topk_decode(
    logits: torch.Tensor,
    open_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    wall_mask: torch.Tensor,
    length_ratio_logit: torch.Tensor,
    length_scale: float = 1.0,
    enforce_grid_parity: bool = True,
) -> torch.Tensor:
    """Length-topK decoder with a free bipartite-grid parity correction.

    Every simple four-neighbour S-to-G path has a node-count parity determined by
    the Manhattan parity of the endpoints.  This immutable constraint removes
    length-head off-by-one errors without search, retry, or graph projection.
    """
    probs = logits.float().softmax(dim=-1)[..., 1]
    batch, n_cells = probs.shape
    open_b = _batch_mask(open_mask, batch, probs.device)
    start_b = _batch_mask(start_mask, batch, probs.device)
    goal_b = _batch_mask(goal_mask, batch, probs.device)
    wall_b = _batch_mask(wall_mask, batch, probs.device)
    ratio = (length_ratio_logit.float().sigmoid() * float(length_scale)).clamp(0.0, 1.0)
    pred = torch.zeros((batch, n_cells), dtype=torch.long, device=probs.device)
    for b in range(batch):
        idx = torch.where(open_b[b])[0]
        n_open = int(idx.numel())
        raw_length = float(ratio[b].item()) * float(n_open)
        length = max(0, min(n_open, int(round(raw_length))))
        if enforce_grid_parity and n_open > 0:
            s = int(torch.nonzero(start_b[b], as_tuple=False)[0, 0].item())
            g = int(torch.nonzero(goal_b[b], as_tuple=False)[0, 0].item())
            sr, sc = divmod(s, GRID)
            gr, gc = divmod(g, GRID)
            # Total node count parity is (Manhattan edge distance + 1) mod 2.
            total_parity = (abs(sr - gr) + abs(sc - gc) + 1) % 2
            interior_parity = total_parity  # subtracting two endpoints preserves parity
            length = _nearest_parity_integer(raw_length, 0, n_open, interior_parity)
        if length > 0:
            top = torch.topk(probs[b, idx], k=length, largest=True).indices
            pred[b, idx[top]] = 1
    pred[start_b] = 1
    pred[goal_b] = 1
    pred[wall_b] = 0
    return pred
