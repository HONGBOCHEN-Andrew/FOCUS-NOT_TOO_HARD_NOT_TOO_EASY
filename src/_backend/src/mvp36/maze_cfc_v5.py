from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .maze_utils import GRID, _neighbor_sum


def batch_mask(mask: torch.Tensor, batch: int, device: torch.device) -> torch.Tensor:
    mask = mask.to(device=device).bool()
    if mask.ndim == 1:
        return mask.unsqueeze(0).expand(batch, -1)
    if mask.ndim == 2 and mask.shape[0] == 1 and batch != 1:
        return mask.expand(batch, -1)
    return mask


def per_sample_open_ce(logits: torch.Tensor, labels: torch.Tensor, open_mask: torch.Tensor) -> torch.Tensor:
    batch, n_cells, n_classes = logits.shape
    labels = labels.to(logits.device).long()
    mask = batch_mask(open_mask, batch, logits.device)
    ce = F.cross_entropy(
        logits.float().reshape(-1, n_classes), labels.reshape(-1), reduction="none"
    ).view(batch, n_cells)
    maskf = mask.float()
    return (ce * maskf).sum(dim=-1) / maskf.sum(dim=-1).clamp_min(1.0)


def per_sample_dice(logits: torch.Tensor, labels: torch.Tensor, open_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    batch = logits.shape[0]
    mask = batch_mask(open_mask, batch, logits.device).float()
    target = labels.to(logits.device).float()
    path = logits.float().softmax(dim=-1)[..., 1]
    inter = (path * target * mask).sum(dim=-1)
    pred_mass = (path * mask).sum(dim=-1)
    gold_mass = (target * mask).sum(dim=-1)
    return 1.0 - (2.0 * inter + eps) / (pred_mass + gold_mass + eps)


def per_sample_length_count_loss(
    length_ratio_logit: torch.Tensor,
    labels: torch.Tensor,
    open_mask: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Train path length in *cell units*, not normalized-ratio squared error.

    A one-cell error in a 500+ open-cell maze is almost invisible under ratio MSE,
    even though it makes exact length-topK decoding impossible.  Smooth-L1 in cell
    units gives every off-by-one error a meaningful gradient.
    """
    batch = labels.shape[0]
    open_b = batch_mask(open_mask, batch, labels.device)
    open_count = open_b.float().sum(dim=-1).clamp_min(1.0)
    target_count = (labels.to(open_b.device).float() * open_b.float()).sum(dim=-1)
    pred_count = length_ratio_logit.float().sigmoid() * open_count
    loss = F.smooth_l1_loss(pred_count, target_count, reduction="none", beta=max(float(beta), 1e-4))
    return loss, pred_count, target_count


def per_sample_length_residual_ce(
    length_ratio_logit: torch.Tensor,
    residual_logits: Optional[torch.Tensor],
    labels: torch.Tensor,
    open_mask: torch.Tensor,
    radius: int = 32,
    label_smoothing: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Classify the integer correction to the legacy ratio-head prediction.

    The old checkpoint initially predicts offset zero, so warm-start behavior is
    unchanged.  Unlike ratio MSE, the target directly distinguishes off-by-one path
    lengths, which are fatal to exact length-topK decoding.
    """
    batch = labels.shape[0]
    device = labels.device
    if residual_logits is None:
        zero = torch.zeros((batch,), device=device, dtype=torch.float32)
        return zero, torch.zeros((batch,), device=device, dtype=torch.long)
    open_b = batch_mask(open_mask, batch, device)
    open_count = open_b.float().sum(dim=-1).clamp_min(1.0)
    target_count = (labels.float() * open_b.float()).sum(dim=-1).round().long()
    base_count = (length_ratio_logit.float().sigmoid() * open_count).round().long()
    radius = max(int(radius), 0)
    residual = (target_count - base_count).clamp(-radius, radius)
    target_class = residual + radius
    loss = F.cross_entropy(
        residual_logits.float(), target_class, reduction="none",
        label_smoothing=max(float(label_smoothing), 0.0),
    )
    return loss, residual


def predicted_interior_count(
    length_ratio_logit: torch.Tensor,
    open_count: torch.Tensor,
    length_residual_logits: Optional[torch.Tensor] = None,
    residual_radius: int = 32,
) -> torch.Tensor:
    base = (length_ratio_logit.float().sigmoid() * open_count.float()).round().long()
    if length_residual_logits is None:
        return base
    radius = max(int(residual_radius), 0)
    offset = length_residual_logits.float().argmax(dim=-1).long() - radius
    return base + offset


def per_sample_topk_boundary_margin(
    logits: torch.Tensor,
    labels: torch.Tensor,
    open_mask: torch.Tensor,
    margin: float = 0.20,
    temperature: float = 0.25,
) -> torch.Tensor:
    batch = logits.shape[0]
    labels = labels.to(logits.device).long()
    open_b = batch_mask(open_mask, batch, logits.device)
    score = logits.float()[..., 1] - logits.float()[..., 0]
    tau = max(float(temperature), 1e-4)
    out = []
    for b in range(batch):
        pos = score[b][open_b[b] & (labels[b] == 1)]
        neg = score[b][open_b[b] & (labels[b] == 0)]
        if pos.numel() == 0 or neg.numel() == 0:
            out.append(score[b].new_tensor(0.0))
            continue
        # Log-mean-exp normalization avoids a path-length-dependent margin shift.
        smooth_min_pos = -tau * (torch.logsumexp(-pos / tau, dim=0) - torch.log(pos.new_tensor(float(pos.numel()))))
        smooth_max_neg = tau * (torch.logsumexp(neg / tau, dim=0) - torch.log(neg.new_tensor(float(neg.numel()))))
        out.append(F.softplus((smooth_max_neg - smooth_min_pos + float(margin)) / tau) * tau)
    return torch.stack(out)


def soft_gold_length_topk_mask(
    logits: torch.Tensor,
    labels: torch.Tensor,
    open_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    wall_mask: torch.Tensor,
    temperature: float = 0.20,
) -> torch.Tensor:
    """Differentiable approximation of the formal length-topK decoder.

    The threshold is the detached K-th score, where K is the gold interior length.
    Gradients therefore train score ordering/topology around the actual decoder
    boundary without backpropagating through a discrete sort operation.
    """
    batch, n_cells, _ = logits.shape
    device = logits.device
    open_b = batch_mask(open_mask, batch, device)
    start_b = batch_mask(start_mask, batch, device)
    goal_b = batch_mask(goal_mask, batch, device)
    wall_b = batch_mask(wall_mask, batch, device)
    labels = labels.to(device).long()
    score = logits.float()[..., 1] - logits.float()[..., 0]
    tau = max(float(temperature), 1e-4)
    soft = torch.zeros((batch, n_cells), dtype=score.dtype, device=device)
    for b in range(batch):
        idx = torch.where(open_b[b])[0]
        if idx.numel() == 0:
            continue
        k = int(((labels[b] == 1) & open_b[b]).sum().item())
        k = max(0, min(k, int(idx.numel())))
        if k <= 0:
            continue
        vals = score[b, idx]
        sorted_vals = torch.sort(vals.detach(), descending=True).values
        if k < int(sorted_vals.numel()):
            # Midpoint between the last selected and first rejected score.  Using
            # the K-th score itself would assign every boundary-positive 0.5 even
            # under perfect separation, creating a non-zero loss at the optimum.
            threshold = 0.5 * (sorted_vals[k - 1] + sorted_vals[k])
        else:
            threshold = sorted_vals[-1] - 4.0 * tau
        soft[b, idx] = torch.sigmoid((vals - threshold) / tau)
    soft[start_b] = 1.0
    soft[goal_b] = 1.0
    soft[wall_b] = 0.0
    return soft


def _edge_fields(path: torch.Tensor, target: torch.Tensor, wall: torch.Tensor):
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
    return pred_h, pred_v, gold_h, gold_v, valid_h, valid_v


def per_sample_decoder_aligned_losses(
    logits: torch.Tensor,
    labels: torch.Tensor,
    wall_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    open_mask: torch.Tensor,
    temperature: float = 0.20,
    tail_fraction: float = 0.10,
    edge_target: float = 0.80,
    edge_temperature: float = 0.10,
) -> Dict[str, torch.Tensor]:
    """Losses on a soft approximation of the *actual* length-topK output.

    Average Dice can remain high when a single missing bridge disconnects the path.
    The worst-edge/tail terms explicitly target the conjunction required by valid and
    exact path decoding.
    """
    batch = logits.shape[0]
    device = logits.device
    labels = labels.to(device).long()
    wall = batch_mask(wall_mask, batch, device)
    start = batch_mask(start_mask, batch, device)
    goal = batch_mask(goal_mask, batch, device)
    open_b = batch_mask(open_mask, batch, device)
    endpoint = start | goal
    target = labels.float()
    soft = soft_gold_length_topk_mask(
        logits, labels, open_b, start, goal, wall, temperature=temperature
    )

    nbr = _neighbor_sum(soft)
    internal_gold = open_b & (labels == 1)
    endpoint_loss = ((nbr - 1.0).pow(2) * endpoint.float()).sum(dim=-1) / endpoint.float().sum(dim=-1).clamp_min(1.0)
    internal_loss = ((nbr - 2.0).pow(2) * internal_gold.float()).sum(dim=-1) / internal_gold.float().sum(dim=-1).clamp_min(1.0)
    selected = (soft * (open_b | endpoint).float()).sum(dim=-1).clamp_min(1.0)
    branch = (soft * F.relu(nbr - 2.0).pow(2) * (open_b | endpoint).float()).sum(dim=-1) / selected
    dead = (soft * F.relu(1.0 - nbr).pow(2) * (open_b | endpoint).float()).sum(dim=-1) / selected

    pred_h, pred_v, gold_h, gold_v, valid_h, valid_v = _edge_fields(soft, target, wall)
    eps = 1e-6
    edge_inter = (pred_h * gold_h * valid_h).sum(dim=(1, 2)) + (pred_v * gold_v * valid_v).sum(dim=(1, 2))
    edge_pred = (pred_h * valid_h).sum(dim=(1, 2)) + (pred_v * valid_v).sum(dim=(1, 2))
    edge_gold = (gold_h * valid_h).sum(dim=(1, 2)) + (gold_v * valid_v).sum(dim=(1, 2))
    edge_dice = 1.0 - (2.0 * edge_inter + eps) / (edge_pred + edge_gold + eps)

    worst_edge = []
    pos_tail = []
    neg_tail = []
    q = max(min(float(tail_fraction), 1.0), 1e-3)
    etau = max(float(edge_temperature), 1e-4)
    for b in range(batch):
        gold_edge_values = torch.cat([
            pred_h[b][gold_h[b].bool() & valid_h[b].bool()],
            pred_v[b][gold_v[b].bool() & valid_v[b].bool()],
        ])
        if gold_edge_values.numel() > 0:
            soft_min_edge = -etau * (
                torch.logsumexp(-gold_edge_values / etau, dim=0)
                - torch.log(gold_edge_values.new_tensor(float(gold_edge_values.numel())))
            )
            worst_edge.append(F.relu(float(edge_target) - soft_min_edge).pow(2))
        else:
            worst_edge.append(soft[b].new_tensor(0.0))

        pos = soft[b][internal_gold[b]].clamp(1e-6, 1.0 - 1e-6)
        neg = soft[b][open_b[b] & (labels[b] == 0)].clamp(1e-6, 1.0 - 1e-6)
        if pos.numel() > 0:
            vals = -torch.log(pos)
            k = max(1, int(round(q * vals.numel())))
            pos_tail.append(torch.topk(vals, k=min(k, vals.numel())).values.mean())
        else:
            pos_tail.append(soft[b].new_tensor(0.0))
        if neg.numel() > 0:
            vals = -torch.log1p(-neg)
            k = max(1, int(round(q * vals.numel())))
            neg_tail.append(torch.topk(vals, k=min(k, vals.numel())).values.mean())
        else:
            neg_tail.append(soft[b].new_tensor(0.0))

    return {
        "soft_mask": soft,
        "endpoint": endpoint_loss,
        "internal": internal_loss,
        "branch": branch,
        "dead": dead,
        "edge_dice": edge_dice,
        "worst_edge": torch.stack(worst_edge),
        "positive_tail": torch.stack(pos_tail),
        "negative_tail": torch.stack(neg_tail),
    }


def per_sample_hard_decode_stats(
    pred: torch.Tensor,
    labels: torch.Tensor,
    open_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    batch = pred.shape[0]
    device = pred.device
    labels = labels.to(device).long()
    open_b = batch_mask(open_mask, batch, device)
    start = batch_mask(start_mask, batch, device)
    goal = batch_mask(goal_mask, batch, device)
    endpoint = start | goal
    wrong = ((pred != labels) & open_b).float().sum(dim=-1)
    wrong_fraction = wrong / open_b.float().sum(dim=-1).clamp_min(1.0)
    tp = ((pred == 1) & (labels == 1) & open_b).float().sum(dim=-1)
    fp = ((pred == 1) & (labels == 0) & open_b).float().sum(dim=-1)
    fn = ((pred == 0) & (labels == 1) & open_b).float().sum(dim=-1)
    f1 = 2.0 * tp / (2.0 * tp + fp + fn).clamp_min(1.0)
    pred_len = ((pred == 1) & open_b).float().sum(dim=-1)
    gold_len = ((labels == 1) & open_b).float().sum(dim=-1).clamp_min(1.0)
    length_rel_error = (pred_len - gold_len).abs() / gold_len
    nbr = _neighbor_sum(pred.float())
    selected_internal = (pred == 1) & open_b
    endpoint_bad = ((nbr - 1.0).abs() > 0.5) & endpoint
    internal_bad = ((nbr - 2.0).abs() > 0.5) & selected_internal
    degree_violation_rate = (endpoint_bad.float().sum(dim=-1) + internal_bad.float().sum(dim=-1)) / (endpoint.float().sum(dim=-1) + selected_internal.float().sum(dim=-1)).clamp_min(1.0)
    exact = (wrong == 0).float()
    return {
        "wrong_fraction": wrong_fraction,
        "f1": f1,
        "length_rel_error": length_rel_error,
        "degree_violation_rate": degree_violation_rate,
        "exact": exact,
    }


def cfc_energy_per_sample(
    logits: torch.Tensor,
    labels: torch.Tensor,
    wall_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    open_mask: torch.Tensor,
    rank_weight: float = 0.04,
    decoder_weight: float = 0.10,
) -> torch.Tensor:
    ce = per_sample_open_ce(logits, labels, open_mask)
    dice = per_sample_dice(logits, labels, open_mask)
    rank = per_sample_topk_boundary_margin(logits, labels, open_mask)
    d = per_sample_decoder_aligned_losses(
        logits, labels, wall_mask, start_mask, goal_mask, open_mask
    )
    decoder = (
        0.20 * d["edge_dice"]
        + 0.20 * d["worst_edge"]
        + 0.15 * d["positive_tail"]
        + 0.10 * d["negative_tail"]
        + 0.10 * d["endpoint"]
        + 0.10 * d["internal"]
        + 0.075 * d["branch"]
        + 0.045 * d["dead"]
    )
    return ce + 0.40 * dice + float(rank_weight) * rank + float(decoder_weight) * decoder


def contraction_defect(
    energy_before: torch.Tensor,
    energy_after: torch.Tensor,
    h: int,
    rho: float = 0.97,
    floor: float = 0.10,
) -> torch.Tensor:
    return torch.log(
        (energy_after.float() + float(floor))
        / ((float(rho) ** max(int(h), 1)) * (energy_before.float() + float(floor))).clamp_min(1e-12)
    )


def select_frontier_time(
    defects: torch.Tensor,
    eligible: torch.Tensor,
    residual: torch.Tensor,
    gamma: float = 0.0,
    residual_bonus: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample selected time index and a boolean selection mask."""
    if defects.ndim != 2 or eligible.shape != defects.shape or residual.shape != defects.shape:
        raise ValueError("defects, eligible, and residual must all be [T,B]")
    _, batch = defects.shape
    selected = torch.zeros((batch,), dtype=torch.long, device=defects.device)
    valid_sample = torch.zeros((batch,), dtype=torch.bool, device=defects.device)
    for b in range(batch):
        idxs = torch.where(eligible[:, b])[0]
        if idxs.numel() == 0:
            continue
        positive = idxs[defects[idxs, b] >= float(gamma)]
        if positive.numel() > 0:
            cost = (defects[positive, b] - float(gamma)).abs() - float(residual_bonus) * residual[positive, b]
            selected[b] = positive[cost.argmin()]
        else:
            # Closest point from inside the repairable region.
            cost = (defects[idxs, b] - float(gamma)).abs() - float(residual_bonus) * residual[idxs, b]
            selected[b] = idxs[cost.argmin()]
        valid_sample[b] = True
    return selected, valid_sample


def nearest_parity_integer(raw_value: float, low: int, high: int, parity: int) -> int:
    candidates = [x for x in range(max(low, 0), max(high, -1) + 1) if x % 2 == parity]
    if not candidates:
        return max(low, min(high, int(round(raw_value))))
    return min(candidates, key=lambda x: (abs(float(x) - raw_value), x))


@torch.no_grad()
def length_topk_decode(
    logits: torch.Tensor,
    open_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    wall_mask: torch.Tensor,
    length_ratio_logit: torch.Tensor,
    length_residual_logits: Optional[torch.Tensor] = None,
    residual_radius: int = 32,
    length_scale: float = 1.0,
    enforce_grid_parity: bool = False,
) -> torch.Tensor:
    probs = logits.float().softmax(dim=-1)[..., 1]
    batch, n_cells = probs.shape
    open_b = batch_mask(open_mask, batch, probs.device)
    start_b = batch_mask(start_mask, batch, probs.device)
    goal_b = batch_mask(goal_mask, batch, probs.device)
    wall_b = batch_mask(wall_mask, batch, probs.device)
    ratio = (length_ratio_logit.float().sigmoid() * float(length_scale)).clamp(0.0, 1.0)
    open_counts = open_b.float().sum(dim=-1)
    base_raw = ratio * open_counts
    if length_residual_logits is not None:
        radius = max(int(residual_radius), 0)
        offsets = length_residual_logits.float().argmax(dim=-1).long() - radius
    else:
        offsets = torch.zeros((batch,), dtype=torch.long, device=probs.device)
    pred = torch.zeros((batch, n_cells), dtype=torch.long, device=probs.device)
    for b in range(batch):
        idx = torch.where(open_b[b])[0]
        n_open = int(idx.numel())
        raw_length = float(base_raw[b].item()) + float(offsets[b].item())
        length = max(0, min(n_open, int(round(raw_length))))
        if enforce_grid_parity and n_open > 0:
            s = int(torch.nonzero(start_b[b], as_tuple=False)[0, 0].item())
            g = int(torch.nonzero(goal_b[b], as_tuple=False)[0, 0].item())
            sr, sc = divmod(s, GRID)
            gr, gc = divmod(g, GRID)
            total_parity = (abs(sr - gr) + abs(sc - gc) + 1) % 2
            length = nearest_parity_integer(raw_length, 0, n_open, total_parity)
        if length > 0:
            top = torch.topk(probs[b, idx], k=length, largest=True).indices
            pred[b, idx[top]] = 1
    pred[start_b] = 1
    pred[goal_b] = 1
    pred[wall_b] = 0
    return pred


def _shift_four(grid: torch.Tensor) -> torch.Tensor:
    """Four-neighbour values [B,4,H,W] with zero outside the grid."""
    zero_row = torch.zeros_like(grid[:, :1, :])
    zero_col = torch.zeros_like(grid[:, :, :1])
    up = torch.cat([zero_row, grid[:, :-1, :]], dim=1)
    down = torch.cat([grid[:, 1:, :], zero_row], dim=1)
    left = torch.cat([zero_col, grid[:, :, :-1]], dim=2)
    right = torch.cat([grid[:, :, 1:], zero_col], dim=2)
    return torch.stack([up, down, left, right], dim=1)


def soft_widest_reachability(
    selected_prob: torch.Tensor,
    start_mask: torch.Tensor,
    wall_mask: torch.Tensor,
    steps: int = 160,
) -> torch.Tensor:
    """Differentiable widest-path flood fill over the predicted soft mask.

    Local product reachability vanishes over 100+ cell paths.  Widest-path
    propagation instead tracks the bottleneck selection strength along the best
    four-neighbour path: r_{t+1}=max(r_t, min(q, max_N r_t)).  It is piecewise
    differentiable and reaches every 30x30 shortest path when steps >= 160.
    """
    batch = selected_prob.shape[0]
    device = selected_prob.device
    wall = batch_mask(wall_mask, batch, device)
    start = batch_mask(start_mask, batch, device)
    q = selected_prob.float().view(batch, GRID, GRID)
    q = q.masked_fill(wall.view(batch, GRID, GRID), 0.0)
    q = torch.where(start.view(batch, GRID, GRID), torch.ones_like(q), q)
    reach = start.float().view(batch, GRID, GRID)
    for _ in range(max(int(steps), 1)):
        neighbor = _shift_four(reach).amax(dim=1)
        candidate = torch.minimum(q, neighbor)
        reach = torch.maximum(reach, candidate)
    return reach.view(batch, -1)


def per_sample_global_connectivity_losses(
    logits: torch.Tensor,
    labels: torch.Tensor,
    open_mask: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    wall_mask: torch.Tensor,
    temperature: float = 0.15,
    steps: int = 160,
) -> Dict[str, torch.Tensor]:
    """Global connectivity aligned with the formal length-topK answer mask."""
    batch = logits.shape[0]
    device = logits.device
    labels = labels.to(device).long()
    start = batch_mask(start_mask, batch, device)
    goal = batch_mask(goal_mask, batch, device)
    wall = batch_mask(wall_mask, batch, device)
    open_b = batch_mask(open_mask, batch, device)
    soft = soft_gold_length_topk_mask(
        logits, labels, open_b, start, goal, wall, temperature=temperature
    )
    reach = soft_widest_reachability(soft, start, wall, steps=steps)
    goal_strength = (reach * goal.float()).sum(dim=-1)
    goal_loss = 1.0 - goal_strength.clamp(0.0, 1.0)

    traversable = open_b | start | goal
    selected_mass = (soft * traversable.float()).sum(dim=-1).clamp_min(1.0)
    # Every selected cell should lie in the start component at roughly its own
    # selection strength.  This directly penalises detached path fragments.
    component_gap = (soft - reach).clamp_min(0.0)
    component_loss = (component_gap * traversable.float()).sum(dim=-1) / selected_mass

    gold = (labels == 1) & traversable
    gold_loss = ((1.0 - reach) * gold.float()).sum(dim=-1) / gold.float().sum(dim=-1).clamp_min(1.0)
    return {
        "goal": goal_loss,
        "component": component_loss,
        "gold_reach": gold_loss,
        "goal_strength": goal_strength.detach(),
        "reachable_selected_fraction": (1.0 - component_loss).detach(),
    }


def per_sample_hard_component_stats(
    pred: torch.Tensor,
    start_mask: torch.Tensor,
    goal_mask: torch.Tensor,
    wall_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """CPU-light hard component diagnostics used only by no-grad CFC selection."""
    batch = pred.shape[0]
    device = pred.device
    start = batch_mask(start_mask, batch, device)
    goal = batch_mask(goal_mask, batch, device)
    wall = batch_mask(wall_mask, batch, device)
    component_counts = []
    unreachable_fracs = []
    goal_connected = []
    for b in range(batch):
        nodes = set(torch.where((pred[b] == 1) & (~wall[b]))[0].detach().cpu().tolist())
        s = int(torch.nonzero(start[b], as_tuple=False)[0, 0].item())
        g = int(torch.nonzero(goal[b], as_tuple=False)[0, 0].item())
        rem = set(nodes)
        comps = 0
        start_comp = set()
        while rem:
            root = next(iter(rem))
            stack = [root]
            comp = {root}
            rem.remove(root)
            while stack:
                u = stack.pop()
                r, c = divmod(u, GRID)
                for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                    rr, cc = r+dr, c+dc
                    if 0 <= rr < GRID and 0 <= cc < GRID:
                        v = rr * GRID + cc
                        if v in rem:
                            rem.remove(v); comp.add(v); stack.append(v)
            comps += 1
            if s in comp:
                start_comp = comp
        component_counts.append(float(comps))
        unreachable_fracs.append(float(len(nodes - start_comp)) / max(len(nodes), 1))
        goal_connected.append(float(g in start_comp))
    return {
        "component_count": torch.tensor(component_counts, device=device),
        "unreachable_fraction": torch.tensor(unreachable_fracs, device=device),
        "goal_connected": torch.tensor(goal_connected, device=device),
    }
