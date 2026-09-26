from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sudoku_utils import (
    correct_logit_margin,
    hard_force_given_logits,
    prepare_sudoku_diagnostic_metadata,
    soft_sudoku_constraint_per_sample,
    state_stats_from_logits,
    sudoku_diagnostics_from_probs,
)


@dataclass
class QTRMExactV7Config:
    num_cells: int = 81
    num_symbols: int = 9
    hidden_dim: int = 256
    qwen_hidden_size: int = 4096
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.05
    beta: float = 1.0
    symbol_mode: str = "equivariant"
    max_cells: int = 900
    use_symbol_attention: bool = True
    use_sudoku_diagnostics: bool = True
    diag_dim: int = 10
    delta_init_std: float = 1e-3
    delta_clip: float = 2.0
    logit_clip: float = 12.0
    use_peer_messages: bool = True
    use_recurrent_gate: bool = True
    inject_gate_bias: float = -0.5
    delta_gate_bias: float = -0.5
    # Optional hidden-state refresh is retained for ablation compatibility but is
    # disabled in the V7 scratch configuration because earlier refresh experiments
    # weakened long-horizon repair.
    hidden_refresh: float = 0.0
    # Optional effective-gate bounds are retained for ablation compatibility.  The
    # validated V7 default leaves the upper bound at one.
    delta_gate_floor: float = 0.0
    delta_gate_ceiling: float = 1.0
    memory_dropout: float = 0.0


class AxialGridBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float, use_symbol_attention: bool = True):
        super().__init__()
        self.use_symbol_attention = bool(use_symbol_attention)
        self.pos_norm = nn.LayerNorm(hidden_dim)
        self.pos_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.sym_norm = nn.LayerNorm(hidden_dim)
        self.sym_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.mlp_norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, N, K, D = u.shape
        x = self.pos_norm(u).permute(0, 2, 1, 3).reshape(B * K, N, D)
        y, _ = self.pos_attn(x, x, x, need_weights=False)
        u = u + y.reshape(B, K, N, D).permute(0, 2, 1, 3)
        if self.use_symbol_attention and K > 1:
            x = self.sym_norm(u).reshape(B * N, K, D)
            y, _ = self.sym_attn(x, x, x, need_weights=False)
            u = u + y.reshape(B, N, K, D)
        u = u + self.mlp(self.mlp_norm(u))
        return u


class SudokuPeerMessage(nn.Module):
    """Learned row/column/box message passing with exact Sudoku topology.

    The block is digit-equivariant: every projection is shared over the nine symbol
    channels, while the row/column/box graph is fixed by the 9x9 state layout.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.row_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.col_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.box_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -0.5)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, N, K, D = u.shape
        if N != 81:
            return u
        x = self.norm(u).view(B, 9, 9, K, D)
        row_peer = (x.sum(dim=2, keepdim=True) - x) / 8.0
        col_peer = (x.sum(dim=1, keepdim=True) - x) / 8.0
        grouped = x.view(B, 3, 3, 3, 3, K, D)  # br, r, bc, c
        box_sum = grouped.sum(dim=(2, 4), keepdim=True)
        box_peer = (box_sum.expand(-1, -1, 3, -1, 3, -1, -1).reshape(B, 9, 9, K, D) - x) / 8.0
        msg = self.row_proj(row_peer) + self.col_proj(col_peer) + self.box_proj(box_peer)
        gate = torch.sigmoid(self.gate(x))
        return u + (gate * msg).reshape(B, N, K, D)


class QwenConditionedGridTRMExactV7(nn.Module):
    def __init__(self, qwen_model: Optional[nn.Module], config: QTRMExactV7Config):
        super().__init__()
        self.qwen = qwen_model
        self.config = config
        D, K = config.hidden_dim, config.num_symbols
        self.memory_proj = nn.Linear(config.qwen_hidden_size, D)
        self.cell_queries = nn.Parameter(torch.randn(config.max_cells, D) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(config.max_cells, D) * 0.02)
        self.row_embed = nn.Parameter(torch.randn(9, D) * 0.02)
        self.col_embed = nn.Parameter(torch.randn(9, D) * 0.02)
        self.box_embed = nn.Parameter(torch.randn(9, D) * 0.02)
        self.cell_cross_attn = nn.MultiheadAttention(D, config.num_heads, dropout=config.dropout, batch_first=True)
        self.cell_norm = nn.LayerNorm(D)
        self.semantic_symbol_embed = nn.Parameter(torch.randn(K, D) * 0.02)
        base_scalar_dim = 3
        self.feature_scalar_dim = base_scalar_dim + (int(config.diag_dim) if config.use_sudoku_diagnostics else 0)
        feature_dim = 2 * D + self.feature_scalar_dim
        self.input_proj = nn.Sequential(nn.Linear(feature_dim, D), nn.GELU(), nn.LayerNorm(D))
        self.state_inject = nn.Sequential(nn.Linear(feature_dim, D), nn.GELU(), nn.Linear(D, D))
        self.inject_gate = nn.Linear(feature_dim, 1)
        nn.init.zeros_(self.inject_gate.weight)
        nn.init.constant_(self.inject_gate.bias, float(config.inject_gate_bias))
        self.recurrent_norm = nn.LayerNorm(D)
        self.blocks = nn.ModuleList(
            [AxialGridBlock(D, config.num_heads, config.dropout, config.use_symbol_attention) for _ in range(config.num_layers)]
        )
        self.peer_message = SudokuPeerMessage(D) if config.use_peer_messages else None
        self.post_step_norm = nn.LayerNorm(D)
        self.delta_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.delta_gate = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))
        nn.init.zeros_(self.delta_gate[-1].weight)
        nn.init.constant_(self.delta_gate[-1].bias, float(config.delta_gate_bias))
        std = float(config.delta_init_std)
        if std > 0:
            nn.init.normal_(self.delta_head[-1].weight, mean=0.0, std=std)
        else:
            nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def _run_qwen(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.qwen is None:
            return torch.zeros(
                (input_ids.shape[0], input_ids.shape[1], self.config.qwen_hidden_size),
                device=input_ids.device,
                dtype=torch.float32,
            )
        from qtrm_backbone_compat import forward_last_hidden_state

        return forward_last_hidden_state(
            self.qwen,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    def _coordinate_memory(self, N: int, indices=None) -> torch.Tensor:
        pos = self.pos_embed[:N]
        if N != 81:
            return pos
        if indices is None:
            idx = torch.arange(81, device=pos.device)
            row = idx // 9
            col = idx % 9
            box = (row // 3) * 3 + (col // 3)
        else:
            row, col, box = indices
        return pos + self.row_embed[row] + self.col_embed[col] + self.box_embed[box]

    def _cell_context(self, qwen_hidden: torch.Tensor, attention_mask: torch.Tensor, N: int) -> torch.Tensor:
        mem = self.memory_proj(qwen_hidden.float())
        B = mem.shape[0]
        coord = self._coordinate_memory(N)
        q = (self.cell_queries[:N] + coord).unsqueeze(0).expand(B, -1, -1)
        key_padding_mask = attention_mask == 0 if attention_mask is not None else None
        ctx, _ = self.cell_cross_attn(q, mem, mem, key_padding_mask=key_padding_mask, need_weights=False)
        return self.cell_norm(ctx + q)

    @torch.no_grad()
    def _feature_metadata(self, reference, given_mask, given_labels):
        """Cache only per-forward constants, not learned embedding expressions.

        Reusing learned expressions could change gradient accumulation order.
        All diagnostics, recurrent computations, histories and losses stay live.
        """
        B, N, K = reference.shape
        gsym = F.one_hot(given_labels.clamp(0, K - 1), num_classes=K).to(dtype=reference.dtype)
        gsym = (gsym * given_mask.unsqueeze(-1).to(dtype=reference.dtype)).unsqueeze(-1)
        gcell = given_mask.to(dtype=reference.dtype).view(B, N, 1, 1).expand(B, N, K, 1)
        indices = None
        if N == 81:
            idx = torch.arange(81, device=reference.device)
            row, col = idx // 9, idx % 9
            indices = (row, col, (row // 3) * 3 + (col // 3))
        diagnostics = (
            prepare_sudoku_diagnostic_metadata(reference, given_mask)
            if self.config.use_sudoku_diagnostics and N == 81 and K == 9 else None
        )
        forced = reference.new_full(reference.shape, -20.0)
        forced.scatter_(-1, given_labels.clamp(0, 8).unsqueeze(-1), 20.0)
        return {
            "gsym": gsym, "gcell": gcell, "indices": indices,
            "diagnostics": diagnostics, "forced_logits": forced,
            "given_mask": given_mask.unsqueeze(-1).bool(),
        }

    def _features(self, cell_ctx: torch.Tensor, y_probs: torch.Tensor, given_mask: torch.Tensor, given_labels: torch.Tensor, metadata=None) -> torch.Tensor:
        B, N, D = cell_ctx.shape
        K = self.config.num_symbols
        pos = self._coordinate_memory(N, None if metadata is None else metadata["indices"]).unsqueeze(0).expand(B, -1, -1)
        cell = cell_ctx.unsqueeze(2).expand(B, N, K, D)
        pos4 = pos.unsqueeze(2).expand(B, N, K, D)
        y_scalar = y_probs.unsqueeze(-1)
        if metadata is None:
            gsym = F.one_hot(given_labels.clamp(0, K - 1), num_classes=K).to(dtype=y_probs.dtype)
            gsym = (gsym * given_mask.unsqueeze(-1).to(dtype=y_probs.dtype)).unsqueeze(-1)
            gcell = given_mask.to(dtype=y_probs.dtype).view(B, N, 1, 1).expand(B, N, K, 1)
        else:
            gsym = metadata["gsym"].to(dtype=y_probs.dtype)
            gcell = metadata["gcell"].to(dtype=y_probs.dtype)
        scalar_parts = [y_scalar, gsym, gcell]
        if self.config.use_sudoku_diagnostics:
            diag = sudoku_diagnostics_from_probs(
                y_probs, given_mask=given_mask,
                metadata=None if metadata is None else metadata["diagnostics"],
            )
            scalar_parts.append(diag.to(dtype=y_probs.dtype, device=y_probs.device))
        if metadata is None:
            return torch.cat([cell, pos4, torch.cat(scalar_parts, dim=-1)], dim=-1)
        # Concatenation is a copy, not a reduction.  Keep every live feature
        # and its independent gradient path, but omit the scalar-only buffer.
        return torch.cat([cell, pos4, *scalar_parts], dim=-1)

    def _make_symbol_state(self, cell_ctx, y_probs, given_mask, given_labels, metadata=None):
        u = self.input_proj(self._features(cell_ctx, y_probs, given_mask, given_labels, metadata))
        if str(self.config.symbol_mode).lower() == "semantic":
            u = u + self.semantic_symbol_embed[: self.config.num_symbols].view(
                1, 1, self.config.num_symbols, self.config.hidden_dim
            )
        return u

    @staticmethod
    def _normalize_step_weights(weights: Optional[Sequence[float]], length: int, device, dtype) -> Optional[torch.Tensor]:
        if weights is None or length <= 0:
            return None
        w = torch.as_tensor(list(weights), device=device, dtype=dtype).flatten()
        if w.numel() < length:
            w = F.pad(w, (0, length - w.numel()))
        elif w.numel() > length:
            w = w[:length]
        if float(w.abs().sum().item()) <= 0.0:
            return None
        return w / w.sum().clamp_min(1e-8)

    @staticmethod
    def _ce_cells(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        B, N, K = logits.shape
        return F.cross_entropy(logits.float().reshape(-1, K), labels.reshape(-1), reduction="none").view(B, N)

    @staticmethod
    def _masked_per_sample(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.to(values.device, values.dtype)
        return (values * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    @staticmethod
    def _topk_masked_per_sample(values: torch.Tensor, mask: torch.Tensor, fraction: float) -> torch.Tensor:
        outputs: List[torch.Tensor] = []
        for b in range(values.shape[0]):
            vb = values[b][mask[b]]
            if vb.numel() == 0:
                outputs.append(values[b].new_zeros(()))
                continue
            k = max(1, int(round(float(fraction) * vb.numel())))
            outputs.append(torch.topk(vb, k=min(k, vb.numel()), largest=True).values.mean())
        return torch.stack(outputs)

    @staticmethod
    def _cvar(values: torch.Tensor, fraction: float) -> torch.Tensor:
        k = max(1, int(round(float(fraction) * values.numel())))
        return torch.topk(values, k=min(k, values.numel()), largest=True).values.mean()

    @staticmethod
    def _sample_weights(weights: Optional[torch.Tensor], batch: int, device, dtype) -> torch.Tensor:
        if weights is None:
            return torch.ones((batch,), device=device, dtype=dtype)
        w = weights.to(device=device, dtype=dtype).reshape(-1)
        if w.numel() != batch:
            raise ValueError(f"sample_weights must have {batch} entries, got {w.numel()}")
        w = w.clamp_min(0.0)
        if float(w.sum().item()) <= 0.0:
            return torch.ones_like(w)
        # Normalize to mean one so loss scale does not depend on curation weights.
        return w * (float(batch) / w.sum().clamp_min(1e-8))

    @staticmethod
    def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return (values * weights).sum() / weights.sum().clamp_min(1e-8)

    @staticmethod
    def _weighted_cvar(values: torch.Tensor, weights: torch.Tensor, fraction: float) -> torch.Tensor:
        k = max(1, int(round(float(fraction) * values.numel())))
        idx = torch.topk(values.detach(), k=min(k, values.numel()), largest=True).indices
        return (values[idx] * weights[idx]).sum() / weights[idx].sum().clamp_min(1e-8)

    @staticmethod
    def _trm_kl_per_step(
        student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor,
        temperature: float, sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        T = float(max(temperature, 1e-4))
        logp = F.log_softmax(student_logits.float() / T, dim=-1)
        q = F.softmax(teacher_logits.float() / T, dim=-1)
        kl = F.kl_div(logp, q, reduction="none").sum(dim=-1)  # [B,T,N]
        m = mask[:, None, :].to(kl.device, kl.dtype)
        per_sample = (kl * m).sum(dim=2) / m.sum(dim=2).clamp_min(1.0)  # [B,T]
        if sample_weights is None:
            return per_sample.mean(dim=0) * (T * T)
        w = sample_weights.to(per_sample.device, per_sample.dtype).view(-1, 1)
        return (per_sample * w).sum(dim=0) / w.sum(dim=0).clamp_min(1e-8) * (T * T)

    @staticmethod
    def _teacher_advantage_gate(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor,
        margin: float,
        temperature: float,
        min_target_prob: float,
        floor: float,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Per-example/per-step trust for process distillation.

        The frozen TRM teacher is valuable early, but a permanently large KL term can
        impose the teacher's own ceiling after the student becomes more target-aligned.
        V5 uses the supervised target to retain teacher KL only where the teacher has
        lower masked cross-entropy than the current student.  This is training-only.
        """
        B, T, N, K = student_logits.shape
        labels_t = labels[:, None, :].expand(B, T, N)
        m = mask[:, None, :].to(student_logits.device, torch.float32)
        denom = m.sum(dim=2).clamp_min(1.0)
        s_ce = F.cross_entropy(
            student_logits.float().reshape(-1, K), labels_t.reshape(-1), reduction="none"
        ).view(B, T, N)
        t_ce = F.cross_entropy(
            teacher_logits.float().reshape(-1, K), labels_t.reshape(-1), reduction="none"
        ).view(B, T, N)
        s_ce_ps = (s_ce * m).sum(dim=2) / denom
        t_ce_ps = (t_ce * m).sum(dim=2) / denom
        advantage = s_ce_ps.detach() - t_ce_ps.detach() - float(margin)
        tau = max(float(temperature), 1e-4)
        gate = torch.sigmoid(advantage / tau)
        t_prob = teacher_logits.float().softmax(dim=-1).gather(-1, labels_t.unsqueeze(-1)).squeeze(-1)
        t_target_prob = (t_prob * m).sum(dim=2) / denom
        if float(min_target_prob) > 0.0:
            gate = gate * torch.sigmoid((t_target_prob - float(min_target_prob)) / tau)
        floor = min(max(float(floor), 0.0), 1.0)
        gate = floor + (1.0 - floor) * gate
        return gate, {
            "teacher_gate_mean": gate.detach().mean(),
            "teacher_better_fraction": (t_ce_ps.detach() + float(margin) < s_ce_ps.detach()).float().mean(),
            "teacher_target_prob_mean": t_target_prob.detach().mean(),
            "teacher_ce_mean": t_ce_ps.detach().mean(),
            "student_ce_for_teacher_mean": s_ce_ps.detach().mean(),
        }

    def encode_cell_context(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, N: int) -> torch.Tensor:
        return self._cell_context(self._run_qwen(input_ids, attention_mask), attention_mask, N)

    def forward_from_cell_context(
        self,
        cell_ctx: torch.Tensor,
        y0: torch.Tensor,
        given_mask: torch.Tensor,
        given_labels: torch.Tensor,
        solution_labels=None,
        k_steps: int = 4,
        teacher_logits=None,
        deep_ce_weight: float = 0.5,
        final_ce_weight: float = 1.0,
        trm_kl_weight: float = 0.0,
        trm_temperature: float = 2.0,
        improvement_ce_weight: float = 0.0,
        improvement_margin: float = 0.0,
        deep_step_weights: Optional[Sequence[float]] = None,
        improvement_step_weights: Optional[Sequence[float]] = None,
        teacher_step_weights: Optional[Sequence[float]] = None,
        return_history: bool = True,
        nongiven_only_loss: bool = True,
        hard_cell_weight: float = 0.0,
        hard_cell_fraction: float = 0.20,
        puzzle_cvar_weight: float = 0.0,
        puzzle_cvar_fraction: float = 0.50,
        margin_weight: float = 0.0,
        margin_target: float = 1.0,
        structural_weight: float = 0.0,
        deep_structural_weight: float = 0.0,
        monotone_weight: float = 0.0,
        monotone_confidence: float = 0.60,
        monotone_margin: float = 0.0,
        sample_weights: Optional[torch.Tensor] = None,
        gate_regularization_weight: float = 0.0,
        fixed_point_weight: float = 0.0,
        worst_margin_weight: float = 0.0,
        worst_margin_temperature: float = 0.25,
        logit_l2_weight: float = 0.0,
        initial_logits_override: Optional[torch.Tensor] = None,
        initial_hidden_state: Optional[torch.Tensor] = None,
        return_hidden_history: bool = False,
        teacher_advantage_gating: bool = False,
        teacher_advantage_margin: float = 0.0,
        teacher_gate_temperature: float = 0.10,
        teacher_min_target_prob: float = 0.0,
        teacher_gate_floor: float = 0.05,
    ) -> Dict[str, Any]:
        B, N, _ = y0.shape
        if float(self.config.memory_dropout) > 0.0:
            cell_ctx = F.dropout(cell_ctx, p=float(self.config.memory_dropout), training=self.training)
        given_mask = given_mask.to(cell_ctx.device).bool()
        given_labels = given_labels.to(cell_ctx.device)
        if initial_logits_override is None:
            logits = y0.clamp_min(1e-6).log().to(cell_ctx.device, dtype=cell_ctx.dtype)
        else:
            logits = initial_logits_override.to(cell_ctx.device, dtype=cell_ctx.dtype)
        # Local, no-gradient metadata remains usable with a None backbone.
        reference = os.environ.get("FIG1_REFERENCE_EXECUTION", "0").strip()
        if reference not in {"0", "1"}:
            raise ValueError(f"FIG1_REFERENCE_EXECUTION must be exactly 0 or 1, got {reference!r}")
        metadata = None if reference == "1" else self._feature_metadata(logits, given_mask, given_labels)
        if metadata is None:
            logits = hard_force_given_logits(logits, given_mask, given_labels)
        else:
            logits = torch.where(metadata["given_mask"], metadata["forced_logits"], logits)
        initial_logits = logits
        if initial_hidden_state is None:
            u = self._make_symbol_state(cell_ctx, logits.softmax(-1), given_mask, given_labels, metadata)
        else:
            u = initial_hidden_state.to(cell_ctx.device, dtype=cell_ctx.dtype)
            expected = (B, N, self.config.num_symbols, self.config.hidden_dim)
            if tuple(u.shape) != expected:
                raise ValueError(f"initial_hidden_state shape {tuple(u.shape)} != {expected}")
        initial_hidden = u
        hist: List[torch.Tensor] = []
        hidden_hist: List[torch.Tensor] = []
        delta_abs_vals: List[torch.Tensor] = []
        delta_std_vals: List[torch.Tensor] = []
        gate_vals: List[torch.Tensor] = []
        gate_train_vals: List[torch.Tensor] = []
        refresh = min(max(float(self.config.hidden_refresh), 0.0), 1.0)
        for _ in range(max(int(k_steps), 1)):
            y = logits.softmax(dim=-1)
            features = self._features(cell_ctx, y, given_mask, given_labels, metadata)
            if refresh > 0.0:
                fresh = self.input_proj(features)
                if str(self.config.symbol_mode).lower() == "semantic":
                    fresh = fresh + self.semantic_symbol_embed[: self.config.num_symbols].view(
                        1, 1, self.config.num_symbols, self.config.hidden_dim
                    )
                u = (1.0 - refresh) * u + refresh * fresh
            inject = self.state_inject(features)
            if self.config.use_recurrent_gate:
                inject = torch.sigmoid(self.inject_gate(features)) * inject
            u = self.recurrent_norm(u + inject)
            for block in self.blocks:
                u = block(u)
            if self.peer_message is not None:
                u = self.peer_message(u)
            u = self.post_step_norm(u)
            raw_delta = self.delta_head(u).squeeze(-1)
            raw_gate = torch.sigmoid(self.delta_gate(u).squeeze(-1))
            lo = float(self.config.delta_gate_floor)
            hi = max(float(self.config.delta_gate_ceiling), lo)
            delta_gate = lo + (hi - lo) * raw_gate
            if float(self.config.delta_clip) > 0.0:
                delta = float(self.config.delta_clip) * torch.tanh(raw_delta / float(self.config.delta_clip))
            else:
                delta = raw_delta
            delta = delta_gate * delta
            delta_abs_vals.append(delta.detach().float().abs().mean())
            delta_std_vals.append(delta.detach().float().std())
            gate_vals.append(delta_gate.detach().float().mean())
            gate_train_vals.append(delta_gate.float().mean())
            logits = logits + float(self.config.beta) * delta
            logits = logits - logits.mean(dim=-1, keepdim=True)
            if float(self.config.logit_clip) > 0.0:
                logits = logits.clamp(-float(self.config.logit_clip), float(self.config.logit_clip))
            if metadata is None:
                logits = hard_force_given_logits(logits, given_mask, given_labels)
            else:
                logits = torch.where(metadata["given_mask"], metadata["forced_logits"].to(dtype=logits.dtype), logits)
            if return_history or solution_labels is not None or teacher_logits is not None:
                hist.append(logits)
            if return_hidden_history:
                hidden_hist.append(u)

        out: Dict[str, Any] = {"logits": logits, "initial_logits": initial_logits}
        if hist:
            out["logits_history"] = torch.stack(hist, dim=1)
        if return_hidden_history:
            out["initial_hidden_state"] = initial_hidden
            out["final_hidden_state"] = u
        if hidden_hist:
            out["hidden_history"] = torch.stack(hidden_hist, dim=1)
        if delta_abs_vals:
            out["delta_abs_mean"] = torch.stack(delta_abs_vals).mean()
            out["delta_std_mean"] = torch.stack(delta_std_vals).mean()
            out["delta_gate_mean"] = torch.stack(gate_vals).mean()
        out["logit_change_mean"] = (logits.float() - initial_logits.float()).abs().mean().detach()
        out.update(
            {k: torch.tensor(v, device=logits.device) for k, v in state_stats_from_logits(logits.float(), given_mask, prefix="state_").items()}
        )

        if solution_labels is not None:
            labels = solution_labels.to(logits.device).long()
            mask = (~given_mask) if nongiven_only_loss else torch.ones_like(given_mask, dtype=torch.bool)
            hist_logits = out.get("logits_history", logits.unsqueeze(1))
            sw = self._sample_weights(sample_weights, B, logits.device, logits.float().dtype)

            final_cells = self._ce_cells(logits, labels)
            final_per_sample = self._masked_per_sample(final_cells, mask)
            final_loss = self._weighted_mean(final_per_sample, sw)
            step_per_sample = torch.stack(
                [self._masked_per_sample(self._ce_cells(hist_logits[:, t], labels), mask) for t in range(hist_logits.shape[1])],
                dim=0,
            )
            step_ces = (step_per_sample * sw.view(1, -1)).sum(dim=1) / sw.sum().clamp_min(1e-8)
            deep_w = self._normalize_step_weights(deep_step_weights, step_ces.shape[0], logits.device, step_ces.dtype)
            deep_loss = step_ces.mean() if deep_w is None else (step_ces * deep_w).sum()
            total = float(final_ce_weight) * final_loss + float(deep_ce_weight) * deep_loss
            out["loss_final_ce"] = final_loss.detach()
            out["loss_deep_ce"] = deep_loss.detach()
            out["step_ce_first"] = step_ces[0].detach()
            out["step_ce_last"] = step_ces[-1].detach()

            if float(hard_cell_weight) > 0.0:
                hard_per_sample = self._topk_masked_per_sample(final_cells, mask, hard_cell_fraction)
                hard_loss = self._weighted_mean(hard_per_sample, sw)
                total = total + float(hard_cell_weight) * hard_loss
                out["loss_hard_cell"] = hard_loss.detach()
            else:
                hard_per_sample = final_per_sample

            if float(puzzle_cvar_weight) > 0.0:
                cvar_loss = self._weighted_cvar(hard_per_sample, sw, puzzle_cvar_fraction)
                total = total + float(puzzle_cvar_weight) * cvar_loss
                out["loss_puzzle_cvar"] = cvar_loss.detach()

            if float(margin_weight) > 0.0:
                margin_cells = F.softplus(float(margin_target) - correct_logit_margin(logits, labels))
                margin_per_sample = self._topk_masked_per_sample(margin_cells, mask, hard_cell_fraction)
                margin_loss = self._weighted_mean(margin_per_sample, sw)
                total = total + float(margin_weight) * margin_loss
                out["loss_margin"] = margin_loss.detach()

            if float(worst_margin_weight) > 0.0:
                margins = correct_logit_margin(logits, labels)
                deficit = float(margin_target) - margins
                mask_f = mask.to(deficit.device, deficit.dtype)
                tau = max(float(worst_margin_temperature), 1e-3)
                # Smooth maximum of margin deficits per puzzle.  Exact success requires
                # every unknown cell to have a positive margin, not merely a good mean.
                neg_inf = torch.finfo(deficit.dtype).min
                scaled = torch.where(mask, deficit / tau, torch.full_like(deficit, neg_inf))
                lse = tau * torch.logsumexp(scaled, dim=1)
                count = mask_f.sum(dim=1).clamp_min(1.0)
                smooth_max = lse - tau * torch.log(count)
                worst_margin_loss = self._weighted_mean(F.softplus(smooth_max / tau) * tau, sw)
                total = total + float(worst_margin_weight) * worst_margin_loss
                out["loss_worst_margin"] = worst_margin_loss.detach()

            if float(logit_l2_weight) > 0.0:
                centered = logits.float() - logits.float().mean(dim=-1, keepdim=True)
                l2_ps = (centered.pow(2).mean(dim=-1) * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
                logit_l2 = self._weighted_mean(l2_ps, sw)
                total = total + float(logit_l2_weight) * logit_l2
                out["loss_logit_l2"] = logit_l2.detach()

            if float(structural_weight) > 0.0:
                struct_loss = self._weighted_mean(soft_sudoku_constraint_per_sample(logits), sw)
                total = total + float(structural_weight) * struct_loss
                out["loss_structural"] = struct_loss.detach()

            if float(deep_structural_weight) > 0.0:
                struct_steps = torch.stack([
                    self._weighted_mean(soft_sudoku_constraint_per_sample(hist_logits[:, t]), sw)
                    for t in range(hist_logits.shape[1])
                ])
                struct_w = self._normalize_step_weights(deep_step_weights, struct_steps.shape[0], logits.device, struct_steps.dtype)
                deep_struct = struct_steps.mean() if struct_w is None else (struct_steps * struct_w).sum()
                total = total + float(deep_structural_weight) * deep_struct
                out["loss_deep_structural"] = deep_struct.detach()

            if float(improvement_ce_weight) > 0.0:
                init_per_sample = self._masked_per_sample(self._ce_cells(initial_logits, labels), mask)
                ce_seq_ps = torch.cat([init_per_sample.unsqueeze(0), step_per_sample], dim=0)
                imp_ps = F.relu(ce_seq_ps[1:] - ce_seq_ps[:-1] + float(improvement_margin))
                imp_terms = (imp_ps * sw.view(1, -1)).sum(dim=1) / sw.sum().clamp_min(1e-8)
                imp_w = self._normalize_step_weights(improvement_step_weights, imp_terms.shape[0], logits.device, imp_terms.dtype)
                imp_loss = imp_terms.mean() if imp_w is None else (imp_terms * imp_w).sum()
                total = total + float(improvement_ce_weight) * imp_loss
                out["loss_improvement_ce"] = imp_loss.detach()

            if float(monotone_weight) > 0.0 and hist_logits.shape[1] > 0:
                seq = torch.cat([initial_logits.unsqueeze(1), hist_logits], dim=1)
                step_terms: List[torch.Tensor] = []
                for t in range(1, seq.shape[1]):
                    prev = seq[:, t - 1]
                    curr = seq[:, t]
                    prev_prob = prev.float().softmax(dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                    prev_correct = prev.argmax(dim=-1).eq(labels)
                    preserve = mask & prev_correct & (prev_prob >= float(monotone_confidence))
                    prev_margin = correct_logit_margin(prev, labels).detach()
                    curr_margin = correct_logit_margin(curr, labels)
                    damage = F.relu(prev_margin + float(monotone_margin) - curr_margin)
                    denom = preserve.float().sum(dim=1).clamp_min(1.0)
                    per_sample_damage = (damage * preserve.float()).sum(dim=1) / denom
                    active = preserve.any(dim=1).float()
                    if active.any():
                        active_w = sw * active
                        step_terms.append((per_sample_damage * active_w).sum() / active_w.sum().clamp_min(1e-8))
                if step_terms:
                    monotone_loss = torch.stack(step_terms).mean()
                    total = total + float(monotone_weight) * monotone_loss
                    out["loss_monotone"] = monotone_loss.detach()

            if float(gate_regularization_weight) > 0.0 and gate_train_vals:
                gate_loss = torch.stack(gate_train_vals).mean()
                total = total + float(gate_regularization_weight) * gate_loss
                out["loss_gate_regularization"] = gate_loss.detach()

            if float(fixed_point_weight) > 0.0 and hist_logits.shape[1] > 0:
                p0 = initial_logits.float().softmax(dim=-1).detach()
                fp_steps = []
                m = mask.float()
                for t in range(hist_logits.shape[1]):
                    logpt = F.log_softmax(hist_logits[:, t].float(), dim=-1)
                    kl_cell = F.kl_div(logpt, p0, reduction="none").sum(dim=-1)
                    fp_ps = (kl_cell * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
                    fp_steps.append(self._weighted_mean(fp_ps, sw))
                fixed_loss = torch.stack(fp_steps).mean()
                total = total + float(fixed_point_weight) * fixed_loss
                out["loss_fixed_point"] = fixed_loss.detach()

            if teacher_logits is not None and float(trm_kl_weight) > 0.0:
                teacher_logits = teacher_logits.to(device=hist_logits.device, dtype=hist_logits.dtype)
                Tn = min(teacher_logits.shape[1], hist_logits.shape[1])
                student_t = hist_logits[:, :Tn]
                teacher_t = teacher_logits[:, :Tn]
                Ttemp = float(max(trm_temperature, 1e-4))
                logp = F.log_softmax(student_t.float() / Ttemp, dim=-1)
                q = F.softmax(teacher_t.float() / Ttemp, dim=-1)
                kl_cell = F.kl_div(logp, q, reduction="none").sum(dim=-1)
                m_kl = mask[:, None, :].to(kl_cell.device, kl_cell.dtype)
                kl_ps = (kl_cell * m_kl).sum(dim=2) / m_kl.sum(dim=2).clamp_min(1.0)
                if bool(teacher_advantage_gating):
                    gate, gate_stats = self._teacher_advantage_gate(
                        student_t, teacher_t, labels, mask,
                        margin=teacher_advantage_margin,
                        temperature=teacher_gate_temperature,
                        min_target_prob=teacher_min_target_prob,
                        floor=teacher_gate_floor,
                    )
                    out.update(gate_stats)
                else:
                    gate = torch.ones_like(kl_ps)
                sample_w = sw.view(-1, 1)
                # Do not renormalise by gate mass: low trust must lower the effective
                # teacher weight, rather than merely selecting a smaller subset.
                per_step_kl = (kl_ps * gate * sample_w).sum(dim=0) / sample_w.sum(dim=0).clamp_min(1e-8)
                per_step_kl = per_step_kl * (Ttemp * Ttemp)
                trm_w = self._normalize_step_weights(teacher_step_weights, Tn, logits.device, per_step_kl.dtype)
                trm_loss = per_step_kl.mean() if trm_w is None else (per_step_kl * trm_w).sum()
                total = total + float(trm_kl_weight) * trm_loss
                out["loss_trm_kl"] = trm_loss.detach()
                out["teacher_effective_weight_mean"] = gate.detach().mean()

            out["loss"] = total
        return out

    def forward(self, input_ids, attention_mask, y0, given_mask, given_labels, **kwargs) -> Dict[str, Any]:
        _, N, _ = y0.shape
        cell_ctx = self.encode_cell_context(input_ids, attention_mask, N)
        return self.forward_from_cell_context(
            cell_ctx=cell_ctx,
            y0=y0,
            given_mask=given_mask,
            given_labels=given_labels,
            **kwargs,
        )

    def save_adapter(self, output_dir: str) -> None:
        import json
        import os

        os.makedirs(output_dir, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("qwen.")},
        }
        # Save the V7 payload plus legacy filenames used by the existing MVP33 tools.
        torch.save(payload, os.path.join(output_dir, "mvp33_qtrm_exact_v7_adapter.pt"))
        torch.save(payload, os.path.join(output_dir, "mvp33_qtrm_exact_v5_adapter.pt"))
        torch.save(payload, os.path.join(output_dir, "mvp33_qtrm_exact_v4_adapter.pt"))
        torch.save(payload, os.path.join(output_dir, "mvp33_qtrm_adapter.pt"))
        for name in ("mvp33_qtrm_exact_v7_config.json", "mvp33_qtrm_exact_v5_config.json", "mvp33_qtrm_exact_v4_config.json", "mvp33_qtrm_config.json"):
            with open(os.path.join(output_dir, name), "w", encoding="utf-8") as f:
                json.dump(asdict(self.config), f, indent=2)
