from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from typing import Any, Dict, List, Optional, Sequence, Set

import torch
import torch.nn as nn
import torch.nn.functional as F

from .maze_utils import (
    GRID, hard_force_fixed_logits, maze_diagnostics_from_probs,
    prepare_maze_diagnostic_metadata, state_stats_from_logits,
)


@dataclass
class MazeQTRMCFCV4Config:
    """Backward-compatible configuration for the successful MVP36 Maze core.

    The parameterized modules deliberately retain the same names and shapes as
    ``MazeQTRMConfig`` from the 15% run.  CFC-v4 changes the *training-state
    distribution*, not the solver architecture.  This lets an old MVP36 checkpoint
    load without replacing its learned recurrent dynamics.
    """

    num_cells: int = 900
    num_symbols: int = 2
    hidden_dim: int = 256
    qwen_hidden_size: int = 4096
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.05
    beta: float = 0.50
    symbol_mode: str = "semantic"
    max_cells: int = 900
    use_symbol_attention: bool = True
    use_maze_diagnostics: bool = True
    diag_dim: int = 15
    delta_init_std: float = 0.0
    delta_clip: float = 2.0
    use_local_message_passing: bool = True
    use_length_head: bool = True
    # Disabled by default to reproduce the successful core exactly.  They are
    # available only as numerical safeguards for new scratch runs.
    center_logits: bool = False
    logit_clip: float = 0.0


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
        batch, n_cells, n_symbols, dim = u.shape
        x = self.pos_norm(u).permute(0, 2, 1, 3).reshape(batch * n_symbols, n_cells, dim)
        y, _ = self.pos_attn(x, x, x, need_weights=False)
        u = u + y.reshape(batch, n_symbols, n_cells, dim).permute(0, 2, 1, 3)
        if self.use_symbol_attention and n_symbols > 1:
            x = self.sym_norm(u).reshape(batch * n_cells, n_symbols, dim)
            y, _ = self.sym_attn(x, x, x, need_weights=False)
            u = u + y.reshape(batch, n_cells, n_symbols, dim)
        return u + self.mlp(self.mlp_norm(u))


class LocalMazeConvBlock(nn.Module):
    """The exact local module used by the successful 15% MVP36 run.

    It is intentionally kept unchanged for a causal CFC comparison and exact
    checkpoint compatibility.  CFC should not be confounded with a replacement
    graph architecture.
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.mlp_norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        batch, n_cells, n_symbols, dim = u.shape
        x = self.norm(u).mean(dim=2).view(batch, GRID, GRID, dim).permute(0, 3, 1, 2)
        msg = self.conv(x).permute(0, 2, 3, 1).reshape(batch, n_cells, dim)
        msg = self.dropout(msg).unsqueeze(2).expand(batch, n_cells, n_symbols, dim)
        u = u + msg
        return u + self.mlp(self.mlp_norm(u))


class QwenConditionedMazeTRMCFCV4(nn.Module):
    def __init__(self, qwen_model: Optional[nn.Module], config: MazeQTRMCFCV4Config):
        super().__init__()
        self.qwen = qwen_model
        self.config = config
        dim, n_symbols = config.hidden_dim, config.num_symbols

        # Names and shapes match the original QwenConditionedMazeTRM exactly.
        self.memory_proj = nn.Linear(config.qwen_hidden_size, dim)
        self.cell_queries = nn.Parameter(torch.randn(config.max_cells, dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(config.max_cells, dim) * 0.02)
        self.cell_cross_attn = nn.MultiheadAttention(dim, config.num_heads, dropout=config.dropout, batch_first=True)
        self.cell_norm = nn.LayerNorm(dim)
        self.symbol_embed = nn.Parameter(torch.randn(n_symbols, dim) * 0.02)
        base_scalar_dim = 4
        self.feature_scalar_dim = base_scalar_dim + (int(config.diag_dim) if config.use_maze_diagnostics else 0)
        self.input_proj = nn.Sequential(nn.Linear(2 * dim + self.feature_scalar_dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.state_inject = nn.Sequential(nn.Linear(2 * dim + self.feature_scalar_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([
            AxialGridBlock(dim, config.num_heads, config.dropout, config.use_symbol_attention)
            for _ in range(config.num_layers)
        ])
        self.local_blocks = nn.ModuleList([
            LocalMazeConvBlock(dim, config.dropout) for _ in range(config.num_layers)
        ])
        self.length_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.delta_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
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

    def _cell_context(self, qwen_hidden: torch.Tensor, attention_mask: torch.Tensor, n_cells: int) -> torch.Tensor:
        mem = self.memory_proj(qwen_hidden.float())
        batch = mem.shape[0]
        query = (self.cell_queries[:n_cells] + self.pos_embed[:n_cells]).unsqueeze(0).expand(batch, -1, -1)
        key_padding_mask = attention_mask == 0 if attention_mask is not None else None
        ctx, _ = self.cell_cross_attn(query, mem, mem, key_padding_mask=key_padding_mask, need_weights=False)
        return self.cell_norm(ctx + query)

    def encode_context(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, n_cells: int) -> Dict[str, torch.Tensor]:
        qhidden = self._run_qwen(input_ids, attention_mask)
        cell_ctx = self._cell_context(qhidden, attention_mask, n_cells)
        length_ratio_logit = self.length_head(cell_ctx.mean(dim=1)).squeeze(-1) if self.config.use_length_head else None
        return {"cell_ctx": cell_ctx, "length_ratio_logit": length_ratio_logit}

    @torch.no_grad()
    def _feature_metadata(self, reference, wall_mask, start_mask, goal_mask, open_mask):
        """Per-forward constants only; never share learned expressions/graphs."""
        batch, n_cells, _ = reference.shape
        fixed = (wall_mask | start_mask | goal_mask).to(dtype=reference.dtype, device=reference.device).view(batch, n_cells, 1)
        openv = open_mask.to(dtype=reference.dtype, device=reference.device).view(batch, n_cells, 1)
        diagnostics = (
            prepare_maze_diagnostic_metadata(reference, wall_mask, start_mask, goal_mask, open_mask)
            if self.config.use_maze_diagnostics else None
        )
        # Use the original assignments once to retain start/goal-over-wall
        # precedence, including overlapping masks. Values are constants only.
        forced_logits = hard_force_fixed_logits(
            torch.zeros_like(reference), wall_mask, start_mask, goal_mask,
        )
        fixed_mask = (wall_mask | start_mask | goal_mask).unsqueeze(-1)
        if reference.shape[-1] != 2:
            # The legacy helper only writes channels 0/1, even for custom
            # configurations with additional symbol channels.
            fixed_mask = fixed_mask & (torch.arange(reference.shape[-1], device=reference.device) < 2)
        return {
            "fixed": fixed, "openv": openv, "diagnostics": diagnostics,
            "fixed_mask": fixed_mask,
            "forced_logits": forced_logits,
        }

    def _features(self, cell_ctx, y_probs, wall_mask, start_mask, goal_mask, open_mask, metadata=None):
        batch, n_cells, dim = cell_ctx.shape
        n_symbols = self.config.num_symbols
        pos = self.pos_embed[:n_cells].unsqueeze(0).expand(batch, -1, -1)
        cell = cell_ctx.unsqueeze(2).expand(batch, n_cells, n_symbols, dim)
        pos4 = pos.unsqueeze(2).expand(batch, n_cells, n_symbols, dim)
        p_non = y_probs[..., 0:1]
        p_path = y_probs[..., 1:2]
        if metadata is None:
            fixed = (wall_mask | start_mask | goal_mask).to(dtype=y_probs.dtype, device=y_probs.device).view(batch, n_cells, 1)
            openv = open_mask.to(dtype=y_probs.dtype, device=y_probs.device).view(batch, n_cells, 1)
        else:
            fixed = metadata["fixed"].to(dtype=y_probs.dtype)
            openv = metadata["openv"].to(dtype=y_probs.dtype)
        scalar_parts = [
            p_non.expand(batch, n_cells, n_symbols).unsqueeze(-1),
            p_path.expand(batch, n_cells, n_symbols).unsqueeze(-1),
            fixed.expand(batch, n_cells, n_symbols).unsqueeze(-1),
            openv.expand(batch, n_cells, n_symbols).unsqueeze(-1),
        ]
        if self.config.use_maze_diagnostics:
            diag = maze_diagnostics_from_probs(
                y_probs, wall_mask, start_mask, goal_mask, open_mask,
                metadata=None if metadata is None else metadata["diagnostics"],
            )
            scalar_parts.append(
                diag.to(dtype=y_probs.dtype, device=y_probs.device)
                .unsqueeze(2)
                .expand(batch, n_cells, n_symbols, diag.shape[-1])
            )
        if metadata is None:
            return torch.cat([cell, pos4, torch.cat(scalar_parts, dim=-1)], dim=-1)
        # Concatenation is a copy, not a reduction.  Keep every live feature
        # and its independent gradient path, but omit the scalar-only buffer.
        return torch.cat([cell, pos4, *scalar_parts], dim=-1)

    def _make_symbol_state(self, cell_ctx, y_probs, wall_mask, start_mask, goal_mask, open_mask, metadata=None):
        u = self.input_proj(self._features(cell_ctx, y_probs, wall_mask, start_mask, goal_mask, open_mask, metadata))
        if str(self.config.symbol_mode).lower() == "semantic":
            u = u + self.symbol_embed[: self.config.num_symbols].view(
                1, 1, self.config.num_symbols, self.config.hidden_dim
            )
        return u

    def forward_from_context(
        self,
        context: Dict[str, torch.Tensor],
        y0: torch.Tensor,
        wall_mask: torch.Tensor,
        start_mask: torch.Tensor,
        goal_mask: torch.Tensor,
        open_mask: torch.Tensor,
        k_steps: int = 4,
        return_history: bool = True,
        initial_hidden: Optional[torch.Tensor] = None,
        initial_logits: Optional[torch.Tensor] = None,
        capture_hidden_steps: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        cell_ctx = context["cell_ctx"]
        wall_mask = wall_mask.to(cell_ctx.device).bool()
        start_mask = start_mask.to(cell_ctx.device).bool()
        goal_mask = goal_mask.to(cell_ctx.device).bool()
        open_mask = open_mask.to(cell_ctx.device).bool()

        if initial_logits is None:
            logits = y0.clamp_min(1e-6).log().to(cell_ctx.device, dtype=cell_ctx.dtype)
        else:
            logits = initial_logits.to(cell_ctx.device, dtype=cell_ctx.dtype)
        logits = hard_force_fixed_logits(logits, wall_mask, start_mask, goal_mask)
        if self.config.center_logits:
            logits = logits - logits.mean(dim=-1, keepdim=True)
            logits = hard_force_fixed_logits(logits, wall_mask, start_mask, goal_mask)
        initial_logits_saved = logits.clone()

        # Local, no-gradient metadata remains usable with a None backbone.
        reference = os.environ.get("FIG1_REFERENCE_EXECUTION", "0").strip()
        if reference not in {"0", "1"}:
            raise ValueError(f"FIG1_REFERENCE_EXECUTION must be exactly 0 or 1, got {reference!r}")
        metadata = (
            None if reference == "1"
            else self._feature_metadata(logits, wall_mask, start_mask, goal_mask, open_mask)
        )

        if initial_hidden is None:
            u = self._make_symbol_state(cell_ctx, logits.softmax(-1), wall_mask, start_mask, goal_mask, open_mask, metadata)
        else:
            u = initial_hidden.to(cell_ctx.device, dtype=cell_ctx.dtype)

        capture: Set[int] = {int(x) for x in (capture_hidden_steps or [])}
        hidden_captures: Dict[int, torch.Tensor] = {}
        if 0 in capture:
            hidden_captures[0] = u.detach()

        trajectory_logits: List[torch.Tensor] = [logits]
        hist: List[torch.Tensor] = []
        delta_abs_vals: List[torch.Tensor] = []
        delta_std_vals: List[torch.Tensor] = []

        for step in range(max(int(k_steps), 1)):
            y = logits.softmax(-1)
            u = u + self.state_inject(self._features(cell_ctx, y, wall_mask, start_mask, goal_mask, open_mask, metadata))
            for li, block in enumerate(self.blocks):
                if self.config.use_local_message_passing:
                    u = self.local_blocks[li](u)
                u = block(u)
            delta = self.delta_head(u).squeeze(-1)
            if float(self.config.delta_clip) > 0.0:
                delta = delta.clamp(-float(self.config.delta_clip), float(self.config.delta_clip))
            delta_abs_vals.append(delta.detach().float().abs().mean())
            delta_std_vals.append(delta.detach().float().std())
            logits = logits + float(self.config.beta) * delta
            if self.config.center_logits:
                logits = logits - logits.mean(dim=-1, keepdim=True)
            if float(self.config.logit_clip) > 0.0:
                logits = logits.clamp(-float(self.config.logit_clip), float(self.config.logit_clip))
            if metadata is None:
                logits = hard_force_fixed_logits(logits, wall_mask, start_mask, goal_mask)
            else:
                logits = torch.where(
                    metadata["fixed_mask"],
                    metadata["forced_logits"].to(dtype=logits.dtype), logits,
                )
            trajectory_logits.append(logits)
            if return_history:
                hist.append(logits)
            step_no = step + 1
            if step_no in capture:
                hidden_captures[step_no] = u.detach()

        out: Dict[str, Any] = {
            "logits": logits,
            "initial_logits": initial_logits_saved,
            "trajectory_logits": torch.stack(trajectory_logits, dim=1),
            "hidden_captures": hidden_captures,
            "final_hidden": u,
            "length_ratio_logit": context.get("length_ratio_logit"),
        }
        if context.get("length_ratio_logit") is not None:
            out["length_ratio"] = context["length_ratio_logit"].sigmoid().detach()
        if hist:
            out["logits_history"] = torch.stack(hist, dim=1)
        if delta_abs_vals:
            out["delta_abs_mean"] = float(torch.stack(delta_abs_vals).mean().item())
            out["delta_std_mean"] = float(torch.stack(delta_std_vals).mean().item())
            out["logit_change_mean"] = float((logits - initial_logits_saved).detach().float().abs().mean().item())
        out.update(state_stats_from_logits(logits, open_mask, prefix="state_"))
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        y0: torch.Tensor,
        wall_mask: torch.Tensor,
        start_mask: torch.Tensor,
        goal_mask: torch.Tensor,
        open_mask: torch.Tensor,
        k_steps: int = 4,
        return_history: bool = True,
        initial_hidden: Optional[torch.Tensor] = None,
        initial_logits: Optional[torch.Tensor] = None,
        capture_hidden_steps: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        context = self.encode_context(input_ids, attention_mask, y0.shape[1])
        out = self.forward_from_context(
            context,
            y0,
            wall_mask,
            start_mask,
            goal_mask,
            open_mask,
            k_steps=k_steps,
            return_history=return_history,
            initial_hidden=initial_hidden,
            initial_logits=initial_logits,
            capture_hidden_steps=capture_hidden_steps,
        )
        out["context"] = context
        return out

    def save_adapter(self, output_dir: str) -> None:
        import json
        import os

        os.makedirs(output_dir, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "state_dict": {
                key: value.detach().cpu()
                for key, value in self.state_dict().items()
                if not key.startswith("qwen.")
            },
        }
        torch.save(payload, os.path.join(output_dir, "mvp36_qtrm_cfc_v4_adapter.pt"))
        with open(os.path.join(output_dir, "mvp36_qtrm_cfc_v4_config.json"), "w", encoding="utf-8") as handle:
            json.dump(asdict(self.config), handle, ensure_ascii=False, indent=2)

    @staticmethod
    def masked_ce(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            labels.reshape(-1),
            reduction="none",
        ).view_as(labels)
        maskf = mask.to(logits.device).float()
        return (ce * maskf).sum() / maskf.sum().clamp_min(1.0)

    @staticmethod
    def teacher_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
        temp = float(max(temperature, 1e-4))
        logp = F.log_softmax(student_logits.float() / temp, dim=-1)
        q = F.softmax(teacher_logits.float() / temp, dim=-1)
        kl = F.kl_div(logp, q, reduction="none").sum(dim=-1)
        maskf = mask.to(student_logits.device).float()
        return ((kl * maskf).sum() / maskf.sum().clamp_min(1.0)) * (temp * temp)
