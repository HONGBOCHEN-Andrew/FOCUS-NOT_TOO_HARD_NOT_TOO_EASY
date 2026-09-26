from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .maze_utils import GRID, clamp_fixed_probs, hard_force_fixed_logits, maze_diagnostics_from_probs, state_stats_from_logits


@dataclass
class MazeQTRMConfig:
    num_cells: int = 900
    num_symbols: int = 2
    hidden_dim: int = 256
    qwen_hidden_size: int = 4096
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.05
    beta: float = 1.0
    symbol_mode: str = 'semantic'
    max_cells: int = 900
    use_symbol_attention: bool = True
    use_maze_diagnostics: bool = True
    diag_dim: int = 15
    delta_init_std: float = 1e-3
    delta_clip: float = 0.0
    use_local_message_passing: bool = True
    use_length_head: bool = True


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
            nn.Linear(hidden_dim, 4 * hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim), nn.Dropout(dropout),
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


class LocalMazeConvBlock(nn.Module):
    """Lightweight 4-neighborhood inductive bias for maze topology.

    The axial/global attention block can propagate information globally, but maze validity
    depends strongly on local up/down/left/right connectivity. This block injects a local
    convolutional message into every cell-symbol latent token, while keeping the recurrent
    adapter parameter-tied across refinement steps.
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.mlp_norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim), nn.Dropout(dropout),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: [B,N,K,D]
        B, N, K, D = u.shape
        x = self.norm(u).mean(dim=2).view(B, GRID, GRID, D).permute(0, 3, 1, 2)
        msg = self.conv(x).permute(0, 2, 3, 1).reshape(B, N, D)
        msg = self.dropout(msg).unsqueeze(2).expand(B, N, K, D)
        u = u + msg
        u = u + self.mlp(self.mlp_norm(u))
        return u


class QwenConditionedMazeTRM(nn.Module):
    def __init__(self, qwen_model: Optional[nn.Module], config: MazeQTRMConfig):
        super().__init__()
        self.qwen = qwen_model
        self.config = config
        D, K = config.hidden_dim, config.num_symbols
        self.memory_proj = nn.Linear(config.qwen_hidden_size, D)
        self.cell_queries = nn.Parameter(torch.randn(config.max_cells, D) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(config.max_cells, D) * 0.02)
        self.cell_cross_attn = nn.MultiheadAttention(D, config.num_heads, dropout=config.dropout, batch_first=True)
        self.cell_norm = nn.LayerNorm(D)
        self.symbol_embed = nn.Parameter(torch.randn(K, D) * 0.02)
        base_scalar_dim = 4  # p(path), p(nonpath), fixed_mask, open_mask
        self.feature_scalar_dim = base_scalar_dim + (int(config.diag_dim) if config.use_maze_diagnostics else 0)
        self.input_proj = nn.Sequential(nn.Linear(2 * D + self.feature_scalar_dim, D), nn.GELU(), nn.LayerNorm(D))
        self.state_inject = nn.Sequential(nn.Linear(2 * D + self.feature_scalar_dim, D), nn.GELU(), nn.Linear(D, D))
        self.blocks = nn.ModuleList([AxialGridBlock(D, config.num_heads, config.dropout, config.use_symbol_attention) for _ in range(config.num_layers)])
        self.local_blocks = nn.ModuleList([LocalMazeConvBlock(D, config.dropout) for _ in range(config.num_layers)])
        self.length_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.delta_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        std = float(getattr(config, 'delta_init_std', 1e-3))
        if std > 0:
            nn.init.normal_(self.delta_head[-1].weight, mean=0.0, std=std)
        else:
            nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def _run_qwen(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.qwen is None:
            return torch.zeros((input_ids.shape[0], input_ids.shape[1], self.config.qwen_hidden_size), device=input_ids.device, dtype=torch.float32)
        out = self.qwen(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        if getattr(out, 'hidden_states', None) is not None:
            return out.hidden_states[-1]
        if hasattr(out, 'last_hidden_state'):
            return out.last_hidden_state
        raise RuntimeError('Qwen output does not expose hidden states')

    def _cell_context(self, qwen_hidden: torch.Tensor, attention_mask: torch.Tensor, N: int) -> torch.Tensor:
        mem = self.memory_proj(qwen_hidden.float())
        B = mem.shape[0]
        q = (self.cell_queries[:N] + self.pos_embed[:N]).unsqueeze(0).expand(B, -1, -1)
        key_padding_mask = attention_mask == 0 if attention_mask is not None else None
        ctx, _ = self.cell_cross_attn(q, mem, mem, key_padding_mask=key_padding_mask, need_weights=False)
        return self.cell_norm(ctx + q)

    def _features(self, cell_ctx, y_probs, wall_mask, start_mask, goal_mask, open_mask):
        B, N, D = cell_ctx.shape
        K = self.config.num_symbols
        pos = self.pos_embed[:N].unsqueeze(0).expand(B, -1, -1)
        cell = cell_ctx.unsqueeze(2).expand(B, N, K, D)
        pos4 = pos.unsqueeze(2).expand(B, N, K, D)
        p_non = y_probs[..., 0:1]
        p_path = y_probs[..., 1:2]
        fixed = (wall_mask | start_mask | goal_mask).to(dtype=y_probs.dtype, device=y_probs.device).view(B, N, 1)
        openv = open_mask.to(dtype=y_probs.dtype, device=y_probs.device).view(B, N, 1)
        scalar_parts = [p_non.expand(B, N, K).unsqueeze(-1), p_path.expand(B, N, K).unsqueeze(-1), fixed.expand(B, N, K).unsqueeze(-1), openv.expand(B, N, K).unsqueeze(-1)]
        if self.config.use_maze_diagnostics:
            diag = maze_diagnostics_from_probs(y_probs, wall_mask, start_mask, goal_mask, open_mask)
            scalar_parts.append(diag.to(dtype=y_probs.dtype, device=y_probs.device).unsqueeze(2).expand(B, N, K, diag.shape[-1]))
        scalars = torch.cat(scalar_parts, dim=-1)
        return torch.cat([cell, pos4, scalars], dim=-1)

    def _make_symbol_state(self, cell_ctx, y_probs, wall_mask, start_mask, goal_mask, open_mask):
        u = self.input_proj(self._features(cell_ctx, y_probs, wall_mask, start_mask, goal_mask, open_mask))
        if str(self.config.symbol_mode).lower() == 'semantic':
            u = u + self.symbol_embed[: self.config.num_symbols].view(1, 1, self.config.num_symbols, self.config.hidden_dim)
        return u

    def forward(
        self,
        input_ids,
        attention_mask,
        y0,
        wall_mask,
        start_mask,
        goal_mask,
        open_mask,
        k_steps: int = 4,
        return_history: bool = True,
    ) -> Dict[str, Any]:
        B, N, K = y0.shape
        qhidden = self._run_qwen(input_ids, attention_mask)
        cell_ctx = self._cell_context(qhidden, attention_mask, N)
        length_ratio_logit = self.length_head(cell_ctx.mean(dim=1)).squeeze(-1) if bool(getattr(self.config, 'use_length_head', True)) else None
        logits = y0.clamp_min(1e-6).log().to(cell_ctx.device, dtype=cell_ctx.dtype)
        logits = hard_force_fixed_logits(logits, wall_mask.to(logits.device), start_mask.to(logits.device), goal_mask.to(logits.device))
        initial_logits = logits.clone()
        u = self._make_symbol_state(cell_ctx, logits.softmax(-1), wall_mask.to(logits.device), start_mask.to(logits.device), goal_mask.to(logits.device), open_mask.to(logits.device))
        hist: List[torch.Tensor] = []
        delta_abs_vals: List[torch.Tensor] = []
        delta_std_vals: List[torch.Tensor] = []
        for _ in range(max(int(k_steps), 1)):
            y = logits.softmax(-1)
            u = u + self.state_inject(self._features(cell_ctx, y, wall_mask.to(y.device), start_mask.to(y.device), goal_mask.to(y.device), open_mask.to(y.device)))
            for li, block in enumerate(self.blocks):
                if bool(getattr(self.config, 'use_local_message_passing', True)):
                    u = self.local_blocks[li](u)
                u = block(u)
            delta = self.delta_head(u).squeeze(-1)
            if float(self.config.delta_clip) > 0.0:
                delta = delta.clamp(-float(self.config.delta_clip), float(self.config.delta_clip))
            delta_abs_vals.append(delta.detach().float().abs().mean())
            delta_std_vals.append(delta.detach().float().std())
            logits = logits + float(self.config.beta) * delta
            logits = hard_force_fixed_logits(logits, wall_mask.to(logits.device), start_mask.to(logits.device), goal_mask.to(logits.device))
            if return_history:
                hist.append(logits)
        out: Dict[str, Any] = {'logits': logits, 'initial_logits': initial_logits}
        if length_ratio_logit is not None:
            out['length_ratio_logit'] = length_ratio_logit
            out['length_ratio'] = length_ratio_logit.sigmoid().detach()
        if hist:
            out['logits_history'] = torch.stack(hist, dim=1)
        if delta_abs_vals:
            out['delta_abs_mean'] = float(torch.stack(delta_abs_vals).mean().item())
            out['delta_std_mean'] = float(torch.stack(delta_std_vals).mean().item())
            if hist:
                out['logit_change_mean'] = float((hist[-1] - initial_logits).detach().float().abs().mean().item())
        out.update(state_stats_from_logits(logits, open_mask.to(logits.device), prefix='state_'))
        return out


    def save_adapter(self, output_dir: str) -> None:
        import json, os
        os.makedirs(output_dir, exist_ok=True)
        payload = {
            'config': asdict(self.config),
            'state_dict': {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith('qwen.')},
        }
        torch.save(payload, os.path.join(output_dir, 'mvp36_qtrm_adapter.pt'))
        with open(os.path.join(output_dir, 'mvp36_qtrm_config.json'), 'w', encoding='utf-8') as f:
            json.dump(asdict(self.config), f, ensure_ascii=False, indent=2)

    @staticmethod
    def masked_ce(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1), reduction='none').view_as(labels)
        maskf = mask.to(logits.device).float()
        return (ce * maskf).sum() / maskf.sum().clamp_min(1.0)

    @staticmethod
    def teacher_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
        T = float(max(temperature, 1e-4))
        logp = F.log_softmax(student_logits.float() / T, dim=-1)
        q = F.softmax(teacher_logits.float() / T, dim=-1)
        kl = F.kl_div(logp, q, reduction='none').sum(dim=-1)
        maskf = mask.to(student_logits.device).float()
        return ((kl * maskf).sum() / maskf.sum().clamp_min(1.0)) * (T * T)
