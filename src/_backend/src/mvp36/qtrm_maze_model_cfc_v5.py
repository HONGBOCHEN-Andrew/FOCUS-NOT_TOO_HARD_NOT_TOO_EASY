from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import torch

from .qtrm_maze_model_cfc_v4 import (
    AxialGridBlock,
    LocalMazeConvBlock,
    MazeQTRMCFCV4Config,
    QwenConditionedMazeTRMCFCV4,
)


@dataclass
class MazeQTRMCFCV5Config(MazeQTRMCFCV4Config):
    """Exact-oriented Maze CFC-v5 while preserving the successful recurrent core.

    The old scalar ratio head remains the default formal length predictor. Optional
    canonical BFS process heads provide dense, training-only supervision for the
    benchmark's deterministic reference-path tie-break. The heads do not run BFS at
    inference; they predict parent directions and distances in parallel.
    """
    use_length_residual_head: bool = False
    length_residual_radius: int = 16
    use_canonical_heads: bool = True
    canonical_parent_classes: int = 5
    canonical_distance_max: float = 256.0


class QwenConditionedMazeTRMCFCV5(QwenConditionedMazeTRMCFCV4):
    config: MazeQTRMCFCV5Config

    def __init__(self, qwen_model: Optional[torch.nn.Module], config: MazeQTRMCFCV5Config):
        super().__init__(qwen_model, config)
        self.config = config

        if bool(config.use_length_residual_head):
            radius = max(int(config.length_residual_radius), 0)
            self.length_residual_head = torch.nn.Sequential(
                torch.nn.LayerNorm(config.hidden_dim),
                torch.nn.Linear(config.hidden_dim, config.hidden_dim),
                torch.nn.GELU(),
                torch.nn.Linear(config.hidden_dim, 2 * radius + 1),
            )
            torch.nn.init.zeros_(self.length_residual_head[-1].weight)
            torch.nn.init.zeros_(self.length_residual_head[-1].bias)
            self.length_residual_head[-1].bias.data[radius] = 1.0
        else:
            self.length_residual_head = None

        if bool(config.use_canonical_heads):
            self.canonical_norm = torch.nn.LayerNorm(config.hidden_dim)
            self.canonical_parent_head = torch.nn.Linear(
                config.hidden_dim, int(config.canonical_parent_classes)
            )
            self.canonical_distance_head = torch.nn.Linear(config.hidden_dim, 1)
            torch.nn.init.normal_(self.canonical_parent_head.weight, mean=0.0, std=1e-3)
            torch.nn.init.zeros_(self.canonical_parent_head.bias)
            torch.nn.init.zeros_(self.canonical_distance_head.weight)
            torch.nn.init.constant_(self.canonical_distance_head.bias, -4.0)
        else:
            self.canonical_norm = None
            self.canonical_parent_head = None
            self.canonical_distance_head = None

    def encode_context(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, n_cells: int) -> Dict[str, torch.Tensor]:
        context = super().encode_context(input_ids, attention_mask, n_cells)
        if self.length_residual_head is not None:
            # Detach by default from the shared task memory: exact length calibration
            # should not dominate the Qwen/cell-memory representation.
            pooled = context["cell_ctx"].mean(dim=1).detach()
            context["length_residual_logits"] = self.length_residual_head(pooled)
        else:
            context["length_residual_logits"] = None
        return context

    def canonical_heads_from_hidden(self, hidden: torch.Tensor, cell_ctx: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.canonical_parent_head is None or self.canonical_distance_head is None:
            return {"canonical_parent_logits": None, "canonical_distance_pred": None}
        # Hidden is [B,N,K,D]. Mean over the binary symbol axis and retain task
        # context through a residual connection.
        features = hidden.mean(dim=2) + cell_ctx
        features = self.canonical_norm(features)
        parent = self.canonical_parent_head(features)
        distance = self.canonical_distance_head(features).squeeze(-1)
        # Softplus keeps distances non-negative while allowing an exact zero at init.
        distance = torch.nn.functional.softplus(distance)
        return {"canonical_parent_logits": parent, "canonical_distance_pred": distance}

    def forward_from_context(self, *args, **kwargs) -> Dict[str, Any]:
        out = super().forward_from_context(*args, **kwargs)
        context = args[0] if args else kwargs.get("context")
        if context is not None:
            out["length_residual_logits"] = context.get("length_residual_logits")
            out.update(self.canonical_heads_from_hidden(out["final_hidden"], context["cell_ctx"]))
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
        torch.save(payload, os.path.join(output_dir, "mvp36_qtrm_cfc_v5_adapter.pt"))
        torch.save(payload, os.path.join(output_dir, "mvp36_qtrm_adapter.pt"))
        with open(os.path.join(output_dir, "mvp36_qtrm_cfc_v5_config.json"), "w", encoding="utf-8") as handle:
            json.dump(asdict(self.config), handle, ensure_ascii=False, indent=2)


__all__ = [
    "AxialGridBlock",
    "LocalMazeConvBlock",
    "MazeQTRMCFCV5Config",
    "QwenConditionedMazeTRMCFCV5",
]
