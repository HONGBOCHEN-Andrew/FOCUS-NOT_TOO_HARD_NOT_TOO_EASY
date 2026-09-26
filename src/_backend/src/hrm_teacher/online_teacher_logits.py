from __future__ import annotations

import os
import sys
from typing import List, Optional
import yaml
import glob

import torch


class OnlineSudokuTeacher:
    """Local TRM Sudoku teacher for on-the-fly logits.

    The teacher in this project only consumes the initial puzzle P and rolls its
    own internal carry for 16 steps. It does *not* take an external student
    state S_prev. So this module implements KD-Lite / online teacher query,
    not full DAgger-style student-conditioned correction.
    """

    def __init__(
        self,
        checkpoint: str,
        device: Optional[str] = None,
        teacher_steps: int = 16,
        align_mode: str = "scaled",
        verbose: bool = True,
        checkpoint_step: Optional[int] = None,
    ):
        self.checkpoint = str(checkpoint)
        self.teacher_steps = int(teacher_steps)
        self.align_mode = str(align_mode).lower()
        if self.align_mode not in {"scaled", "stride2"}:
            raise ValueError(f"Unsupported align_mode={align_mode!r}")
        self.checkpoint_step = int(checkpoint_step) if checkpoint_step is not None else None

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(device)
        self.model = self._load_teacher(self.checkpoint, self.device, checkpoint_step=self.checkpoint_step)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._printed = False
        self.verbose = bool(verbose)

    @staticmethod
    def _load_teacher(checkpoint: str, device: str, checkpoint_step: Optional[int] = None):
        """Load the supported local TRM checkpoint format; no remote model lookup."""
        return OnlineSudokuTeacher._load_trm_teacher(
            checkpoint, device, checkpoint_step=checkpoint_step
        )

    @staticmethod
    def _load_trm_teacher(checkpoint: str, device: str, checkpoint_step: Optional[int] = None):
        """Load bundled TRM code with local all_config.yaml and step_<number> weights."""
        if not os.path.isdir(checkpoint):
            raise FileNotFoundError(
                f"Sudoku teacher requires a local TRM checkpoint directory: {checkpoint}"
            )
        config_file = os.path.join(checkpoint, "all_config.yaml")
        if not os.path.isfile(config_file):
            raise FileNotFoundError(f"Missing TRM teacher configuration: {config_file}")
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid TRM teacher YAML configuration: {config_file}") from exc
        if not isinstance(cfg, dict) or not isinstance(cfg.get("arch"), dict):
            raise ValueError(f"TRM teacher configuration must contain an arch mapping: {config_file}")
        arch = cfg["arch"]
        if not (arch.get("mlp_t", False) or "trm" in str(arch.get("name", "")).lower()):
            raise ValueError(
                "Unsupported Sudoku teacher architecture; this package supports local TRM "
                "checkpoints identified by arch.mlp_t=true or a TRM architecture name."
            )
        required_fields = (
            "H_cycles", "L_cycles", "H_layers", "L_layers", "hidden_size", "expansion",
            "num_heads", "pos_encodings", "halt_max_steps", "halt_exploration_prob",
        )
        missing_fields = [key for key in required_fields if key not in arch]
        if missing_fields:
            raise ValueError(
                "TRM teacher configuration is missing architecture fields: " + ", ".join(missing_fields)
            )

        from models.recursive_reasoning import trm

        # Build model config
        model_config = {
            "batch_size": 1,
            "seq_len": 81,
            "puzzle_emb_ndim": int(arch.get("puzzle_emb_ndim", 0)),
            "num_puzzle_identifiers": 1,
            "vocab_size": 11,
            "H_cycles": int(arch["H_cycles"]),
            "L_cycles": int(arch["L_cycles"]),
            "H_layers": int(arch["H_layers"]),
            "L_layers": int(arch["L_layers"]),
            "hidden_size": int(arch["hidden_size"]),
            "expansion": float(arch["expansion"]),
            "num_heads": int(arch["num_heads"]),
            "pos_encodings": str(arch["pos_encodings"]),
            "halt_max_steps": int(arch["halt_max_steps"]),
            "halt_exploration_prob": float(arch["halt_exploration_prob"]),
            "forward_dtype": str(arch.get("forward_dtype", "bfloat16")),
            "mlp_t": bool(arch.get("mlp_t", False)),
            "puzzle_emb_len": int(arch.get("puzzle_emb_len", 0)),
            "no_ACT_continue": bool(arch.get("no_ACT_continue", True)),
        }

        # Create model
        model = trm.TinyRecursiveReasoningModel_ACTV1(model_config)

        # Find step file - default to step_65100 if not specified
        if checkpoint_step is not None:
            # Use specified step
            step_file = os.path.join(checkpoint, f"step_{checkpoint_step}")
            if not os.path.exists(step_file):
                raise FileNotFoundError(f"Checkpoint step file not found: {step_file}")
        else:
            # Default to step_65100
            checkpoint_step = 65100
            step_file = os.path.join(checkpoint, f"step_{checkpoint_step}")
            if not os.path.exists(step_file):
                # Fallback to latest step file if step_65100 doesn't exist
                step_files = glob.glob(os.path.join(checkpoint, "step_*"))
                if not step_files:
                    raise FileNotFoundError(f"No step_* checkpoint files found in {checkpoint}")

                # Sort by step number (extract number from filename)
                def get_step_num(f):
                    basename = os.path.basename(f)
                    try:
                        return int(basename.split("_")[1])
                    except (ValueError, IndexError):
                        return 0

                step_files.sort(key=get_step_num, reverse=True)
                step_file = step_files[0]

        print(f"[OnlineSudokuTeacher] Loading TRM checkpoint: {step_file}", file=sys.stderr)

        # Load weights
        sd = torch.load(step_file, map_location="cpu")

        # Strip checkpoint keys (handle prefixes like _orig_mod., module., model., and add inner. if needed)
        model_keys = set(model.state_dict().keys())
        new_sd = {}
        for k, v in sd.items():
            nk = str(k)
            # Remove prefixes
            if nk.startswith("_orig_mod."):
                nk = nk[len("_orig_mod."):]
            if nk.startswith("module."):
                nk = nk[len("module."):]
            if nk.startswith("model."):
                nk = nk[len("model."):]
            # Add inner. prefix if needed
            if not nk.startswith("inner.") and ("inner." + nk) in model_keys:
                nk = "inner." + nk
            new_sd[nk] = v

        missing, unexpected = model.load_state_dict(new_sd, strict=False)
        if missing:
            print(f"[OnlineSudokuTeacher] Missing keys (first 5): {missing[:5]}", file=sys.stderr)
        if unexpected:
            print(f"[OnlineSudokuTeacher] Unexpected keys (first 5): {unexpected[:5]}", file=sys.stderr)

        model = model.to(device)
        return model

    def _align_indices(self, student_k_steps: int) -> List[int]:
        k = max(int(student_k_steps), 1)
        T = max(int(self.teacher_steps), 1)
        if self.align_mode == "stride2":
            # Stride-two alignment when student K=8:
            # student 1..8 <-> teacher 2,4,6,...,16.
            # For k < 8, we take the first k aligned steps.
            idx = [min(2 * (i + 1) - 1, T - 1) for i in range(k)]
            return idx
        # Scaled is the safer default under K curriculum:
        # K=8 -> 2,4,...,16 ; K=4 -> 4,8,12,16 ; K=2 -> 8,16.
        idx = []
        for i in range(k):
            t = int(round(((i + 1) * T) / float(k))) - 1
            t = max(0, min(t, T - 1))
            idx.append(t)
        return idx

    @torch.no_grad()
    def get_aligned_digit_logits(self, teacher_puzzle_digits: torch.Tensor, student_k_steps: int) -> torch.Tensor:
        """Return aligned teacher digit logits [B, K, 81, 9].

        Inputs:
          teacher_puzzle_digits: [B,81] with values 0..9, where 0 means blank.
          student_k_steps: actual K used by the student on this optimizer step.
        """
        if teacher_puzzle_digits.dim() != 2 or teacher_puzzle_digits.size(-1) != 81:
            raise ValueError(
                f"teacher_puzzle_digits must have shape [B,81], got {tuple(teacher_puzzle_digits.shape)}"
            )

        inputs = teacher_puzzle_digits.to(device=self.device, dtype=torch.int32) + 1  # 0..9 -> 1..10
        puzzle_ids = torch.zeros((inputs.shape[0],), device=self.device, dtype=torch.int32)
        batch = {"inputs": inputs, "puzzle_identifiers": puzzle_ids}

        # The TRM teacher allocates carry tensors on the active device.
        try:
            with torch.device(self.device):
                carry = self.model.initial_carry(batch)
        except Exception:
            carry = self.model.initial_carry(batch)

        step_logits = []
        for _ in range(int(self.teacher_steps)):
            carry, outputs = self.model(carry=carry, batch=batch)
            logits = outputs["logits"]  # [B,81,11], classes {PAD, '.', 1..9}
            if logits.dim() != 3 or logits.size(1) != 81 or logits.size(-1) < 11:
                raise ValueError(f"Unexpected teacher logits shape: {tuple(logits.shape)}")
            digit_logits = logits[..., 2:11].to(dtype=torch.float32)  # keep digits 1..9 only
            step_logits.append(digit_logits)
            if bool(carry.halted.all().item()):
                break

        if not step_logits:
            raise RuntimeError("Teacher produced zero steps.")
        while len(step_logits) < int(self.teacher_steps):
            step_logits.append(step_logits[-1])

        all_logits = torch.stack(step_logits[: int(self.teacher_steps)], dim=1)  # [B,T,81,9]
        idx = torch.tensor(self._align_indices(student_k_steps), device=all_logits.device, dtype=torch.long)
        aligned = all_logits.index_select(1, idx)

        if self.verbose and (not self._printed):
            print(
                f"[OnlineSudokuTeacher] loaded={self.checkpoint} | device={self.device} | "
                f"teacher_steps={self.teacher_steps} | align_mode={self.align_mode} | "
                f"aligned_shape={tuple(aligned.shape)}",
                file=sys.stderr,
            )
            self._printed = True
        return aligned
