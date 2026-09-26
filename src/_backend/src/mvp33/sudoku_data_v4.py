from __future__ import annotations

import gzip
import json
import math
import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import Dataset

from .sudoku_utils import (
    apply_digit_permutation,
    apply_sudoku_automorphism,
    build_qtrm_sudoku_prompt,
    digits0_from_puzzle,
    digits81_from_text,
    extract_puzzle81,
    extract_solution81,
    labels_from_solution,
    make_y0_from_puzzle,
    random_digit_permutation,
)


_GROUP_KEYS = (
    "base_id", "base_idx", "base_index", "source_id", "origin_id",
    "group_id", "task_id", "puzzle_id", "family_id",
)


class SudokuJsonlDatasetV4(Dataset):
    """JSONL Sudoku dataset with explicit source and task-group metadata.

    The original 71,407-row QTRM archive is known to come from 707 base puzzles,
    i.e. 101 rows per base puzzle.  `group_size=101` therefore prevents static
    augmentation count from masquerading as task diversity.  If an explicit group
    key is present it takes precedence.
    """

    def __init__(
        self,
        path: str,
        max_samples: int = 0,
        source_name: str = "primary",
        group_size: int = 0,
        group_key: str = "",
    ):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        self.path = str(path)
        self.source_name = str(source_name)
        self.group_size = max(int(group_size), 0)
        self.group_key = str(group_key).strip()
        self.rows: List[Dict[str, Any]] = []
        self.group_to_indices: Dict[str, List[int]] = defaultdict(list)

        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for raw_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                idx = len(self.rows)
                gid = self._infer_group_id(row, idx)
                item = dict(row)
                item["_task_source"] = self.source_name
                item["_task_group_id"] = f"{self.source_name}:{gid}"
                item["_row_index"] = idx
                item["_difficulty_prior"] = self._difficulty_prior(row)
                self.rows.append(item)
                self.group_to_indices[item["_task_group_id"]].append(idx)
                if max_samples and len(self.rows) >= int(max_samples):
                    break
        if not self.rows:
            raise ValueError(f"Dataset is empty: {path}")
        self.group_ids = sorted(self.group_to_indices)

    def _infer_group_id(self, row: Dict[str, Any], idx: int) -> str:
        if self.group_key and self.group_key in row:
            return str(row[self.group_key])
        for key in _GROUP_KEYS:
            if key in row and row[key] not in (None, ""):
                return str(row[key])
        if self.group_size > 0:
            return str(idx // self.group_size)
        return str(idx)

    @staticmethod
    def _difficulty_prior(row: Dict[str, Any]) -> float:
        nodes = float(row.get("solve_nodes", 0.0) or 0.0)
        backs = float(row.get("solve_backtracks", 0.0) or 0.0)
        clues = float(row.get("clue_count", 0.0) or 0.0)
        score = 1.0 + 0.05 * math.log1p(nodes) + 0.08 * math.log1p(backs)
        if clues > 0:
            # Lower clue counts are usually more difficult, but keep this a weak prior.
            score += 0.02 * max(0.0, 27.0 - clues)
        return float(min(max(score, 0.25), 4.0))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.rows[idx]


class MultiSourceSudokuCorpus:
    """A lightweight container used by the adaptive task sampler."""

    def __init__(self, datasets: Sequence[SudokuJsonlDatasetV4]):
        self.datasets = list(datasets)
        if not self.datasets:
            raise ValueError("At least one dataset is required")
        self.by_source = {ds.source_name: ds for ds in self.datasets}
        if len(self.by_source) != len(self.datasets):
            raise ValueError("Dataset source_name values must be unique")

    def source_names(self) -> List[str]:
        return list(self.by_source)

    def get(self, source: str, index: int) -> Dict[str, Any]:
        return self.by_source[source][int(index)]

    def summary(self) -> Dict[str, Any]:
        return {
            name: {
                "rows": len(ds),
                "groups": len(ds.group_ids),
                "path": ds.path,
                "group_size_fallback": ds.group_size,
            }
            for name, ds in self.by_source.items()
        }


def _parse_teacher_traj(raw: Any) -> Optional[torch.Tensor]:
    if raw is None:
        return None
    boards: List[List[int]] = []
    if isinstance(raw, str):
        s = digits81_from_text(raw)
        boards.append([int(ch) - 1 for ch in s])
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                s = digits81_from_text(item)
                boards.append([int(ch) - 1 for ch in s])
            else:
                vals = list(item)
                if len(vals) != 81:
                    continue
                mx, mn = max(int(v) for v in vals), min(int(v) for v in vals)
                if mn >= 1 and mx <= 9:
                    boards.append([int(v) - 1 for v in vals])
                elif mn >= 0 and mx <= 8:
                    boards.append([int(v) for v in vals])
    if not boards:
        return None
    return torch.tensor(boards, dtype=torch.long)


class QTRMSudokuCollatorV4:
    """QTRM collator with online Sudoku symmetries and task metadata."""

    def __init__(
        self,
        tokenizer,
        max_length: int = 512,
        digit_perm_prob: float = 0.0,
        seed: int = 42,
        grid_perm_prob: float = 0.0,
        transpose_prob: float = 0.5,
    ):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.digit_perm_prob = float(digit_perm_prob)
        self.grid_perm_prob = float(grid_perm_prob)
        self.transpose_prob = float(transpose_prob)
        self.rng = random.Random(int(seed))
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

    def _maybe_perm(self, puzzle81: str, solution81: str) -> tuple[str, str]:
        if self.grid_perm_prob > 0.0 and self.rng.random() < self.grid_perm_prob:
            state = self.rng.getstate()
            puzzle81 = apply_sudoku_automorphism(puzzle81, self.rng, self.transpose_prob)
            self.rng.setstate(state)
            solution81 = apply_sudoku_automorphism(solution81, self.rng, self.transpose_prob)
        if self.digit_perm_prob > 0.0 and self.rng.random() < self.digit_perm_prob:
            mp = random_digit_permutation(self.rng)
            puzzle81 = apply_digit_permutation(puzzle81, mp)
            solution81 = apply_digit_permutation(solution81, mp)
        return puzzle81, solution81

    def __call__(self, examples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        prompts: List[str] = []
        puzzles: List[str] = []
        solutions: List[str] = []
        y0_list: List[torch.Tensor] = []
        given_mask_list: List[torch.Tensor] = []
        given_labels_list: List[torch.Tensor] = []
        solution_labels_list: List[torch.Tensor] = []
        puzzle_digits_list: List[torch.Tensor] = []
        traj_list: List[Optional[torch.Tensor]] = []
        sources: List[str] = []
        groups: List[str] = []
        row_indices: List[int] = []
        priors: List[float] = []

        for ex in examples:
            p = extract_puzzle81(ex)
            s = extract_solution81(ex)
            p, s = self._maybe_perm(p, s)
            prompts.append(build_qtrm_sudoku_prompt(p))
            puzzles.append(p)
            solutions.append(s)
            y0, gm, gl = make_y0_from_puzzle(p)
            y0_list.append(y0)
            given_mask_list.append(gm)
            given_labels_list.append(gl)
            solution_labels_list.append(labels_from_solution(s))
            puzzle_digits_list.append(digits0_from_puzzle(p))
            traj_list.append(_parse_teacher_traj(ex.get("teacher_traj", ex.get("trm_teacher_traj", ex.get("trm_teacher_boards")))))
            sources.append(str(ex.get("_task_source", "primary")))
            groups.append(str(ex.get("_task_group_id", f"primary:{ex.get('_row_index', 0)}")))
            row_indices.append(int(ex.get("_row_index", 0)))
            priors.append(float(ex.get("_difficulty_prior", 1.0)))

        enc = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            add_special_tokens=True,
        )
        out: Dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "y0": torch.stack(y0_list),
            "given_mask": torch.stack(given_mask_list),
            "given_labels": torch.stack(given_labels_list),
            "solution_labels": torch.stack(solution_labels_list),
            "puzzle_digits": torch.stack(puzzle_digits_list),
            "puzzle_str": puzzles,
            "solution_str": solutions,
            "task_source": sources,
            "task_group_id": groups,
            "task_row_index": row_indices,
            "task_difficulty_prior": torch.tensor(priors, dtype=torch.float32),
        }
        if any(t is not None for t in traj_list):
            max_t = max((t.shape[0] for t in traj_list if t is not None), default=0)
            if max_t:
                padded = torch.full((len(examples), max_t, 81), -100, dtype=torch.long)
                mask = torch.zeros((len(examples), max_t), dtype=torch.bool)
                for i, t in enumerate(traj_list):
                    if t is None:
                        continue
                    T = min(max_t, t.shape[0])
                    padded[i, :T] = t[:T]
                    mask[i, :T] = True
                out["teacher_traj_labels"] = padded
                out["teacher_traj_mask"] = mask
        return out
