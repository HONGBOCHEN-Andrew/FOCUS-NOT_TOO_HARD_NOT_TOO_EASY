from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset

from .maze_canonical_v5 import (
    canonical_answer_from_question,
    canonical_bfs_targets,
    transform_canonical_order,
    verify_reference_canonical,
)
from .maze_utils import (
    N_CELLS,
    apply_dihedral_to_grid_str,
    build_maze_prompt,
    build_prefix_teacher,
    flat_to_tensor_ids,
    init_y0_from_question,
    load_teacher_cache,
    path_labels_from_answer,
    read_jsonl,
    teacher_binary_logits_from_entry,
)


@dataclass
class MazeExample:
    sample_id: str
    split: str
    source: str
    rating: str
    question: str
    answer: str
    source_split: str = ''
    source_index: int = 0
    source_id: str = ''
    aug_id: int = 0


class MazeJSONLDataset(Dataset):
    """Maze JSONL dataset with safe teacher-cache handling.

    Important change vs. mvp36 alpha:
    - Missing teacher entries no longer silently become prefix teachers unless explicitly
      allowed. This prevents accidental teacher-semantics drift.
    - Collator carries teacher_available masks so KL loss can skip missing teachers.
    """
    def __init__(
        self,
        jsonl: str,
        split: str,
        teacher_jsonl: Optional[str] = None,
        train_aug: bool = False,
        seed: int = 0,
        strict_teacher_cache: bool = False,
        allow_prefix_teacher: bool = False,
        prefix_teacher_steps: int = 8,
        open_path_prior: float = 0.20,
        use_canonical_targets: bool = True,
        canonical_order: str = "DLRU",
        verify_canonical_reference: bool = False,
        canonical_relabel_answer: bool = False,
        canonical_teacher_aug0_only: bool = True,
    ):
        rows = read_jsonl(jsonl)
        self.items = [MazeExample(**r) for r in rows]
        self.split = split
        self.train_aug = bool(train_aug)
        self.rng = random.Random(seed)
        self.teacher_cache = load_teacher_cache(teacher_jsonl)
        self.teacher_jsonl = teacher_jsonl or ''
        self.strict_teacher_cache = bool(strict_teacher_cache)
        self.allow_prefix_teacher = bool(allow_prefix_teacher)
        self.prefix_teacher_steps = int(prefix_teacher_steps)
        self.open_path_prior = float(open_path_prior)
        self.use_canonical_targets = bool(use_canonical_targets)
        self.canonical_order = str(canonical_order)
        self.verify_canonical_reference = bool(verify_canonical_reference)
        self.canonical_relabel_answer = bool(canonical_relabel_answer)
        self.canonical_teacher_aug0_only = bool(canonical_teacher_aug0_only)
        self._canonical_cache: Dict[str, Dict[str, torch.Tensor]] = {}

        if self.teacher_jsonl:
            hit = sum(1 for ex in self.items if ex.sample_id in self.teacher_cache)
            print(f"[MazeJSONLDataset] teacher coverage {split}: {hit}/{len(self.items)} from {self.teacher_jsonl}")
            if self.strict_teacher_cache and hit < len(self.items):
                raise RuntimeError(
                    f"Teacher cache incomplete for {split}: {hit}/{len(self.items)}. "
                    "Rebuild the teacher cache for this exact JSONL, disable teacher KL, "
                    "or pass --strict_teacher_cache 0."
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.items[idx]
        aug_idx = self.rng.randrange(8) if self.train_aug else 0
        question = apply_dihedral_to_grid_str(ex.question, aug_idx)
        answer = apply_dihedral_to_grid_str(ex.answer, aug_idx)

        teacher_available = False
        teacher = teacher_binary_logits_from_entry(self.teacher_cache.get(ex.sample_id), aug_idx)
        if teacher is not None:
            teacher_available = True
        elif self.allow_prefix_teacher:
            # Debug-only fallback. Keep teacher_available=False so KL can ignore it unless
            # the user intentionally enables prefix-teacher training logic elsewhere.
            teacher = build_prefix_teacher(answer, steps=self.prefix_teacher_steps)
        else:
            teacher = torch.zeros((1, N_CELLS, 2), dtype=torch.float32)

        # The archived D4 corpus transforms the original reference mask.  A fixed
        # DLRU tie-break in the transformed coordinates is therefore not preserved.
        # For exact-reference training we optionally relabel every transformed maze
        # with the same canonical policy used by the unaugmented dev/test split.
        source_aug = int(getattr(ex, "aug_id", 0))
        effective_aug = source_aug if not self.train_aug else aug_idx
        effective_order = (
            self.canonical_order
            if self.canonical_relabel_answer
            else transform_canonical_order(self.canonical_order, effective_aug)
        )
        if self.canonical_relabel_answer:
            answer = canonical_answer_from_question(question, order=self.canonical_order)
            # Existing D4 teacher caches target the transformed original reference.
            # They remain aligned only for the untransformed canonical row.
            if self.canonical_teacher_aug0_only and effective_aug != 0:
                teacher_available = False
                teacher = torch.zeros((1, N_CELLS, 2), dtype=torch.float32)

        y0, masks = init_y0_from_question(question, open_path_prior=self.open_path_prior)
        labels = path_labels_from_answer(answer)
        canonical = {}
        if self.use_canonical_targets:
            cache_key = f"{effective_order}:{question}"
            canonical = self._canonical_cache.get(cache_key)
            if canonical is None:
                canonical = canonical_bfs_targets(question, order=effective_order)
                self._canonical_cache[cache_key] = canonical
            if self.verify_canonical_reference and not verify_reference_canonical(question, labels, order=effective_order):
                raise RuntimeError(
                    f"Reference path for {ex.sample_id} does not match canonical BFS order {effective_order}. "
                    "Enable canonical relabeling or use the correct transformed order."
                )
        prompt = build_maze_prompt(question)
        return {
            'sample_id': ex.sample_id,
            'question': question,
            'answer': answer,
            'prompt': prompt,
            'input_ids_raw': flat_to_tensor_ids(question),
            'path_labels': labels,
            'y0': y0,
            'teacher_logits': teacher,
            'teacher_available': bool(teacher_available),
            'aug_idx': aug_idx,
            **canonical,
            **masks,
        }


class MazeCollator:
    def __init__(self, tokenizer, max_length: int = 4096):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompts = [x['prompt'] for x in batch]
        enc = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        )
        out: Dict[str, Any] = {
            'input_ids': enc['input_ids'],
            'attention_mask': enc['attention_mask'],
            'sample_ids': [x['sample_id'] for x in batch],
            'questions': [x['question'] for x in batch],
            'answers': [x['answer'] for x in batch],
            'path_labels': torch.stack([x['path_labels'] for x in batch], dim=0),
            'y0': torch.stack([x['y0'] for x in batch], dim=0),
            'wall_mask': torch.stack([x['wall_mask'] for x in batch], dim=0),
            'start_mask': torch.stack([x['start_mask'] for x in batch], dim=0),
            'goal_mask': torch.stack([x['goal_mask'] for x in batch], dim=0),
            'open_mask': torch.stack([x['open_mask'] for x in batch], dim=0),
            'fixed_mask': torch.stack([x['fixed_mask'] for x in batch], dim=0),
            'teacher_available': torch.tensor([bool(x.get('teacher_available', False)) for x in batch], dtype=torch.bool),
        }
        max_t = max(int(x['teacher_logits'].shape[0]) for x in batch)
        teacher = torch.zeros((len(batch), max_t, N_CELLS, 2), dtype=torch.float32)
        teacher_mask = torch.zeros((len(batch), max_t), dtype=torch.bool)
        for i, x in enumerate(batch):
            t = x['teacher_logits']
            teacher[i, : t.shape[0]] = t
            if bool(x.get('teacher_available', False)):
                teacher_mask[i, : t.shape[0]] = True
        out['teacher_logits'] = teacher
        out['teacher_mask'] = teacher_mask
        if 'canonical_parent' in batch[0]:
            out['canonical_parent'] = torch.stack([x['canonical_parent'] for x in batch], dim=0)
            out['canonical_distance'] = torch.stack([x['canonical_distance'] for x in batch], dim=0)
            out['canonical_reachable'] = torch.stack([x['canonical_reachable'] for x in batch], dim=0)
            out['canonical_start_index'] = torch.stack([x['canonical_start_index'] for x in batch], dim=0)
            out['canonical_goal_index'] = torch.stack([x['canonical_goal_index'] for x in batch], dim=0)
        return out
