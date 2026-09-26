from __future__ import annotations

import argparse
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch

from .maze_utils import (
    GRID,
    N_CELLS,
    apply_dihedral_to_binary_grid,
    apply_dihedral_to_grid_str,
    apply_teacher_aug_binary_logits,
    question_to_string,
    read_jsonl,
    write_jsonl,
)


def _transform_teacher_path_probs(value: Any, aug_idx: int) -> Any:
    t = torch.tensor(value, dtype=torch.float32)
    if t.ndim == 2 and t.shape == (GRID, GRID):
        return apply_dihedral_to_binary_grid(t, aug_idx).tolist()
    if t.ndim == 3 and t.shape[-2:] == (GRID, GRID):
        return apply_dihedral_to_binary_grid(t, aug_idx).tolist()
    if t.ndim == 2 and t.shape[-1] == N_CELLS:
        return apply_dihedral_to_binary_grid(t.reshape(t.shape[0], GRID, GRID), aug_idx).reshape(t.shape[0], N_CELLS).tolist()
    raise ValueError(f'Unsupported teacher_path_probs shape: {tuple(t.shape)}')


def _transform_teacher_logits(value: Any, aug_idx: int) -> Any:
    t = torch.tensor(value, dtype=torch.float32)
    return apply_teacher_aug_binary_logits(t, aug_idx).tolist()


def _transform_grid_sequence(value: Any, aug_idx: int) -> Any:
    out = []
    for step in value:
        if isinstance(step, str):
            out.append(apply_dihedral_to_grid_str(step, aug_idx))
            continue
        if isinstance(step, list):
            out.append(apply_dihedral_to_grid_str(question_to_string(step), aug_idx))
            continue
        raise ValueError(f'Unsupported grid sequence entry type: {type(step)!r}')
    return out


def _transform_coord(coord: Sequence[int], aug_idx: int, side: int = GRID) -> List[int]:
    if len(coord) != 2:
        raise ValueError(f'Expected 2D coordinate, got {coord!r}')
    r, c = int(coord[0]), int(coord[1])
    probe = torch.zeros((side, side), dtype=torch.float32)
    probe[r, c] = 1.0
    probe = apply_dihedral_to_binary_grid(probe, aug_idx)
    new_r, new_c = torch.nonzero(probe > 0.5, as_tuple=False)[0].tolist()
    return [int(new_r), int(new_c)]


def _transform_coords(value: Any, aug_idx: int) -> Any:
    if not isinstance(value, list):
        return value
    if not value:
        return []
    if isinstance(value[0], (list, tuple)) and len(value[0]) == 2 and all(isinstance(v, (int, float)) for v in value[0]):
        return [_transform_coord(coord, aug_idx) for coord in value]
    if isinstance(value[0], list):
        return [[_transform_coord(coord, aug_idx) for coord in seq] for seq in value]
    return value


def transform_example_d4(ex: Dict[str, Any], aug_idx: int) -> Dict[str, Any]:
    out = dict(ex)
    source_id = str(ex.get('source_id') or ex.get('sample_id') or ex.get('id') or 'maze')
    out['source_id'] = source_id
    out['aug_id'] = int(aug_idx)
    out['sample_id'] = f'{source_id}__d4_{aug_idx}'

    if 'question' in out:
        out['question'] = apply_dihedral_to_grid_str(out['question'], aug_idx)
    if 'grid' in out:
        out['grid'] = apply_dihedral_to_grid_str(out['grid'], aug_idx)
    if 'answer' in out:
        out['answer'] = apply_dihedral_to_grid_str(out['answer'], aug_idx)
    if 'target' in out:
        out['target'] = apply_dihedral_to_grid_str(out['target'], aug_idx)

    if 'teacher_path_probs' in out:
        out['teacher_path_probs'] = _transform_teacher_path_probs(out['teacher_path_probs'], aug_idx)
    if 'teacher_binary_logits' in out:
        out['teacher_binary_logits'] = _transform_teacher_logits(out['teacher_binary_logits'], aug_idx)
    if 'teacher_logits' in out:
        out['teacher_logits'] = _transform_teacher_logits(out['teacher_logits'], aug_idx)
    if 'teacher_traj' in out:
        out['teacher_traj'] = _transform_grid_sequence(out['teacher_traj'], aug_idx)
    if 'teacher_grids' in out:
        out['teacher_grids'] = _transform_grid_sequence(out['teacher_grids'], aug_idx)

    for key in ('coords', 'path_coords', 'teacher_coords', 'teacher_path_coords'):
        if key in out:
            out[key] = _transform_coords(out[key], aug_idx)

    return out


def expand_rows_d4(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ex in rows:
        for aug_idx in range(8):
            out.append(transform_example_d4(ex, aug_idx))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description='Expand Maze train JSONL with explicit 8-way D4 augmentation')
    ap.add_argument('--input_jsonl', required=True)
    ap.add_argument('--output_jsonl', required=True)
    args = ap.parse_args()

    rows = read_jsonl(args.input_jsonl)
    out = expand_rows_d4(rows)
    write_jsonl(args.output_jsonl, out)
    print(f'[mvp36] wrote {len(out)} rows to {args.output_jsonl}')


if __name__ == '__main__':
    main()
