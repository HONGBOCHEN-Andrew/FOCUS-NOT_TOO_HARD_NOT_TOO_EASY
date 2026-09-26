from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from huggingface_hub import hf_hub_download

from .expand_maze_train_d4 import expand_rows_d4
from .maze_utils import question_to_string, write_jsonl


def resolve_csv(data_dir: Optional[str], source_repo: str, split: str) -> str:
    name = f'{split}.csv'
    if data_dir:
        p = Path(data_dir) / name
        if not p.exists():
            raise FileNotFoundError(f'Missing {p}')
        return str(p)
    return hf_hub_download(source_repo, name, repo_type='dataset')


def read_csv_rows(csv_path: str) -> List[Sequence[str]]:
    with open(csv_path, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    if len(rows) == 0:
        raise ValueError(f'No rows found in {csv_path}')
    return rows


def row_to_record(row: Sequence[str], split: str, source_index: int, source_repo: str) -> Dict[str, object]:
    if len(row) < 4:
        raise ValueError(f'Expected at least 4 columns, got {len(row)}: {row}')
    source, question, answer, rating = row[:4]
    q = question_to_string(question)
    a = question_to_string(answer)
    return {
        'sample_id': f'{split}__{source_index:04d}',
        'split': split,
        'source_split': 'train' if split in {'train', 'dev'} else 'test',
        'source_index': int(source_index),
        'source': source or source_repo,
        'rating': rating,
        'question': q,
        'answer': a,
    }


def build_protocol_rows(
    train_rows: List[Sequence[str]],
    test_rows: List[Sequence[str]],
    source_repo: str,
    dev_size: int,
    seed: int,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    n_train = len(train_rows)
    if dev_size <= 0 or dev_size >= n_train:
        raise ValueError(f'dev_size must be in [1, {n_train-1}], got {dev_size}')
    rng = random.Random(seed)
    idxs = list(range(n_train))
    rng.shuffle(idxs)
    dev_ids = set(idxs[:dev_size])

    train_out: List[Dict[str, object]] = []
    dev_out: List[Dict[str, object]] = []
    for idx, row in enumerate(train_rows):
        split = 'dev' if idx in dev_ids else 'train'
        rec = row_to_record(row, split=split, source_index=idx, source_repo=source_repo)
        if split == 'dev':
            dev_out.append(rec)
        else:
            train_out.append(rec)

    test_out = [row_to_record(row, split='test', source_index=idx, source_repo=source_repo) for idx, row in enumerate(test_rows)]
    return train_out, dev_out, test_out


def write_protocol(
    output_dir: str,
    train_rows: List[Dict[str, object]],
    dev_rows: List[Dict[str, object]],
    test_rows: List[Dict[str, object]],
    seed: int,
    dev_size: int,
    source_repo: str,
    expand_train_d4: bool,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_path = out / 'maze_train900.jsonl'
    train_d4_path = out / 'maze_train900_d4x8.jsonl'
    dev_path = out / 'maze_dev100.jsonl'
    test_path = out / 'maze_test1000.jsonl'
    write_jsonl(str(train_path), train_rows)
    train_expanded_rows: List[Dict[str, object]] = []
    if expand_train_d4:
        train_expanded_rows = expand_rows_d4(train_rows)
        write_jsonl(str(train_d4_path), train_expanded_rows)
    write_jsonl(str(dev_path), dev_rows)
    write_jsonl(str(test_path), test_rows)

    # Backwards-compatible aliases for existing tooling.
    shutil.copyfile(train_path, out / 'maze_train.jsonl')
    shutil.copyfile(dev_path, out / 'maze_dev.jsonl')
    shutil.copyfile(test_path, out / 'maze_test.jsonl')

    manifest = {
        'source_repo': source_repo,
        'seed': int(seed),
        'dev_size': int(dev_size),
        'counts': {
            'train900': len(train_rows),
            'train900_d4x8': len(train_expanded_rows),
            'dev100': len(dev_rows),
            'test1000': len(test_rows),
        },
        'files': {
            'train_raw': str(train_path.name),
            'train_expanded': str(train_d4_path.name) if expand_train_d4 else '',
            'dev': str(dev_path.name),
            'test': str(test_path.name),
            'train_alias': 'maze_train.jsonl',
            'dev_alias': 'maze_dev.jsonl',
            'test_alias': 'maze_test.jsonl',
        },
        'protocol': {
            'train': 'official train split minus held-out dev100',
            'dev': 'held-out subset of official train split for model selection',
            'test': 'official test split for final locked evaluation only',
            'train_augmentation': 'explicit D4 x8 expansion on train900 only',
            'train_runtime_d4': 'disabled by default; set D4_PROB>0 only for extra augmentation experiments',
            'eval_augmentation': 'none',
        },
    }
    with open(out / 'maze_protocol_manifest.json', 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description='Build official Maze-Hard train/dev/test JSONL files for MVP36')
    ap.add_argument('--data_dir', default='')
    ap.add_argument('--source_repo', default='sapientinc/maze-30x30-hard-1k')
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--dev_size', type=int, default=100)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--expand_train_d4', type=int, default=1)
    args = ap.parse_args()

    train_csv = resolve_csv(args.data_dir or None, args.source_repo, 'train')
    test_csv = resolve_csv(args.data_dir or None, args.source_repo, 'test')
    train_rows = read_csv_rows(train_csv)
    test_rows = read_csv_rows(test_csv)
    train_out, dev_out, test_out = build_protocol_rows(
        train_rows=train_rows,
        test_rows=test_rows,
        source_repo=args.source_repo,
        dev_size=int(args.dev_size),
        seed=int(args.seed),
    )
    write_protocol(
        args.output_dir,
        train_out,
        dev_out,
        test_out,
        args.seed,
        args.dev_size,
        args.source_repo,
        bool(args.expand_train_d4),
    )
    print(f'[mvp36] wrote train/dev/test protocol files under {args.output_dir}')
    if args.expand_train_d4:
        print(f'[mvp36] train={len(train_out)} train_d4x8={len(train_out) * 8} dev={len(dev_out)} test={len(test_out)} seed={args.seed}')
    else:
        print(f'[mvp36] train={len(train_out)} dev={len(dev_out)} test={len(test_out)} seed={args.seed}')


if __name__ == '__main__':
    main()
