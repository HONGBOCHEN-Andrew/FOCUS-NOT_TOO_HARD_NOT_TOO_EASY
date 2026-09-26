#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Optional

from generate_unique_sudoku_v7 import canonical_eval_key, _extract_puzzle_from_row


def rows(path: str) -> Iterable[Dict[str, object]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def key_set(path: str) -> set[str]:
    out: set[str] = set()
    for row in rows(path):
        puzzle = _extract_puzzle_from_row(row)
        if puzzle:
            out.add(canonical_eval_key(puzzle))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train_jsonl", required=True)
    p.add_argument("--eval_jsonl", required=True)
    p.add_argument("--out_json", default="")
    args = p.parse_args()
    train = key_set(args.train_jsonl)
    evaluation = key_set(args.eval_jsonl)
    overlap = train & evaluation
    result = {
        "train_unique_canonical_keys": len(train),
        "eval_unique_canonical_keys": len(evaluation),
        "overlap_count": len(overlap),
        "overlap_fraction_of_eval": len(overlap) / max(len(evaluation), 1),
        "canonicalization": "D4 geometry plus first-occurrence digit normalization; does not enumerate all Sudoku row/column automorphisms",
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
