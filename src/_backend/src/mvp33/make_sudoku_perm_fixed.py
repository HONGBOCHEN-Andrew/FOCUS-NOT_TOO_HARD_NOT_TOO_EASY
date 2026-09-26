from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Any

from .sudoku_utils import apply_digit_permutation, extract_puzzle81, extract_solution81, random_digit_permutation


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in_jsonl", required=True)
    p.add_argument("--out_jsonl", required=True)
    p.add_argument("--seed", type=int, default=12345)
    args = p.parse_args()
    rng = random.Random(args.seed)
    inp = Path(args.in_jsonl)
    outp = Path(args.out_jsonl)
    outp.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with inp.open("r", encoding="utf-8") as f, outp.open("w", encoding="utf-8") as g:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex: Dict[str, Any] = json.loads(line)
            puzzle = extract_puzzle81(ex)
            sol = extract_solution81(ex)
            mp = random_digit_permutation(rng)
            ex["puzzle"] = apply_digit_permutation(puzzle, mp)
            ex["solution"] = apply_digit_permutation(sol, mp)
            # Keep original for audit/debug.
            ex["orig_puzzle"] = puzzle
            ex["orig_solution"] = sol
            ex["fixed_digit_perm_seed"] = args.seed
            g.write(json.dumps(ex, ensure_ascii=False) + "\n")
            n += 1
    print(json.dumps({"event": "made_fixed_perm", "in": str(inp), "out": str(outp), "n": n, "seed": args.seed}, ensure_ascii=False))


if __name__ == "__main__":
    main()
