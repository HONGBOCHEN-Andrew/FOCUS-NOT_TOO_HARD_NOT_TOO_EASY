#!/usr/bin/env python3
"""Generate independent uniquely-solvable Sudoku contexts for CFC-V7.

The generator is intentionally offline.  It uses an exact solver only to verify
uniqueness and to record a weak difficulty prior; the trained model never calls this
solver at inference.  Each accepted row is an independent task group.  Online digit,
row/column, band/stack and transpose augmentation is performed by the training
collator, so this tool does not inflate row count with static symmetries.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ALL = (1 << 9) - 1


@dataclass
class SolveStats:
    nodes: int = 0
    backtracks: int = 0


def bit_to_digit(bit: int) -> int:
    return bit.bit_length()


def init_masks(board: List[int]):
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    for index, digit in enumerate(board):
        if digit == 0:
            continue
        row, col = divmod(index, 9)
        box = (row // 3) * 3 + col // 3
        bit = 1 << (digit - 1)
        if (rows[row] | cols[col] | boxes[box]) & bit:
            return None
        rows[row] |= bit; cols[col] |= bit; boxes[box] |= bit
    return rows, cols, boxes


def candidate_mask(index: int, rows, cols, boxes) -> int:
    row, col = divmod(index, 9)
    box = (row // 3) * 3 + col // 3
    return ALL & ~(rows[row] | cols[col] | boxes[box])


def choose_mrv(board, rows, cols, boxes, rng: Optional[random.Random] = None):
    best_count, best = 10, []
    for index, digit in enumerate(board):
        if digit:
            continue
        mask = candidate_mask(index, rows, cols, boxes)
        count = mask.bit_count()
        if count == 0:
            return index, 0
        if count < best_count:
            best_count, best = count, [(index, mask)]
        elif count == best_count:
            best.append((index, mask))
    if not best:
        return -1, 0
    return rng.choice(best) if rng is not None else best[0]


def solve_count(board: List[int], limit: int = 2, stats: Optional[SolveStats] = None) -> Tuple[int, Optional[List[int]]]:
    masks = init_masks(board)
    if masks is None:
        return 0, None
    rows, cols, boxes = masks
    count, first = 0, None

    def dfs() -> None:
        nonlocal count, first
        if count >= limit:
            return
        if stats is not None:
            stats.nodes += 1
        index, mask = choose_mrv(board, rows, cols, boxes)
        if index == -1:
            count += 1
            if first is None:
                first = board.copy()
            return
        if mask == 0:
            if stats is not None:
                stats.backtracks += 1
            return
        row, col = divmod(index, 9)
        box = (row // 3) * 3 + col // 3
        before = count
        while mask and count < limit:
            bit = mask & -mask
            mask -= bit
            board[index] = bit_to_digit(bit)
            rows[row] |= bit; cols[col] |= bit; boxes[box] |= bit
            dfs()
            rows[row] ^= bit; cols[col] ^= bit; boxes[box] ^= bit
            board[index] = 0
        if stats is not None and count == before:
            stats.backtracks += 1

    dfs()
    return count, first


def random_solution(rng: random.Random) -> List[int]:
    board = [0] * 81
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9

    def dfs() -> bool:
        index, mask = choose_mrv(board, rows, cols, boxes, rng)
        if index == -1:
            return True
        bits = []
        while mask:
            bit = mask & -mask
            mask -= bit
            bits.append(bit)
        rng.shuffle(bits)
        row, col = divmod(index, 9)
        box = (row // 3) * 3 + col // 3
        for bit in bits:
            board[index] = bit_to_digit(bit)
            rows[row] |= bit; cols[col] |= bit; boxes[box] |= bit
            if dfs():
                return True
            rows[row] ^= bit; cols[col] ^= bit; boxes[box] ^= bit
            board[index] = 0
        return False

    if not dfs():
        raise RuntimeError("Could not generate a full grid")
    return board


def carve_unique(solution: List[int], target_clues: int, rng: random.Random) -> List[int]:
    puzzle = solution.copy()
    order = list(range(81))
    clues = 81
    for _pass in range(4):
        rng.shuffle(order)
        changed = False
        for index in order:
            if clues <= target_clues:
                return puzzle
            if puzzle[index] == 0:
                continue
            old = puzzle[index]
            puzzle[index] = 0
            solutions, _ = solve_count(puzzle.copy(), limit=2)
            if solutions == 1:
                clues -= 1
                changed = True
            else:
                puzzle[index] = old
        if not changed:
            break
    return puzzle


def encode(board: List[int]) -> str:
    return "".join(str(value) for value in board)


def difficulty_bin(nodes: int, backtracks: int) -> str:
    score = math.log1p(max(nodes, 0)) + 0.75 * math.log1p(max(backtracks, 0))
    if score < 5.0:
        return "easy"
    if score < 7.5:
        return "medium"
    return "hard"



def _digit_normalize(puzzle81: str) -> str:
    mapping: Dict[str, str] = {}
    nxt = 1
    out: List[str] = []
    for ch in puzzle81:
        if ch == "0":
            out.append("0")
            continue
        if ch not in mapping:
            mapping[ch] = str(nxt)
            nxt += 1
        out.append(mapping[ch])
    return "".join(out)


def _grid_transform(puzzle81: str, rotation: int, reflect: bool) -> str:
    grid = [list(puzzle81[r * 9:(r + 1) * 9]) for r in range(9)]
    if reflect:
        grid = [list(reversed(row)) for row in grid]
    for _ in range(rotation % 4):
        grid = [list(row) for row in zip(*grid[::-1])]
    return "".join("".join(row) for row in grid)


def canonical_eval_key(puzzle81: str) -> str:
    """Best-effort decontamination under D4 geometry and digit renaming."""
    return min(
        _digit_normalize(_grid_transform(puzzle81, rotation, reflect))
        for reflect in (False, True)
        for rotation in range(4)
    )


def _extract_puzzle_from_row(row: Dict[str, object]) -> Optional[str]:
    for key in ("puzzle", "question", "input", "grid", "input_grid"):
        value = row.get(key)
        if isinstance(value, str):
            digits = "".join(ch for ch in value if ch.isdigit())
            if len(digits) >= 81:
                return digits[:81]
        if isinstance(value, list):
            flat: List[str] = []
            try:
                for item in value:
                    if isinstance(item, list):
                        flat.extend(str(int(x)) for x in item)
                    else:
                        flat.append(str(int(item)))
                digits = "".join(flat)
                if len(digits) == 81:
                    return digits
            except Exception:
                pass
    return None


def load_exclusion_keys(paths: List[str]) -> set[str]:
    keys: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                puzzle = _extract_puzzle_from_row(row)
                if puzzle and len(puzzle) == 81:
                    keys.add(canonical_eval_key(puzzle))
    return keys


def one_attempt(payload: Tuple[int, int, int]) -> Optional[Dict[str, object]]:
    attempt, seed, target_clues = payload
    rng = random.Random(seed + attempt * 1000003)
    solution = random_solution(rng)
    puzzle = carve_unique(solution, target_clues, rng)
    clue_count = sum(value != 0 for value in puzzle)
    if clue_count > target_clues + 1:
        return None
    stats = SolveStats()
    count, solved = solve_count(puzzle.copy(), limit=2, stats=stats)
    if count != 1 or solved != solution:
        return None
    return {
        "puzzle": encode(puzzle),
        "solution": encode(solution),
        "clue_count": clue_count,
        "solve_nodes": stats.nodes,
        "solve_backtracks": stats.backtracks,
        "difficulty_bin": difficulty_bin(stats.nodes, stats.backtracks),
        "generator_version": "cfc_v7_unique_v1",
    }


def load_reference_clue_values(path: str, clues_min: int, clues_max: int) -> List[int]:
    """Extract an empirical clue-count distribution from training data only."""
    if not path:
        return []
    values: List[int] = []
    seen = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            raw = None
            for key in ("puzzle", "puzzle81", "input", "question", "grid"):
                if key in row and row[key] is not None:
                    raw = str(row[key])
                    break
            if raw is None:
                continue
            digits = "".join(ch for ch in raw if ch.isdigit())
            if len(digits) < 81:
                continue
            puzzle = digits[:81]
            if puzzle in seen:
                continue
            seen.add(puzzle)
            count = sum(ch in "123456789" for ch in puzzle)
            if clues_min <= count <= clues_max:
                values.append(count)
    return values


def payloads(max_attempts: int, seed: int, clue_values: List[int]) -> Iterable[Tuple[int, int, int]]:
    for attempt in range(max_attempts):
        yield attempt, seed, clue_values[attempt % len(clue_values)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument("--num_puzzles", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--clues_min", type=int, default=22)
    parser.add_argument("--clues_max", type=int, default=27)
    parser.add_argument("--reference_jsonl", default="", help="Optional training-only JSONL used to match the clue-count distribution")
    parser.add_argument("--min_solve_nodes", type=int, default=0)
    parser.add_argument("--max_solve_nodes", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max_attempts", type=int, default=1000000)
    parser.add_argument("--exclude_jsonl", action="append", default=[],
                        help="Evaluation JSONL to exclude under D4 + digit-normalized puzzle hashing; may be repeated.")
    args = parser.parse_args()
    if not (17 <= args.clues_min <= args.clues_max <= 40):
        raise ValueError("Require 17 <= clues_min <= clues_max <= 40")

    exclusion_keys = load_exclusion_keys(list(args.exclude_jsonl))
    output = Path(args.out_jsonl)
    output.parent.mkdir(parents=True, exist_ok=True)
    clue_values = load_reference_clue_values(args.reference_jsonl, args.clues_min, args.clues_max)
    clue_source = "reference_jsonl" if clue_values else "uniform_range"
    if not clue_values:
        clue_values = list(range(args.clues_min, args.clues_max + 1))
    random.Random(args.seed + 17).shuffle(clue_values)
    seen = set()
    seen_canonical = set()
    counts_by_clue = {value: 0 for value in clue_values}
    counts_by_bin = {"easy": 0, "medium": 0, "hard": 0}
    accepted = 0

    iterator = payloads(args.max_attempts, args.seed, clue_values)
    pool = None
    if args.workers > 1:
        pool = mp.Pool(processes=args.workers)
        results = pool.imap_unordered(one_attempt, iterator, chunksize=8)
    else:
        results = map(one_attempt, iterator)

    try:
        with output.open("w", encoding="utf-8") as handle:
            for row in results:
                if row is None:
                    continue
                nodes = int(row["solve_nodes"])
                if nodes < args.min_solve_nodes:
                    continue
                if args.max_solve_nodes > 0 and nodes > args.max_solve_nodes:
                    continue
                key = str(row["puzzle"])
                canonical_key = canonical_eval_key(key)
                if canonical_key in exclusion_keys:
                    continue
                if key in seen or canonical_key in seen_canonical:
                    continue
                seen.add(key)
                seen_canonical.add(canonical_key)
                row["base_id"] = f"cfcv7-{accepted:07d}"
                row["source"] = "generated_unique_sudoku_cfc_v7"
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                accepted += 1
                counts_by_clue[int(row["clue_count"])] = counts_by_clue.get(int(row["clue_count"]), 0) + 1
                counts_by_bin[str(row["difficulty_bin"])] += 1
                if accepted % 100 == 0 or accepted == args.num_puzzles:
                    print(json.dumps({
                        "accepted": accepted,
                        "target": args.num_puzzles,
                        "clue_counts": counts_by_clue,
                        "difficulty_bins": counts_by_bin,
                    }), flush=True)
                if accepted >= args.num_puzzles:
                    break
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()

    if accepted < args.num_puzzles:
        raise RuntimeError(f"Generated only {accepted}/{args.num_puzzles} tasks")
    metadata = {
        "generator": "generate_unique_sudoku_v7.py",
        "arguments": vars(args),
        "accepted": accepted,
        "clue_counts": counts_by_clue,
        "difficulty_bins": counts_by_bin,
        "solver_use": "offline uniqueness verification and metadata only",
        "clue_distribution_source": clue_source,
        "reference_jsonl": args.reference_jsonl,
        "excluded_evaluation_files": list(args.exclude_jsonl),
        "excluded_canonical_keys": len(exclusion_keys),
        "generated_canonical_keys": len(seen_canonical),
        "within_generated_deduplication": "exact puzzle plus D4/digit-normalized canonical key",
    }
    output.with_suffix(output.suffix + ".meta.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
