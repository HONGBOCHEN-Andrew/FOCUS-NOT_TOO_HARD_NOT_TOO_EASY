from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

SUDOKU_CELLS = 81
MAZE_CELLS = 900


@dataclass(frozen=True)
class DirectExample:
    example_id: str
    task: str
    prompt: str
    target: str
    metadata: Mapping[str, Any]


def _first_value(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    raise KeyError(f"None of keys {keys} found in record with keys={sorted(row)}")


def _digits(text: Any) -> str:
    return "".join(ch for ch in str(text) if ch.isdigit())


def extract_sudoku(row: Mapping[str, Any]) -> Tuple[str, str]:
    puzzle = _digits(_first_value(row, ("puzzle", "question", "input", "grid")))
    solution = _digits(_first_value(row, ("solution", "answer", "target", "output")))
    if len(puzzle) != SUDOKU_CELLS or any(ch not in "0123456789" for ch in puzzle):
        raise ValueError(f"Expected 81 Sudoku puzzle digits, got {len(puzzle)}")
    if len(solution) != SUDOKU_CELLS or any(ch not in "123456789" for ch in solution):
        raise ValueError(f"Expected 81 Sudoku solution digits, got {len(solution)}")
    return puzzle, solution


def normalize_grid_text(value: Any) -> str:
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return "".join(str(ch) for row in value for ch in row)
        return "".join(str(ch) for ch in value)
    return str(value).replace("\r", "").replace("\n", "")


def extract_maze(row: Mapping[str, Any]) -> Tuple[str, str]:
    question = normalize_grid_text(_first_value(row, ("question", "puzzle", "input", "maze")))
    answer = normalize_grid_text(_first_value(row, ("answer", "solution", "target", "path")))
    if len(question) != MAZE_CELLS:
        raise ValueError(f"Expected 900 maze cells, got {len(question)}")
    if len(answer) != MAZE_CELLS:
        raise ValueError(f"Expected 900 maze answer cells, got {len(answer)}")
    return question, answer


def maze_answer_to_bits(answer: str) -> str:
    if len(answer) != MAZE_CELLS:
        raise ValueError(f"Expected 900 maze cells, got {len(answer)}")
    return "".join("1" if ch in {"o", "S", "G", "1"} else "0" for ch in answer)


def sudoku_prompt(puzzle: str) -> str:
    rows = [" ".join("." if ch == "0" else ch for ch in puzzle[r * 9 : (r + 1) * 9]) for r in range(9)]
    return (
        "Solve the 9x9 Sudoku. Digits 1-9 must appear exactly once in every row, "
        "column, and 3x3 box. The symbol . denotes an empty cell.\n\n"
        + "\n".join(rows)
        + "\n\nReturn only the completed grid as exactly 81 digits in row-major order. "
        "Do not include spaces, explanations, or code fences."
    )


def maze_prompt(question: str) -> str:
    rows = [question[r * 30 : (r + 1) * 30] for r in range(30)]
    return (
        "Find the canonical shortest path in this 30x30 maze. # is a wall, a space is "
        "an open cell, S is the start, and G is the goal. When multiple shortest paths "
        "exist, use breadth-first-search tie breaking in this neighbor order: Down, Left, "
        "Right, Up.\n\n"
        + "\n".join(rows)
        + "\n\nReturn only a 900-character binary path mask in row-major order. Use 1 for "
        "cells on the path, including S and G, and 0 for every other cell. Do not "
        "include spaces, explanations, or code fences."
    )


def direct_example(row: Mapping[str, Any], task: str, index: int) -> DirectExample:
    task = task.lower()
    example_id = str(row.get("id", row.get("sample_id", f"{task}-{index}")))
    if task == "sudoku":
        puzzle, solution = extract_sudoku(row)
        return DirectExample(example_id, task, sudoku_prompt(puzzle), solution, dict(row))
    if task == "maze":
        question, answer = extract_maze(row)
        return DirectExample(example_id, task, maze_prompt(question), maze_answer_to_bits(answer), dict(row))
    raise ValueError(f"Unknown task: {task}")


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No records found in {path}")
    return rows


def parse_canonical_output(text: str, task: str) -> Tuple[Optional[str], bool]:
    """Parse strict canonical output.

    Newlines and ordinary spacing are allowed; explanatory words, code fences, or
    extra digits/bits cause a parse failure. This prevents a permissive parser from
    becoming an unreported advantage for direct baselines.
    """
    task = task.lower()
    stripped = text.strip()
    if "```" in stripped:
        return None, True
    if task == "sudoku":
        compact = re.sub(r"[\s,;|]+", "", stripped)
        if len(compact) == SUDOKU_CELLS and set(compact) <= set("123456789"):
            return compact, False
        return None, True
    if task == "maze":
        compact = re.sub(r"[\s,;|]+", "", stripped)
        if len(compact) == MAZE_CELLS and set(compact) <= {"0", "1"}:
            return compact, False
        return None, True
    raise ValueError(f"Unknown task: {task}")


def score_prediction(raw_text: str, target: str, task: str) -> Dict[str, Any]:
    parsed, failed = parse_canonical_output(raw_text, task)
    return {
        "parsed_output": parsed,
        "parse_failure": bool(failed),
        "correct": bool(parsed == target) if parsed is not None else False,
    }
