#!/usr/bin/env python3
"""Build and verify the eligible Sudoku test pool after the development prefix.

Supply the official 422,786-row corpus and a separate 1,000-row development
file; neither is bundled. The development file must match rows 0--999 by
puzzle and solution, even if its IDs and metadata differ. This tool creates
or verifies the remaining 421,786 rows.

The output is a candidate pool, not the paper's final 1,000-problem test set.
Use the original frozen test file or its exact selection manifest for paper
results. This tool does not reconstruct that selection.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, TextIO, Tuple


DEFAULT_OFFICIAL_N = 422_786
DEFAULT_ANALYSIS_N = 1_000


class SplitValidationError(RuntimeError):
    """Raised when the official/prefix/tail split contract is violated."""


@contextmanager
def _open_text(path: Path) -> Iterator[TextIO]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            yield handle
    else:
        with path.open("r", encoding="utf-8", newline="") as handle:
            yield handle


def _validated_row(raw: str, path: Path, line_number: int) -> Dict[str, object]:
    try:
        row = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SplitValidationError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
    if not isinstance(row, dict):
        raise SplitValidationError(f"expected a JSON object at {path}:{line_number}")
    for field in ("puzzle", "solution"):
        value = row.get(field)
        if not isinstance(value, str) or len(value) != 81 or not value.isdigit():
            raise SplitValidationError(
                f"invalid {field!r} at {path}:{line_number}; expected 81 decimal digits"
            )
    return row


def _key(row: Dict[str, object]) -> Tuple[str, str]:
    return str(row["puzzle"]), str(row["solution"])


def _update_signature(digest: "hashlib._Hash", row: Dict[str, object]) -> None:
    puzzle, solution = _key(row)
    digest.update(puzzle.encode("ascii"))
    digest.update(b"\0")
    digest.update(solution.encode("ascii"))
    digest.update(b"\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_analysis(path: Path, expected_n: int) -> tuple[list[Dict[str, object]], set[Tuple[str, str]], str]:
    rows: list[Dict[str, object]] = []
    keys: set[Tuple[str, str]] = set()
    digest = hashlib.sha256()
    with _open_text(path) as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                raise SplitValidationError(f"blank line at {path}:{line_number}")
            row = _validated_row(raw, path, line_number)
            row_key = _key(row)
            if row_key in keys:
                raise SplitValidationError(f"duplicate analysis puzzle/solution at {path}:{line_number}")
            rows.append(row)
            keys.add(row_key)
            _update_signature(digest, row)
    if len(rows) != expected_n:
        raise SplitValidationError(
            f"analysis file has {len(rows)} rows; expected exactly {expected_n}"
        )
    return rows, keys, digest.hexdigest()


def prepare_or_verify(
    official_path: Path,
    analysis_path: Path,
    tail_path: Path,
    expected_official_n: int,
    analysis_n: int,
    verify_only: bool,
    overwrite: bool,
) -> Dict[str, object]:
    if expected_official_n <= analysis_n or analysis_n <= 0:
        raise SplitValidationError("expected_official_n must be greater than analysis_n > 0")
    expected_tail_n = expected_official_n - analysis_n
    for path in (official_path, analysis_path):
        if not path.is_file():
            raise SplitValidationError(f"missing input file: {path}")
    resolved_tail = tail_path.resolve()
    if resolved_tail in {official_path.resolve(), analysis_path.resolve()}:
        raise SplitValidationError("tail output must differ from official and analysis inputs")
    if verify_only and not tail_path.is_file():
        raise SplitValidationError(f"missing tail file for verification: {tail_path}")
    if not verify_only and tail_path.exists() and not overwrite:
        raise SplitValidationError(
            f"tail already exists: {tail_path}; use --verify-only or explicit --overwrite"
        )

    analysis_rows, analysis_keys, analysis_signature = _read_analysis(analysis_path, analysis_n)
    prefix_digest = hashlib.sha256()
    tail_digest = hashlib.sha256()
    official_count = 0
    tail_count = 0
    first_tail_id = None
    last_tail_id = None
    temporary_path: Path | None = None
    output_handle: TextIO | None = None

    if not verify_only:
        tail_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{tail_path.name}.", suffix=".partial", dir=str(tail_path.parent)
        )
        os.close(fd)
        temporary_path = Path(temp_name)
        output_handle = temporary_path.open("w", encoding="utf-8", newline="\n")

    try:
        with _open_text(official_path) as official_handle:
            tail_context = _open_text(tail_path) if verify_only else None
            if tail_context is not None:
                tail_handle = tail_context.__enter__()
            else:
                tail_handle = None
            try:
                for line_number, raw in enumerate(official_handle, 1):
                    if not raw.strip():
                        raise SplitValidationError(f"blank line at {official_path}:{line_number}")
                    official_count += 1
                    if official_count > expected_official_n:
                        raise SplitValidationError(
                            f"official file has more than {expected_official_n} rows"
                        )
                    row = _validated_row(raw, official_path, line_number)
                    if official_count <= analysis_n:
                        expected = analysis_rows[official_count - 1]
                        if _key(row) != _key(expected):
                            raise SplitValidationError(
                                "analysis row does not match official prefix at one-based row "
                                f"{official_count}"
                            )
                        _update_signature(prefix_digest, row)
                        continue

                    if _key(row) in analysis_keys:
                        raise SplitValidationError(
                            "official tail reuses an analysis puzzle/solution at one-based row "
                            f"{official_count}"
                        )
                    tail_count += 1
                    first_tail_id = row.get("id") if first_tail_id is None else first_tail_id
                    last_tail_id = row.get("id")
                    _update_signature(tail_digest, row)
                    if output_handle is not None:
                        output_handle.write(raw.rstrip("\r\n") + "\n")
                    else:
                        assert tail_handle is not None
                        tail_raw = tail_handle.readline()
                        if not tail_raw:
                            raise SplitValidationError(
                                f"tail ends early after {tail_count - 1} rows; expected {expected_tail_n}"
                            )
                        tail_row = _validated_row(tail_raw, tail_path, tail_count)
                        if tail_row != row:
                            raise SplitValidationError(
                                f"tail row {tail_count} is not the corresponding official row"
                            )
                if official_count != expected_official_n:
                    raise SplitValidationError(
                        f"official file has {official_count} rows; expected {expected_official_n}"
                    )
                if tail_count != expected_tail_n:
                    raise SplitValidationError(
                        f"tail has {tail_count} rows; expected {expected_tail_n}"
                    )
                if tail_handle is not None and tail_handle.readline():
                    raise SplitValidationError(
                        f"tail has more than the expected {expected_tail_n} rows"
                    )
            finally:
                if tail_context is not None:
                    tail_context.__exit__(None, None, None)

        if output_handle is not None:
            output_handle.flush()
            os.fsync(output_handle.fileno())
            output_handle.close()
            output_handle = None
            assert temporary_path is not None
            os.replace(temporary_path, tail_path)
            temporary_path = None
    finally:
        if output_handle is not None:
            output_handle.close()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    prefix_signature = prefix_digest.hexdigest()
    if prefix_signature != analysis_signature:
        raise SplitValidationError("official prefix and analysis signatures differ")
    return {
        "status": "verified",
        "operation": "verify" if verify_only else "generate",
        "official_jsonl": str(official_path.resolve()),
        "analysis_jsonl": str(analysis_path.resolve()),
        "locked_tail_jsonl": str(tail_path.resolve()),
        "official_rows": official_count,
        "analysis_prefix_rows": analysis_n,
        "locked_tail_rows": tail_count,
        "official_prefix_zero_based_indices": [0, analysis_n - 1],
        "locked_tail_zero_based_indices": [analysis_n, expected_official_n - 1],
        "analysis_signature_sha256": analysis_signature,
        "official_prefix_signature_sha256": prefix_signature,
        "locked_tail_signature_sha256": tail_digest.hexdigest(),
        "locked_tail_file_sha256": _sha256_file(tail_path),
        "analysis_tail_puzzle_solution_overlap": 0,
        "first_locked_tail_id": first_tail_id,
        "last_locked_tail_id": last_tail_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-jsonl", type=Path, required=True)
    parser.add_argument("--analysis-jsonl", type=Path, required=True)
    parser.add_argument("--tail-jsonl", type=Path, required=True)
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--expected-official-n", type=int, default=DEFAULT_OFFICIAL_N)
    parser.add_argument("--analysis-n", type=int, default=DEFAULT_ANALYSIS_N)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.verify_only and args.overwrite:
        parser.error("--verify-only and --overwrite are mutually exclusive")

    try:
        report = prepare_or_verify(
            official_path=args.official_jsonl,
            analysis_path=args.analysis_jsonl,
            tail_path=args.tail_jsonl,
            expected_official_n=args.expected_official_n,
            analysis_n=args.analysis_n,
            verify_only=args.verify_only,
            overwrite=args.overwrite,
        )
    except SplitValidationError as exc:
        parser.exit(2, f"Sudoku split validation failed: {exc}\n")

    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(payload, end="")
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
