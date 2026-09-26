#!/usr/bin/env python3
"""Verify recurrent evaluation coverage, settings, and supplied asset fingerprints."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _same_path(value: object, expected: Path) -> bool:
    if not isinstance(value, str) or not value:
        return False
    return Path(value).expanduser().resolve() == expected.expanduser().resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_fingerprint(checkpoint_dir: Path, checkpoint_kind: str = "auto") -> dict[str, Any]:
    """Hash exactly the checkpoint payload class used by the evaluators.

    Optimizer-only ``trainer_state.pt`` is intentionally excluded. The selected
    Recurrent adapter, evaluator config/tokenizer files, and every LoRA adapter file
    are content-hashed and folded into a path-independent aggregate.
    """
    root = checkpoint_dir.resolve()
    if checkpoint_kind == "auto":
        checkpoint_kind = "sudoku" if any(root.glob("mvp33*_adapter.pt")) else "maze"
    if checkpoint_kind == "sudoku":
        adapter_candidates = (
            "mvp33_qtrm_exact_v7_adapter.pt", "mvp33_qtrm_exact_v5_adapter.pt",
            "mvp33_qtrm_exact_v4_adapter.pt", "mvp33_qtrm_exact_v3_adapter.pt",
            "mvp33_qtrm_exact_adapter.pt", "mvp33_qtrm_adapter.pt",
        )
        lora_dir = root / "qwen_lora"
        config_candidates: tuple[str, ...] = ()
    elif checkpoint_kind == "maze":
        adapter_candidates = (
            "mvp36_qtrm_adapter.pt", "mvp36_qtrm_cfc_v5_adapter.pt",
            "mvp36_qtrm_cfc_v4_adapter.pt",
        )
        lora_dir = root / "qwen_adapter"
        config_candidates = (
            "mvp36_qtrm_cfc_v5_config.json", "mvp36_qtrm_cfc_v4_config.json",
            "mvp36_qtrm_config.json",
        )
    else:
        raise ValueError(f"unknown checkpoint_kind: {checkpoint_kind}")

    selected_adapter = next((root / name for name in adapter_candidates if (root / name).is_file()), None)
    if selected_adapter is None:
        raise FileNotFoundError(f"no evaluator adapter payload under {root}")
    selected: set[Path] = {selected_adapter}
    selected_config = next((root / name for name in config_candidates if (root / name).is_file()), None)
    if selected_config is not None:
        selected.add(selected_config)
    if checkpoint_kind == "sudoku":
        for path in root.iterdir():
            if path.is_file() and (
                path.name.startswith("tokenizer") or path.name in {
                    "added_tokens.json", "special_tokens_map.json", "vocab.json", "merges.txt",
                }
            ):
                selected.add(path)
    if lora_dir.is_dir():
        selected.update(path for path in lora_dir.rglob("*") if path.is_file())

    records = []
    aggregate = hashlib.sha256()
    for path in sorted(selected, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        file_hash = file_sha256(path)
        size = path.stat().st_size
        records.append({"relative_path": relative, "size": size, "sha256": file_hash})
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(str(size).encode("ascii"))
        aggregate.update(b"\0")
        aggregate.update(file_hash.encode("ascii"))
        aggregate.update(b"\n")
    return {
        "kind": checkpoint_kind,
        "sha256": aggregate.hexdigest(),
        "files": records,
        "file_count": len(records),
        "total_bytes": sum(record["size"] for record in records),
    }


def _as_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1


def _validate_prediction_rows(
    path: Path,
    expected_checkpoint: Path | None,
    expected_k: int,
    expected_decoder: str,
) -> tuple[int, dict[str, float], list[str]]:
    errors: list[str] = []
    rows = 0
    row_indices: set[int] = set()
    aggregates = {
        "correct": 0.0,
        "wrong_cells": 0.0,
        "conflicts": 0.0,
        "cell_accuracy": 0.0,
        "ce": 0.0,
        "entropy": 0.0,
        "valid_path": 0.0,
        "optimal_path": 0.0,
        "path_f1": 0.0,
        "topology_violations": 0.0,
    }
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            rows += 1
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"invalid prediction JSON at row {line_number}: {exc}")
                continue
            row_index = _as_int(payload.get("row_index", -1))
            if row_index < 0 or row_index in row_indices:
                errors.append(f"invalid/duplicate row_index={payload.get('row_index')!r} at row {line_number}")
            else:
                row_indices.add(row_index)
            correct = payload.get("correct")
            if not isinstance(correct, bool):
                errors.append(f"prediction correct must be boolean at row {line_number}")
            else:
                aggregates["correct"] += int(correct)
            for field in aggregates:
                if field == "correct" or field not in payload:
                    continue
                value = payload.get(field)
                if field in {"valid_path", "optimal_path"}:
                    if not isinstance(value, bool):
                        errors.append(f"prediction {field} must be boolean at row {line_number}")
                        continue
                    aggregates[field] += int(value)
                else:
                    try:
                        numeric = float(value)
                    except (TypeError, ValueError):
                        errors.append(f"prediction {field} must be numeric at row {line_number}")
                        continue
                    if not math.isfinite(numeric):
                        errors.append(f"prediction {field} is non-finite at row {line_number}")
                    else:
                        aggregates[field] += numeric
            if _as_int(payload.get("k", -1)) != expected_k and not any("prediction k=" in x for x in errors):
                errors.append(f"prediction k={payload.get('k')!r} at row {line_number}, expected {expected_k}")
            if expected_decoder and payload.get("decoder") != expected_decoder and not any("prediction decoder=" in x for x in errors):
                errors.append(
                    f"prediction decoder={payload.get('decoder')!r} at row {line_number}, expected {expected_decoder!r}"
                )
            if expected_checkpoint is not None and not _same_path(payload.get("checkpoint"), expected_checkpoint):
                if not any("prediction checkpoint=" in x for x in errors):
                    errors.append(
                        f"prediction checkpoint={payload.get('checkpoint')!r} at row {line_number}, "
                        f"expected {str(expected_checkpoint.resolve())!r}"
                    )
    if row_indices != set(range(rows)):
        errors.append("prediction row_index values must be exactly contiguous 0..n-1")
    return rows, aggregates, errors


def _metric_matches(payload: dict[str, Any], key: str, expected: float) -> bool:
    try:
        actual = float(payload.get(key))
    except (TypeError, ValueError):
        return False
    return math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--expected-n", type=int, required=True)
    parser.add_argument("--expected-k", type=int, required=True)
    parser.add_argument("--expected-decoder", default="")
    parser.add_argument("--expected-checkpoint-dir", type=Path)
    parser.add_argument("--expected-selection-json", type=Path)
    parser.add_argument("--expected-eval-jsonl", type=Path)
    parser.add_argument("--checkpoint-kind", choices=("auto", "sudoku", "maze"), default="auto")
    parser.add_argument("--verify-predictions", action="store_true")
    args = parser.parse_args()

    payload = json.loads(args.summary.read_text(encoding="utf-8"))
    errors: list[str] = []
    if _as_int(payload.get("n", -1)) != args.expected_n:
        errors.append(f"n={payload.get('n')!r}, expected {args.expected_n}")
    if _as_int(payload.get("k", -1)) != args.expected_k:
        errors.append(f"k={payload.get('k')!r}, expected {args.expected_k}")
    if args.expected_decoder and payload.get("decoder") != args.expected_decoder:
        errors.append(
            f"decoder={payload.get('decoder')!r}, expected {args.expected_decoder!r}"
        )
    if args.expected_checkpoint_dir is not None and not _same_path(
        payload.get("checkpoint"), args.expected_checkpoint_dir
    ):
        errors.append(
            f"checkpoint={payload.get('checkpoint')!r}, expected "
            f"{str(args.expected_checkpoint_dir.resolve())!r}"
        )
    if args.expected_checkpoint_dir is not None and args.expected_checkpoint_dir.is_dir():
        try:
            expected_checkpoint_fingerprint = checkpoint_fingerprint(
                args.expected_checkpoint_dir, args.checkpoint_kind
            )["sha256"]
        except (OSError, ValueError) as exc:
            errors.append(f"cannot fingerprint checkpoint: {exc}")
        else:
            if payload.get("checkpoint_payload_fingerprint_sha256") != expected_checkpoint_fingerprint:
                errors.append(
                    "checkpoint_payload_fingerprint_sha256="
                    f"{payload.get('checkpoint_payload_fingerprint_sha256')!r}, expected "
                    f"{expected_checkpoint_fingerprint!r}"
                )
    if args.expected_eval_jsonl is not None:
        if not args.expected_eval_jsonl.is_file():
            errors.append(f"missing expected evaluation dataset: {args.expected_eval_jsonl}")
        else:
            expected_eval_hash = file_sha256(args.expected_eval_jsonl)
            if not _same_path(payload.get("eval_dataset"), args.expected_eval_jsonl):
                errors.append(
                    f"eval_dataset={payload.get('eval_dataset')!r}, expected "
                    f"{str(args.expected_eval_jsonl.resolve())!r}"
                )
            if payload.get("eval_dataset_sha256") != expected_eval_hash:
                errors.append(
                    f"eval_dataset_sha256={payload.get('eval_dataset_sha256')!r}, "
                    f"expected {expected_eval_hash!r}"
                )
    if args.expected_selection_json is not None:
        if not args.expected_selection_json.is_file():
            errors.append(f"missing expected selection JSON: {args.expected_selection_json}")
        else:
            expected_selection_hash = file_sha256(args.expected_selection_json)
            if payload.get("checkpoint_selection_sha256") != expected_selection_hash:
                errors.append(
                    f"checkpoint_selection_sha256={payload.get('checkpoint_selection_sha256')!r}, "
                    f"expected {expected_selection_hash!r}"
                )
            if not _same_path(
                payload.get("checkpoint_selection_json"), args.expected_selection_json
            ):
                errors.append(
                    f"checkpoint_selection_json={payload.get('checkpoint_selection_json')!r}, "
                    f"expected {str(args.expected_selection_json.resolve())!r}"
                )
    if args.verify_predictions:
        predictions_value = payload.get("predictions_jsonl", "")
        predictions = Path(predictions_value) if isinstance(predictions_value, str) and predictions_value else None
        if predictions is None or not predictions.is_file():
            errors.append(f"missing predictions_jsonl: {predictions}")
        else:
            expected_predictions = args.summary.resolve().parent / "predictions.jsonl"
            if predictions.resolve() != expected_predictions.resolve():
                errors.append(
                    f"predictions_jsonl={str(predictions.resolve())!r}, expected sibling "
                    f"{str(expected_predictions.resolve())!r}"
                )
            predictions_hash = file_sha256(predictions)
            if payload.get("predictions_sha256") != predictions_hash:
                errors.append(
                    f"predictions_sha256={payload.get('predictions_sha256')!r}, expected {predictions_hash!r}"
                )
            rows, aggregates, prediction_errors = _validate_prediction_rows(
                predictions,
                args.expected_checkpoint_dir,
                args.expected_k,
                args.expected_decoder,
            )
            errors.extend(prediction_errors)
            if rows != args.expected_n:
                errors.append(f"prediction rows={rows}, expected {args.expected_n}")
            if rows > 0:
                if _as_int(payload.get("correct", -1)) != int(aggregates["correct"]):
                    errors.append(
                        f"summary correct={payload.get('correct')!r}, prediction rows={int(aggregates['correct'])}"
                    )
                if not _metric_matches(payload, "accuracy", aggregates["correct"] / rows):
                    errors.append("summary accuracy does not match prediction rows")
                if args.checkpoint_kind == "maze" or "valid" in payload:
                    maze_metrics = {
                        "valid": aggregates["valid_path"],
                        "valid_rate": aggregates["valid_path"] / rows,
                        "optimal": aggregates["optimal_path"],
                        "optimal_rate": aggregates["optimal_path"] / rows,
                        "path_f1": aggregates["path_f1"] / rows,
                        "topology_violations_mean": aggregates["topology_violations"] / rows,
                    }
                    for key, expected in maze_metrics.items():
                        if not _metric_matches(payload, key, expected):
                            errors.append(f"summary {key} does not match prediction rows")
                else:
                    sudoku_metrics = {
                        "wrong_cells_mean": aggregates["wrong_cells"] / rows,
                        "conflicts_mean": aggregates["conflicts"] / rows,
                        "cell_accuracy": aggregates["cell_accuracy"] / rows,
                        "ce": aggregates["ce"] / rows,
                        "entropy": aggregates["entropy"] / rows,
                    }
                    for key, expected in sudoku_metrics.items():
                        if not _metric_matches(payload, key, expected):
                            errors.append(f"summary {key} does not match prediction rows")
    if errors:
        raise SystemExit("Invalid evaluation summary: " + "; ".join(errors))
    print(
        json.dumps(
            {
                "status": "valid",
                "summary": str(args.summary.resolve()),
                "n": args.expected_n,
                "k": args.expected_k,
                "decoder": args.expected_decoder or None,
                "eval_dataset": (
                    str(args.expected_eval_jsonl.resolve())
                    if args.expected_eval_jsonl is not None else None
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
