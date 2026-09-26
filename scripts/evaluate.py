#!/usr/bin/env python3
"""Evaluate a development-selected checkpoint on a separate test file."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import BACKEND, cli_arguments, runtime_environment

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['sudoku', 'maze'], required=True)
    parser.add_argument('--method', choices=['focus', 'direct', 'one-step', 'recurrent'], default='focus')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    k = args.steps if args.steps is not None else (1 if args.method == 'one-step' else (128 if args.task == 'sudoku' else 16))
    if k < 0:
        raise ValueError('Evaluation steps must be nonnegative')
    values = {'checkpoint_dir': args.checkpoint, 'model_name': args.model, 'eval_jsonl': args.test,
              'output_jsonl': args.output / 'predictions.jsonl',
              'summary_json': args.output / 'summary.json', 'k': k}
    if args.task == 'maze':
        values['decoder'] = 'canonical_parent'
        if args.method in ('one-step', 'recurrent'):
            values['decoder'] = 'threshold'
            values['decode_threshold'] = 0.5
    command = [sys.executable, str(BACKEND / 'tools' / f'export_{args.task}_predictions.py'),
               *cli_arguments(values)]
    if args.method == 'direct':
        if args.steps is not None:
            raise ValueError('Direct prediction has no recurrent steps')
        values = {'task': args.task, 'model_name': args.model, 'adapter_dir': args.checkpoint,
                  'eval_jsonl': args.test, 'output_dir': args.output,
                  'max_length': 512 if args.task == 'sudoku' else 4096,
                  'eval_batch_size': 16 if args.task == 'sudoku' else 4}
        command = [sys.executable, '-m', 'table2_baselines.direct_lora', 'eval', *cli_arguments(values)]
    if args.dry_run:
        print(json.dumps({'command': command}, indent=2))
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Evaluation output must be new or empty')
    subprocess.run(command, check=True, cwd=ROOT, env=runtime_environment(args.verbose))

if __name__ == '__main__':
    main()
