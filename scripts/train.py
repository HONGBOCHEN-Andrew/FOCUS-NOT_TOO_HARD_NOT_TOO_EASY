#!/usr/bin/env python3
"""Train one task/method using the retained scientific configuration."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import load_config, training_arguments, cli_arguments, runtime_environment, resolve_baseline_run

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['sudoku', 'maze'], required=True)
    parser.add_argument('--method', default='focus')
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/main.yaml')
    parser.add_argument('--ablation-config', type=Path, default=ROOT / 'configs/ablation.yaml')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    assets = load_config(args.assets)
    if args.method in ('direct', 'one-step', 'recurrent'):
        values = resolve_baseline_run(args.task, args.method, assets, args.output, config)
        values['source_config'] = str(args.config.resolve())
        values['source_assets'] = str(args.assets.resolve())
        command = values['command']
    else:
        values = training_arguments(args.task, args.method, assets, args.output,
                                    config, load_config(args.ablation_config))
        module = 'sudoku.train' if args.task == 'sudoku' else 'maze.train'
        command = [sys.executable, '-m', module, *cli_arguments(values)]
    if args.dry_run:
        report = values if args.method in ('direct', 'one-step', 'recurrent') else {'command': command, 'arguments': values}
        print(json.dumps(report, indent=2))
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output directory must be new or empty; refusing to overwrite a run')
    args.output.mkdir(parents=True, exist_ok=True)
    # Persist the resolved recipe once; metrics are intentionally compact.
    (args.output / 'config.json').write_text(json.dumps(values, indent=2) + '\n')
    subprocess.run(command, check=True, cwd=ROOT,
                   env=runtime_environment(args.verbose or config['logging'].get('verbose', False)))

if __name__ == '__main__':
    main()
