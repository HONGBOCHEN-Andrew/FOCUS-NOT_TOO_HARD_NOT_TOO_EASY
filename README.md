# FOCUS — anonymous code

Minimal source snapshot for inspecting FOCUS and running source-task experiments.
No datasets, model weights, Git history or cluster configuration are bundled.

```text
src/model.py       LLM-conditioned recurrent models
src/method.py      energies, candidate selection and replay
src/dataset.py     task data loading and collation
src/utils.py       configuration and command construction
configs/           main and ablation recipes
scripts/           training, evaluation and reproduction entry points
assets/README.md   required external assets
```

`src/_backend/` contains the single shared implementation and checkpoint
compatibility modules. These are real training/evaluation code, not placeholders.
Original parameter names are retained so saved checkpoints remain loadable.

## Setup

Use Python 3.10/3.11 and install a CUDA-compatible PyTorch build. Then:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The packaged configurations use JSON-compatible YAML so CPU entry-point tests
do not require PyYAML. Ordinary YAML is also supported when PyYAML is installed.
GPU execution has not been validated for this packaging revision.

## Training

Create an external asset JSON as described in `assets/README.md`.

```bash
python scripts/train.py --task maze --method focus \
  --assets /absolute/path/to/assets.maze.json --output /absolute/path/to/runs/focus
```

Add `--dry-run` to inspect the resolved command without loading a model or
writing a run. Methods: `focus`, `random`, `energy-hard`, `fixed-mix`,
`no-penalty`, `random-penalty`, `memory-reset`, `direct`, `one-step`, `recurrent`.
The same trainer supports the FOCUS component ablations; they are not separate
copies of the implementation.

```bash
FOCUS_ASSETS=/absolute/path/to/assets.maze.json FOCUS_OUT=/absolute/path/to/runs/main \
  bash scripts/reproduce_main.sh maze
FOCUS_ASSETS=/absolute/path/to/assets.maze.json FOCUS_OUT=/absolute/path/to/runs/ablations \
  bash scripts/reproduce_ablation.sh maze
```

The ablation script runs sequentially and trains fresh runs; executing it is
not a lightweight smoke test. Sudoku uses 50,000 updates; Maze uses 16,000.

## Evaluation

After development-only checkpoint selection:

```bash
python scripts/evaluate.py --task maze --checkpoint /absolute/path/to/checkpoint \
  --model /absolute/path/to/base-model --test /absolute/path/to/test1000.jsonl \
  --output /absolute/path/to/evaluation
```

The evaluator writes predictions and a summary. Default FOCUS horizons are
Sudoku 128 and Maze 16; the Maze FOCUS evaluator uses canonical-parent decoding.
Use `--method direct`, `--method one-step` or `--method recurrent` for the
corresponding baseline interface. One-step defaults to one update; Direct
uses text decoding without a recurrent horizon. Maze state baselines use
their original threshold decoder, not the FOCUS canonical decoder.

## Logging and scope

Default training output keeps loss, learning rates and development solve rates
every 500 updates. Resolved configuration and initialization evidence are
saved once. Safety checks and checkpoint-selection rules remain active.
`--verbose` restores diagnostic log fields without changing the objective.

This is a **source-task code artifact**, not a complete numerical replication
package. Exact data, teacher assets and selected checkpoints are still needed.
The downstream evaluation harness is not included. No GPU accuracy result was
reproduced during packaging. A static or unit-test pass is not a paper-result
replication.

The supplied repository has no top-level license. Confirm redistribution rights
and preserve third-party attribution before public release. A private repository
under a personal account is not itself an anonymous reviewer link.
