# FOCUS — Not Too Hard, Not Too Easy

This repository contains the Sudoku-Extreme and Maze-Hard implementations of
Frontier-Oriented Curation Using Self-trajectories (FOCUS), source-task baselines,
and component ablations. It includes training and prediction export code. Data,
base-model weights, frozen teacher assets, selected checkpoints, and the downstream
transfer-evaluation harness are not bundled.

## Code organization

```text
src/model.py                public solver classes
src/method.py               energies, frontier selection and complete-state replay
src/dataset.py              public dataset and collator classes
src/utils.py                configuration and command construction
src/_backend/src/sudoku/    Sudoku model, training, data and sampling
src/_backend/src/maze/      Maze model, training, data and decoding
src/_backend/src/baselines/ Direct LoRA and state-baseline protocols
src/_backend/common/       selection, replay, numerics and backbone utilities
src/_backend/models/       frozen teacher-model implementations
src/_backend/tools/        data preparation, prediction export and validation
configs/                   main training and ablation recipes
scripts/                   training, evaluation and reproduction entry points
assets/README.md           external asset requirements and data formats
tests/                     configuration, import and CPU model checks
```

Each task's `model.py` defines its solver, `train.py` implements FOCUS and matched
curation methods, and `train_baselines.py` implements one-step and recurrent
final-only training. Maze shares its recurrent layers through `model_core.py`.
Legacy checkpoint filenames (`mvp33_*`, `mvp36_*`), parameter keys, and selected
configuration/protocol identifiers are retained for compatibility with saved
weights and run records.

## Setup

Use Python 3.10 or newer and a CUDA-compatible PyTorch build for training.
PyTorch 2.8 or newer is required by the gradient-clipping implementation.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The CPU import, recurrent-step and checkpoint-roundtrip checks were tested with
Python 3.12 and PyTorch 2.10. They use small models without downloading a backbone;
runtime tests skip when their dependencies are unavailable. Configuration checks
also run without model dependencies because the supplied YAML files use
JSON-compatible syntax. These checks do not reproduce the reported accuracies;
GPU training and held-out accuracy have not been rerun for this release revision.

## Methods

Use the following values for `scripts/train.py --method`:

| Command name | Paper method or control | Training change |
| --- | --- | --- |
| `focus` | FOCUS | Frontier selection, complete-state replay and defect penalty. |
| `random` | Random curation | Uniform rollout-state selection using the complete Random recipe, without the FOCUS defect penalty. |
| `energy-hard` | Energy-Hard | Select high-energy rollout states without the FOCUS defect penalty. |
| `fixed-mix` | Fixed Mix | Use a fixed mixture of clean, corrupted and self-rollout states without the FOCUS defect penalty. |
| `no-penalty` | FOCUS w/o defect penalty | Keep frontier selection and complete-state replay; remove only the defect penalty. |
| `random-penalty` | Random selection within FOCUS | Replace only frontier selection with random selection; retain the defect penalty and complete-state replay. |
| `memory-reset` | Recurrent-memory reset | Keep the selected answer and FOCUS objective; reset its replay memory to the task's initial memory. |
| `direct` | Direct LoRA SFT | Train direct answer generation without the recurrent state module. |
| `one-step` | One-step State-SFT | Supervise one update from the initial explicit state. |
| `recurrent` | Recurrent final-only | Supervise the final state after repeated updates from initialization. |

`random`, `energy-hard` and `fixed-mix` compare complete curation schemes.
`no-penalty`, `random-penalty` and `memory-reset` isolate individual FOCUS
components. In particular, `random` and `random-penalty` are different experiments.

## Training

Create an external asset JSON for the task using [the asset guide](assets/README.md).
Run commands from the repository root. First inspect a resolved command:

```bash
python scripts/train.py --task maze --method focus \
  --assets /absolute/path/to/assets.maze.json \
  --output /absolute/path/to/runs/maze-focus --dry-run
```

Remove `--dry-run` to train. It resolves arguments without loading a model,
opening datasets, or creating a run, so it does not verify asset availability.
The output directory must be new or empty. The resolved configuration is saved
as `config.json`; `--verbose` includes additional diagnostic logs.

```bash
python scripts/train.py --task sudoku --method recurrent \
  --assets /absolute/path/to/assets.sudoku.json \
  --output /absolute/path/to/runs/sudoku-recurrent
```

The supplied recipes use seed 42. Sudoku uses 50,000 optimizer updates with
batch size 2 and gradient accumulation 8; Maze uses 16,000 updates with batch
size 1 and accumulation 16. Default logging and development evaluation occur
every 500 updates. Use development data to select checkpoints before held-out
evaluation.

The convenience scripts launch training only:

```bash
FOCUS_ASSETS=/absolute/path/to/assets.maze.json FOCUS_OUT=/absolute/path/to/runs/main \
  bash scripts/reproduce_main.sh maze
FOCUS_ASSETS=/absolute/path/to/assets.maze.json FOCUS_OUT=/absolute/path/to/runs/components \
  bash scripts/reproduce_ablation.sh maze
```

`reproduce_main.sh` trains one FOCUS run. `reproduce_ablation.sh` sequentially
trains `focus`, `no-penalty`, `random-penalty` and `memory-reset`. They do not
produce a complete paper table or run final test evaluation. Use the individual
training entry point for the other curation schemes and baselines.

## Configuration

`--config` selects the main configuration, and `--ablation-config` selects the
method overrides. The shipped configurations specify the reported training
budgets and task settings. Custom settings describe a new run unless they match
the corresponding paper protocol.

For `direct`, `one-step` and `recurrent`, compatible run controls are inherited
from `tasks.<task>.train`: update budget, batch size, gradient accumulation,
sequence length, evaluation/checkpoint cadence, training sample limits, LoRA
settings and precision options. State baselines also inherit `eval_batch_size`.
Direct keeps its default evaluation batch size of 16 for Sudoku and 4 for Maze.
Baseline evaluation uses all supplied development rows unless explicitly limited.
FOCUS selectors and losses are not inherited; baseline learning-rate recipes,
objectives and locked recurrence horizons remain method-specific.

An optional `baselines` block inside `tasks.<task>` overrides supported baseline
settings. For example, add this block to the Maze task in a copy of the main
configuration:

```json
{
  "baselines": {
    "shared": {"save_steps": 500},
    "direct": {"eval_batch_size": 4},
    "one-step": {},
    "recurrent": {}
  }
}
```

The `shared` block overrides inherited values, followed by the selected method's
block. Unknown or inapplicable override fields are rejected before a run is
created. `--dry-run` and the saved `config.json` expose effective baseline
arguments, their sources and the training fields that were not inherited.

## Evaluation

Evaluate a development-selected checkpoint on an external test JSONL:

```bash
python scripts/evaluate.py --task maze --method focus \
  --checkpoint /absolute/path/to/selected-checkpoint \
  --model /absolute/path/to/base-model \
  --test /absolute/path/to/maze-test1000.jsonl \
  --output /absolute/path/to/evaluation/maze-focus
```

`--dry-run` prints the command without evaluation. Default recurrent horizons
are Sudoku 128 and Maze 16; `--steps` explicitly overrides the horizon. One-step
defaults to one update. Sudoku uses argmax over digits; Maze FOCUS uses
canonical-parent decoding. Use `--method focus` for the matched curation and
FOCUS component checkpoints, which share that evaluation interface.

Use `--method one-step` or `recurrent` for their baseline checkpoints; Maze uses
threshold decoding at 0.5 for these methods. Use `--method direct` for Direct
LoRA checkpoints; it uses text decoding and does not accept `--steps`.
State-model evaluation writes `predictions.jsonl` and `summary.json`; Direct
evaluation writes its result to `metrics.json` with a runtime manifest.

The evaluator accepts a supplied dataset and therefore also supports exploratory
evaluation. A successful run alone does not establish that the fixed paper test
set was used. For the source-task test protocol:

1. Match the test file's SHA-256 to `official_test_sha256` in
   `src/_backend/configs/task_defaults.json`; each task has exactly 1,000 rows.
2. Use the development-selected checkpoint and the appropriate locked horizon
   and decoder.
3. Validate state-model output against those selected inputs, for example:

```bash
shasum -a 256 /absolute/path/to/maze-test1000.jsonl
python src/_backend/tools/validate_eval_summary.py \
  --summary /absolute/path/to/evaluation/maze-focus/summary.json \
  --expected-n 1000 --expected-k 16 --expected-decoder canonical_parent \
  --expected-eval-jsonl /absolute/path/to/maze-test1000.jsonl \
  --expected-checkpoint-dir /absolute/path/to/selected-checkpoint \
  --checkpoint-kind maze --verify-predictions
```

For Sudoku, use `--expected-k 128 --checkpoint-kind sudoku` and omit
`--expected-decoder`. One-step uses `--expected-k 1`; Maze state baselines use
`--expected-decoder threshold`. The validator checks consistency with the supplied
file and checkpoint, output cardinality, prediction records and summary metrics.
It does not establish the official test-file identity unless the hash comparison
in step 1 has also been performed, and it does not validate Direct's `metrics.json`
format. The frozen assets and result-to-checkpoint manifest are not included.

No top-level license is included in this snapshot.
