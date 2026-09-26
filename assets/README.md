# External assets

Store datasets, model weights, teacher assets and run outputs outside the source
tree. The examples below describe required inputs; the repository does not bundle
these files or provide download links or a result-to-checkpoint manifest.

## Asset JSON files

For Maze FOCUS and its curation/component variants:

```json
{
  "model_name": "/absolute/path/to/base-model",
  "train_jsonl": "/absolute/path/to/maze-train-d4.jsonl",
  "val_jsonl": "/absolute/path/to/maze-dev100.jsonl",
  "teacher_jsonl": "/absolute/path/to/maze-teacher-cache.jsonl",
  "test_jsonl": "/absolute/path/to/maze-test1000.jsonl"
}
```

For Sudoku FOCUS and its curation/component variants:

```json
{
  "model_name": "/absolute/path/to/base-model",
  "train_jsonl": "/absolute/path/to/sudoku-train71407.jsonl",
  "synthetic_jsonl": "/absolute/path/to/sudoku-synthetic50000.jsonl",
  "val_jsonl": "/absolute/path/to/sudoku-dev1000.jsonl",
  "val_perm_jsonl": "/absolute/path/to/sudoku-dev1000-permuted.jsonl",
  "trm_ckpt": "/absolute/path/to/sudoku-trm-teacher",
  "test_jsonl": "/absolute/path/to/sudoku-test1000.jsonl"
}
```

`val_jsonl` and `val_perm_jsonl` are development data. The optional `test_jsonl`
entry lets the launcher reject using that same file path for training or
development; training does not read it. Final evaluation receives `--test`
separately. Path checks do not replace a puzzle-level overlap audit.

Direct, one-step and recurrent final-only baselines require `model_name`,
`train_jsonl` and `val_jsonl`, and do not use teacher assets. Supply the same
Sudoku `synthetic_jsonl` and `val_perm_jsonl` inputs when running the corresponding
paper recipe. A local base-model directory must contain the model and tokenizer
files expected by Transformers; the configured LoRA target modules must exist in
that backbone.

## Sudoku data and teacher

The supplied training recipe uses 71,407 symmetry-augmented primary records from
707 source puzzles and a separate 50,000-puzzle synthetic corpus. Augmented
records are not distinct underlying puzzles. Preserve primary-puzzle group IDs
and row ordering: the primary sampler can use the archived 101-record grouping
when explicit group metadata is absent.

The canonical JSONL row contains `puzzle` and `solution`: each is an 81-character
string, with `0` for an empty puzzle cell and digits `1`–`9` for the solution.
Optional `base_id` identifies the source puzzle. Generated rows may also contain
`clue_count`, `solve_nodes`, `solve_backtracks` and `difficulty_bin`. The reader
accepts `.jsonl` and gzip-compressed JSONL. `val_perm_jsonl` is a fixed permuted
development set, not a held-out test set.

The Sudoku teacher loader uses a local TRM checkpoint directory. Under the
supplied configuration it must contain:

```text
sudoku-trm-teacher/
  all_config.yaml
  step_65100
```

`step_65100` is the checkpoint filename without an added extension.
`all_config.yaml` must identify TRM under `arch` (`mlp_t: true` or a `name`
containing `trm`). It must supply `H_cycles`, `L_cycles`, `H_layers`, `L_layers`,
`hidden_size`, `expansion`, `num_heads`, `pos_encodings`, `halt_max_steps` and
`halt_exploration_prob` for that checkpoint. The packaged loader uses the bundled TRM
implementation; a model identifier or an HRM checkpoint is not a substitute for
these local assets. The teacher supplies training supervision only and is absent
from recurrent inference.

The Sudoku evaluation corpus contains 422,786 examples. Its first 1,000 form the
fixed development set. The paper's held-out test contains 1,000 unique problems
sampled without replacement from the disjoint 421,786-example remainder, using
seed `20260831`.

`src/_backend/tools/prepare_sudoku_locked_tail.py` constructs or verifies that
remainder. Its output is the eligible test pool, not the final 1,000-problem test
file. The exact sampled test file and index manifest are not bundled; the seed
alone does not specify the random-number implementation, input ordering or output
serialization. Use the frozen file matching the recorded SHA-256 for comparisons
with reported results. The remainder is not a training pool.

`generate_sudoku.py`, `audit_sudoku_overlap.py` and the fixed-permutation utility
provide data-preparation support. Regeneration is not guaranteed to reproduce the
exact frozen training files used in the paper.

## Maze data and teacher cache

The source split has 900 training, 100 development and 1,000 test mazes. The
packaged FOCUS training configuration expects a D4-expanded training JSONL with
7,200 rows, preserving the original split. Development and held-out files retain
100 and 1,000 rows respectively.

Every Maze JSONL row requires `sample_id`, `split`, `source`, `rating`, `question`
and `answer`. The grids are flattened 900-character strings for a 30 × 30 maze:
`#` is a wall, space is open, `S` is the start, `G` is the goal, and `o` marks the
reference path in the answer. Augmented files also retain `source_split`,
`source_index`, `source_id` and `aug_id` when available. Reference targets use the
fixed down–left–right–up canonical shortest-path convention.

The teacher JSONL is keyed by matching `sample_id`. Its supported representations
include `teacher_binary_logits` with shape `[steps, 900, 2]`,
`teacher_path_probs` with shape `[steps, 30, 30]`, or `teacher_grids` containing
reference-format grids for successive teacher steps. The default strict cache
check requires entries for every training row; entries must also contain usable
teacher outputs. The configured canonicalization policy uses teacher supervision
only where it remains aligned with the transformed target.

Maze split, D4 expansion and teacher-preparation utilities are under
`src/_backend/src/maze/`. Teacher checkpoints and caches are external assets.

## Evaluation checkpoints and file identity

State-model evaluation needs both the recurrent adapter and its trained language
model LoRA adapter. Sudoku checkpoints store the latter under `qwen_lora/`; Maze
uses `qwen_adapter/`. Direct LoRA checkpoints use `lora_adapter/`. Keep the saved
configuration and tokenizer files with the selected checkpoint. Legacy
`mvp33_*`/`mvp36_*` adapter filenames remain part of the load/save format.

Expected test cardinalities and file hashes are recorded in
`src/_backend/configs/task_defaults.json`. A hash documents an expected file; it
does not provide access to it. See the root README for evaluation and output
validation commands.
