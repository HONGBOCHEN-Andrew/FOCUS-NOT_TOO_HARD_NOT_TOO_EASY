# External data and model assets

Keep real assets and local path files outside the repository. Example for Maze:

```json
{
  "model_name": "/absolute/path/to/base-model",
  "train_jsonl": "/absolute/path/to/maze-train.jsonl",
  "val_jsonl": "/absolute/path/to/maze-dev.jsonl",
  "teacher_jsonl": "/absolute/path/to/maze-teacher-cache.jsonl"
}
```

For Sudoku, replace `teacher_jsonl` with `trm_ckpt` (teacher directory),
`synthetic_jsonl` and `val_perm_jsonl`. `val_jsonl` is development data, never
the held-out test. The evaluation entry point receives the test file separately.

Sudoku primary training has 71,407 augmented records from 707 source puzzles,
plus 50,000 synthetic puzzles. Source-task held-out evaluations use 1,000
instances per task. The synthetic generator and overlap audit are retained in
`src/_backend/tools/`; regenerated data is not guaranteed to be the identical
training corpus used in the paper.

Data, base model weights, frozen teacher assets and development-selected
checkpoints are not bundled. Anonymous access/download instructions and a
result-to-checkpoint manifest remain to be supplied. Do not infer artifact
availability from a filename or integrity hash.
