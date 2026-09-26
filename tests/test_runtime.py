"""CPU import and checkpoint smoke tests; no assets or model downloads required."""
from dataclasses import asdict
import importlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REQUIRED_MODULES = ("torch", "transformers", "peft", "numpy", "yaml", "pydantic")
MISSING_MODULES = tuple(
    name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None
)


@unittest.skipIf(MISSING_MODULES, "Runtime dependencies unavailable: " + ", ".join(MISSING_MODULES))
class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from src.utils import setup_imports

        setup_imports()
        cls.torch = torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def test_public_and_runtime_entry_points_import(self):
        for name in (
            "src.model", "src.method", "src.dataset",
            "sudoku.train", "sudoku.train_baselines",
            "maze.train", "maze.train_baselines",
            "baselines.direct_lora",
            "tools.export_sudoku_predictions", "tools.export_maze_predictions",
        ):
            with self.subTest(module=name):
                importlib.import_module(name)

    def test_shared_execution_audit_resolves_numerics(self):
        from training_performance import execution_audit

        audit = execution_audit(task="sudoku")
        policy = audit["numerical_policy"]
        self.assertEqual(Path(policy["numerics_helper_path"]).name, "training_numerics.py")
        self.assertEqual(len(policy["numerics_helper_sha256"]), 64)
        self.assertFalse(policy["silent_nonfinite_step_skip"])

    def _checkpoint_roundtrip(self, model, config_type, solver_type, inputs, filenames, output_keys):
        torch = self.torch
        model.eval()
        with torch.no_grad():
            expected = model(**inputs)
        with tempfile.TemporaryDirectory(prefix="focus-checkpoint-") as directory:
            model.save_adapter(directory)
            for filename in filenames:
                self.assertTrue((Path(directory) / filename).is_file(), filename)
            payload = torch.load(Path(directory) / filenames[0], map_location="cpu", weights_only=True)
            self.assertEqual(set(payload), {"config", "state_dict"})
            self.assertEqual(payload["config"], asdict(model.config))
            self.assertFalse(any(key.startswith("qwen.") for key in payload["state_dict"]))
            restored = solver_type(None, config_type(**payload["config"]))
            restored.load_state_dict(payload["state_dict"], strict=True)
            restored.eval()
            with torch.no_grad():
                actual = restored(**inputs)
        self.assertEqual(tuple(actual["logits"].shape), tuple(inputs["y0"].shape))
        for key in output_keys:
            self.assertTrue(torch.isfinite(actual[key]).all(), key)
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        return actual

    def test_sudoku_checkpoint_and_recurrent_step(self):
        from src.model import SudokuConfig, SudokuSolver

        torch = self.torch
        config = SudokuConfig(
            hidden_dim=8, qwen_hidden_size=8, num_heads=2, num_layers=1,
            max_cells=81, dropout=0.0, delta_init_std=0.01,
        )
        given_mask = torch.zeros((1, 81), dtype=torch.bool)
        given_mask[0, :2] = True
        given_labels = torch.zeros((1, 81), dtype=torch.long)
        given_labels[0, 1] = 1
        inputs = {
            "input_ids": torch.zeros((1, 4), dtype=torch.long),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
            "y0": torch.full((1, 81, 9), 1.0 / 9),
            "given_mask": given_mask, "given_labels": given_labels,
            "k_steps": 1, "return_hidden_history": True,
        }
        output = self._checkpoint_roundtrip(
            SudokuSolver(None, config), SudokuConfig, SudokuSolver, inputs,
            ("mvp33_qtrm_exact_v7_adapter.pt", "mvp33_qtrm_adapter.pt"),
            ("logits", "final_hidden_state", "logits_history"),
        )
        torch.testing.assert_close(output["logits"].argmax(-1)[given_mask], given_labels[given_mask])
        self.assertEqual(output["logits_history"].shape[1], 1)

    def test_maze_checkpoint_and_recurrent_step(self):
        from src.model import MazeConfig, MazeSolver

        torch = self.torch
        config = MazeConfig(
            hidden_dim=8, qwen_hidden_size=8, num_heads=2, num_layers=1,
            dropout=0.0, delta_init_std=0.01,
        )
        wall_mask = torch.zeros((1, 900), dtype=torch.bool)
        wall_mask[0, 1] = True
        start_mask = torch.zeros_like(wall_mask)
        start_mask[0, 0] = True
        goal_mask = torch.zeros_like(wall_mask)
        goal_mask[0, -1] = True
        inputs = {
            "input_ids": torch.zeros((1, 4), dtype=torch.long),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
            "y0": torch.full((1, 900, 2), 0.5),
            "wall_mask": wall_mask, "start_mask": start_mask,
            "goal_mask": goal_mask, "open_mask": ~wall_mask, "k_steps": 1,
        }
        output = self._checkpoint_roundtrip(
            MazeSolver(None, config), MazeConfig, MazeSolver, inputs,
            ("mvp36_qtrm_cfc_v5_adapter.pt", "mvp36_qtrm_adapter.pt"),
            ("logits", "final_hidden", "canonical_parent_logits", "canonical_distance_pred"),
        )
        predicted = output["logits"].argmax(-1)
        self.assertTrue((predicted[wall_mask] == 0).all())
        self.assertTrue((predicted[start_mask | goal_mask] == 1).all())
        self.assertEqual(output["logits_history"].shape[1], 1)


if __name__ == "__main__":
    unittest.main()
