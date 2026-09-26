"""Check packaged entry points using local temporary assets and mocked weights."""
from contextlib import redirect_stderr
import importlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REQUIRED_MODULES = ("torch", "yaml", "numpy", "pydantic")
MISSING_MODULES = tuple(name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None)


@unittest.skipIf(MISSING_MODULES, "Runtime dependencies unavailable: " + ", ".join(MISSING_MODULES))
class LegacyEntrypointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.utils import setup_imports

        setup_imports()
        cls.teacher_module = importlib.import_module("hrm_teacher.online_teacher_logits")
        cls.trm = importlib.import_module("models.recursive_reasoning.trm")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.arch = {
            "name": "trm@TinyRecursiveReasoningModel_ACTV1",
            "H_cycles": 2, "L_cycles": 3, "H_layers": 0, "L_layers": 2,
            "hidden_size": 16, "expansion": 2.0, "num_heads": 2,
            "pos_encodings": "rope", "halt_max_steps": 16,
            "halt_exploration_prob": 0.1, "mlp_t": True,
            "puzzle_emb_ndim": 4, "puzzle_emb_len": 8,
            "forward_dtype": "float32", "no_ACT_continue": False,
        }

    def write_config(self, arch=None):
        (self.root / "all_config.yaml").write_text(json.dumps({"arch": self.arch if arch is None else arch}))

    def fake_model(self):
        model = Mock()
        model.state_dict.return_value = {"inner.weight": None, "inner.bias": None}
        model.load_state_dict.return_value = ([], [])
        model.to.return_value = model
        model.parameters.return_value = [Mock()]
        return model

    def test_removed_audit_flag_is_rejected_before_model_loading(self):
        trainer = importlib.import_module("sudoku.train_baselines")
        argv = [
            "train_baselines", "--model_name", "unused-model",
            "--train_jsonl", "unused-train", "--val_jsonl", "unused-val",
            "--output_dir", str(self.root), "--audit_manifest", "unused.json",
        ]
        stderr = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stderr(stderr), patch(
            "backbone_compat.load_hidden_state_lm"
        ) as loader:
            with self.assertRaises(SystemExit) as error:
                trainer.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("unrecognized arguments: --audit_manifest", stderr.getvalue())
        loader.assert_not_called()

    def test_teacher_requires_local_directory_and_configuration(self):
        teacher = self.teacher_module.OnlineSudokuTeacher
        with patch.object(self.trm, "TinyRecursiveReasoningModel_ACTV1") as constructor:
            with self.assertRaisesRegex(FileNotFoundError, "local TRM checkpoint directory"):
                teacher._load_teacher(str(self.root / "missing"), "cpu")
            with self.assertRaisesRegex(FileNotFoundError, "Missing TRM teacher configuration"):
                teacher._load_teacher(str(self.root), "cpu")
            constructor.assert_not_called()

    def test_teacher_rejects_invalid_or_unsupported_configuration(self):
        teacher = self.teacher_module.OnlineSudokuTeacher
        cases = [
            ("[unterminated", "Invalid TRM teacher YAML"),
            ("[]", "arch mapping"),
            (json.dumps({"arch": {**self.arch, "name": "hrm", "mlp_t": False}}), "Unsupported Sudoku teacher architecture"),
            (json.dumps({"arch": {"mlp_t": True}}), "missing architecture fields"),
        ]
        with patch.object(self.trm, "TinyRecursiveReasoningModel_ACTV1") as constructor:
            for text, message in cases:
                with self.subTest(message=message):
                    (self.root / "all_config.yaml").write_text(text)
                    with self.assertRaisesRegex(ValueError, message):
                        teacher._load_teacher(str(self.root), "cpu")
            constructor.assert_not_called()

    def test_supported_teacher_preserves_config_weights_and_default_step(self):
        self.write_config()
        for step in (65100, 70000):
            (self.root / f"step_{step}").touch()
        # A checkpoint-local Python file must not replace the bundled implementation.
        (self.root / "trm.py").write_text("raise AssertionError('checkpoint code imported')\n")
        model = self.fake_model()
        weights = {"_orig_mod.module.model.weight": "w", "module.inner.bias": "b", "other": "x"}
        original_path = list(sys.path)
        with patch.object(self.trm, "TinyRecursiveReasoningModel_ACTV1", return_value=model) as constructor, patch.object(
            self.teacher_module.torch, "load", return_value=weights
        ) as load, redirect_stderr(io.StringIO()):
            teacher = self.teacher_module.OnlineSudokuTeacher(str(self.root), device="cpu", verbose=False)
        self.assertIs(teacher.model, model)
        self.assertEqual(sys.path, original_path)
        self.assertEqual(Path(load.call_args.args[0]).name, "step_65100")
        self.assertEqual(load.call_args.kwargs, {"map_location": "cpu"})
        constructor.assert_called_once_with({
            "batch_size": 1, "seq_len": 81, "num_puzzle_identifiers": 1, "vocab_size": 11,
            **{key: value for key, value in self.arch.items() if key != "name"},
        })
        model.load_state_dict.assert_called_once_with({"inner.weight": "w", "inner.bias": "b", "other": "x"}, strict=False)
        model.to.assert_called_once_with("cpu")
        model.eval.assert_called_once()
        model.parameters.return_value[0].requires_grad_.assert_called_once_with(False)

    def test_teacher_preserves_explicit_step_and_latest_fallback(self):
        self.write_config()
        for step in (9, 100):
            (self.root / f"step_{step}").touch()
        for requested, expected in ((9, "step_9"), (None, "step_100")):
            with self.subTest(requested=requested), patch.object(
                self.trm, "TinyRecursiveReasoningModel_ACTV1", return_value=self.fake_model()
            ), patch.object(self.teacher_module.torch, "load", return_value={}) as load, redirect_stderr(io.StringIO()):
                self.teacher_module.OnlineSudokuTeacher._load_teacher(str(self.root), "cpu", checkpoint_step=requested)
            self.assertEqual(Path(load.call_args.args[0]).name, expected)

    def test_teacher_reports_missing_weights_without_loading(self):
        self.write_config()
        with patch.object(self.trm, "TinyRecursiveReasoningModel_ACTV1", return_value=self.fake_model()), patch.object(
            self.teacher_module.torch, "load"
        ) as load:
            for requested, message in ((None, "No step_"), (17, "Checkpoint step file not found")):
                with self.subTest(requested=requested), self.assertRaisesRegex(FileNotFoundError, message):
                    self.teacher_module.OnlineSudokuTeacher._load_teacher(str(self.root), "cpu", checkpoint_step=requested)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
