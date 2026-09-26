"""CPU-only packaging and configuration checks, not model accuracy tests."""
from pathlib import Path
import ast
import copy
import json
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import BACKEND, load_config, training_arguments, baseline_command, setup_imports
setup_imports()
from review_logging import compact_log

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.main = load_config(ROOT / 'configs/main.yaml')
        self.arms = load_config(ROOT / 'configs/ablation.yaml')
        self.assets = {name: '/external/' + name for name in
                       ('model_name', 'train_jsonl', 'val_jsonl', 'synthetic_jsonl',
                        'val_perm_jsonl', 'trm_ckpt', 'teacher_jsonl')}

    def args(self, task, method):
        return training_arguments(task, method, self.assets, '/external/output', self.main, self.arms)

    def test_training_budgets(self):
        for task, steps, batch, accum in [('sudoku', 50000, 2, 8), ('maze', 16000, 1, 16)]:
            values = self.args(task, 'focus')
            self.assertEqual(int(values['max_steps']), steps)
            self.assertEqual(int(values['batch_size']), batch)
            self.assertEqual(int(values['grad_accum']), accum)

    def test_selector_changes_only_selector(self):
        for task in ('sudoku', 'maze'):
            full, random = self.args(task, 'focus'), self.args(task, 'random-penalty')
            self.assertEqual({k for k in full if full[k] != random[k]}, {'focus_selector'})

    def test_reset_changes_only_memory(self):
        for task in ('sudoku', 'maze'):
            full, reset = self.args(task, 'focus'), self.args(task, 'memory-reset')
            self.assertEqual({k for k in full if full[k] != reset[k]}, {'replay_memory_mode'})

    def test_random_is_not_random_with_penalty(self):
        values = self.args('sudoku', 'random')
        self.assertEqual(values['frontier_use_contraction_loss'], '0')
        self.assertEqual(self.args('sudoku', 'random-penalty')['frontier_use_contraction_loss'], '1')

    def test_sudoku_penalty_ablation(self):
        values = self.args('sudoku', 'no-penalty')
        self.assertEqual(values['curator_mode'], 'cfc')
        self.assertEqual(values['frontier_use_contraction_loss'], '0')

    def test_no_training_test_leakage(self):
        self.assets['test_jsonl'] = self.assets['val_jsonl']
        with self.assertRaises(ValueError):
            self.args('maze', 'focus')

    def test_baseline_modules_resolve(self):
        for task in ('sudoku', 'maze'):
            for method in ('direct', 'one-step', 'recurrent'):
                command = baseline_command(task, method, self.assets, '/external/output', self.main)
                module = command[command.index('-m') + 1]
                self.assertTrue((BACKEND / 'src' / Path(*module.split('.'))).with_suffix('.py').is_file())

    def test_config_arguments_exist_in_trainers(self):
        for task, module in [('sudoku', 'mvp33/train_qtrm_sudoku_full_cfc_v3.py'),
                             ('maze', 'mvp36/train_qtrm_maze_full_cfc_v3.py')]:
            tree = ast.parse((BACKEND / 'src' / module).read_text())
            flags = {arg.value[2:] for node in ast.walk(tree)
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                     and node.func.attr == 'add_argument' for arg in node.args
                     if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith('--')}
            for method in self.arms['methods']:
                self.assertFalse(set(self.args(task, method)) - flags)

    def test_public_exports_exist(self):
        modules = {}
        for path in (BACKEND / 'src').rglob('*.py'):
            tree = ast.parse(path.read_text())
            name = '.'.join(path.relative_to(BACKEND / 'src').with_suffix('').parts)
            modules[name] = {node.name for node in tree.body
                             if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        for path in (ROOT / 'src').glob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module in modules:
                    for alias in node.names:
                        self.assertIn(alias.name, modules[node.module])

    def test_held_out_cardinality(self):
        values = load_config(BACKEND / 'configs/task_defaults.json')
        self.assertEqual(values['sudoku']['official_test_n'], 1000)
        self.assertEqual(values['maze']['official_test_n'], 1000)

    def test_log_does_not_modify_payload(self):
        value = {'step': 8, 'loss': 1.2, 'eval_k16_exact': .9, 'input_trace_sha256': 'private-debug'}
        before = copy.deepcopy(value)
        result = compact_log(value)
        self.assertEqual(value, before)
        self.assertEqual(set(result), {'step', 'loss', 'eval_k16_exact'})

    def test_python_syntax(self):
        for path in ROOT.rglob('*.py'):
            ast.parse(path.read_text(), filename=str(path))

    def test_shell_syntax(self):
        for path in (ROOT / 'scripts').glob('*.sh'):
            subprocess.run(['bash', '-n', str(path)], check=True)

if __name__ == '__main__':
    unittest.main()
