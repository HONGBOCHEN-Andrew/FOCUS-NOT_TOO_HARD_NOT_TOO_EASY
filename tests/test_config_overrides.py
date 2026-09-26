"""Regression checks for configuration resolution; never start training."""
import argparse
import ast
import copy
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import load_config, resolve_baseline_run, setup_imports


class BaselineConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / 'configs/main.yaml')
        self.assets = {key: '/external/' + key for key in
                       ('model_name', 'train_jsonl', 'val_jsonl', 'synthetic_jsonl', 'val_perm_jsonl')}

    def resolve(self, task='sudoku', method='direct'):
        return resolve_baseline_run(task, method, self.assets, '/external/output', self.config)

    def test_default_recipe_and_separate_evaluation_defaults(self):
        for task, steps, direct_batch in [('sudoku', 50000, 16), ('maze', 16000, 4)]:
            for method in ('direct', 'one-step', 'recurrent'):
                with self.subTest(task=task, method=method):
                    run = self.resolve(task, method)
                    self.assertEqual(int(run['arguments']['max_steps']), steps)
                    self.assertEqual(int(run['arguments']['eval_batch_size']), direct_batch if method == 'direct' else 2)
                    self.assertEqual(int(run['arguments']['max_eval_samples']), 0)
                    self.assertEqual(run['baseline_controls']['lora_alpha'], 32)
                    if task == 'maze' and method != 'direct':
                        self.assertEqual(run['baseline_controls']['adapter_lr'], 1e-4)
                        self.assertIn('adapter_lr', run['not_inherited_from_focus'])

    def test_changed_run_controls_reach_every_baseline(self):
        changes = dict(max_steps='7', batch_size='3', grad_accum='1', max_length='256',
                       lora_rank='4', lora_alpha='8', lora_dropout='0', bf16='0',
                       gradient_checkpointing=False, eval_steps='2', save_steps='3')
        for task in ('sudoku', 'maze'):
            self.config['tasks'][task]['train'].update(changes)
            for method in ('direct', 'one-step', 'recurrent'):
                run = self.resolve(task, method)
                for key in changes:
                    actual = run['arguments'][key]
                    if actual in ('true', 'false'):
                        actual = int(actual == 'true')
                    self.assertEqual(float(actual), float(changes[key]), (task, method, key))
                    self.assertEqual(run['control_sources'][key], f'tasks.{task}.train.{key}')

    def test_shared_then_method_overrides_accept_zero(self):
        self.config['tasks']['sudoku']['baselines'] = {
            'shared': {'eval_batch_size': 3, 'max_eval_samples': 0, 'lora_dropout': 0},
            'direct': {'eval_batch_size': 5, 'warmup_steps': 0, 'weight_decay': 0, 'lora_alpha': 0},
        }
        run = self.resolve()
        self.assertEqual(run['arguments']['eval_batch_size'], '5')
        self.assertEqual(run['arguments']['warmup_steps'], '0')
        self.assertEqual(run['arguments']['lora_alpha'], '0')
        self.assertEqual(run['control_sources']['eval_batch_size'], 'tasks.sudoku.baselines.direct.eval_batch_size')
        self.assertEqual(self.resolve(method='one-step')['arguments']['eval_batch_size'], '3')

    def test_invalid_unknown_and_inapplicable_overrides_fail(self):
        for method, overrides in [('direct', {'max_steps': 0}), ('direct', {'bf16': 'maybe'}),
                                  ('direct', {'max_step': 7}), ('direct', {'adapter_lr': 1e-4}),
                                  ('recurrent', {'lora_lr': 1e-5}), ('direct', {'lora_dropout': 1}),
                                  ('direct', {'lora_rank': 0}), ('direct', {'lora_lr': float('nan')})]:
            with self.subTest(method=method, overrides=overrides):
                self.config['tasks']['sudoku']['baselines'] = {'shared': overrides}
                with self.assertRaises(ValueError):
                    self.resolve(method=method)

    def test_sudoku_schedule_uses_resolved_budget_and_validates_overrides(self):
        self.config['tasks']['sudoku']['train']['max_steps'] = 7
        run = self.resolve(method='recurrent')
        self.assertEqual(run['arguments']['lr_knot_steps'], '0,7')
        self.config['tasks']['sudoku']['baselines'] = {'recurrent': {
            'lr_knot_steps': '0,3,7', 'adapter_lr_knots': '0,0.0001,0',
            'lora_lr_knots': '0,0.00001,0',
        }}
        self.assertEqual(self.resolve(method='recurrent')['arguments']['lr_knot_steps'], '0,3,7')
        self.config['tasks']['sudoku']['baselines']['recurrent']['lr_knot_steps'] = '0,3,8'
        with self.assertRaises(ValueError):
            self.resolve(method='recurrent')

    def test_shared_keys_are_valid_for_every_method(self):
        self.config['tasks']['sudoku']['baselines'] = {'shared': {'lora_lr': 1e-4}}
        for method in ('direct', 'one-step', 'recurrent'):
            with self.assertRaises(ValueError):
                self.resolve(method=method)
        self.config['tasks']['sudoku']['baselines'] = {'shared': {'weight_decay': 0}}
        for method in ('direct', 'one-step', 'recurrent'):
            self.assertEqual(self.resolve(method=method)['arguments']['weight_decay'], '0.0')

    def test_cli_invalid_override_does_not_create_output(self):
        self.config['tasks']['sudoku']['baselines'] = {'direct': {'max_steps': 0}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text(json.dumps(self.config))
            (root / 'assets.json').write_text(json.dumps(self.assets))
            output = root / 'run'
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/train.py'),
                                     '--task', 'sudoku', '--method', 'direct',
                                     '--config', str(root / 'config.json'), '--assets', str(root / 'assets.json'),
                                     '--output', str(output)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('max_steps must be >= 1', result.stderr)
            self.assertFalse(output.exists())

    def test_saved_config_has_same_resolution_as_dry_run(self):
        self.config['tasks']['sudoku']['baselines'] = {'direct': {'max_steps': 7}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text(json.dumps(self.config))
            (root / 'assets.json').write_text(json.dumps(self.assets))
            argv = ['--task', 'sudoku', '--method', 'direct', '--config', str(root / 'config.json'),
                    '--assets', str(root / 'assets.json'), '--output', str(root / 'run')]
            preview = subprocess.run([sys.executable, str(ROOT / 'scripts/train.py'), *argv, '--dry-run'],
                                     check=True, capture_output=True, text=True)
            expected = json.loads(preview.stdout)
            self.assertFalse((root / 'run').exists())
            spec = importlib.util.spec_from_file_location('focus_train_entry', ROOT / 'scripts/train.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with patch.object(sys, 'argv', ['train.py', *argv]), patch.object(module.subprocess, 'run') as execute:
                module.main()
            execute.assert_called_once()
            saved = json.loads((root / 'run/config.json').read_text())
            self.assertEqual(saved, expected)
            self.assertEqual(saved['arguments']['max_steps'], '7')
            self.assertIn('tasks.sudoku.baselines.direct.max_steps', saved['control_sources'].values())


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('torch', 'peft', 'transformers')),
                     'Runtime parser dependencies unavailable')
class ActualBaselineParserTests(unittest.TestCase):
    setUp = BaselineConfigTests.setUp
    resolve = BaselineConfigTests.resolve
    @staticmethod
    def parser(module, variable):
        # Execute only construction of the real parser, stopping before parse_args
        # and every operation that reads data, loads a model, or creates outputs.
        node = ast.parse(inspect.getsource(module.main)).body[0]
        statements = []
        for statement in node.body:
            if (isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call)
                    and isinstance(statement.value.func, ast.Attribute)
                    and statement.value.func.attr == 'parse_args'):
                break
            statements.append(statement)
        node.name = '_config_test_parser'
        node.body = statements + [ast.Return(ast.Name(id=variable, ctx=ast.Load()))]
        tree = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        namespace = vars(module).copy()
        exec(compile(tree, '<baseline-parser-check>', 'exec'), namespace)
        return namespace['_config_test_parser']()

    def test_default_and_custom_commands_parse_with_real_types(self):
        setup_imports()
        direct = importlib.import_module('baselines.direct_lora')
        for task in ('sudoku', 'maze'):
            state_module = importlib.import_module(f'{task}.train_baselines')
            state_parser = self.parser(state_module, 'p' if task == 'sudoku' else 'parser')
            for custom in (False, True):
                config = copy.deepcopy(self.config)
                if custom:
                    self.config['tasks'][task]['train'].update(max_steps='7', bf16='0', gradient_checkpointing=False)
                    self.config['tasks'][task]['baselines'] = {'shared': {'lora_dropout': 0, 'eval_batch_size': 3},
                                                              'direct': {'warmup_steps': 0, 'lora_alpha': 0}}
                for method in ('direct', 'one-step', 'recurrent'):
                    command = self.resolve(task, method)['command']
                    args = (direct.build_parser().parse_args(command[3:]) if method == 'direct'
                            else state_parser.parse_args(command[3:]))
                    self.assertEqual(args.max_steps, 7 if custom else (50000 if task == 'sudoku' else 16000))
                    self.assertIsInstance(args.lora_alpha, int)
                    if custom:
                        self.assertFalse(args.bf16)
                        self.assertFalse(args.gradient_checkpointing)
                    if method != 'direct':
                        state_module._validate_final_only_fast_path(args)
                self.config = config


if __name__ == '__main__':
    unittest.main()
