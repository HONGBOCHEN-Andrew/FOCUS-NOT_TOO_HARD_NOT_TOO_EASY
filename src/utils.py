"""Configuration and entry-point utilities; no model or optimizer side effects."""
from pathlib import Path
import json
import math
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / 'src' / '_backend'

def setup_imports():
    for path in reversed([BACKEND / 'common', BACKEND / 'src', BACKEND, BACKEND / 'tools']):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

def load_config(path):
    text = Path(path).read_text(encoding='utf-8')
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml
        result = yaml.safe_load(text)
        if not isinstance(result, dict):
            raise ValueError('Configuration must be a mapping')
        return result

def cli_arguments(values):
    arguments = []
    for name, value in values.items():
        if value is None:
            continue
        arguments.extend(['--' + name, str(int(value) if isinstance(value, bool) else value)])
    return arguments

def training_arguments(task, method, assets, output, main, ablations):
    if task not in main['tasks']:
        raise ValueError(f'Unknown task: {task}')
    if method not in ablations['methods']:
        raise ValueError(f'Unknown method: {method}')
    values = dict(main['tasks'][task]['train'])
    values.update(ablations['methods'][method])
    required = ['model_name', 'train_jsonl', 'val_jsonl']
    required += ['synthetic_jsonl', 'val_perm_jsonl', 'trm_ckpt'] if task == 'sudoku' else ['teacher_jsonl']
    for name in required:
        if not assets.get(name):
            raise ValueError(f'Missing asset: {name}')
        values[name] = assets[name]
    for name in ('train_jsonl', 'val_jsonl'):
        if assets.get('test_jsonl') and Path(assets[name]).resolve() == Path(assets['test_jsonl']).resolve():
            raise ValueError(f'{name} must not be the held-out test file')
    if Path(assets['train_jsonl']).resolve() == Path(assets['val_jsonl']).resolve():
        raise ValueError('Training and development files must differ')
    values['output_dir'] = str(output)
    values['seed'] = main['seed']
    values['logging_steps'] = main['logging']['every_updates']
    if task == 'sudoku':
        policies = {'cfc': ('cfc', '1'), 'random': ('random_trajectory', '0'),
                    'energy_hard': ('energy_hard', '0'), 'fixed': ('fixed_mixture', '0'),
                    'frontier_only': ('cfc', '0')}
        values['curator_mode'], values['frontier_use_contraction_loss'] = policies[values['matched_variant']]
    return values

def runtime_environment(verbose=False):
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(map(str, [BACKEND / 'common', BACKEND / 'src', BACKEND, BACKEND / 'tools']))
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env['FOCUS_VERBOSE'] = '1' if verbose else '0'
    return env

_BASELINE_METHODS = ('direct', 'one-step', 'recurrent')
_SHARED_RUN_KEYS = {
    'max_steps', 'batch_size', 'grad_accum', 'max_length', 'max_train_samples',
    'eval_steps', 'save_steps', 'lora_rank', 'lora_alpha', 'lora_dropout',
    'lora_target_modules', 'bf16', 'gradient_checkpointing',
}
_POSITIVE_INTS = {'max_steps', 'batch_size', 'grad_accum', 'max_length',
                  'eval_steps', 'save_steps', 'logging_steps', 'eval_batch_size',
                  'lora_rank', 'max_new_tokens_sudoku', 'max_new_tokens_maze'}
_NONNEGATIVE_INTS = {'max_train_samples', 'max_synthetic_samples', 'max_eval_samples',
                     'warmup_steps', 'seed', 'expected_train_rows', 'expected_dev_rows',
                     'min_train_rows', 'lora_alpha'}
_BOOL_KEYS = {'bf16', 'gradient_checkpointing', 'require_protocol_check', 'trust_remote_code'}
_FLOAT_KEYS = {'lora_dropout', 'lora_lr', 'adapter_lr', 'weight_decay',
               'max_grad_norm', 'adapter_max_grad_norm', 'lora_max_grad_norm'}
_SCHEDULE_KEYS = {'lr_knot_steps', 'adapter_lr_knots', 'lora_lr_knots'}


def _baseline_value(name, value):
    """Normalize configuration before any output directory or model is created."""
    if name in _BOOL_KEYS:
        if isinstance(value, bool):
            return int(value)
        if str(value).lower() in ('0', 'false', '1', 'true'):
            return int(str(value).lower() in ('1', 'true'))
        raise ValueError(f'{name} must be true/false or 1/0')
    if name in _POSITIVE_INTS | _NONNEGATIVE_INTS:
        try:
            number = int(str(value))
        except (ValueError, TypeError):
            raise ValueError(f'{name} must be an integer') from None
        minimum = 1 if name in _POSITIVE_INTS else 0
        if number < minimum:
            raise ValueError(f'{name} must be >= {minimum}')
        return number
    if name in _FLOAT_KEYS:
        try:
            number = float(value)
        except (ValueError, TypeError):
            raise ValueError(f'{name} must be a finite nonnegative number') from None
        if not math.isfinite(number) or number < 0 or (name == 'lora_dropout' and number >= 1):
            raise ValueError(f'Invalid {name}: {value!r}')
        return number
    if name in _SCHEDULE_KEYS or name == 'lora_target_modules':
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{name} must be a nonempty comma-separated string')
        return value
    raise ValueError(f'Unsupported baseline setting: {name}')


def _baseline_method_defaults(task, method):
    if method == 'direct':
        return {'lora_lr': 1e-5, 'weight_decay': 0.01, 'warmup_steps': 500,
                'max_grad_norm': 0.5, 'trust_remote_code': 1,
                'max_new_tokens_' + task: 128 if task == 'sudoku' else 1100}
    values = {'weight_decay': 0.01, 'adapter_max_grad_norm': 2.0 if task == 'sudoku' else 1.0,
              'lora_max_grad_norm': 0.5 if task == 'sudoku' else 1.0}
    if task == 'maze':
        values.update(adapter_lr=1e-4, lora_lr=5e-6, warmup_steps=200,
                      require_protocol_check=1, expected_train_rows=7200,
                      expected_dev_rows=100, min_train_rows=7000)
    return values


def _baseline_allowed_keys(task, method):
    keys = _SHARED_RUN_KEYS | {'eval_batch_size', 'max_eval_samples', 'logging_steps', 'seed'}
    if task == 'sudoku':
        keys |= {'max_synthetic_samples'}
        if method != 'direct':
            keys |= _SCHEDULE_KEYS
    return keys | _baseline_method_defaults(task, method).keys()


def resolve_baseline_run(task, method, assets, output, main):
    """Resolve shared run controls and explicit tasks.<task>.baselines overrides.

    FOCUS objectives, model settings, and learning rates are not inherited.
    Direct evaluation batch sizes and baseline evaluation limits keep their
    separate defaults unless a baseline block overrides them.
    """
    import argparse
    setup_imports()
    from baselines.state_commands import build_state_command
    if method not in _BASELINE_METHODS or task not in main.get('tasks', {}):
        raise ValueError(f'Unknown baseline task/method: {task}/{method}')
    variants = {'direct': 'direct_lora_sft', 'one-step': 'one_step_state_sft',
                'recurrent': 'recurrent_final_only'}
    defaults = load_config(BACKEND / 'configs/task_defaults.json')[task]
    required = ['model_name', 'train_jsonl', 'val_jsonl']
    for name in required:
        if not assets.get(name):
            raise ValueError(f'Missing asset: {name}')
    if Path(assets['train_jsonl']).resolve() == Path(assets['val_jsonl']).resolve():
        raise ValueError('Training and development files must differ')
    for name in ('train_jsonl', 'val_jsonl'):
        if assets.get('test_jsonl') and Path(assets[name]).resolve() == Path(assets['test_jsonl']).resolve():
            raise ValueError(f'{name} must not be the held-out test file')
    task_config = main['tasks'][task]
    inherited = _SHARED_RUN_KEYS | ({'max_synthetic_samples'} if task == 'sudoku' else set())
    if method != 'direct':
        inherited |= {'eval_batch_size'}
    controls = {key: defaults[key] for key in
                ('max_steps', 'batch_size', 'grad_accum', 'max_length', 'eval_steps', 'save_steps')}
    controls.update(eval_batch_size=defaults['direct_eval_batch_size'] if method == 'direct' else defaults['eval_batch_size'],
                    max_train_samples=0, max_eval_samples=0, lora_rank=16, lora_alpha=32,
                    lora_dropout=0.05, lora_target_modules='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj',
                    bf16=1, gradient_checkpointing=1)
    if task == 'sudoku':
        controls['max_synthetic_samples'] = 0
    controls.update(_baseline_method_defaults(task, method))
    sources = {key: 'baseline recipe default' for key in controls}
    for key in inherited:
        if key in task_config['train']:
            controls[key] = task_config['train'][key]
            sources[key] = f'tasks.{task}.train.{key}'
    controls.update(seed=main['seed'], logging_steps=main['logging']['every_updates'])
    sources.update(seed='seed', logging_steps='logging.every_updates')
    blocks = task_config.get('baselines', {})
    if not isinstance(blocks, dict) or set(blocks) - {'shared', *_BASELINE_METHODS}:
        raise ValueError(f'tasks.{task}.baselines must contain only shared/direct/one-step/recurrent mappings')
    for block, values in blocks.items():
        if not isinstance(values, dict):
            raise ValueError(f'tasks.{task}.baselines.{block} must be a mapping')
        allowed = (set.intersection(*(_baseline_allowed_keys(task, name) for name in _BASELINE_METHODS))
                   if block == 'shared' else _baseline_allowed_keys(task, block))
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f'Unsupported baseline overrides for {task}/{block}: {sorted(unknown)}')
        for key, value in values.items():
            _baseline_value(key, value)
    explicit = set()
    for block in ('shared', method):
        for key, value in blocks.get(block, {}).items():
            controls[key] = value
            sources[key] = f'tasks.{task}.baselines.{block}.{key}'
            explicit.add(key)
    controls = {key: _baseline_value(key, value) for key, value in controls.items()}
    if task == 'sudoku' and method != 'direct':
        from baselines.state_commands import _sudoku_lr_profile
        recipe_schedule = dict(zip(('lr_knot_steps', 'adapter_lr_knots', 'lora_lr_knots'),
                                   _sudoku_lr_profile(controls['max_steps'], defaults)))
        for key, value in recipe_schedule.items():
            if key not in controls:
                controls[key] = value
                sources[key] = 'baseline recipe schedule for resolved max_steps'
        try:
            steps = [int(x) for x in controls['lr_knot_steps'].split(',')]
            rates = [[float(x) for x in controls[key].split(',')]
                     for key in ('adapter_lr_knots', 'lora_lr_knots')]
            valid = (len(steps) >= 2 and steps[0] == 0 and steps[-1] == controls['max_steps']
                     and all(a < b for a, b in zip(steps, steps[1:]))
                     and all(len(row) == len(steps) and all(math.isfinite(x) and x >= 0 for x in row) for row in rates))
        except ValueError:
            valid = False
        if not valid:
            raise ValueError('Sudoku baseline LR knots must be increasing from 0 to max_steps with matching finite rate lists')
    args = argparse.Namespace(
        task=task, variant=variants[method], model_name=assets['model_name'],
        train_jsonl=assets['train_jsonl'], eval_jsonl=assets['val_jsonl'],
        synthetic_jsonl=assets.get('synthetic_jsonl', ''), val_perm_jsonl=assets.get('val_perm_jsonl', ''),
        trm_ckpt='', teacher_jsonl='', output_dir=str(output), seed=controls['seed'],
        locked_k=0, max_steps=defaults['max_steps'], batch_size=defaults['batch_size'],
        grad_accum=defaults['grad_accum'], eval_batch_size=defaults['eval_batch_size'],
        max_length=defaults['max_length'], max_train_samples=0, max_synthetic_samples=0,
        max_eval_samples=0, eval_steps=defaults['eval_steps'], save_steps=defaults['save_steps'],
        logging_steps=main['logging']['every_updates'], lora_rank=16, lora_alpha=32,
        lora_dropout=0.05, lora_target_modules='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj',
        bf16=1, gradient_checkpointing=1, require_protocol_check=1,
    )
    for key, value in controls.items():
        setattr(args, key, value)
    if method != 'direct':
        command, _, _ = build_state_command(args)
    else:
        values = {name: getattr(args, name) for name in
              ('task', 'model_name', 'train_jsonl', 'synthetic_jsonl', 'eval_jsonl',
               'output_dir', 'seed', 'max_steps', 'batch_size', 'grad_accum', 'max_length',
               'max_train_samples', 'max_synthetic_samples', 'max_eval_samples',
               'eval_steps', 'save_steps', 'logging_steps', 'lora_rank', 'lora_alpha',
               'lora_dropout', 'lora_target_modules', 'bf16', 'gradient_checkpointing')}
        values['eval_batch_size'] = controls['eval_batch_size']
        command = [sys.executable, '-m', 'baselines.direct_lora', 'train', *cli_arguments(values)]
    # Add only explicitly requested method knobs; unmodified baseline commands
    # retain their original defaults and objective-defining flags.
    for key in sorted(explicit):
        flag = '--' + key
        if flag in command:
            for index, token in enumerate(command[:-1]):
                if token == flag:
                    command[index + 1] = str(controls[key])
        else:
            command.extend(cli_arguments({key: controls[key]}))
    effective = {token[2:]: command[index + 1] for index, token in enumerate(command[:-1])
                 if token.startswith('--')}
    return {'method': method, 'task': task, 'seed': controls['seed'], 'command': command,
            'arguments': effective, 'baseline_controls': controls, 'control_sources': sources,
            'not_inherited_from_focus': sorted(set(task_config['train']) - inherited)}


def baseline_command(task, method, assets, output, main):
    return resolve_baseline_run(task, method, assets, output, main)['command']
