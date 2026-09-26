"""Configuration and entry-point utilities; no model or optimizer side effects."""
from pathlib import Path
import json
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

def baseline_command(task, method, assets, output, main):
    """Use the original state-baseline command builder without cluster gates."""
    import argparse
    setup_imports()
    from table2_baselines.state_commands import build_state_command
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
    args = argparse.Namespace(
        task=task, variant=variants[method], model_name=assets['model_name'],
        train_jsonl=assets['train_jsonl'], eval_jsonl=assets['val_jsonl'],
        synthetic_jsonl=assets.get('synthetic_jsonl', ''), val_perm_jsonl=assets.get('val_perm_jsonl', ''),
        trm_ckpt='', teacher_jsonl='', output_dir=str(output), seed=main['seed'],
        locked_k=0, max_steps=defaults['max_steps'], batch_size=defaults['batch_size'],
        grad_accum=defaults['grad_accum'], eval_batch_size=defaults['eval_batch_size'],
        max_length=defaults['max_length'], max_train_samples=0, max_synthetic_samples=0,
        max_eval_samples=0, eval_steps=defaults['eval_steps'], save_steps=defaults['save_steps'],
        logging_steps=main['logging']['every_updates'], lora_rank=16, lora_alpha=32,
        lora_dropout=0.05, lora_target_modules='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj',
        bf16=1, gradient_checkpointing=1, fixed_recipe='', require_protocol_check=1,
    )
    if method != 'direct':
        command, _, _ = build_state_command(args)
        return command
    values = {name: getattr(args, name) for name in
              ('task', 'model_name', 'train_jsonl', 'synthetic_jsonl', 'eval_jsonl',
               'output_dir', 'seed', 'max_steps', 'batch_size', 'grad_accum', 'max_length',
               'max_train_samples', 'max_synthetic_samples', 'max_eval_samples',
               'eval_steps', 'save_steps', 'logging_steps', 'lora_rank', 'lora_alpha',
               'lora_dropout', 'lora_target_modules', 'bf16', 'gradient_checkpointing')}
    values['eval_batch_size'] = defaults.get('direct_eval_batch_size', defaults['eval_batch_size'])
    return [sys.executable, '-m', 'table2_baselines.direct_lora', 'train', *cli_arguments(values)]
