from __future__ import annotations

import argparse
import importlib
import os
import shutil
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml
from huggingface_hub import snapshot_download

from .maze_utils import CHAR2ID, GRID, N_CELLS, question_to_string, read_jsonl, write_jsonl


def _maze_default_arch_cfg() -> Dict[str, Any]:
    # Mirror the official TRM Maze-Hard recipe when a HF checkpoint ships only raw weights.
    return {
        'puzzle_emb_ndim': 512,
        'H_cycles': 3,
        'L_cycles': 4,
        'H_layers': 0,
        'L_layers': 2,
        'hidden_size': 512,
        'expansion': 4.0,
        'num_heads': 8,
        'pos_encodings': 'rope',
        'rms_norm_eps': 1e-5,
        'rope_theta': 10000.0,
        'forward_dtype': 'bfloat16',
        'mlp_t': False,
        'puzzle_emb_len': 16,
        'halt_max_steps': 16,
        'halt_exploration_prob': 0.0,
        'no_ACT_continue': True,
    }


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _extract_arch_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    arch = cfg.get('arch', cfg)
    loss = arch.get('loss', {}) if isinstance(arch, dict) else {}
    out = {}
    keys = [
        'puzzle_emb_ndim', 'H_cycles', 'L_cycles', 'H_layers', 'L_layers', 'hidden_size',
        'expansion', 'num_heads', 'pos_encodings', 'rms_norm_eps', 'rope_theta', 'forward_dtype',
        'mlp_t', 'puzzle_emb_len', 'halt_max_steps', 'halt_exploration_prob', 'no_ACT_continue'
    ]
    for k in keys:
        if isinstance(arch, dict) and k in arch:
            out[k] = arch[k]
    # Safe defaults for fields not always explicit in yaml.
    out.setdefault('puzzle_emb_ndim', 0)
    out.setdefault('H_cycles', 3)
    out.setdefault('L_cycles', 4)
    out.setdefault('H_layers', int(out.get('L_layers', 2)))
    out.setdefault('L_layers', 2)
    out.setdefault('hidden_size', 256)
    out.setdefault('expansion', 4.0)
    out.setdefault('num_heads', 4)
    out.setdefault('pos_encodings', 'rope')
    out.setdefault('rms_norm_eps', 1e-5)
    out.setdefault('rope_theta', 10000.0)
    out.setdefault('forward_dtype', 'bfloat16')
    out.setdefault('mlp_t', False)
    out.setdefault('puzzle_emb_len', 16)
    out.setdefault('halt_max_steps', 16)
    out.setdefault('halt_exploration_prob', 0.0)
    out.setdefault('no_ACT_continue', True)
    return out


def _infer_arch_cfg_from_state(state: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    cfg = _maze_default_arch_cfg()
    normalized = _normalize_state_dict(state)

    h_init = normalized.get('inner.H_init')
    if torch.is_tensor(h_init) and h_init.ndim == 1:
        cfg['hidden_size'] = int(h_init.shape[0])

    puzzle_emb = normalized.get('inner.puzzle_emb.weights')
    if torch.is_tensor(puzzle_emb) and puzzle_emb.ndim == 2:
        cfg['puzzle_emb_ndim'] = int(puzzle_emb.shape[1])

    l_layer_ids = sorted(
        {
            int(parts[3])
            for key in normalized
            if key.startswith('inner.L_level.layers.')
            for parts in [key.split('.')]
            if len(parts) > 3 and parts[3].isdigit()
        }
    )
    if l_layer_ids:
        cfg['L_layers'] = len(l_layer_ids)

    h_layer_ids = sorted(
        {
            int(parts[3])
            for key in normalized
            if key.startswith('inner.H_level.layers.')
            for parts in [key.split('.')]
            if len(parts) > 3 and parts[3].isdigit()
        }
    )
    cfg['H_layers'] = len(h_layer_ids)

    if any(key.startswith('inner.embed_pos.') for key in normalized):
        cfg['pos_encodings'] = 'learned'
    else:
        cfg['pos_encodings'] = 'rope'

    if any('.self_attn.' in key for key in normalized):
        cfg['mlp_t'] = False
    elif any('.mlp_t.' in key for key in normalized):
        cfg['mlp_t'] = True

    embed_tokens = normalized.get('inner.embed_tokens.embedding_weight')
    if torch.is_tensor(embed_tokens) and embed_tokens.ndim == 2:
        vocab_size = int(embed_tokens.shape[0])
        if vocab_size != len(CHAR2ID) + 1:
            raise ValueError(f'Unexpected TRM vocab size {vocab_size}, expected {len(CHAR2ID) + 1}')

    down_proj = normalized.get('inner.L_level.layers.0.mlp.down_proj.weight')
    if torch.is_tensor(down_proj) and down_proj.ndim == 2 and cfg['hidden_size'] > 0:
        inter = int(down_proj.shape[1])
        candidate = (3.0 * inter) / (2.0 * float(cfg['hidden_size']))
        if candidate > 0:
            cfg['expansion'] = candidate

    return cfg


def _normalize_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        for prefix in ('_orig_mod.model.', 'module.model.', 'model.', '_orig_mod.', 'module.'):
            if k.startswith(prefix):
                k = k[len(prefix):]
                break
        out[k] = v
    return out


def _copy_tree_resolving_links(src_dir: str, dst_dir: str) -> str:
    os.makedirs(dst_dir, exist_ok=True)
    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        dst_path = os.path.join(dst_dir, item)
        if os.path.islink(src_path):
            real_path = os.path.realpath(src_path)
            if os.path.isfile(real_path):
                shutil.copy2(real_path, dst_path)
            elif os.path.isdir(real_path):
                shutil.copytree(real_path, dst_path, dirs_exist_ok=True)
        elif os.path.isfile(src_path):
            shutil.copy2(src_path, dst_path)
        elif os.path.isdir(src_path):
            shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
    return dst_dir


def download_model_to_local(repo_id: str, local_dir: str) -> str:
    tmp_dir = snapshot_download(repo_id=repo_id, repo_type='model')
    return _copy_tree_resolving_links(tmp_dir, local_dir)


def resolve_teacher_files(
    checkpoint: str,
    config_yaml: str,
    model_repo: str = '',
    local_model_dir: str = '',
    checkpoint_name: str = '',
) -> tuple[str, str]:
    ckpt = str(checkpoint or '').strip()
    cfg = str(config_yaml or '').strip()
    if ckpt and cfg:
        return ckpt, cfg
    if not model_repo:
        raise ValueError('Need either explicit --trm_checkpoint/--trm_config_yaml or --model_repo')
    model_dir = str(local_model_dir or '').strip()
    if model_dir:
        checkpoint_path = os.path.join(model_dir, checkpoint_name or 'checkpoint')
        config_path = os.path.join(model_dir, 'all_config.yaml')
        if not (os.path.exists(checkpoint_path) and os.path.exists(config_path)):
            Path(model_dir).mkdir(parents=True, exist_ok=True)
            download_model_to_local(model_repo, model_dir)
        return checkpoint_path, config_path
    cache_dir = snapshot_download(repo_id=model_repo, repo_type='model')
    return os.path.join(cache_dir, checkpoint_name or 'checkpoint'), os.path.join(cache_dir, 'all_config.yaml')


def load_trm_model(trm_repo_path: str, checkpoint: str, config_yaml: str, device: str = 'cuda'):
    repo = Path(trm_repo_path)
    if not repo.exists():
        raise FileNotFoundError(f'TRM repo path not found: {repo}')
    sys.path.insert(0, str(repo))
    trm_mod = importlib.import_module('models.recursive_reasoning.trm')
    raw_state = torch.load(checkpoint, map_location='cpu')
    cfg = {}
    if isinstance(raw_state, dict):
        cfg = raw_state.get('config') or raw_state.get('model_config') or {}
    if (not cfg) and config_yaml and Path(config_yaml).exists():
        cfg = _load_yaml(config_yaml)
    if isinstance(raw_state, dict):
        if 'state_dict' in raw_state and isinstance(raw_state['state_dict'], dict):
            state = raw_state['state_dict']
        elif 'model' in raw_state and isinstance(raw_state['model'], dict):
            state = raw_state['model']
        else:
            state = {k: v for k, v in raw_state.items() if torch.is_tensor(v)}
    else:
        state = raw_state
    arch_cfg = _extract_arch_cfg(cfg) if cfg else _infer_arch_cfg_from_state(state)
    model_cfg = dict(
        batch_size=1,
        seq_len=N_CELLS,
        num_puzzle_identifiers=1,
        vocab_size=len(CHAR2ID) + 1,
        **arch_cfg,
    )
    print('[trm_maze_teacher] model_cfg:', json.dumps(model_cfg, sort_keys=True))
    model = trm_mod.TinyRecursiveReasoningModel_ACTV1(model_cfg)
    state = _normalize_state_dict(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print('[trm_maze_teacher] loaded checkpoint')
    if missing:
        print('[trm_maze_teacher] missing keys:', missing[:20])
    if unexpected:
        print('[trm_maze_teacher] unexpected keys:', unexpected[:20])
    model = model.to(device)
    if hasattr(model.inner, 'H_init') and isinstance(model.inner.H_init, torch.Tensor):
        model.inner.H_init = model.inner.H_init.to(device)
    if hasattr(model.inner, 'L_init') and isinstance(model.inner.L_init, torch.Tensor):
        model.inner.L_init = model.inner.L_init.to(device)
    model.eval()
    return model


def question_to_batch(question: str, device: str):
    q = question_to_string(question)
    ids = torch.tensor([[CHAR2ID[ch] for ch in q]], dtype=torch.long, device=device)
    batch = {'inputs': ids, 'puzzle_identifiers': torch.zeros((1,), dtype=torch.long, device=device)}
    return batch


def teacher_logits_to_path_probs(logits: torch.Tensor) -> torch.Tensor:
    # logits: [1,N,V], V includes pad and chars. Path token is 'o'.
    path_idx = CHAR2ID['o']
    probs = logits.softmax(-1)
    path_prob = probs[..., path_idx]
    return path_prob.view(GRID, GRID)


def _move_carry_to_device(carry: Any, device: str) -> Any:
    carry.steps = carry.steps.to(device)
    carry.halted = carry.halted.to(device)
    carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
    carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
    carry.current_data = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in carry.current_data.items()}
    return carry


def build_teacher_cache(input_jsonl: str, output_jsonl: str, trm_repo_path: str, trm_checkpoint: str, trm_config_yaml: str, steps: int = 16, device: str = 'cuda') -> None:
    model = load_trm_model(trm_repo_path, trm_checkpoint, trm_config_yaml, device=device)
    rows = read_jsonl(input_jsonl)
    out = []
    with torch.no_grad():
        for ex in rows:
            batch = question_to_batch(ex['question'], device=device)
            try:
                with torch.device(device):
                    carry = model.initial_carry(batch)
            except Exception:
                carry = model.initial_carry(batch)
            carry = _move_carry_to_device(carry, device)
            traj = []
            for _ in range(int(steps)):
                carry, outputs = model(carry, batch)
                logits = outputs['logits']  # [1,N,V]
                p = teacher_logits_to_path_probs(logits[0:1]).cpu().float().tolist()
                traj.append(p)
            out.append({'sample_id': ex['sample_id'], 'teacher_path_probs': traj})
    write_jsonl(output_jsonl, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_jsonl', required=True)
    ap.add_argument('--output_jsonl', required=True)
    ap.add_argument('--trm_repo_path', required=True)
    ap.add_argument('--trm_checkpoint', default='')
    ap.add_argument('--trm_config_yaml', default='')
    ap.add_argument('--model_repo', default='')
    ap.add_argument('--local_model_dir', default='')
    ap.add_argument('--checkpoint_name', default='checkpoint')
    ap.add_argument('--steps', type=int, default=16)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    trm_checkpoint, trm_config_yaml = resolve_teacher_files(
        checkpoint=args.trm_checkpoint,
        config_yaml=args.trm_config_yaml,
        model_repo=args.model_repo,
        local_model_dir=args.local_model_dir,
        checkpoint_name=args.checkpoint_name,
    )
    build_teacher_cache(
        args.input_jsonl,
        args.output_jsonl,
        args.trm_repo_path,
        trm_checkpoint,
        trm_config_yaml,
        steps=args.steps,
        device=args.device,
    )


if __name__ == '__main__':
    main()
