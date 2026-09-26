from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml
from huggingface_hub import snapshot_download

from .maze_utils import CHAR2ID, GRID, N_CELLS, question_to_string, read_jsonl, write_jsonl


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


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _extract_arch_cfg(cfg: Dict[str, Any], task: str = 'maze') -> Dict[str, Any]:
    arch = cfg.get('arch', cfg)
    out = {}
    keys = [
        'puzzle_emb_ndim', 'H_cycles', 'L_cycles', 'H_layers', 'L_layers', 'hidden_size',
        'expansion', 'num_heads', 'pos_encodings', 'rms_norm_eps', 'rope_theta', 'forward_dtype',
        'mlp_t', 'puzzle_emb_len', 'halt_max_steps', 'halt_exploration_prob', 'no_ACT_continue'
    ]
    for k in keys:
        if isinstance(arch, dict) and k in arch:
            out[k] = arch[k]
    out.setdefault('batch_size', 1)
    out.setdefault('seq_len', N_CELLS)
    out.setdefault('num_puzzle_identifiers', 1)
    out.setdefault('vocab_size', len(CHAR2ID) + 1)
    out.setdefault('puzzle_emb_ndim', 0)
    out.setdefault('H_cycles', 3)
    out.setdefault('L_cycles', 4)
    out.setdefault('H_layers', 2)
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
    out.setdefault('halt_max_steps', 60 if task == 'maze' else 200)
    out.setdefault('halt_exploration_prob', 0.0)
    out.setdefault('no_ACT_continue', True)
    return out


def _normalize_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for key, value in sd.items():
        new_key = key
        for prefix in ('_orig_mod.', 'module.', 'model.'):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        if not new_key.startswith('inner.'):
            inner_roots = ('H_init', 'L_init', 'embed_tokens', 'lm_head', 'q_head', 'puzzle_emb', 'H_', 'L_')
            if any(new_key.startswith(root) for root in inner_roots):
                new_key = 'inner.' + new_key
        out[new_key] = value
    return out


def _resolve_model_dir(repo_id: str, local_model_dir: Optional[str]) -> str:
    if local_model_dir:
        checkpoint_path = os.path.join(local_model_dir, 'checkpoint')
        if os.path.exists(checkpoint_path):
            return local_model_dir
        Path(local_model_dir).mkdir(parents=True, exist_ok=True)
        return download_model_to_local(repo_id, local_model_dir)
    return snapshot_download(repo_id=repo_id, repo_type='model')


def load_hrm_from_hf(repo_id: str, trm_root: str, device: str = 'cuda', local_model_dir: Optional[str] = None):
    trm_root = str(Path(trm_root).resolve())
    if trm_root not in sys.path:
        sys.path.insert(0, trm_root)
    from models.recursive_reasoning.hrm import HierarchicalReasoningModel_ACTV1

    model_dir = _resolve_model_dir(repo_id, local_model_dir)
    checkpoint_path = os.path.join(model_dir, 'checkpoint')
    config_path = os.path.join(model_dir, 'all_config.yaml')

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    except Exception:
        if not local_model_dir:
            raise
        shutil.rmtree(local_model_dir, ignore_errors=True)
        model_dir = download_model_to_local(repo_id, local_model_dir)
        checkpoint_path = os.path.join(model_dir, 'checkpoint')
        config_path = os.path.join(model_dir, 'all_config.yaml')
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

    config_dict = None
    if isinstance(checkpoint, dict):
        config_dict = checkpoint.get('config') or checkpoint.get('model_config')
    if config_dict is None and os.path.exists(config_path):
        config_dict = _extract_arch_cfg(_load_yaml(config_path), task='maze')
    else:
        config_dict = _extract_arch_cfg(config_dict or {}, task='maze')

    model = HierarchicalReasoningModel_ACTV1(config_dict)
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = {k: v for k, v in checkpoint.items() if torch.is_tensor(v)}
    else:
        state_dict = checkpoint
    state_dict = _normalize_state_dict(state_dict)
    try:
        incompatible = model.load_state_dict(state_dict, strict=False, assign=True)
    except TypeError:
        incompatible = model.load_state_dict(state_dict, strict=False)
    missing = list(getattr(incompatible, 'missing_keys', []))
    unexpected = list(getattr(incompatible, 'unexpected_keys', []))
    if missing:
        print('[hrm_hf_maze_teacher] missing keys:', missing[:20])
    if unexpected:
        print('[hrm_hf_maze_teacher] unexpected keys:', unexpected[:20])
    model = model.to(device)
    model.eval()
    return model


def question_to_batch(question: str, device: str):
    q = question_to_string(question)
    ids = torch.tensor([[CHAR2ID[ch] for ch in q]], dtype=torch.int32, device=device)
    puzzle_ids = torch.zeros((1,), dtype=torch.int32, device=device)
    return {'inputs': ids, 'puzzle_identifiers': puzzle_ids}


def logits_to_path_probs(logits: torch.Tensor) -> torch.Tensor:
    path_idx = CHAR2ID['o']
    probs = logits.softmax(-1)
    return probs[..., path_idx].view(GRID, GRID)


def build_teacher_cache(
    input_jsonl: str,
    output_jsonl: str,
    trm_root: str,
    repo_id: str,
    local_model_dir: Optional[str] = None,
    steps: int = 16,
    device: str = 'cuda',
) -> None:
    rows = read_jsonl(input_jsonl)
    model = load_hrm_from_hf(repo_id=repo_id, trm_root=trm_root, device=device, local_model_dir=local_model_dir)
    out = []
    with torch.inference_mode():
        for ex in rows:
            batch = question_to_batch(ex['question'], device=device)
            with torch.device(device):
                carry = model.initial_carry(batch)
            traj = []
            for _ in range(int(steps)):
                carry, outputs = model(carry=carry, batch=batch)
                p = logits_to_path_probs(outputs['logits'][0:1]).cpu().float().tolist()
                traj.append(p)
                halted = getattr(carry, 'halted', None)
                if halted is not None and bool(halted.all().item()):
                    break
            while len(traj) < int(steps):
                traj.append(traj[-1])
            out.append({'sample_id': ex['sample_id'], 'teacher_path_probs': traj[: int(steps)]})
    write_jsonl(output_jsonl, out)
    print(f'[hrm_hf_maze_teacher] wrote {len(out)} rows -> {output_jsonl}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_jsonl', required=True)
    ap.add_argument('--output_jsonl', required=True)
    ap.add_argument('--trm_root', required=True)
    ap.add_argument('--repo_id', default='sapientinc/HRM-checkpoint-maze-30x30-hard')
    ap.add_argument('--local_model_dir', default='')
    ap.add_argument('--steps', type=int, default=16)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    build_teacher_cache(
        input_jsonl=args.input_jsonl,
        output_jsonl=args.output_jsonl,
        trm_root=args.trm_root,
        repo_id=args.repo_id,
        local_model_dir=args.local_model_dir or None,
        steps=args.steps,
        device=args.device,
    )


if __name__ == '__main__':
    main()
