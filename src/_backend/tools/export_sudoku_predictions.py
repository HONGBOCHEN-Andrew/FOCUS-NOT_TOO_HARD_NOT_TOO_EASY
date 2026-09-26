#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "common"))

from tools.validate_eval_summary import checkpoint_fingerprint, file_sha256


def _bool(x):
    return x if isinstance(x, bool) else str(x).lower() in {"1", "true", "yes", "on"}


def load_model(args, device, dtype):
    from peft import PeftModel
    from qtrm_backbone_compat import load_hidden_state_lm, load_tokenizer_compat
    from mvp33.qtrm_model_exact_v7 import QTRMExactV7Config, QwenConditionedGridTRMExactV7
    tok_path = args.checkpoint_dir if os.path.isfile(os.path.join(args.checkpoint_dir, "tokenizer_config.json")) else args.model_name
    tokenizer = load_tokenizer_compat(tok_path, trust_remote_code=args.trust_remote_code)
    base = load_hidden_state_lm(args.model_name, torch_dtype=dtype, trust_remote_code=args.trust_remote_code, low_cpu_mem_usage=True)
    lora_dir = os.path.join(args.checkpoint_dir, "qwen_lora")
    if not os.path.isfile(os.path.join(lora_dir, 'adapter_config.json')) or not any(
            os.path.isfile(os.path.join(lora_dir, name)) for name in ('adapter_model.safetensors','adapter_model.bin')):
        raise FileNotFoundError(f'Missing trained LoRA under {lora_dir}')
    qwen = PeftModel.from_pretrained(base, lora_dir)
    adapter_path = ""
    for name in (
        "mvp33_qtrm_exact_v7_adapter.pt", "mvp33_qtrm_exact_v5_adapter.pt",
        "mvp33_qtrm_exact_v4_adapter.pt", "mvp33_qtrm_exact_v3_adapter.pt",
        "mvp33_qtrm_exact_adapter.pt", "mvp33_qtrm_adapter.pt",
    ):
        candidate = os.path.join(args.checkpoint_dir, name)
        if os.path.isfile(candidate):
            adapter_path = candidate; break
    if not adapter_path:
        raise FileNotFoundError(f"No QTRM adapter payload under {args.checkpoint_dir}")
    payload = torch.load(adapter_path, map_location="cpu")
    allowed = set(QTRMExactV7Config.__dataclass_fields__)
    cfg = QTRMExactV7Config(**{k: v for k, v in dict(payload["config"]).items() if k in allowed})
    model = QwenConditionedGridTRMExactV7(qwen, cfg)
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected adapter keys: {unexpected[:20]}")
    serious_missing = [key for key in missing if not key.startswith('qwen.')]
    if serious_missing:
        raise RuntimeError(f'Missing recurrent checkpoint keys: {serious_missing[:20]}')
    model.to(device).eval()
    return tokenizer, model, [k for k in missing if not k.startswith("qwen.")]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint_dir', required=True)
    p.add_argument('--model_name', required=True)
    p.add_argument('--eval_jsonl', required=True)
    p.add_argument('--output_jsonl', required=True)
    p.add_argument('--summary_json', default='')
    p.add_argument('--k', type=int, default=128)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--max_length', type=int, default=512)
    p.add_argument('--max_eval_samples', type=int, default=0)
    p.add_argument('--bf16', type=_bool, default=True)
    p.add_argument('--trust_remote_code', type=_bool, default=True)
    args=p.parse_args()
    from mvp33.sudoku_data_v4 import QTRMSudokuCollatorV4, SudokuJsonlDatasetV4
    from mvp33.sudoku_utils import count_conflicts
    from mvp33.train_qtrm_sudoku_cfc_exact_v5 import move_batch
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype=torch.bfloat16 if args.bf16 and device.type=='cuda' else torch.float32
    checkpoint_payload=checkpoint_fingerprint(Path(args.checkpoint_dir),'sudoku')
    eval_dataset=Path(args.eval_jsonl).expanduser().resolve()
    eval_dataset_sha256=file_sha256(eval_dataset)
    tokenizer, model, missing = load_model(args, device, dtype)
    ds=SudokuJsonlDatasetV4(args.eval_jsonl,args.max_eval_samples,source_name='evaluation')
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,collate_fn=QTRMSudokuCollatorV4(tokenizer,args.max_length,0.0,0,0.0,0.0))
    amp_dtype=torch.bfloat16 if args.bf16 and device.type=='cuda' else None
    out_path=Path(args.output_jsonl); out_path.parent.mkdir(parents=True,exist_ok=True)
    n=correct=0; wrong_sum=conf_sum=cell_sum=ce_sum=entropy_sum=0.0
    with out_path.open('w',encoding='utf-8') as f, torch.no_grad():
        for batch in loader:
            bd=move_batch(batch,device)
            ctx=torch.autocast(device_type='cuda',dtype=amp_dtype) if amp_dtype is not None else nullcontext()
            with ctx:
                out=model(input_ids=bd['input_ids'],attention_mask=bd['attention_mask'],y0=bd['y0'],given_mask=bd['given_mask'],given_labels=bd['given_labels'],solution_labels=None,k_steps=args.k,deep_ce_weight=0.0,final_ce_weight=0.0,trm_kl_weight=0.0,improvement_ce_weight=0.0,return_history=False)
            logits=out['logits'].float()
            pred=logits.argmax(-1)
            labels=bd['solution_labels'].long()
            unknown=~bd['given_mask'].bool()
            probs=logits.softmax(-1)
            ce_cells=F.cross_entropy(logits.reshape(-1,9),labels.reshape(-1),reduction='none').view_as(labels)
            entropy=-(probs*probs.clamp_min(1e-8).log()).sum(-1)
            for b,puzzle in enumerate(batch['puzzle_str']):
                board=''.join(str(int(x)+1) for x in pred[b].cpu().tolist())
                solution=batch['solution_str'][b]
                wrong=int((pred[b][unknown[b]]!=labels[b][unknown[b]]).sum().item())
                unk=int(unknown[b].sum().item())
                exact=wrong==0
                conflicts=count_conflicts(puzzle,board)
                cell_acc=1.0-wrong/max(unk,1)
                ce=float(ce_cells[b][unknown[b]].mean().item()) if unk else 0.0
                ent=float(entropy[b][unknown[b]].mean().item()) if unk else 0.0
                example_id=hashlib.sha256((puzzle+'|'+solution).encode()).hexdigest()[:24]
                row={
                    'example_id':example_id,'row_index':int(batch['task_row_index'][b]),
                    'puzzle':puzzle,'gold':solution,'prediction':board,'correct':exact,
                    'wrong_cells':wrong,'conflicts':conflicts,'cell_accuracy':cell_acc,
                    'ce':ce,'entropy':ent,'k':args.k,'checkpoint':str(Path(args.checkpoint_dir).resolve()),
                    'parse_failure':False,'truncated':False,'completion_tokens':0,
                }
                f.write(json.dumps(row,sort_keys=True)+'\n')
                n+=1; correct+=int(exact); wrong_sum+=wrong; conf_sum+=conflicts; cell_sum+=cell_acc; ce_sum+=ce; entropy_sum+=ent
    summary={'n':n,'correct':correct,'accuracy':correct/max(n,1),'wrong_cells_mean':wrong_sum/max(n,1),'conflicts_mean':conf_sum/max(n,1),'cell_accuracy':cell_sum/max(n,1),'ce':ce_sum/max(n,1),'entropy':entropy_sum/max(n,1),'k':args.k,'checkpoint':str(Path(args.checkpoint_dir).resolve()),'checkpoint_payload_fingerprint_sha256':checkpoint_payload['sha256'],'checkpoint_payload_files':checkpoint_payload['file_count'],'eval_dataset':str(eval_dataset),'eval_dataset_sha256':eval_dataset_sha256,'missing_non_qwen_keys':missing,'predictions_jsonl':str(out_path.resolve()),'predictions_sha256':file_sha256(out_path)}
    summary_path=Path(args.summary_json) if args.summary_json else out_path.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(summary,indent=2,sort_keys=True),encoding='utf-8')
    print(json.dumps(summary,sort_keys=True))

if __name__=='__main__': main()
