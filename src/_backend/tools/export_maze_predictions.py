#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'common'))

from tools.validate_eval_summary import checkpoint_fingerprint, file_sha256

def load_complete_recurrent_weights(model, checkpoint):
    from mvp36.train_qtrm_maze_cfc_v5 import _load_checkpoint_weights
    loaded=_load_checkpoint_weights(model,str(checkpoint))
    missing=[key for key in loaded['missing'] if not key.startswith('qwen.')]
    unexpected=[key for key in loaded['unexpected'] if not key.startswith('qwen.')]
    if missing or unexpected:
        raise RuntimeError(f'Incomplete recurrent checkpoint: missing={missing}, unexpected={unexpected}')
    return loaded


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint_dir',required=True)
    p.add_argument('--model_name',required=True)
    p.add_argument('--eval_jsonl',required=True)
    p.add_argument('--output_jsonl',required=True)
    p.add_argument('--summary_json',default='')
    p.add_argument('--k',type=int,default=16)
    p.add_argument('--decoder',choices=['canonical_parent','length_topk','threshold'],default='canonical_parent')
    p.add_argument('--batch_size',type=int,default=2)
    p.add_argument('--max_length',type=int,default=4096)
    p.add_argument('--max_eval_samples',type=int,default=0)
    p.add_argument('--open_path_prior',type=float,default=0.20)
    p.add_argument('--decode_threshold',type=float,default=0.35)
    p.add_argument('--decode_length_scale',type=float,default=1.0)
    p.add_argument('--decode_grid_parity',type=int,default=0)
    p.add_argument('--length_residual_radius',type=int,default=32)
    p.add_argument('--canonical_order',default='DLRU')
    p.add_argument('--canonical_decode_parent_weight',type=float,default=1.0)
    p.add_argument('--canonical_decode_distance_weight',type=float,default=0.35)
    p.add_argument('--canonical_distance_max',type=float,default=256.0)
    p.add_argument('--canonical_decode_max_steps',type=int,default=256)
    a=p.parse_args()
    from mvp36.maze_data import MazeCollator, MazeJSONLDataset
    from mvp36.maze_utils import evaluate_predicted_path
    from mvp36.qtrm_maze_model_cfc_v5 import MazeQTRMCFCV5Config, QwenConditionedMazeTRMCFCV5
    from mvp36.train_qtrm_maze import maybe_build_qwen
    from mvp36.train_qtrm_maze_cfc_v5 import _decode
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt=Path(a.checkpoint_dir)
    ckpt_resolved=ckpt.resolve()
    checkpoint_payload=checkpoint_fingerprint(ckpt_resolved,'maze')
    eval_dataset=Path(a.eval_jsonl).expanduser().resolve()
    eval_dataset_sha256=file_sha256(eval_dataset)
    selection_path=ckpt/'selection.json'
    selection_sha256=(hashlib.sha256(selection_path.read_bytes()).hexdigest() if selection_path.is_file() else None)
    cfg_path=ckpt/'mvp36_qtrm_cfc_v5_config.json'
    if not cfg_path.is_file():
        candidates=[ckpt/'mvp36_qtrm_cfc_v4_config.json',ckpt/'mvp36_qtrm_config.json']
        cfg_path=next((x for x in candidates if x.is_file()),None)
        if cfg_path is None: raise FileNotFoundError(f'No Maze config under {ckpt}')
    cfg_dict=json.loads(Path(cfg_path).read_text())
    allowed=set(MazeQTRMCFCV5Config.__dataclass_fields__)
    cfg=MazeQTRMCFCV5Config(**{k:v for k,v in cfg_dict.items() if k in allowed})
    tokenizer,base=maybe_build_qwen(a.model_name,gradient_checkpointing=False)
    if tokenizer is None or base is None: raise RuntimeError('real language model required')
    adapter_dir=ckpt/'qwen_adapter'
    if (adapter_dir/'adapter_config.json').is_file() and any((adapter_dir/name).is_file() for name in ('adapter_model.safetensors','adapter_model.bin')):
        from peft import PeftModel
        qwen=PeftModel.from_pretrained(base,str(adapter_dir),is_trainable=False)
    else: raise FileNotFoundError(f'Missing trained LoRA under {adapter_dir}')
    model=QwenConditionedMazeTRMCFCV5(qwen,cfg).to(device)
    load_complete_recurrent_weights(model,ckpt)
    model.eval()
    ds=MazeJSONLDataset(a.eval_jsonl,split='eval',teacher_jsonl=None,train_aug=False,seed=0,open_path_prior=a.open_path_prior,canonical_relabel_answer=True,use_canonical_targets=True,canonical_order=a.canonical_order,verify_canonical_reference=False)
    if a.max_eval_samples>0: ds.items=ds.items[:a.max_eval_samples]
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=False,collate_fn=MazeCollator(tokenizer,max_length=a.max_length))
    decode_args=SimpleNamespace(**vars(a)); decode_args.decode_mode=a.decoder
    out_path=Path(a.output_jsonl); out_path.parent.mkdir(parents=True,exist_ok=True)
    n=correct=valid=optimal=0; f1_sum=topo_sum=0.0
    with out_path.open('w',encoding='utf-8') as f, torch.no_grad():
        offset=0
        for batch in loader:
            y0=batch['y0'].to(device); wall=batch['wall_mask'].to(device); start=batch['start_mask'].to(device); goal=batch['goal_mask'].to(device); open_mask=batch['open_mask'].to(device)
            context=model.encode_context(batch['input_ids'].to(device),batch['attention_mask'].to(device),y0.shape[1])
            out=model.forward_from_context(context,y0,wall,start,goal,open_mask,k_steps=a.k,return_history=False,capture_hidden_steps=[a.k])
            trajectory=out['trajectory_logits']; logits=trajectory[:,a.k] if a.k<trajectory.shape[1] else trajectory[:,-1]
            length_logit=context.get('length_ratio_logit'); residual=context.get('length_residual_logits')
            parent_logits=distance_pred=None
            hidden=out.get('hidden_captures',{}).get(int(a.k))
            if hidden is not None:
                heads=model.canonical_heads_from_hidden(hidden,context['cell_ctx'])
                parent_logits=heads.get('canonical_parent_logits'); distance_pred=heads.get('canonical_distance_pred')
            pred=_decode(decode_args,logits,open_mask,start,goal,wall,length_logit,residual,parent_logits,distance_pred,mode_override=a.decoder)
            for b in range(pred.shape[0]):
                metrics=evaluate_predicted_path(batch['questions'][b],batch['answers'][b],pred[b].cpu())
                q=batch['questions'][b]; ans=batch['answers'][b]
                eid=hashlib.sha256((q+'|'+ans).encode()).hexdigest()[:24]
                row={'example_id':eid,'row_index':offset+b,'correct':bool(metrics['exact']),'valid_path':bool(metrics['valid_path']),'optimal_path':bool(metrics['optimal_path']),'path_f1':float(metrics['path_f1']),'topology_violations':float(metrics['topology_violations']),'prediction_mask':' '.join(map(str,pred[b].long().cpu().tolist())),'k':a.k,'decoder':a.decoder,'checkpoint':str(ckpt_resolved),'parse_failure':False,'truncated':False,'completion_tokens':0}
                f.write(json.dumps(row,sort_keys=True)+'\n')
                n+=1; correct+=int(row['correct']); valid+=int(row['valid_path']); optimal+=int(row['optimal_path']); f1_sum+=row['path_f1']; topo_sum+=row['topology_violations']
            offset+=pred.shape[0]
    summary={'n':n,'correct':correct,'accuracy':correct/max(n,1),'valid':valid,'valid_rate':valid/max(n,1),'optimal':optimal,'optimal_rate':optimal/max(n,1),'path_f1':f1_sum/max(n,1),'topology_violations_mean':topo_sum/max(n,1),'k':a.k,'decoder':a.decoder,'checkpoint':str(ckpt_resolved),'checkpoint_payload_fingerprint_sha256':checkpoint_payload['sha256'],'checkpoint_payload_files':checkpoint_payload['file_count'],'checkpoint_selection_json':str(selection_path.resolve()) if selection_path.is_file() else None,'checkpoint_selection_sha256':selection_sha256,'eval_dataset':str(eval_dataset),'eval_dataset_sha256':eval_dataset_sha256,'predictions_jsonl':str(out_path.resolve()),'predictions_sha256':file_sha256(out_path)}
    summary_path=Path(a.summary_json) if a.summary_json else out_path.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(summary,indent=2,sort_keys=True),encoding='utf-8')
    print(json.dumps(summary,sort_keys=True))
if __name__=='__main__': main()
