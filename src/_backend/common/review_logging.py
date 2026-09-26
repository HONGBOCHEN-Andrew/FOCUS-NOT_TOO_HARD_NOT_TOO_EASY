"""Compact output only; never modifies training tensors or selection scores."""
import os
import json

def compact_log(payload):
    if os.environ.get('FOCUS_VERBOSE') == '1' or not isinstance(payload, dict):
        return payload
    keys = {'event', 'step', 'finetune_step', 'split', 'seed', 'task', 'method',
            'max_steps', 'status', 'error', 'errors', 'loss', 'lr_adapter', 'lr_lora',
            'adapter_lr', 'lora_lr', 'best_exact', 'best_k128', 'decoder', 'k'}
    return {key: value for key, value in payload.items()
            if key in keys or key.startswith('loss_')
            or (key.startswith('eval_') and key.endswith(('_exact', '_valid')))}

def log_record(payload):
    record = compact_log(payload)
    if record:
        print(json.dumps(record, sort_keys=True), flush=True)
