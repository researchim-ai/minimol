#!/usr/bin/env python3
"""Bounded local Carbon pilot. Run A with Transformers4, X with Transformers5."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from scipy.special import expit
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from minimol.evaluation.carbon_benchmark import (
    THRESHOLDS,
    fit_temperature,
    object_errors,
    paired_summary,
    prompt,
)
from minimol.tracking import sha256_file

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--kind', choices=['a', 'x'], required=True)
p.add_argument('--model', required=True)
p.add_argument('--root', default='artifacts/carbon_benchmark_v1')
p.add_argument('--batch-size', type=int, default=8)
p.add_argument('--extra-site', help='Optional existing dependency directory, appended after current environment')
a = p.parse_args()
if a.extra_site:
    sys.path.append(a.extra_site)
root, model_path = Path(a.root), Path(a.model)
out = root/('carbon_'+a.kind)
out.mkdir(exist_ok=False)
started = time.monotonic()
try:
    protocol = json.loads((root/'protocol.json').read_text())
    for path, expected in protocol['source_hashes'].items():
        if sha256_file(Path(path)) != expected:
            raise ValueError('frozen source changed: '+path)
    for split, spec in protocol['selection'].items():
        if sha256_file(root/f'{split}.npz') != spec['sha256']:
            raise ValueError('frozen objects changed')
    if sha256_file(root/'minimol_reference.npz') != protocol['reference_subset_sha256']:
        raise ValueError('reference changed')
    # Full local inventory hashes bind the exact evaluated weights/custom code.
    inventory = {str(path.relative_to(model_path)): sha256_file(path)
        for path in sorted(model_path.iterdir()) if path.is_file() and
        (path.suffix in {'.json', '.py', '.safetensors', '.jinja'} or path.name == 'README.md')}
    atomic_json(out/'model_inventory.json', inventory)
    atomic_json(out/'status.json', {'status': 'loading', 'started_unix': time.time()})
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True, local_files_only=True)
    tokenizer.padding_side = 'right'
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(23)
    if a.kind == 'a':
        model = AutoModel.from_pretrained(str(model_path), trust_remote_code=True,
            local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    else:
        from transformers import BitsAndBytesConfig
        if int(transformers.__version__.split('.')[0]) < 5:
            raise ValueError('Carbon-X requires Transformers5')
        model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True,
            dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 0},
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    loaded = time.monotonic()
    arrays = {s: dict(np.load(root/f'{s}.npz', allow_pickle=False)) for s in protocol['selection']}
    alphabet = np.array(list('ACGTN'))

    def sequences(split):
        d = arrays[split]
        return [''.join(alphabet[row[:int(n)]]) for row, n in zip(d['codes'], d['lengths'], strict=True)]

    if a.kind == 'a':
        features = {}
        for split in arrays:
            rows, texts = [], sequences(split)
            for start in range(0, len(texts), a.batch_size):
                inputs = tokenizer(texts[start:start+a.batch_size], padding=True, return_tensors='pt')
                inputs = {k: v.to('cuda') for k, v in inputs.items() if k in ['input_ids', 'attention_mask']}
                with torch.inference_mode():
                    h = model(**inputs, return_dict=True).last_hidden_state.float()
                    valid = (inputs['attention_mask'].bool() & (inputs['input_ids'] >= 32)).unsqueeze(-1)
                    if not valid.any(1).all():
                        raise ValueError('no DNA tokens to pool')
                    rows.append(((h*valid).sum(1)/valid.sum(1)).cpu().numpy())
                atomic_json(out/'status.json', {'status': 'features', 'split': split, 'objects_done': start+len(h)})
            features[split] = np.concatenate(rows)
        train = features['train']
        mean, std = train.mean(0), train.std(0).clip(.01)
        features = {k: np.column_stack([(v-mean)/std, np.ones(len(v))]) for k, v in features.items()}
        predictions = {s: np.zeros_like(arrays[s]['y'], dtype=float) for s in arrays}
        for assay in range(len(protocol['assays'])):
            keep = arrays['train']['mask'][:, assay]
            x, y = features['train'][keep], arrays['train']['y'][keep, assay]
            penalty = np.eye(x.shape[1])*10
            penalty[-1, -1] = 0
            weight = np.linalg.solve(x.T@x+penalty, x.T@y)
            for split in arrays:
                predictions[split][:, assay] = features[split]@weight
        c = arrays['calibration']
        scale = np.array([max(.05, np.std((predictions['calibration']-c['y'])[c['mask'][:, i], i]))
                          for i in range(len(protocol['assays']))])
        logits = {s: (predictions[s][..., None]-THRESHOLDS)/scale[None, :, None]
                  for s in ['calibration', 'validation']}
    else:
        yes, no = [tokenizer.encode(x, add_special_tokens=False) for x in ['Yes', 'No']]
        if len(yes) != 1 or len(no) != 1:
            raise ValueError('single-token Yes/No required')
        atomic_json(out/'answer_tokens.json', {'Yes': yes, 'No': no})
        logits = {}
        for split in ['calibration', 'validation']:
            texts = sequences(split)
            prompts = [prompt(text, assay, t) for text in texts for assay in protocol['assays'] for t in THRESHOLDS]
            results = []
            for start in range(0, len(prompts), a.batch_size):
                messages = [[{'role': 'user', 'content': text}] for text in prompts[start:start+a.batch_size]]
                inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, padding=True, return_dict=True, return_tensors='pt')
                inputs = {k: v.to('cuda') for k, v in inputs.items() if k in ['input_ids', 'attention_mask']}
                with torch.inference_mode():
                    output = model(**inputs, use_cache=False).logits
                    last = inputs['attention_mask'].sum(-1)-1
                    value = output[torch.arange(len(last), device='cuda'), last]
                    results.extend((value[:, yes[0]]-value[:, no[0]]).float().cpu().tolist())
                atomic_json(out/'status.json', {'status': 'scoring', 'split': split,
                    'questions_done': len(results), 'questions_total': len(prompts)})
            logits[split] = np.array(results).reshape(len(texts), len(protocol['assays']), len(THRESHOLDS))
    cal, dev = arrays['calibration'], arrays['validation']
    temperature = fit_temperature(logits['calibration'], cal['y'], cal['mask'])
    raw, probabilities = expit(logits['validation']), expit(logits['validation']/temperature)
    baseline = np.load(root/'minimol_reference.npz')['probabilities']
    errors = object_errors(probabilities, dev['y'], dev['mask'])
    result = paired_summary(errors, object_errors(baseline, dev['y'], dev['mask']), dev['locus_group'])
    result.update(kind=a.kind, temperature=temperature, raw_brier=float(object_errors(raw, dev['y'], dev['mask']).mean()),
        scope=protocol['scope'], old_test_reused=False, calibration_n=len(cal['y']),
        load_seconds=loaded-started, elapsed_seconds=time.monotonic()-started,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(), transformers_version=transformers.__version__,
        model_inventory_sha256=sha256_file(out/'model_inventory.json'), protocol_sha256=sha256_file(root/'protocol.json'),
        quantization='NF4 double quant BF16 compute' if a.kind == 'x' else 'BF16 SDPA',
        probability_definition='conditional on first answer token being Yes or No' if a.kind == 'x' else 'logistic residual scale + calibration temperature',
        license_status='LOCAL_USE', release_decision='NOT_READY')
    if a.kind == 'a':
        result['per_assay_mae'] = {name: float(np.abs(predictions['validation'][:, i]-dev['y'][:, i])[dev['mask'][:, i]].mean())
                                  for i, name in enumerate(protocol['assays'])}
    np.savez_compressed(out/'predictions.npz', probabilities=probabilities, raw=raw, errors=errors,
                        sequence_hash=dev['sequence_hash'])
    atomic_json(out/'result.json', result)
    atomic_json(out/'status.json', {'status': 'completed'})
    print(json.dumps(result, indent=2))
except Exception as exc:
    atomic_json(out/'status.json', {'status': 'failed', 'error': repr(exc)})
    raise
