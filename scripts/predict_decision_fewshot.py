#!/usr/bin/env python3
"""Bounded few-shot base-LM benchmark. Demonstrations always come from train."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from minimol.decision_lora import canonical, fingerprint, load_records
from minimol.decision_provenance import scoring_identity
from minimol.evaluation.decision_fewshot import (
    DemonstrationTokenizer,
    candidate_probabilities,
    select_demonstrations,
)


def main():
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, help='Pinned local model snapshot')
    p.add_argument('--revision', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split', choices=['development', 'calibration'], default='development')
    p.add_argument('--shots', type=int, default=4)
    p.add_argument('--missing-task-policy',choices=['error','zero-shot'],default='error')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--max-length', type=int, default=4096)
    p.add_argument('--device', default='cpu')
    p.add_argument('--max-seconds', type=float, default=1800.)
    args = p.parse_args()
    target = Path(args.out)
    if target.exists():
        raise ValueError('refusing to overwrite predictions')
    if not Path(args.model).is_dir() or len(args.revision) != 40:
        raise ValueError('a local pinned snapshot and full revision SHA are required')
    if args.max_seconds <= 0 or args.shots < 0:
        raise ValueError('invalid budget or shot count')
    records = load_records(args.data, required_splits=['train', args.split])
    if any(r.split == 'test' for r in records):
        raise ValueError('few-shot benchmark input must not contain closed-test labels')
    evaluation = [r for r in records if r.split == args.split]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    bank={}
    cold=[]
    demonstrations={}
    for record in evaluation:
        key=record.track+'/'+record.task
        if key not in bank:
            try:
                bank[key]=select_demonstrations(records,record,shots=args.shots,seed=args.seed)
            except ValueError:
                if args.missing_task_policy!='zero-shot':
                    raise
                bank[key]=[]
                cold.append(key)
        demonstrations[record.id]=bank[key]
    # Fail before model allocation if any candidate completion exceeds context.
    from minimol.decision_lora import encode_completion
    for record in evaluation:
        wrapped = DemonstrationTokenizer(tokenizer, demonstrations[record.id])
        for option in record.options:
            encode_completion(wrapped, record, option.code, args.max_length)
    cuda = args.device.startswith('cuda')
    if cuda:
        torch.cuda.set_device(torch.device(args.device))
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
        trust_remote_code=False, torch_dtype=dtype).to(args.device).eval()
    model.config.use_cache = False
    args.qlora, args.adapter, args.compute_dtype = False, None, str(dtype)
    identity = scoring_identity(args, tokenizer)
    # The same train demonstration bank identifies dev and calibration predictions.
    train_ids = sorted({example.id for examples in demonstrations.values() for example in examples})
    identity['fewshot'] = {'shots': args.shots, 'seed': args.seed,
        'missing_task_policy':args.missing_task_policy, 'cold_tasks_zero_shot':sorted(cold),
        'shots_per_task':{task:len(values) for task,values in bank.items()},
        'train_examples_sha256': hashlib.sha256(canonical(sorted(
            [r.model_dump() for r in records if r.id in train_ids], key=lambda x: x['id'])).encode()).hexdigest(),
        'selection_policy': 'same_track_task_independent_train_groups_semantic_diversity_v1'}
    rows, durations = [], []
    started = time.monotonic()
    for record in evaluation:
        if time.monotonic()-started > args.max_seconds:
            raise TimeoutError('few-shot inference budget exceeded; no incomplete scored artifact written')
        tick = time.monotonic()
        probabilities = candidate_probabilities(model, DemonstrationTokenizer(tokenizer, demonstrations[record.id]),
                                               record, max_length=args.max_length)
        durations.append(time.monotonic()-tick)
        rows.append({'id': record.id, 'codes': [o.code for o in record.options], 'probabilities': probabilities})
    result = {'data_sha256': fingerprint(args.data), 'split': args.split, 'scoring_identity': identity,
              'demonstration_ids': train_ids, 'predictions': rows,
              'model': args.model, 'revision': args.revision, 'adapter': None, 'temperature': 1.,
              'confidence_status': 'uncalibrated few-shot conditional candidate likelihood',
              'timing': {'questions': len(rows), 'elapsed_seconds': time.monotonic()-started,
                         'question_p50_seconds': float(np.median(durations)),
                         'question_p95_seconds': float(np.quantile(durations, .95)),
                         'scope': 'each complete question includes all candidate scoring; no HTTP; no warmup exclusion'},
              'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated() if cuda else None}
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix+'.tmp')
    temporary.write_text(json.dumps(result, indent=2)+'\n')
    temporary.replace(target)
    print(json.dumps({'questions': len(rows), 'shots': args.shots, 'out': str(target)}))


if __name__ == '__main__':
    main()
