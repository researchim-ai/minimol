#!/usr/bin/env python3
"""Bounded real-data train-step benchmarks; disposable weights, GPU0 only."""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from minimol.data.normalize import LabelScaler
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_array_data import ArrayRegDataset
from minimol.training.reg_array_train import forward_batch
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_mae_refine import EMAReg

ROOT = Path('artifacts/reg_construct_speed_v1')
SOURCE = Path('artifacts/reg_construct_campaign_v1/trials/construct_2m/seed_11/candidate.pt')


def case(batch_size, precision):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('GPU0 only')
    set_seed(11)
    torch.backends.cudnn.benchmark = True
    _, arrays = load_author_cache('data/processed/malinois_full_author_v1')
    ar = arrays['train']
    scaler = LabelScaler().fit(ar['y'], ar['mask'])
    dataset = ArrayRegDataset(ar, scaler)
    model = ConstructRegV2().cuda()
    load_checkpoint(SOURCE, model)
    model = EMAReg(model).cuda().train()
    optimizer = torch.optim.AdamW(model.student.parameters(), lr=1e-5, weight_decay=.01)
    torch.cuda.reset_peak_memory_stats()
    tick = None
    for step in range(15):
        if step == 3:
            torch.cuda.synchronize()
            tick = time.perf_counter()
        # Includes real CPU encoding, transfer, forward/backward, clipping, AdamW and EMA.
        start = step * batch_size
        batch = dataset.collate(list(range(start, start + batch_size)))
        batch['full_length_batch'] = bool(batch['pad_mask'].all())
        batch = move_batch(batch, torch.device('cuda:0'))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
            prediction = forward_batch(model.student, batch)
            loss = ((prediction.float() - batch['y_raw']).abs() * batch['y_mask']).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.student.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        model.update()
        if not bool(torch.isfinite(loss)):
            raise ValueError('nonfinite benchmark loss')
    torch.cuda.synchronize()
    seconds = time.perf_counter() - tick
    result = {'status': 'PASS', 'batch_size': batch_size, 'precision': precision,
              'measured_steps': 12, 'warmup_steps': 3, 'seconds': seconds,
              'examples_per_second': 12 * batch_size / seconds,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
              'quality_evidence': False, 'test_opened': False,
              'scope': 'real train data, disposable model, CPU collate through EMA; no validation/checkpoint saving'}
    atomic_json(ROOT / f'{precision}_{batch_size}.json', result)
    print(json.dumps(result), flush=True)
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='store_true')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--precision', choices=['fp32', 'bf16'], default='fp32')
    args = parser.parse_args()
    if args.case:
        case(args.batch_size, args.precision)
        return
    if ROOT.exists():
        raise ValueError('profile already exists; preserve results')
    ROOT.mkdir()
    started = time.monotonic()
    rows = []
    for precision in ['fp32', 'bf16']:
        for batch in [128, 256, 512, 1024]:
            path = ROOT / f'{precision}_{batch}.json'
            log = ROOT / f'{precision}_{batch}.log'
            remaining = 600 - (time.monotonic() - started)
            if remaining < 5:
                break
            try:
                with log.open('w') as output:
                    process = subprocess.run([sys.executable, __file__, '--case', '--batch-size', str(batch),
                        '--precision', precision], stdout=output, stderr=subprocess.STDOUT,
                        timeout=min(60, remaining), check=False)
                if process.returncode != 0:
                    raise RuntimeError(f'case exited {process.returncode}; see {log}')
                rows.append(json.loads(path.read_text()))
            except (subprocess.TimeoutExpired, RuntimeError) as error:
                row = {'status': 'FAILED', 'batch_size': batch, 'precision': precision, 'error': str(error)}
                rows.append(row)
                atomic_json(path, row)
            atomic_json(ROOT / 'progress.json', {'cases': rows, 'elapsed_seconds': time.monotonic()-started})
    usable = [r for r in rows if r['status'] == 'PASS' and r['peak_reserved_bytes'] < 21 * 1024**3]
    best = max(usable, key=lambda r: r['examples_per_second']) if usable else None
    atomic_json(ROOT / 'report.json', {'cases': rows, 'fastest_with_headroom': best,
        'elapsed_seconds': time.monotonic()-started, 'cap_seconds': 600, 'gpu': '0',
        'source_sha256': sha256_file(SOURCE), 'script_sha256': sha256_file(__file__),
        'torch_version': torch.__version__, 'quality_evidence': False, 'test_opened': False})


if __name__ == '__main__':
    main()
