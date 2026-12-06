#!/usr/bin/env python3
"""Bounded engineering comparison; wait for a free GPU, never stop other projects."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def gpu_processes(gpu):
    uuid = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=uuid', '--format=csv,noheader'], text=True, timeout=5).strip()
    rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True, timeout=5)
    return [int(pid.strip()) for line in rows.splitlines() if ',' in line
            for identity, pid in [line.split(',', 1)] if identity.strip() == uuid]


def wait_for_gpu(gpu, seconds):
    deadline = time.monotonic()+seconds
    while gpu_processes(gpu):
        if time.monotonic() >= deadline:
            raise TimeoutError('GPU still occupied; no model loaded or training started')
        time.sleep(min(20, max(.01, deadline-time.monotonic())))


def profile(args):
    wait_for_gpu(args.gpu, args.wait_seconds)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import gc

    import torch
    from torch.utils.data import DataLoader

    from minimol.data.normalize import LabelScaler
    from minimol.models.tiny_screen import TinyScreen, event_probability
    from minimol.seeding import set_seed
    from minimol.training.loop import amp_context, move_batch, set_cosine_lr
    from minimol.training.losses import masked_huber
    from minimol.training.reg_array_data import ArrayRegDataset, load_cache
    from minimol.training.reg_array_train import forward_batch, make_loader
    from minimol.training.reg_length_batches import RegLengthBatchSampler
    from minimol.training.train_tiny_screen import TRAIN_THRESHOLDS

    started = time.monotonic()
    manifest, parts = load_cache(args.cache)
    arrays = parts['train']
    scaler = LabelScaler().fit(arrays['y'], arrays['mask'])
    device = torch.device('cuda:0')
    result = {'version': 'reg_runtime_v1', 'gpu': args.gpu, 'recipes': {}, 'cache': args.cache,
              'scope': 'Engineering throughput only. Length grouping changes order: no quality or exact old-run continuation claim.',
              'official_test_used': False, 'source_data_sha256': manifest['data_sha256']}

    def check_resources():
        if time.monotonic()-started > args.work_seconds:
            raise TimeoutError('bounded runtime profiling budget exhausted')
        if any(pid != os.getpid() for pid in gpu_processes(args.gpu)):
            raise RuntimeError('another GPU compute process appeared; stopping our profile')

    def loader(grouped):
        if not grouped:
            return make_loader(arrays, scaler, batch_size=128, shuffle=True, seed=11)
        dataset = ArrayRegDataset(arrays, scaler)
        generator = torch.Generator().manual_seed(11)
        sampler = RegLengthBatchSampler(arrays['lengths'], 128, generator=generator)

        def collate(indices):
            batch = dataset.collate(indices)
            batch['full_length_batch'] = bool(batch['pad_mask'].all())
            return batch

        return DataLoader(dataset, batch_sampler=sampler, generator=generator, collate_fn=collate)

    for grouped in [False, True]:
        check_resources()
        set_seed(11)
        model = TinyScreen('positional', n_assays=len(manifest['assays'])).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
        data = loader(grouped)
        iterator = iter(data)

        def step(batch, index, module=model, optim=optimizer, total_steps=len(data)*20):
            batch = move_batch(batch, device)
            optim.zero_grad(set_to_none=True)
            with amp_context(device, 'bf16'):
                mu, scale = forward_batch(module, batch)
                p = event_probability(mu, mu.new_tensor(TRAIN_THRESHOLDS), scale)
                event = (batch['y_raw'].unsqueeze(-1) > p.new_tensor(TRAIN_THRESHOLDS)).to(p.dtype)
                mask = batch['y_mask'].unsqueeze(-1).expand_as(p).to(p.dtype)
                loss = masked_huber(mu, batch['y_raw'], batch['y_mask'])+((p-event).square()*mask).sum()/mask.sum().clamp(min=1)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite runtime profile loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            set_cosine_lr(optim, index+1, total_steps, 3e-4)
            return float(loss.detach())

        for index in range(12):
            step(next(iterator), index)
        torch.cuda.synchronize()
        check_resources()
        full, examples = 0, 0
        tick = time.monotonic()
        for index in range(args.steps):
            batch = next(iterator)
            full += batch['full_length_batch']
            examples += len(batch['y_raw'])
            step(batch, index+12)
            if index % 32 == 31 and time.monotonic()-started > args.work_seconds:
                raise TimeoutError('runtime profile time exceeded')
        torch.cuda.synchronize()
        elapsed = time.monotonic()-tick
        stats = {'steps': args.steps, 'examples': examples, 'elapsed_seconds': elapsed,
                 'examples_per_second': examples/elapsed, 'full_length_batch_fraction': full/args.steps,
                 'steps_per_epoch': len(data)}
        # Profile a short separate window, outside throughput timing.
        check_resources()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as trace:
            for index in range(8):
                step(next(iterator), index+args.steps+12)
        ops = sorted(trace.key_averages(), key=lambda e: e.self_device_time_total, reverse=True)[:15]
        stats['top_device_ops'] = [{'name': e.key, 'calls': e.count,
            'self_device_microseconds': e.self_device_time_total,
            'self_cpu_microseconds': e.self_cpu_time_total} for e in ops]
        result['recipes']['length_grouped' if grouped else 'random'] = stats
        del step, trace, ops, optimizer, model, data, iterator
        gc.collect()
        torch.cuda.empty_cache()
    result['throughput_ratio'] = result['recipes']['length_grouped']['examples_per_second']/result['recipes']['random']['examples_per_second']
    result['elapsed_seconds'] = time.monotonic()-started
    check_resources()
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True)
    p.add_argument('--gpu', default='1', choices=['0', '1'])
    p.add_argument('--wait-seconds', type=int, default=900)
    p.add_argument('--work-seconds', type=int, default=240)
    p.add_argument('--steps', type=int, default=96)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    if not 0 <= args.wait_seconds <= 900 or not 1 <= args.work_seconds <= 240 or not 32 <= args.steps <= 128:
        raise ValueError('runtime profile bounds invalid')
    out = Path(args.out)
    if out.exists():
        raise ValueError('do not overwrite an existing profile')
    value = profile(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(value, indent=2)+'\n')
