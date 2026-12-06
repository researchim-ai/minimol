#!/usr/bin/env python3
"""Bounded train-only optimization diagnostic; not a generalization benchmark."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from minimol.models.specialist_adapters import encode_flank, malinois_model
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_assay_objectives import masked_l1_assay_kl

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--recipe', choices=['author_adam', 'current_adamw'], required=True)
p.add_argument('--out', required=True)
p.add_argument('--steps', type=int, default=32)
a = p.parse_args()
if not 1 <= a.steps <= 64:
    raise ValueError('bounded diagnostic: 1..64 updates')
out = Path(a.out)
if out.exists():
    raise ValueError('cannot overwrite diagnostic')
out.mkdir(parents=True)
start = time.monotonic()
# Read only the existing training arrays; no validation or calibration labels.
root = Path('data/processed/malinois_array_v1/train')
ar = {k: np.load(root/(k+'.npy'), mmap_mode='r', allow_pickle=False)
      for k in ['codes', 'lengths', 'mask', 'y', 'sequence_hash']}
ids = np.flatnonzero((ar['lengths'] == 200) & ar['mask'].all(-1))
ids = ids[np.argsort(ar['sequence_hash'][ids])[:512]]
if len(ids) != 512:
    raise ValueError('512 complete training inserts required')
published, constants, blob = malinois_model()
set_seed(11)
# Construct from architecture args only: never load pretrained weights into student.
model = type(published)(**vars(blob['model_hparams'])).cuda()
assert not torch.equal(next(model.parameters()).cpu(), next(published.parameters()).cpu())
del published
count = sum(p.numel() for p in model.parameters())
assert count == 4107183
codes = torch.tensor(np.array(ar['codes'][ids]), device='cuda', dtype=torch.long)
insert = torch.nn.functional.one_hot(codes, 5).permute(0, 2, 1)[:, :4].float()
left = encode_flank(constants.MPRA_UPSTREAM[-200:]).cuda()[None]
right = encode_flank(constants.MPRA_DOWNSTREAM[:200]).cuda()[None]
x = torch.cat([left.expand(len(ids), -1, -1), insert, right.expand(len(ids), -1, -1)], -1)
y = torch.tensor(np.array(ar['y'][ids]), device='cuda', dtype=torch.float32)
mask = torch.ones_like(y, dtype=torch.bool)
if a.recipe == 'author_adam':
    optimizer = torch.optim.Adam(model.parameters(), **vars(blob['graph_hparams'])['optimizer_args'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=4096)
else:
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    # 4175updates/epoch,60epoch fixed horizon; no short-run compressed cosine.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4175*60)

def evaluate():
    model.eval()
    with torch.no_grad():
        outputs = torch.cat([model(x[i:i+128]) for i in range(0, len(x), 128)])
        return {'train_subset_mae': float((outputs-y).abs().mean()),
                'train_subset_loss': float(masked_l1_assay_kl(outputs, y, mask))}

before = evaluate()
torch.cuda.reset_peak_memory_stats()
losses = []
for step in range(a.steps):
    model.train()
    ids_batch = torch.randperm(len(x), device='cuda')[:128]
    batch = x[ids_batch]
    flip = torch.rand(len(batch), 1, 1, device='cuda') < .5
    batch = torch.where(flip, batch.flip([1, 2]), batch)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        output = model(batch)
        loss = masked_l1_assay_kl(output, y[ids_batch], mask[ids_batch])
    if not torch.isfinite(loss):
        raise ValueError('nonfinite training loss')
    loss.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError('nonfinite gradient')
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    scheduler.step()
    losses.append(float(loss.detach()))
after = evaluate()
torch.cuda.synchronize()
atomic_json(out/'result.json', {'status': 'COMPLETED_DIAGNOSTIC', 'recipe': a.recipe,
    'parameters': count, 'initialization': 'random, no pretrained weights',
    'before': before, 'after': after, 'losses': losses, 'optimizer_updates': a.steps,
    'batch_size': 128, 'subset_objects': 512, 'elapsed_seconds': time.monotonic()-start,
    'peak_bytes': torch.cuda.max_memory_allocated(), 'validation_used': False,
    'official_test_used': False, 'source_checkpoint_sha256': sha256_file(Path('artifacts/specialist_sources_v1/malinois_checkpoint.pt')),
    'subset_hash': __import__('hashlib').sha256('\n'.join(ar['sequence_hash'][ids]).encode()).hexdigest(),
    'limitations': 'Train-only short diagnostic, not model ranking. Batch128 vs author1076; random init vs warmstart; stochastic full-construct RC; not exact author training.'})
