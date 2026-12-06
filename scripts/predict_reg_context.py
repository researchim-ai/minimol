#!/usr/bin/env python3
"""Score candidates with explicit context; predicted activity is not experimental truth."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol.models.reg_context import ContextRegressor
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint
from minimol.training.loop import resolve_device
from minimol.training.reg_context_engine import ContextDataset, predict_context

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint', required=True)
p.add_argument('--input', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
out = Path(a.out)
if out.exists():
    raise ValueError('prediction output already exists')
blob = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
meta = blob['metadata']
if meta.get('model_family') != 'reg_context_v1':
    raise ValueError('context-model checkpoint required')
records = [json.loads(line) for line in Path(a.input).read_text().splitlines() if line.strip()]
if not records or len(records) > 100000:
    raise ValueError('1..100000 candidate rows required')
contexts = meta['contexts']
for row in records:
    if row['context'] not in contexts:
        raise ValueError('unknown biological context')
    row['context_id'] = contexts.index(row['context'])
frame = pd.DataFrame(records)
frame['activity'] = 0.  # Dataset encoding placeholder only; never emitted as a label.
means, stds = np.asarray(meta['means']), np.asarray(meta['stds'])
device = resolve_device()
model = ContextRegressor(contexts).to(device)
load_checkpoint(a.checkpoint, model, map_location=device)
predicted = predict_context(model, ContextDataset(frame, means, stds), means, stds,
                            device, average_rc=False)
reference = None
if 'reference_sequence' in frame and frame['reference_sequence'].notna().all():
    ref = frame.copy()
    ref['sequence'] = ref['reference_sequence']
    reference = predict_context(model, ContextDataset(ref, means, stds), means, stds,
                                device, average_rc=False)
digest = sha256_file(a.checkpoint)
for i, row in enumerate(records):
    row.update(predicted_activity=float(predicted[i]), prediction_kind='model_estimate',
               model_sha256=digest)
    if reference is not None:
        row['predicted_reference_activity'] = float(reference[i])
        row['predicted_activity_delta'] = float(predicted[i] - reference[i])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(''.join(json.dumps(row) + '\n' for row in records))
