#!/usr/bin/env python3
"""Train a compact task-context regressor on the prepared measured lentiMPRA corpus."""
import argparse
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.reg_context_engine import load_context_data, train_context_regressor

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', default='data/processed/lentimpra_v1')
p.add_argument('--out', required=True)
p.add_argument('--initialization')
p.add_argument('--epochs', type=int, default=24)
p.add_argument('--patience', type=int, default=6)
p.add_argument('--stop-after-epochs', type=int)
p.add_argument('--resume', action='store_true')
a = p.parse_args()
frame, manifest = load_context_data(a.data)
paths = ['scripts/train_reg_context.py', 'src/minimol/training/reg_context_engine.py',
         'src/minimol/models/reg_context.py', 'src/minimol/models/reg_gated.py',
         'src/minimol/models/tiny_screen.py', 'src/minimol/models/blocks.py',
         'src/minimol/training/loop.py', 'src/minimol/training/checkpoint.py',
         str(Path(a.data) / 'manifest.json')]
if a.initialization:
    paths.append(a.initialization)
provenance = {path: sha256_file(path) for path in paths}
train_context_regressor(frame, manifest, a.out, provenance=provenance,
    initialization=a.initialization, epochs=a.epochs, patience=a.patience,
    stop_after_epochs=a.stop_after_epochs, resume=a.resume)
