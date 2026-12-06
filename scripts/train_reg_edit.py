#!/usr/bin/env python3
"""Fit a measured edit map or a matched paired-sequence baseline."""
import argparse
import json
from pathlib import Path

from minimol.data.satmut import load_satmut
from minimol.tracking import sha256_file
from minimol.training.reg_edit_engine import train_edits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/processed/satmut_decision_v1')
    p.add_argument('--out', required=True)
    p.add_argument('--mode', choices=['map', 'paired'], required=True)
    p.add_argument('--initialization', default='artifacts/reg_gated_features_v1/pretrain/encoder.pt')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--stop-after-epochs', type=int)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    variants, replay, manifest = load_satmut(a.data)
    sources = ['src/minimol/models/reg_edit.py', 'src/minimol/training/reg_edit_engine.py',
               'src/minimol/evaluation/reg_edit_decisions.py', 'src/minimol/evaluation/reg_query_replay.py',
               'scripts/train_reg_edit.py', str(Path(a.data)/'manifest.json')]
    result = train_edits(variants, replay, manifest, a.out, mode=a.mode, initialization=a.initialization,
        provenance={f: sha256_file(f) for f in sources}, epochs=a.epochs, patience=a.patience,
        steps=a.steps, stop_after_epochs=a.stop_after_epochs, resume=a.resume)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
