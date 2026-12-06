#!/usr/bin/env python3
"""Train full-public-split BassetSpatial-LR128 with a fixed16epoch schedule."""
import argparse
import json

from minimol.tracking import sha256_file
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_spatial_lr_engine import train_spatial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--stop-after-epochs', type=int)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    manifest, arrays = load_author_cache('data/processed/malinois_full_author_v1')
    reference = json.load(open('artifacts/reg_expanded_v1/run/training_result.json'))['best_validation_mae']
    files = ['scripts/train_reg_spatial_lr.py', 'src/minimol/models/reg_spatial_lr.py',
        'src/minimol/training/reg_spatial_lr_engine.py', 'artifacts/basset_transfer_audit_v1/parent.pkl',
        'artifacts/reg_expanded_v1/run/training_result.json']
    report = train_spatial(arrays, manifest, a.out, reference_mae=reference,
        provenance={f: sha256_file(f) for f in files}, stop_after_epochs=a.stop_after_epochs, resume=a.resume)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
