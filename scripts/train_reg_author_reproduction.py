#!/usr/bin/env python3
"""Bounded rung of full-public-train author-architecture/recipe reproduction."""
import argparse
import json

from minimol.tracking import sha256_file
from minimol.training.reg_author_reproduction import reproduce
from minimol.training.reg_author_split_data import load_author_cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--stop-after-epochs', type=int, required=True)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    manifest, arrays = load_author_cache('data/processed/malinois_full_author_v1')
    files = ['scripts/train_reg_author_reproduction.py', 'src/minimol/training/reg_author_reproduction.py']
    print(json.dumps(reproduce(arrays, manifest, a.out,
        provenance={f: sha256_file(f) for f in files}, stop_after_epochs=a.stop_after_epochs, resume=a.resume), indent=2))


if __name__ == '__main__':
    main()
