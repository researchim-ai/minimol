#!/usr/bin/env python3
"""Train the warm-started 1.76M multiscale encoder on the complete public train split."""
import argparse
import json
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_expanded_engine import train_expanded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', default='data/processed/malinois_full_author_v1')
    p.add_argument('--initialization', default='artifacts/reg_mae_refine_v1/run/candidate.pt')
    p.add_argument('--out', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after-epochs', type=int)
    a = p.parse_args()
    manifest, arrays = load_author_cache(a.cache)
    sources = ['scripts/train_reg_expanded.py', 'src/minimol/training/reg_expanded_engine.py',
               'src/minimol/models/reg_expanded.py',
               str(Path(a.cache)/'manifest.json')]
    result = train_expanded(arrays, manifest, a.out, initialization=a.initialization,
        provenance={p: sha256_file(p) for p in sources}, stop_after_epochs=a.stop_after_epochs, resume=a.resume)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
