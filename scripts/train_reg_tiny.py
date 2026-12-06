#!/usr/bin/env python3
"""One provenance-bound Reg recipe; preserves epoch-boundary resume state."""
import argparse
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.train_tiny_screen import (
    load_screen_rows,
    screen_provenance,
    train_tiny_recipe,
)

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', required=True)
p.add_argument('--split', required=True)
p.add_argument('--out', required=True)
p.add_argument('--recipe', choices=['huber', 'distribution', 'positional'], required=True)
p.add_argument('--seed', type=int, required=True)
p.add_argument('--epochs', type=int, default=20)
p.add_argument('--patience', type=int, default=5)
p.add_argument('--resume', action='store_true')
args = p.parse_args()
available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
if available < 8*1024**2:
    raise RuntimeError('Reg data preparation requires at least8GiB available host RAM; stage left resumable')
data, split, out = Path(args.data), Path(args.split), Path(args.out)
provenance = screen_provenance(data, split)
provenance['source_hashes']['train_reg_tiny.py'] = sha256_file(Path(__file__))
manifest, assays, grouped = load_screen_rows(data, split)
print({key: len(value) for key, value in grouped.items()}, flush=True)
train_tiny_recipe(args.recipe, grouped, assays, out, split_version=manifest['version'],
                  epochs=args.epochs, patience=args.patience, seed=args.seed, provenance=provenance,
                  resume_from=out/'checkpoint_last.pt' if args.resume and (out/'checkpoint_last.pt').exists() else None)
