#!/usr/bin/env python3
"""Generate bounded single-substitution candidates from training DNA; no activity labels."""
import argparse
import json
from pathlib import Path

from minimol.data.reg_candidates import generate_candidates
from minimol.training.reg_context_engine import load_context_data

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', default='data/processed/lentimpra_v1')
p.add_argument('--out', required=True)
p.add_argument('--seeds', type=int, default=16)
p.add_argument('--variants-per-seed', type=int, default=8)
a = p.parse_args()
out = Path(a.out)
if out.exists():
    raise ValueError('candidate output already exists')
frame, _ = load_context_data(a.data)
rows = generate_candidates(frame, seeds=a.seeds, variants_per_seed=a.variants_per_seed)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(''.join(json.dumps(row) + '\n' for row in rows))
print(json.dumps({'unmeasured_candidates': len(rows), 'experimental_labels_generated': 0}))
