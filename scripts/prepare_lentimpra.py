#!/usr/bin/env python3
"""Import real lentiMPRA measurements with published folds and safe chromosome splits."""
import argparse
import json

from minimol.data.lentimpra import prepare_lentimpra

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--raw', default='data/raw/lentimpra_agarwal2025')
p.add_argument('--out', default='data/processed/lentimpra_v1')
p.add_argument('--malinois-raw', default='data/raw/malinois')
a = p.parse_args()
result = prepare_lentimpra(a.raw, a.out, malinois_raw=a.malinois_raw)
print(json.dumps({k: result[k] for k in ['per_cell', 'split_counts', 'split_context_counts']}, indent=2))
