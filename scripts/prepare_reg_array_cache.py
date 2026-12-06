#!/usr/bin/env python3
"""Prepare a verified LOCAL_USE mmap cache from official training rows only."""
import argparse
import time
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_array_data import save_partition
from minimol.training.train_tiny_screen import load_screen_rows, screen_provenance

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', required=True)
p.add_argument('--split', required=True)
p.add_argument('--out', required=True)
args = p.parse_args()
root = Path(args.out)
if root.exists():
    raise ValueError('cache directory already exists; do not overwrite')
available = next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
if available < 10*1024**2:
    raise RuntimeError('cache preparation requires10GiB available host RAM')
started = time.monotonic()
provenance = screen_provenance(Path(args.data), Path(args.split))
manifest, assays, grouped = load_screen_rows(Path(args.data), Path(args.split))
root.mkdir()
hashes = {}
for name, rows in grouped.items():
    hashes.update(save_partition(rows, root/name))
    print({'partition': name, 'rows': len(rows)}, flush=True)
atomic_json(root/'manifest.json', {'version': 'reg_array_cache_v1', 'assays': assays,
    'split_version': manifest['version'], **provenance, 'array_hashes': hashes,
    'cache_builder_sha256': sha256_file(Path(__file__)),
    'array_module_sha256': sha256_file(Path('src/minimol/training/reg_array_data.py')),
    'official_test_used': False, 'official_validation_used': False, 'license_status': 'LOCAL_USE',
    'elapsed_seconds': time.monotonic()-started})
