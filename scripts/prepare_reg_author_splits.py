#!/usr/bin/env python3
"""Prepare all eligible author train/validation rows; test labels stay unopened."""
import argparse
import json

from minimol.training.reg_author_split_data import build_author_cache

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--raw', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
print(json.dumps(build_author_cache(a.raw, a.out)['counts']))
