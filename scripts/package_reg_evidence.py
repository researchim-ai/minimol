#!/usr/bin/env python3
"""Freeze selected Reg family and evidence without reopening test labels."""
import argparse
import json

from minimol.reg_evidence_package import build_package, verify_package

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--followup')
p.add_argument('--cache')
p.add_argument('--out')
p.add_argument('--verify')
a = p.parse_args()
if a.verify:
    result = verify_package(a.verify)
else:
    if not all([a.followup, a.cache, a.out]):
        p.error('--followup, --cache and --out are required to build')
    result = build_package(a.followup, a.cache, a.out)
print(json.dumps(result, indent=2))
