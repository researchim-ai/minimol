#!/usr/bin/env python3
"""Export a verified completed development run, without release promotion."""
import argparse
import json

from minimol.reg_tiny_bundle import export_tiny_reg

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--run', required=True)
p.add_argument('--cache', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
print(json.dumps(export_tiny_reg(a.stage, a.run, a.cache, a.out), indent=2))
