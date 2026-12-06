#!/usr/bin/env python3
"""Prepare train-only constraint counterfactuals, preserving the original evaluation."""
import argparse
import json

from minimol.data.decision_choice_curriculum import build_curriculum

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
p.add_argument('--max-variants', type=int, default=4)
a = p.parse_args()
print(json.dumps(build_curriculum(a.data, a.out, max_variants=a.max_variants), indent=2))
