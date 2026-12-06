#!/usr/bin/env python3
"""Compare continuous and interrupted/resumed CPU LoRA training."""
import argparse
import json

from minimol.training.decision_resume import prove_cpu_resume

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',required=True)
args=p.parse_args()
print(json.dumps(prove_cpu_resume(args.out),indent=2))
