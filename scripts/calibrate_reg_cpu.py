#!/usr/bin/env python3
"""Refit CPU temperature on inner calibration only; preserve evaluated CUDA models."""
import argparse
import json

from minimol.reg_cpu_calibration import calibrate_cpu_bundle

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--package', required=True)
p.add_argument('--cache', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
print(json.dumps(calibrate_cpu_bundle(a.package, a.cache, a.out), indent=2))
