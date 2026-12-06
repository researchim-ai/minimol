#!/usr/bin/env python3
"""Freeze one selected recipe/calibration before opening any official test labels."""
import argparse
import json

from minimol.evaluation.reg_independent import freeze_evaluation

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
r = freeze_evaluation(a.stage, a.data, a.out)
print(json.dumps({'selected_recipe': r['selected_recipe'], 'test_labels_opened': False, 'protocol': a.out}))
