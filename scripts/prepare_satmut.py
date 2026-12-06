#!/usr/bin/env python3
"""Prepare verified measured SNVs and locus-purged activity replay."""
import argparse
import json

from minimol.data.satmut import prepare_satmut

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--raw', default='data/raw/satmut_kircher2019')
p.add_argument('--out', default='data/processed/satmut_decision_v1')
p.add_argument('--split', default='configs/data/satmut_element_split.json')
p.add_argument('--replay', default='data/processed/lentimpra_v1')
a = p.parse_args()
print(json.dumps(prepare_satmut(a.raw, a.out, split_config=a.split, replay_source=a.replay), indent=2))
