#!/usr/bin/env python3
"""Recompute a paired exploratory comparison from saved, uncalibrated model outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from minimol.decision_lora import fingerprint, load_records
from minimol.evaluation.decision_benchmark import paired_comparison
from minimol.evaluation.decision_challenge import score_challenge
from minimol.training.decision_workflow import atomic_json


def compare(data, candidate, baseline, out):
    if Path(out).exists():
        raise ValueError('new comparison output required')
    records = load_records(data, required_splits=('development',))
    if any(r.split != 'development' for r in records):
        raise ValueError('exploratory development only')
    artifacts = [json.loads(Path(p).read_text()) for p in [candidate, baseline]]
    for artifact in artifacts:
        if artifact['data_sha256'] != fingerprint(data) or artifact['split'] != 'development':
            raise ValueError('comparison data/split identity mismatch')
        if artifact.get('temperature', 1.) != 1. or artifact.get('calibration'):
            raise ValueError('this comparison requires uncalibrated outputs')
    identities = [{k: v for k, v in a['scoring_identity'].items() if k != 'adapter_sha256'} for a in artifacts]
    if identities[0] != identities[1]:
        raise ValueError('base/tokenizer/context/dtype/scoring policy mismatch')
    result = {'data_sha256': fingerprint(data), 'split': 'development',
              'candidate_artifact_sha256': fingerprint(candidate), 'baseline_artifact_sha256': fingerprint(baseline),
              'candidate': score_challenge(records, artifacts[0]['predictions']),
              'baseline': score_challenge(records, artifacts[1]['predictions']),
              'paired_comparison': paired_comparison(records, artifacts[0]['predictions'], artifacts[1]['predictions']),
              'scope': 'Uncalibrated, paired exploratory challenge for this fixed prompt. Not independent test confirmation or exhaustive prompt optimization.'}
    atomic_json(out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['data', 'candidate', 'baseline', 'out']:
        parser.add_argument('--'+name, required=True)
    result = compare(**vars(parser.parse_args()))
    print(result['paired_comparison'])


if __name__ == '__main__':
    main()
