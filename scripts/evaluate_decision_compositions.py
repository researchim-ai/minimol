#!/usr/bin/env python3
"""Score full compositional datasets, including all compound policy constraints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from minimol.data.decision_challenge import TASKS, VERSION, solve
from minimol.decision_lora import (
    fingerprint,
    load_records,
    rescale_probabilities,
    score_predictions,
)
from minimol.evaluation.decision_benchmark import paired_comparison
from minimol.evaluation.decision_challenge import score_challenge
from minimol.training.decision_workflow import atomic_json


def evaluate_compositions(data, out, *, kind=None, predictions=None, calibration=None,
                          baseline=None, split='development'):
    if Path(out).exists():
        raise ValueError('new evaluation output required')
    if bool(kind) == bool(predictions) or kind not in (None, 'rule', 'uniform'):
        raise ValueError('choose exactly one of predictions or rule/uniform')
    if split not in {'development', 'calibration'}:
        raise ValueError('only development/calibration; sealed test requires a separate protocol')
    records = load_records(data, required_splits=(split,))
    if any(r.split == 'test' or r.source != VERSION or r.task not in TASKS for r in records):
        raise ValueError('unexpected source/task or closed-test labels')
    selected = [r for r in records if r.split == split]
    digest = fingerprint(data)
    identity = None
    if predictions:
        raw = json.loads(Path(predictions).read_text())
        if raw['data_sha256'] != digest or raw['split'] != split:
            raise ValueError('prediction data/split mismatch')
        values = raw['predictions']
        score_predictions(selected, values)  # Reject corrupt raw probabilities before any rescaling.
        identity = raw.get('scoring_identity')
        if calibration:
            fitted = json.loads(Path(calibration).read_text())
            if (not identity or fitted['identity'] != identity or fitted['data_sha256'] != digest
                    or fitted['fit_split'] != 'calibration'):
                raise ValueError('calibration identity/data mismatch')
            values = [{**p, 'probabilities': rescale_probabilities(p['probabilities'], fitted['temperature'])} for p in values]
    else:
        if calibration:
            raise ValueError('rule/uniform controls do not consume model calibration')
        values = []
        for row in selected:
            expected = solve(row.state, row.task)
            probabilities = [1/len(row.options)]*len(row.options) if kind == 'uniform' else [
                float(type(o.value) is type(expected) and o.value == expected) for o in row.options]
            values.append({'id': row.id, 'codes': [o.code for o in row.options], 'probabilities': probabilities})
    result = {'data_sha256': digest, 'split': split, 'predictions': values,
              'source': str(predictions) if predictions else kind, 'calibration': str(calibration) if calibration else None,
              'scoring_identity': identity, **score_challenge(selected, values)}
    result['scope'] = 'Synthetic compositional '+split+'; compound constraints scored explicitly. No sealed-test evaluation or biological quality claim.'
    if baseline:
        comparator = json.loads(Path(baseline).read_text())
        if comparator['data_sha256'] != digest or comparator['split'] != split:
            raise ValueError('baseline data/split mismatch')
        result['paired_comparison'] = paired_comparison(selected, values, comparator['predictions'])
    atomic_json(out, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--kind', choices=['rule', 'uniform'])
    source.add_argument('--predictions')
    p.add_argument('--calibration')
    p.add_argument('--baseline')
    p.add_argument('--split', choices=['development', 'calibration'], default='development')
    result = evaluate_compositions(**vars(p.parse_args()))
    print({k: v['accuracy'] for k, v in result['metrics'].items()})


if __name__ == '__main__':
    main()
