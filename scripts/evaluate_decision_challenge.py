#!/usr/bin/env python3
"""Evaluate rule/uniform controls or a saved adapter on an exploratory challenge."""
from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

from minimol.data.decision_challenge import VERSION, solve
from minimol.decision_lora import fingerprint, inference_request, load_records
from minimol.evaluation.decision_challenge import score_challenge
from minimol.training.decision_workflow import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--kind', choices=['rule', 'uniform'])
    source.add_argument('--run')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-seconds', type=float, default=600)
    args = parser.parse_args()
    if Path(args.out).exists():
        raise ValueError('refusing to overwrite evaluation')
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        raise ValueError('positive finite inference budget required')
    started = time.monotonic()
    records = load_records(args.data, required_splits=('development',))
    if any(r.split != 'development' or r.source != VERSION for r in records):
        raise ValueError('only exploratory compositional development is allowed')
    for record in records:
        gold = next(o.value for o in record.options if o.code == record.answer)
        expected = solve(record.state, record.task)
        if type(expected) is not type(gold) or expected != gold:
            raise ValueError('label disagrees with formal rules')
    identity = {}
    predictions = []
    if args.run:
        from minimol.decision_runtime import DecisionModel

        model = DecisionModel.load(args.run, device=args.device)
        identity = {'model_version': model.model_version, 'scoring_identity': model.identity,
                    'confidence_status': 'uncalibrated on new rule compositions; restricted candidate likelihood',
                    'calibration_fitted_here': False}
        grouped = defaultdict(list)
        for record in records:
            grouped[record.group_id].append(record)
        for index, subset in enumerate(grouped.values(), start=1):
            if time.monotonic()-started >= args.max_seconds:
                raise TimeoutError('challenge inference budget exhausted')
            response = model.predict(inference_request(subset))
            if [a['question_id'] for a in response['answers']] != [r.id for r in subset]:
                raise ValueError('runtime question identity/order mismatch')
            predictions.extend({'id': a['question_id'], 'codes': a['codes'],
                                'probabilities': a['probabilities']} for a in response['answers'])
            if index % 16 == 0 or index == len(grouped):
                print(f'challenge groups {index}/{len(grouped)}; elapsed {time.monotonic()-started:.1f}s', flush=True)
    else:
        for record in records:
            expected = solve(record.state, record.task)
            probabilities = [1/len(record.options)]*len(record.options) if args.kind == 'uniform' else [
                float(type(o.value) is type(expected) and o.value == expected) for o in record.options]
            predictions.append({'id': record.id, 'codes': [o.code for o in record.options],
                                'probabilities': probabilities})
    result = {'data_sha256': fingerprint(args.data), 'split': 'development',
              'source': args.run or args.kind, 'predictions': predictions, **identity,
              **score_challenge(records, predictions), 'elapsed_seconds': time.monotonic()-started,
              'evaluator_sha256': fingerprint(__file__)}
    atomic_json(args.out, result)
    print({k: v['accuracy'] for k, v in result['metrics'].items()})


if __name__ == '__main__':
    main()
