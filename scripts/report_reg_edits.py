#!/usr/bin/env python3
"""Compare matched held-element predictions and fixed-budget selection utility."""
import argparse
import json
from pathlib import Path

import numpy as np

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_edit_decisions import compare_edit_reports
from minimol.training.decision_workflow import atomic_json


def compare_runs(root):
    root = Path(root)
    _, state = verify_receipts(root)
    if not {'map_fit', 'paired_fit'} <= set(state['completed']):
        raise ValueError('both frozen producer fits must complete before comparison')
    reports = {m: json.loads((root/m/'result.json').read_text()) for m in ['map', 'paired']}
    predictions = {m: np.load(root/m/'test_predictions.npz', allow_pickle=False) for m in reports}
    a, b = (predictions[m] for m in ['map', 'paired'])
    if not np.array_equal(a['variant_id'], b['variant_id']) or not np.array_equal(a['y'], b['y']):
        raise ValueError('same measured variants and order required')
    ma, mb = (reports[m]['metadata'] for m in ['map', 'paired'])
    for key in ['seed', 'data_sha256', 'replay_sha256', 'initialization_sha256', 'schedule', 'effect_scales']:
        if ma[key] != mb[key]:
            raise ValueError('matched training identity differs: '+key)
    result = compare_edit_reports(reports['map']['test'], reports['paired']['test'])
    utility = {}
    for mode, report in reports.items():
        pools = report['test']['pools']
        utility[mode] = {k: float(np.mean([p['policies']['predicted_effect']['20'][k] for p in pools]))
            for k in ['mean_measured_effect', 'effect_hit_rate', 'regret']}
        utility[mode].update(parameters=report['param_count'],
            measured_pool_inference_seconds=report['inference']['test_pool_seconds'], epochs=report['epochs'])
    result.update(utility=utility, status='completed', release_decision='NOT_READY',
        scope='Matched architecture ablation, one seed and three held-out families; not a claim against all published models')
    atomic_json(root/'comparison.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True)
    print(json.dumps(compare_runs(p.parse_args().stage), indent=2))
