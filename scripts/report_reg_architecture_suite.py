#!/usr/bin/env python3
"""Compare completed architecture candidates on paired inner development only."""
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.evaluation.reg_gated_comparison import compare_gated
from minimol.training.decision_workflow import atomic_json

roots = {name: Path(f'artifacts/reg_{name}_gpu0_v1') for name in ['gated', 'cell', 'attention']}
results = {}
for name, root in roots.items():
    _, state = verify_receipts(root)
    if state['status'] != 'completed':
        raise ValueError('all producers must complete')
    result = read_reg_result(root/'runs/seed11')
    report = result['report']
    if report['param_count'] > 1000000 or report['model_family'] != name+'_reg_v1' or report['seed'] != 11:
        raise ValueError('model identity/cap mismatch')
    results[name] = result
atomic_json(roots['attention']/'architecture_comparison.json', {
    'scope': 'single-seed development architecture screen; no independent superiority claim',
    'parameters': {name: r['report']['param_count'] for name, r in results.items()},
    'comparisons': {name: compare_gated(results[name], results['gated']) for name in ['cell', 'attention']},
    'release_decision': 'NOT_READY', 'official_test_used': False})
