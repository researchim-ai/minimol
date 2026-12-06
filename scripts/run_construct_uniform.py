#!/usr/bin/env python3
"""One prespecified uniform-sampling continuation within the existing allocation."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import run_construct_campaign as previous
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path('artifacts/reg_construct_uniform_v1')
PARENT = Path('artifacts/reg_construct_campaign_v1')
CONFIG = Path('configs/evaluation/reg_construct_uniform_v1.json')


def admission(epoch_seconds, available, epochs):
    required = ((epochs - 1) + 2 * epochs) * epoch_seconds * 1.3 + 600
    return {'status': 'PASS' if required < available else 'INSUFFICIENT_BUDGET',
            'reserved_seconds': required, 'horizon_epochs': epochs,
            'winner_encoder_seeds': [11, 23, 47], 'horizon_cut': False}


def worker(config):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('GPU0 only')
    from minimol.training.construct_reg_train import reference_guard, trial
    from minimol.training.reg_activity_corrector import score
    from minimol.training.reg_author_split_data import load_author_cache
    plan = StagePlan.model_validate_json((ROOT / 'execution_plan.json').read_text())
    state = json.loads((ROOT / 'execution/status.json').read_text())
    deadline = time.monotonic() + plan.max_wall_seconds - state['elapsed_seconds'] - 90
    _, arrays = load_author_cache(config['cache'])
    previous.ROOT = ROOT
    previous.gpu_resume_smoke(config, arrays, deadline)
    with np.load(config['validation_reference']) as ref:
        if (not np.array_equal(ref['sequence_hash'], arrays['validation']['sequence_hash'])
                or not np.array_equal(ref['y'], arrays['validation']['y'])):
            raise ValueError('validation reference identity changed')
        reference = score(torch.tensor(ref['malinois']), torch.tensor(ref['y']))
    recipe = 'construct_2m'
    profile_path = ROOT / 'profile.json'
    if profile_path.exists():
        profile = json.loads(profile_path.read_text())
    else:
        torch.cuda.reset_peak_memory_stats()
        profile = trial(config, arrays, recipe, 11, ROOT / 'trials/seed_11', deadline, stop_after_epochs=1)
        profile['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
        profile['quality_used_for_ranking'] = False
        atomic_json(profile_path, profile)
    admitted = admission(profile['cumulative_trial_seconds'], deadline - time.monotonic(), config['epochs'])
    if profile['peak_cuda_bytes'] > 20 * 1024**3:
        admitted['status'] = 'INSUFFICIENT_MEMORY'
    atomic_json(ROOT / 'admission.json', admitted)
    if admitted['status'] != 'PASS':
        atomic_json(ROOT / 'report.json', {'status': 'NOT_ADMITTED', 'admission': admitted, 'test_opened': False})
        return
    reports = {}
    passed = False
    for seed in [11, 23, 47]:
        reports[str(seed)] = trial(config, arrays, recipe, seed, ROOT / f'trials/seed_{seed}', deadline)
        passed = reference_guard(reports[str(seed)]['best'], reference, config['validation_target'])
        atomic_json(ROOT / 'selection.json', {'reports': reports, 'last_seed_pass': passed,
                                              'reference': reference, 'test_opened': False})
        if not passed:
            break
    confirmed = passed and len(reports) == 3
    comparison = {'test_opened': False}
    if confirmed:
        comparison = previous.evaluate_fixed(config, recipe, ROOT / 'trials/seed_11/candidate.pt')
    status = ('WIN_ON_KNOWN_PUBLIC_TEST' if comparison.get('public_test_gate_pass')
              else 'NO_GO_TEST' if confirmed else 'NO_GO')
    atomic_json(ROOT / 'report.json', {'status': status, 'three_seed_validation_pass': confirmed,
        'trials': reports, 'reference': reference, 'comparison': comparison,
        'test_opened': comparison['test_opened'], 'release': 'NOT_READY',
        'admission': admitted, 'new_allocation_seconds': 0,
        'output_hashes': {str(p): sha256_file(p) for p in (ROOT / 'trials').rglob('*') if p.is_file()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        worker(config)
        return
    if args.resume:
        run_stage(ROOT / 'execution_plan.json', resume=True)
        return
    if ROOT.exists():
        raise ValueError('existing campaign requires explicit --resume; no budget reset')
    parent, state = verify_receipts(PARENT)
    if state['status'] != 'completed':
        raise ValueError('parent must be completed and verified')
    if config['active_duplication'] or config['device'] != 'cuda:0':
        raise ValueError('uniform sampling on GPU0 is fixed')
    cap = parent.max_wall_seconds - state['elapsed_seconds']
    if cap <= 600:
        raise ValueError('insufficient original allocation')
    files = [__file__, str(CONFIG), 'docs/ConstructRegV2_Uniform.md',
             'tests/unit/test_construct_uniform_campaign.py', str(PARENT / 'report.json'),
             str(PARENT / 'execution/status.json'), str(PARENT / 'execution_plan.json')]
    inputs = dict(parent.input_hashes) | {str(Path(p)): sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT / 'budget_ledger.json', {'new_allocation_seconds': 0,
        'original_allocation_seconds': parent.max_wall_seconds,
        'parent_charged_seconds': state['elapsed_seconds'], 'campaign_cap_seconds': cap,
        'old_separate_reserve_carried_seconds': 0, 'budget_reset': False,
        'authorization': config['authorization'], 'gpu': '0'})
    plan = StagePlan(gpu='0', journal_dir=str(ROOT / 'execution'), input_hashes=inputs,
        max_wall_seconds=cap, jobs=[{'name': 'uniform',
        'argv': ['.venv/bin/python', __file__, '--worker'], 'timeout_seconds': cap - 30,
        'expected_outputs': [str(ROOT / 'report.json')]}])
    atomic_json(ROOT / 'execution_plan.json', plan.model_dump())
    run_stage(ROOT / 'execution_plan.json')


if __name__ == '__main__':
    main()
