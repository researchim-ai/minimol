#!/usr/bin/env python3
"""Checkpointed retry using ONLY the unspent portion of the existing 3h budget."""
import argparse
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path('artifacts/reg_multisource_recovery_v1')
CONFIG = Path('configs/evaluation/reg_multisource_recovery_v1.json')


def gpu_smoke(config, root, deadline):
    import torch
    from torch.utils.data import DataLoader

    from minimol.training import reg_multisource as engine
    from minimol.training import reg_multisource_resume as recovery
    from minimol.training.reg_multisource_launch import smoke
    original_arm = engine.train_arm
    checks = {}

    class InterruptedForCheck(Exception):
        pass

    def exercise(cfg, admitted, arm, seed, output, limit):
        raw_loader = engine.load_training  # smoke supplies disposable subset/batches
        original_save = recovery.save_resume

        def load(*args):
            arrays, batches, audit = raw_loader(*args)
            loaders = {k: DataLoader(v, batch_size=None,
                generator=torch.Generator().manual_seed(seed+i)) for i, (k, v) in enumerate(batches.items())}
            return arrays, loaders, audit

        cfg = dict(cfg, pretrain_save_cycles=1, target_save_steps=1)
        engine.load_training = load
        try:
            reference = Path(output).with_name(arm+'_reference')
            recovery.train_arm(cfg, admitted, arm, seed, reference, limit)
            phase = 'pretrain' if arm == 'control' else 'target'

            def stop(path, bundle, optimizer, key, current_phase, state):
                original_save(path, bundle, optimizer, key, current_phase, state)
                if current_phase == phase:
                    raise InterruptedForCheck()

            recovery.save_resume = stop
            try:
                recovery.train_arm(cfg, admitted, arm, seed, output, limit)
            except InterruptedForCheck:
                pass
            else:
                raise ValueError('GPU interruption check was not exercised')
            recovery.save_resume = original_save
            result = recovery.train_arm(cfg, admitted, arm, seed, output, limit)
            a = torch.load(reference/'target/resume.pt', map_location='cpu', weights_only=False)['model_state']
            b = torch.load(Path(output)/'target/resume.pt', map_location='cpu', weights_only=False)['model_state']
            for k in a:
                torch.testing.assert_close(a[k], b[k], atol=1e-6, rtol=1e-6)
            checks[arm] = {'interrupted_phase': phase, 'passed': True,
                'bitwise_equal_all_model_states': all(torch.equal(a[k], b[k]) for k in a)}
            return result
        finally:
            recovery.save_resume = original_save
            engine.load_training = raw_loader

    engine.train_arm = exercise
    try:
        smoke(config, root, deadline)
    finally:
        engine.train_arm = original_arm
    atomic_json(Path(root)/'gpu_resume_checks.json', checks)


def work(config, phase):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('GPU0 only')
    from minimol.training import reg_multisource as engine
    from minimol.training.reg_multisource_launch import seal_outputs
    from minimol.training.reg_multisource_resume import train_arm
    status = json.loads((ROOT/'execution/status.json').read_text())
    remaining = config['remaining_at_creation']-status['elapsed_seconds']-30
    deadline = time.monotonic()+remaining
    tick = time.monotonic()
    original = engine.train_arm
    engine.train_arm = train_arm
    try:
        if phase == 'prepare':
            gpu_smoke(config, ROOT/'smoke', min(deadline, tick+120))
            admission = engine.profile(config, ROOT, remaining-(time.monotonic()-tick))
            admission['checkpoint_overhead_reserve_seconds'] = 180
            admission['required_seconds_with_confirmation'] += 180
            if admission['required_seconds_with_confirmation'] > admission['available_seconds_after_profile']:
                admission['status'] = 'INSUFFICIENT_BUDGET'
            atomic_json(ROOT/'admission.json', admission)
            print(json.dumps({'phase': 'prepared', 'admission': admission}), flush=True)
        else:
            admitted = json.loads((ROOT/'admission.json').read_text())
            result = engine.run_development(config, ROOT, admitted, deadline)
            seal_outputs(ROOT)
            inventory = json.loads((ROOT/'outputs_manifest.json').read_text())
            result.update(outputs=inventory, elapsed_this_attempt_seconds=time.monotonic()-tick,
                inherited_cap_seconds=config['remaining_at_creation'], new_allocation_seconds=0,
                checkpoint_policy='100 pretrain cycles / 250 target updates, exact replay')
            atomic_json(ROOT/'report.json', result)
            print(json.dumps(result), flush=True)
    finally:
        engine.train_arm = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=['prepare', 'train'])
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        work(config, args.worker)
        return
    if args.resume:
        run_stage(ROOT/'execution_plan.json', resume=True)
        return
    if ROOT.exists():
        raise ValueError('existing study; explicit --resume preserves cumulative budget')
    parent, state = verify_receipts(config['parent'])
    remaining = parent.max_wall_seconds-state['elapsed_seconds']
    if (state['status'] != 'failed' or 'stage terminated' not in state.get('error', '')
            or abs(remaining-config['remaining_at_creation']) > 1e-6):
        raise ValueError('interrupted source or inherited budget mismatch')
    files = [str(CONFIG), __file__, 'src/minimol/training/reg_multisource_resume.py',
        'tests/unit/test_reg_multisource_resume.py', 'docs/Reg_Multisource_Recovery.md',
        str(Path(config['parent'])/'execution/status.json'),
        str(Path(config['parent'])/'execution_plan.json')]
    inputs = dict(parent.input_hashes) | {str(Path(p)): sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT/'budget_ledger.json', {'parent': config['parent'], 'inherited_remaining_seconds': remaining,
        'parent_spent_seconds': state['elapsed_seconds'], 'new_allocation_seconds': 0,
        'budget_reset': False, 'gpu': '0', 'old_separate_reserved_seconds': 758.0129837789984,
        'authorization': 'user requested checkpoint repair and retry after interruption diagnosis'})
    jobs = [{'name': 'prepare', 'argv': ['.venv/bin/python', __file__, '--worker', 'prepare'],
        'timeout_seconds': 180, 'expected_outputs': [str(ROOT/'smoke/report.json'),
        str(ROOT/'smoke/gpu_resume_checks.json'), str(ROOT/'admission.json')]},
        {'name': 'train', 'argv': ['.venv/bin/python', __file__, '--worker', 'train'],
        'timeout_seconds': remaining-15, 'expected_outputs': [str(ROOT/'report.json')]}]
    plan = StagePlan(gpu='0', journal_dir=str(ROOT/'execution'), input_hashes=inputs,
        max_wall_seconds=remaining, jobs=jobs)
    atomic_json(ROOT/'execution_plan.json', plan.model_dump())
    run_stage(ROOT/'execution_plan.json')


if __name__ == '__main__':
    main()
