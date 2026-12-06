"""Launch checks and receipts for the separately allocated multisource study."""
import json
import time
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def budget_ledger(parent, parent_remaining, new_seconds, authorization):
    if new_seconds != 10800 or not authorization.strip() or parent_remaining < 0:
        raise ValueError('this study requires the recorded, separately authorized 3h allocation')
    return {'parent': parent, 'prior_budget_remaining_seconds': parent_remaining,
        'prior_budget_carried_into_this_study_seconds': 0,
        'prior_budget_reserved_seconds': parent_remaining,
        'new_allocation_seconds': new_seconds, 'study_cap_seconds': new_seconds,
        'authorization': authorization, 'budget_reset': False, 'gpu': '0'}


def smoke(config, root, deadline):
    """Exercise the REAL pretrain -> target -> export path on a disposable subset."""
    import torch

    from minimol.data.normalize import LabelScaler
    from minimol.training import reg_multisource as engine
    from minimol.training.reg_length_train import grouped_loader

    tick = time.monotonic()
    Path(root).mkdir(exist_ok=False)
    arrays, loaders, audit = engine.load_training(config, 11)
    tiny = {split: {k: v[:(256 if split == 'train' else 512)] for k, v in values.items()}
            for split, values in arrays.items()}
    batches = {k: [next(iter(v))] for k, v in loaders.items()}
    scaler = LabelScaler().fit(tiny['train']['y'], tiny['train']['mask'])
    count = len(grouped_loader(tiny['train'], scaler, batch_size=128, shuffle=True, seed=11))
    original_loader = engine.load_training
    results = {}
    try:
        engine.load_training = lambda *_: (tiny, batches, audit)
        for arm in ['control', 'multisource']:
            admitted = {'status': 'PASS', 'pretrain_cycles': 2,
                'pretrain_updates_per_arm': 6, 'target_updates_per_arm': count}
            report, _ = engine.train_arm(dict(config, target_epochs=1), admitted,
                arm, 11, Path(root)/arm, deadline)
            results[arm] = {'updates': report['updates'],
                'encoder_stem_updated': report['encoder_stem_updated'],
                'scale_head_weights_unchanged': report['scale_head_weights_unchanged'],
                'export_max_difference': report['export_max_difference']}
    finally:
        engine.load_training = original_loader
    # Smoke weights are never selection candidates. Keep checks/reports, remove bulky temporaries.
    for path in Path(root).rglob('*'):
        if path.suffix in {'.pt', '.npz'}:
            path.unlink()
    torch.cuda.empty_cache()
    result = {'status': 'PASS', 'arms': results, 'elapsed_seconds': time.monotonic()-tick,
        'scope': 'disposable integration check; no quality comparison or promotion',
        'temporary_weights_removed': True, 'test_opened': False}
    atomic_json(Path(root)/'report.json', result)
    return result


def seal_outputs(root):
    root = Path(root)
    outputs = {}
    for folder in ['control', 'multisource', 'confirmation']:
        directory = root/folder
        if directory.exists():
            outputs.update({str(p): sha256_file(p) for p in directory.rglob('*') if p.is_file()})
    atomic_json(root/'outputs_manifest.json', {'output_hashes': outputs})


def worker(config, root, cap):
    import os

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('GPU0 only')
    from minimol.training.reg_multisource import profile, run_development
    root = Path(root)
    tick = time.monotonic()
    atomic_json(root/'progress.json', {'phase': 'integration_smoke', 'test_opened': False})
    smoke(config, root/'smoke', tick+120)
    atomic_json(root/'progress.json', {'phase': 'cost_admission', 'test_opened': False})
    admitted = profile(config, root, cap-(time.monotonic()-tick)-90)
    atomic_json(root/'progress.json', {'phase': 'development' if admitted['status'] == 'PASS' else 'budget_refused',
        'admission': admitted, 'test_opened': False})
    result = run_development(config, root, admitted, tick+cap-90)
    result.update(elapsed_seconds=time.monotonic()-tick, admission=admitted,
        new_allocation_seconds=cap, parameters=1819506)
    seal_outputs(root)
    atomic_json(root/'report.json', result)
    atomic_json(root/'progress.json', {'phase': 'completed', 'status': result['status'], 'test_opened': False})
    print(json.dumps(result), flush=True)
