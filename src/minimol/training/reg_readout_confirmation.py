"""Confirm the useful summary control with a new head seed before one test."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from minimol.models.reg_expanded import ExpandedReg
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_joint_functional import initialize
from minimol.training.reg_readout_probe import ResidualReadout, extract, validation


def qualified(report, baseline, baseline_cells):
    return (report['mae'] <= baseline*.995
            and all(c <= b*1.01 for c, b in zip(report['per_cell_mae'], baseline_cells, strict=True)))


def confirm(out):
    out = Path(out)
    start = time.monotonic()
    config = json.loads(Path('configs/evaluation/reg_functional_v1.json').read_text())
    manifest, arrays = load_author_cache(config['primary_cache'])
    device = torch.device('cuda:0')
    model, optimizer, scaler, metadata = initialize(config, manifest, device)
    primary = model.average.primary.eval()
    del optimizer
    data = {split: extract(primary, arrays[split], scaler, device) for split in ['train', 'validation']}
    torch.manual_seed(23)
    probe = ResidualReadout(primary, 'summary').to(device).train()
    optimizer = torch.optim.AdamW(probe.residual.parameters(), lr=3e-4, weight_decay=.01)
    baseline, _ = validation(probe.residual, data['validation'], 'summary')
    if abs(baseline['mae']-config['initial_validation_mae']) > 1e-6:
        raise ValueError('confirmation baseline parity failed')
    best, best_epoch, step, history = dict(baseline), 0, 0, []
    n = len(data['train']['y'])
    batches = math.ceil(n/128)
    generator = torch.Generator().manual_seed(23)
    meta = dict(metadata) | {'model_family': 'frozen_residual_readout_probe_v1', 'basis': 'summary',
        'seed': 23, 'encoder_frozen': True, 'epochs_budget': 16, 'test_labels_used': False,
        'param_count': sum(p.numel() for p in probe.parameters()), 'generic_fit_resume_supported': False,
        'initial_checkpoint_sha256': config['initialization_sha256']}
    save_checkpoint(out/'candidate.pt', probe, None, meta | {'validation': best, 'epoch': 0})
    for epoch in range(16):
        permutation = torch.randperm(n, generator=generator).to(device)
        for ids in permutation.split(128):
            optimizer.param_groups[0]['lr'] = 3e-4*.5*(1+math.cos(math.pi*step/(16*batches-1)))
            optimizer.zero_grad(set_to_none=True)
            mu = data['train']['mu'][ids]+probe.residual(data['train']['summary'][ids])
            loss = (mu-data['train']['y'][ids]).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.residual.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
        metric, _ = validation(probe.residual, data['validation'], 'summary')
        history.append({'epoch': epoch+1, 'step': step, **metric})
        if metric['mae'] < best['mae']:
            best, best_epoch = metric, epoch+1
            save_checkpoint(out/'candidate.pt', probe, None, meta | {'validation': best, 'epoch': best_epoch})
        print(json.dumps(history[-1]), flush=True)
        atomic_json(out/'progress.json', {'epoch': epoch+1, 'best': best, 'history': history})
    report = {'status': 'completed', 'baseline': baseline, 'best': best, 'best_epoch': best_epoch,
        'steps': step, 'seed': 23, 'elapsed_seconds': time.monotonic()-start, 'history': history,
        'qualified': qualified(best, baseline['mae'], baseline['per_cell_mae']),
        'test_labels_read': False, 'encoder_frozen': True}
    atomic_json(out/'report.json', report)
    return report


def evaluate(stage):
    from minimol.data.normalize import LabelScaler
    from minimol.evaluation.carbon_benchmark import paired_summary
    from minimol.tracking import sha256_file
    from minimol.training.reg_array_train import predict
    from minimol.training.reg_author_split_data import frame_arrays, load_public_frame
    stage = Path(stage)
    seed23 = json.loads((stage/'confirmation/report.json').read_text())
    parent = Path('artifacts/reg_readout_probe_v1')
    seed11 = json.loads((parent/'report.json').read_text())['results']['summary']
    if not (qualified(seed11['best'], seed11['baseline']['mae'], seed11['baseline']['per_cell_mae'])
            and seed23['qualified']):
        result = {'status': 'NO_GO', 'test_opened': False, 'reason': 'summary refinement confirmation failed'}
        atomic_json(stage/'comparison.json', result)
        return result
    # Model choice is fixed BEFORE reading test: seed11 summary, never better test seed.
    checkpoint = parent/'summary/candidate.pt'
    device = torch.device('cuda:0')
    model = ResidualReadout(ExpandedReg(), 'summary').to(device).eval()
    blob = load_checkpoint(checkpoint, model, map_location=device)
    if blob['metadata']['basis'] != 'summary' or blob['metadata']['seed'] != 11:
        raise ValueError('fixed candidate identity changed')
    scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
    manifest, arrays = load_author_cache('data/processed/malinois_full_author_v1')
    for path, digest in manifest['source_hashes'].items():
        if sha256_file(path) != digest:
            raise ValueError('public data source changed')
    from minimol.evaluation.decision_repair import verify_receipts
    verify_receipts('artifacts/reg_full_author_v1')
    reference = np.load('artifacts/reg_full_author_v1/test_comparison/malinois.npz')
    frame, _ = load_public_frame('data/raw/malinois', 'test')
    test = frame_arrays(frame)
    if (not np.array_equal(reference['sequence_hash'], test['sequence_hash'])
            or not np.array_equal(reference['y'], test['y'].astype(np.float32))
            or not np.array_equal(reference['mask'], test['mask'])):
        raise ValueError('reference test alignment failed')
    mu, _, y, mask = predict(model, test, scaler, device, 128)
    # Fixed frozen source is a reference, not another test-selected candidate.
    source_mu, _, sy, smask = predict(model.primary, test, scaler, device, 128)
    if not torch.equal(y, sy) or not torch.equal(mask, smask) or not bool(mask.all()):
        raise ValueError('source/test alignment failed')
    a, s, y = mu.numpy().astype(float), source_mu.numpy().astype(float), y.numpy().astype(float)
    r = reference['mu'].astype(float)
    per_cell = np.abs(a-y).mean(0)
    source_mae, reference_mae = float(np.abs(s-y).mean()), float(np.abs(r-y).mean())
    candidate_mae = float(per_cell.mean())
    paired = paired_summary(np.abs(a-y).mean(1), np.abs(r-y).mean(1), reference['locus_group'])
    report = {'status': 'completed', 'test_opened': True, 'candidate_test_mae': candidate_mae,
        'candidate_per_cell_mae': per_cell.tolist(), 'source_test_mae': source_mae,
        'malinois_test_mae': reference_mae, 'gain_vs_source': 1-candidate_mae/source_mae,
        'gap_to_malinois': candidate_mae-reference_mae,
        'beats_malinois': candidate_mae < reference_mae, 'candidate_parameters': 1819506,
        'malinois_parameters': 4107183, 'test_rows': len(y), 'test_used_for_selection': False,
        'selected_seed': 11, 'confirmation_seed': 23, 'seed11_validation': seed11['best'],
        'seed23_validation': seed23['best'], 'paired_vs_malinois': paired,
        'checkpoint_sha256': sha256_file(checkpoint), 'release': 'NOT_READY',
        'scope': 'known public test previously inspected in project; fixed encoder shared by both head seeds; no fresh holdout'}
    np.savez_compressed(stage/'test_predictions.npz', mu=a, source_mu=s, y=y,
        sequence_hash=test['sequence_hash'], locus_group=reference['locus_group'])
    atomic_json(stage/'comparison.json', report)
    return report
