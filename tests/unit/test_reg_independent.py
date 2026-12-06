import numpy as np
import pandas as pd
import pytest

from minimol.data.sequences import reverse_complement, sequence_hash
from minimol.evaluation.reg_holdout_data import audit_holdout_metadata
from minimol.evaluation.reg_independent import compare_independent, freeze_evaluation


def metadata(sequences, chromosome, positions):
    return pd.DataFrame([{'sequence': s, 'sequence_hash': sequence_hash(s), 'chromosome': chromosome,
                          'group_id': f'chr{chromosome}:{p}'} for s, p in zip(sequences, positions, strict=True)])


def test_metadata_audit_is_label_free_and_merges_nearby_and_rc_objects():
    training = metadata(['AAAAAGGG'], '1', [100])
    held = metadata(['ACGTACGA', 'CCCCGGAA', 'TTTGCCAA'], '2', [100, 105, 300])
    groups, report = audit_holdout_metadata(training, held)
    assert report['holdout_groups'] == 2
    assert not report['labels_read']
    assert groups[sequence_hash('ACGTACGA')] == groups[sequence_hash('CCCCGGAA')]
    held = metadata(['ACGTACGA', reverse_complement('ACGTACGA')], '2', [100, 1000])
    assert audit_holdout_metadata(training, held)[1]['holdout_groups'] == 1


def test_train_chromosome_rc_overlap_and_unknown_loci_rejected():
    training = metadata(['AAAAAGGG'], '1', [100])
    with pytest.raises(ValueError, match='chromosomes overlap'):
        audit_holdout_metadata(training, metadata(['ACGTACGA'], '1', [1000]))
    with pytest.raises(ValueError, match='duplicate'):
        audit_holdout_metadata(training, metadata([reverse_complement('AAAAAGGG')], '2', [100]))
    held = metadata(['ACGTACGA'], '2', [100])
    held.loc[0, 'group_id'] = 'unknown'
    with pytest.raises(ValueError, match='coordinates'):
        audit_holdout_metadata(training, held)


def test_independent_comparison_requires_paired_seeds_groups_and_choice_guard():
    baseline = np.tile(np.linspace(.2, .6, 100), (3, 1))
    candidate = baseline*.9
    groups = np.repeat(np.arange(50).astype(str), 2)
    correct = np.ones((3, 100), dtype=bool)
    report = compare_independent(candidate, baseline, groups, correct, correct)
    assert report['evaluation_decision'] == 'PASS_ON_THIS_HOLDOUT'
    assert report['release_decision'] == 'NOT_READY'
    poor = correct.copy()
    poor[:, :2] = False
    assert compare_independent(candidate, baseline, groups, poor, correct)['evaluation_decision'] == 'NO_GO'
    with pytest.raises(ValueError, match='30'):
        compare_independent(candidate, baseline, np.array(['one']*100), correct, correct)
    with pytest.raises(ValueError, match='three'):
        compare_independent(candidate[:2], baseline[:2], groups, correct, correct)


def test_freezer_rejects_incomplete_stage_before_reading_data(tmp_path, monkeypatch):
    from minimol.evaluation import reg_independent

    monkeypatch.setattr(reg_independent, 'verify_receipts', lambda _: (None, {'status': 'running', 'completed': {}}))
    with pytest.raises(ValueError, match='completed confirmation'):
        freeze_evaluation(tmp_path/'stage', tmp_path/'nonexistent_data', tmp_path/'protocol.json')
    assert not (tmp_path/'protocol.json').exists()


def passing_stage(tmp_path):
    import hashlib
    import json
    import sys

    import torch

    from minimol.decision_lora import canonical
    from minimol.evaluation.reg_biological_confirmation import (
        biological_confirmation,
        read_biological_result,
    )
    from minimol.models.tiny_screen import event_probability
    from minimol.tracking import sha256_file

    root = tmp_path/'stage'
    root.mkdir()
    data = tmp_path/'data.parquet'
    data.write_bytes(b'not-read-as-test-labels')
    source = root/'source.txt'
    source.write_text('frozen')
    jobs, completed, results = [], {}, {}
    for seed in [11, 23, 47]:
        results[seed] = {}
        for recipe in ['huber', 'distribution', 'positional']:
            directory = root/'runs'/f'seed{seed}'/recipe
            directory.mkdir(parents=True)
            y = np.tile([1., 0.], (100, 1)).astype(np.float32)
            mu = np.ones_like(y) if recipe == 'huber' else y+(0.1 if recipe == 'distribution' else 0.)
            scale = np.full_like(y, .5)
            mask = np.ones_like(y, dtype=bool)
            thresholds = np.array([.25, .75], dtype=np.float32)
            p = event_probability(torch.from_numpy(mu), torch.from_numpy(thresholds), torch.from_numpy(scale)).numpy()
            expected = float(((p-(y[..., None] > thresholds))**2).mean())
            checkpoint = directory/'checkpoint_best.pt'
            checkpoint.write_bytes(b'fixture-weights-hash-only')
            report = {'seed': seed, 'recipe': recipe, 'data_sha256': sha256_file(data), 'source_hashes': {'fixture': 'same'},
                'official_test_used': False, 'official_validation_used': False, 'epochs_budget': 20, 'patience': 5,
                'held_out_thresholds': thresholds.tolist(), 'temperature': 1., 'checkpoint_sha256': sha256_file(checkpoint),
                'development_object_macro_brier': expected, 'param_count': 700000, 'per_assay': {'A': {}, 'B': {}}}
            (directory/'metrics.json').write_text(json.dumps(report))
            np.savez(directory/'development_predictions.npz', mu=mu, scale=scale, y=y, mask=mask,
                sequence_hash=np.arange(100).astype(str), locus_group=np.repeat(np.arange(50).astype(str), 2),
                held_out_thresholds=thresholds, temperature=np.array([1.], dtype=np.float32))
            results[seed][recipe] = read_biological_result(directory)
            name = f'seed{seed}_{recipe}'
            argv = [sys.executable, '-c', 'pass']
            outputs = [str(directory/'metrics.json'), str(directory/'development_predictions.npz')]
            jobs.append({'name': name, 'argv': argv, 'timeout_seconds': 1, 'expected_outputs': outputs})
            completed[name] = {'output_hashes': {p: sha256_file(p) for p in outputs},
                'argv_sha256': hashlib.sha256(canonical(argv).encode()).hexdigest()}
    (root/'confirmation.json').write_text(json.dumps(biological_confirmation(results)))
    argv = [sys.executable, '-c', 'pass']
    jobs.append({'name': 'report', 'argv': argv, 'timeout_seconds': 1, 'expected_outputs': [str(root/'confirmation.json')]})
    completed['report'] = {'output_hashes': {str(root/'confirmation.json'): sha256_file(root/'confirmation.json')},
                           'argv_sha256': hashlib.sha256(canonical(argv).encode()).hexdigest()}
    plan = {'version': 2, 'gpu': '', 'journal_dir': str(root/'execution'), 'max_wall_seconds': 30,
            'input_hashes': {str(source): sha256_file(source)}, 'jobs': jobs}
    (root/'execution_plan.json').write_text(json.dumps(plan))
    (root/'execution').mkdir()
    (root/'execution/status.json').write_text(json.dumps({'status': 'completed', 'completed': completed,
        'plan_sha256': sha256_file(root/'execution_plan.json')}))
    return root, data


def test_protocol_freezes_weights_calibration_without_loading_test_and_detects_tampering(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path

    import torch

    stage, data = passing_stage(tmp_path)
    monkeypatch.setattr(pd, 'read_parquet', lambda *a, **k: pytest.fail('test labels must remain closed'))
    target = tmp_path/'protocol.json'
    protocol = freeze_evaluation(stage, data, target)
    assert not protocol['test_labels_opened']
    assert len(protocol['models']) == 6
    assert protocol == freeze_evaluation(stage, data, None)
    spec = importlib.util.spec_from_file_location('reg_eval', Path(__file__).parents[2]/'scripts/evaluate_reg_independent.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    protocol['models'][0]['temperature'] = 2.
    target.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match='protocol differs'):
        module.evaluate(target, tmp_path/'out', torch.device('cpu'))
    assert not target.with_suffix('.opened.json').exists()
