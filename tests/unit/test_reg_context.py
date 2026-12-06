import json
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from minimol.data.sequences import reverse_complement
from minimol.models.reg_context import ContextRegressor, reverse_complement_input
from minimol.training.reg_context_engine import context_statistics, train_context_regressor


def fixture():
    rng = np.random.default_rng(41)
    rows = []
    for split in ['train', 'validation', 'test']:
        for context in range(2):
            for i in range(3):
                core = ''.join(rng.choice(list('ACGT'), 200))
                obj = f'{split}:{context}:{i}'
                for seq in [core, reverse_complement(core)]:
                    rows.append({'sequence': seq, 'activity': context * 10 + i,
                        'pair_activity': context * 10 + i, 'context_id': context,
                        'object_id': obj, 'group_id': obj, 'split': split,
                        'paired_evaluation_eligible': True})
    return pd.DataFrame(rows)


def test_context_parameter_cap_and_acgtn_reverse_complement():
    model = ContextRegressor(['study:assay:A', 'study:assay:B', 'study:assay:C'])
    assert model.parameter_count < 1000000
    assert model.encoder.stem is not None
    x = torch.zeros(2, 5, 200)
    x[:, 4, 0] = 1
    x[:, 0, 1:] = 1
    rc = reverse_complement_input(x)
    assert rc[:, 4, -1].eq(1).all()
    torch.testing.assert_close(reverse_complement_input(rc), x, rtol=0, atol=0)
    assert model(x, torch.tensor([0, 2])).shape == (2,)


def test_train_scaling_and_balanced_sampler_resume(tmp_path):
    frame = fixture()
    train = frame.loc[frame['split'] == 'train']
    means, stds = context_statistics(train, 2)
    np.testing.assert_allclose(means, [1, 11])
    changed = frame.copy()
    changed.loc[changed['split'] == 'test', 'activity'] = 999
    actual = context_statistics(changed.loc[changed['split'] == 'train'], 2)
    np.testing.assert_array_equal(actual[0], means)
    np.testing.assert_array_equal(actual[1], stds)
    manifest = {'contexts': ['a', 'b'], 'data_sha256': 'a'*64}
    kw = dict(provenance={'fixture': 'same'}, epochs=2, patience=0, batch_size=6)
    train_context_regressor(frame, manifest, tmp_path / 'whole', **kw)
    train_context_regressor(frame, manifest, tmp_path / 'split', stop_after_epochs=1, **kw)
    assert not (tmp_path / 'split/result.json').exists()
    train_context_regressor(frame, manifest, tmp_path / 'split', resume=True, **kw)
    a = torch.load(tmp_path / 'whole/checkpoint_last.pt', weights_only=False)
    b = torch.load(tmp_path / 'split/checkpoint_last.pt', weights_only=False)
    for key, value in a['model_state'].items():
        torch.testing.assert_close(value, b['model_state'][key], rtol=0, atol=0)
    sequence = frame.iloc[0]['sequence']
    alternate = ('A' if sequence[0] != 'A' else 'C') + sequence[1:]
    request = tmp_path / 'candidates.jsonl'
    request.write_text(json.dumps({'sequence': alternate, 'reference_sequence': sequence,
        'context': 'a', 'label_kind': 'unmeasured_candidate', 'experimental_activity': None}) + '\n')
    output = tmp_path / 'predictions.jsonl'
    subprocess.run([sys.executable, 'scripts/predict_reg_context.py', '--checkpoint',
                    str(tmp_path / 'whole/checkpoint_best.pt'), '--input', str(request),
                    '--out', str(output)], check=True)
    prediction = json.loads(output.read_text())
    assert prediction['prediction_kind'] == 'model_estimate'
    assert prediction['experimental_activity'] is None
    assert np.isfinite(prediction['predicted_activity_delta'])
    assert prediction['predicted_activity_delta'] == (prediction['predicted_activity']
                                                      - prediction['predicted_reference_activity'])
