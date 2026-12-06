import json

import numpy as np
import pandas as pd
import pytest
from test_research_specs import assembly_factory as assembly_factory

from minimol.hub.core import digest, read_json, write_json
from minimol.research_regression import (
    make_experiment,
    predict,
    raw_features,
    scale_features,
    train,
    verify,
)
from minimol.research_specs import build
from minimol.tracking import sha256_file


@pytest.fixture
def regression_case(assembly_factory, tmp_path):
    root = assembly_factory()
    manifest = read_json(root/'manifest.json')
    manifest.pop('identity')
    manifest['source']['kind'] = 'regression'
    manifest['source']['metric'] = 'mae'
    for split in ['train', 'validation']:
        path = root/f'{split}.parquet'
        frame = pd.read_parquet(path)
        frame['value'] = [float(len(s)/3) for s in frame.smiles]
        frame.to_parquet(path, index=False)
        manifest['files'][path.name] = sha256_file(path)
    manifest['identity'] = digest(manifest)
    write_json(root/'manifest.json', manifest)
    contract = tmp_path/'artifacts/contract'
    build(root, contract)
    config = tmp_path/'artifacts/experiment.json'
    make_experiment(contract/'bundle.json', config, epochs=3, seconds=20)
    return root, tmp_path, config


def test_descriptor_fit_is_train_only_and_does_not_change_with_validation():
    bits = __import__('scipy').sparse.csr_matrix(np.eye(3, dtype=np.float32))
    descriptors = np.array([[1., 2.], [3., 4.], [5., 6.]], np.float32)
    _, stats = scale_features(bits, descriptors)
    assert stats['mean'] == [3., 4.]
    frozen = json.dumps(stats)
    _, reused = scale_features(bits, descriptors+1000, stats)
    assert json.dumps(reused) == frozen


def test_train_reload_and_context_guard(regression_case, monkeypatch):
    root, workspace, config = regression_case
    original = pd.read_parquet
    def guarded(path, *args, **kwargs):
        assert path.name in {'train.parquet', 'validation.parquet', 'validation_predictions.parquet'}
        return original(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', guarded)
    out = workspace/'artifacts/model'
    report = train(config, out)
    assert report['parameters'] == 140929 and report['feature_width'] == 1032
    assert report['train_rows'] == 6 and report['normalization_fit_split'] == 'train'
    assert not report['test_labels_read'] and not report['pretrained_weights_used']
    assert verify(out)['rows'] == 4
    val = pd.read_parquet(root/'validation.parquet')
    actual = predict(out, val[['smiles', 'assay_id']].to_dict('records'))
    saved = pd.read_parquet(out/'validation_predictions.parquet')
    assert np.allclose([r['prediction'] for r in actual], saved.prediction, atol=1e-6)
    with pytest.raises(ValueError, match='context'):
        predict(out, [dict(smiles='CCO', assay_id='wrong')])
    card = read_json(out/'model_card.json')
    card['parameters'] = 1
    write_json(out/'model_card.json', card)
    with pytest.raises(ValueError, match='card content'):
        verify(out)
    (out/'model.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='artifact changed'):
        predict(out, [dict(smiles='CCO', assay_id='test')])


def test_rna_regression_network_uses_directional_features(assembly_factory, tmp_path):
    root = assembly_factory('rna', rna=True)
    contract = tmp_path/'artifacts/rna_contract'
    build(root, contract)
    config = tmp_path/'artifacts/rna_experiment.json'
    make_experiment(contract/'bundle.json', config, epochs=2, seconds=20)
    out = tmp_path/'artifacts/rna_model'
    report = train(config, out)
    assert report['parameters'] == 75393 and report['feature_width'] == 520
    assert verify(out)['rows'] == 4
    val = pd.read_parquet(root/'validation.parquet')
    records = val[['sequence', 'assay_id', 'chemistry', 'cell', 'cds_context']].to_dict('records')
    assert len(predict(out, records)) == 4
    with pytest.raises(ValueError):
        raw_features(pd.DataFrame([dict(sequence='ACGU')]), 'rna')


def test_binary_contract_is_not_silently_trained_as_regression(assembly_factory, tmp_path):
    contract = tmp_path/'artifacts/contract'
    build(assembly_factory(), contract)
    with pytest.raises(ValueError, match='regression task'):
        make_experiment(contract/'bundle.json', tmp_path/'artifacts/experiment.json')
