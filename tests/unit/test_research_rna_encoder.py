import numpy as np
import pandas as pd
import pytest
import torch
from test_research_specs import assembly_factory as assembly_factory

from minimol.hub.core import read_json
from minimol.research_regression import make_experiment as make_reference
from minimol.research_regression import train as train_reference
from minimol.research_rna_encoder import (
    Encoder,
    encode,
    make_experiment,
    predict,
    preflight,
    train,
    verify,
)
from minimol.research_specs import build
from minimol.tracking import sha256_file


@pytest.fixture
def reference(assembly_factory, tmp_path):
    root = assembly_factory('rna', rna=True)
    contract = tmp_path/'artifacts/contract'
    build(root, contract)
    make_reference(contract/'bundle.json', tmp_path/'artifacts/mlp_experiment.json', epochs=2, seconds=20)
    model = tmp_path/'artifacts/mlp'
    train_reference(tmp_path/'artifacts/mlp_experiment.json', model)
    config = tmp_path/'artifacts/encoder_experiment.json'
    make_experiment(model, config, epochs=2, seconds=20)
    return root, tmp_path, model, config


def test_order_encoding_is_exact_and_rejects_implicit_transformations():
    x = encode(['AC'*25, 'CA'*25])
    assert x.shape == (2, 4, 50) and x.dtype == torch.float32 and x.is_contiguous()
    assert x[0, 0, 0] == 1 and x[0, 1, 1] == 1
    assert torch.equal(x.sum(2)[0], x.sum(2)[1]) and not torch.equal(x[0], x[1])
    for bad in ['ACGU', 'A'*49, 'A'*51, 'a'*50, 'N'*50]:
        with pytest.raises(ValueError, match='directional ACGT'):
            encode([bad])


def test_encoder_size_and_batch_independent_prediction():
    torch.manual_seed(11)
    model = Encoder().eval()
    assert sum(p.numel() for p in model.parameters()) == 40065
    x = encode(['AC'*25, 'CA'*25])
    with torch.no_grad():
        alone = model(x[:1])
        together = model(x)
    assert torch.allclose(alone, together[:1], atol=1e-6)
    assert not torch.allclose(together[:1], together[1:], atol=1e-6)
    with pytest.raises(ValueError, match='4channels'):
        model(x.transpose(1, 2))


def test_train_context_and_native_reload_without_test_labels(reference, monkeypatch):
    root, workspace, mlp, config = reference
    old_sha = sha256_file(mlp/'model.pt')
    original = pd.read_parquet
    def guarded(path, *args, **kwargs):
        assert path.name in {'train.parquet', 'validation.parquet', 'validation_predictions.parquet'}
        return original(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', guarded)
    out = workspace/'artifacts/encoder'
    report = train(config, out)
    assert report['parameters'] == 40065 and report['reference_parameters'] == 75393
    assert report['train_rows'] == 6 and report['completed_epochs'] == 2
    assert report['normalized_on'] == 'train only' and not report['pretrained_weights_used']
    assert old_sha == sha256_file(mlp/'model.pt')
    assert verify(out)['rows'] == 4
    rows = pd.read_parquet(root/'validation.parquet')[['sequence', 'assay_id', 'chemistry', 'cell', 'cds_context']].to_dict('records')
    output = predict(out, rows)
    saved = pd.read_parquet(out/'validation_predictions.parquet')
    assert np.allclose([r['prediction'] for r in output], saved.prediction, atol=1e-6)
    bad = dict(rows[0], chemistry='modified')
    with pytest.raises(ValueError, match='matched RNA'):
        predict(out, [bad])
    (out/'model.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='artifact changed'):
        predict(out, rows)


def test_reference_identity_is_checked_before_fit(reference):
    _, _, mlp, config = reference
    report = read_json(mlp/'report.json')
    assert report['modality'] == 'rna'
    (mlp/'report.json').write_text('{}')
    with pytest.raises(ValueError, match='reference report changed'):
        preflight(config)
