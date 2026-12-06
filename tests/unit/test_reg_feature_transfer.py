from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from minimol.models.reg_gated import GatedReg
from minimol.training.reg_feature_transfer import load_encoder_initialization, pretrain_encoder


def arrays():
    rng = np.random.default_rng(13)
    return {'codes': rng.integers(0, 4, (8, 32), dtype=np.uint8),
            'lengths': np.full(8, 32), 'y': rng.normal(size=(8, 3)),
            'mask': np.ones((8, 3), bool),
            **{k: np.arange(8).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}


class ToyTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SimpleNamespace(transfer={'parent_sha256': 'a' * 64})

    def forward(self, x, pad_mask=None):
        return x[:, :4].mean(-1).repeat(1, 250)


def test_label_independent_pretraining_and_encoder_only_export(tmp_path, monkeypatch):
    monkeypatch.setattr('minimol.training.reg_feature_transfer.BassetFeatureTeacher', ToyTeacher)
    a = arrays()
    provenance = {'data_sha256': 'a' * 64, 'source_hashes': {'array_manifest': 'cache'}}
    kwargs = dict(provenance=provenance, epochs=3, stats_count=8, batch_size=4)
    report = pretrain_encoder(a, tmp_path / 'a', **kwargs)
    b = {**a, 'y': a['y'] * 100 + 73}
    pretrain_encoder(b, tmp_path / 'b', **kwargs)
    first = torch.load(tmp_path / 'a/encoder.pt', weights_only=True)
    second = torch.load(tmp_path / 'b/encoder.pt', weights_only=True)
    assert report['probe_after'] < report['probe_before']
    assert report['training_partition'] == 'train'
    for name, value in first['encoder_state'].items():
        torch.testing.assert_close(value, second['encoder_state'][name], rtol=0, atol=0)
    torch.manual_seed(11)
    model = GatedReg()
    heads = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith('encoder.')}
    load_encoder_initialization(model, tmp_path / 'a/encoder.pt')
    assert sum(p.numel() for p in model.parameters()) == 915375
    for name, value in heads.items():
        torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
    first['metadata']['training_partition'] = 'validation'
    torch.save(first, tmp_path / 'bad.pt')
    with pytest.raises(ValueError, match='train only'):
        load_encoder_initialization(model, tmp_path / 'bad.pt')


@pytest.mark.skipif(not Path('artifacts/basset_transfer_audit_v1/parent.pkl').exists(),
                    reason='local parent absent')
def test_real_teacher_frozen_padding_and_shared_features():
    from minimol.training.reg_feature_transfer import BassetFeatureTeacher
    teacher = BassetFeatureTeacher()
    teacher.train()
    assert not teacher.training
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not hasattr(teacher.backbone.network, 'branched')
    assert not hasattr(teacher.backbone.network, 'output')
    x = torch.nn.functional.one_hot(torch.arange(32) % 4, 5).T.float()[None]
    padded = torch.nn.functional.pad(x, (0, 9), value=17.)
    mask = torch.arange(41)[None] < 32
    expected = teacher(x)
    actual = teacher(padded, mask)
    assert expected.shape == (1, 1000)
    assert not expected.requires_grad
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_finetune_resume_matches_continuous(tmp_path):
    from minimol.training.reg_feature_gated_engine import train_feature_gated_recipe
    from minimol.training.reg_length_train import grouped_loader
    model = GatedReg()
    init = tmp_path / 'init.pt'
    provenance = {'data_sha256': 'a' * 64, 'source_hashes': {'array_manifest': 'cache'}}
    torch.save({'format': 'gated_basset_features_v1', 'encoder_state': model.encoder.state_dict(),
                'metadata': {'training_partition': 'train', **provenance}}, init)
    parts = {s: arrays() for s in ['train', 'validation', 'calibration']}
    kwargs = dict(provenance=provenance, split_version='fixture', initialization=init,
                  epochs=2, patience=0, batch_size=4, loader_factory=grouped_loader)
    train_feature_gated_recipe('gated_positional', parts, ['A', 'B', 'C'], tmp_path / 'whole', **kwargs)
    train_feature_gated_recipe('gated_positional', parts, ['A', 'B', 'C'], tmp_path / 'split',
                               stop_after_epochs=1, **kwargs)
    assert (tmp_path / 'split/rung_1.json').exists()
    assert not (tmp_path / 'split/metrics.json').exists()
    train_feature_gated_recipe('gated_positional', parts, ['A', 'B', 'C'], tmp_path / 'split',
                               resume_from=tmp_path / 'split/checkpoint_last.pt', **kwargs)
    a = torch.load(tmp_path / 'whole/checkpoint_last.pt', weights_only=False)
    b = torch.load(tmp_path / 'split/checkpoint_last.pt', weights_only=False)
    for k, v in a['model_state'].items():
        torch.testing.assert_close(v, b['model_state'][k], rtol=0, atol=0)
