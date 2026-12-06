
import numpy as np
import pytest
import torch

from minimol.errors import MinimolError
from minimol.models.specialist_adapters import SOURCE, HumanLegNet, malinois_model
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_specialist_engine import train_specialist_recipe

pytestmark = pytest.mark.skipif(not (SOURCE/'human_legnet/model.py').exists(), reason='optional pinned external source absent')


def test_official_networks_strict_load_and_rc_padding_invariance():
    if (SOURCE/'malinois_checkpoint.pt').exists():
        model, _, _ = malinois_model()
        assert sum(p.numel() for p in model.parameters()) == 4107183
        assert model.eval()(torch.zeros(2, 4, 600)).shape == (2, 3)
    model = HumanLegNet().eval()
    x = torch.nn.functional.one_hot(torch.arange(200)[None] % 4, 5).permute(0, 2, 1).float()
    a = model(x)
    rc = torch.cat([x[:, :4].flip([1, 2]), x[:, 4:]], 1)
    torch.testing.assert_close(a, model(rc))
    mask = torch.arange(200)[None] < 150
    x = x*mask[:, None]
    torch.testing.assert_close(model(x, mask), model(x[:, :, :150]), atol=1e-6, rtol=1e-5)


def test_human_legnet_resume_preserves_augmentation_rng(tmp_path):
    arrays = {s: {'codes': np.zeros((6, 200), dtype=np.uint8), 'lengths': np.full(6, 200),
        'y': np.tile([.2, .4, .6], (6, 1)), 'mask': np.ones((6, 3), bool),
        **{k: np.arange(6).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    args = dict(provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3, loader_factory=grouped_loader)
    full, resumed = tmp_path/'full', tmp_path/'resumed'
    train_specialist_recipe('human_legnet', arrays, ['A', 'B', 'C'], full, **args)
    with pytest.raises(MinimolError, match='interruption saved'):
        train_specialist_recipe('human_legnet', arrays, ['A', 'B', 'C'], resumed, stop_after_epochs=1, **args)
    train_specialist_recipe('human_legnet', arrays, ['A', 'B', 'C'], resumed,
        resume_from=resumed/'checkpoint_last.pt', **args)
    a, b = [torch.load(p/'checkpoint_last.pt', weights_only=False) for p in [full, resumed]]
    assert a['training_state']['history'] == b['training_state']['history']
    for key in a['model_state']:
        torch.testing.assert_close(a['model_state'][key], b['model_state'][key], atol=0, rtol=0)
