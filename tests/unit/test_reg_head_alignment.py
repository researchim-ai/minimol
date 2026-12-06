import time

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.tracking import sha256_file
from minimol.training import reg_head_alignment as alignment
from minimol.training.checkpoint import save_checkpoint
from minimol.training.reg_endtoend_finish import FullPointReg


@pytest.mark.parametrize('mode', ['residual', 'both'])
def test_cached_head_gradients_preserve_encoder_and_scale_and_match_dna_forward(mode):
    torch.manual_seed(10)
    model = alignment.AlignedReadout(mode).train()
    x = torch.nn.functional.one_hot(torch.randint(0, 5, (3, 30)), 5).permute(0, 2, 1).float()
    with torch.no_grad():
        features = model.primary.encoder(x)
        torch.testing.assert_close(model.from_features(features), model(x)[0])
    frozen = {k: v.clone() for k, v in model.state_dict().items()
              if k.startswith(('primary.encoder.', 'primary.scale_head.'))}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    alignment.update(model, optimizer, features, torch.randn(3, 3), 0.)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in frozen.items())
    assert any(p.grad is not None for p in model.residual.parameters())
    assert any(p.grad is not None for p in model.primary.head.parameters()) == (mode == 'both')
    assert sum(p.numel() for p in model.parameters()) == 1819506
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == (78292 if mode == 'both' else 56835)


def test_existing_head_fit_resumes_same_shuffle_optimizer_and_best_snapshot(tmp_path, monkeypatch):
    torch.manual_seed(19)
    model = FullPointReg().eval()
    scaler = LabelScaler().fit(np.array([[0., 1., 2.], [1., 2., 3.]]), np.ones((2, 3), bool))
    source = tmp_path/'source.pt'
    save_checkpoint(source, model, None, {'test_labels_used': False, 'scaler': scaler.state_dict()})
    data = {split: {'x': torch.randn(n, 144), 'y': torch.randn(n, 3)}
            for split, n in [('train', 260), ('validation', 32)]}
    probe = alignment.AlignedReadout('both')
    probe.load_state_dict(model.state_dict())
    initial, _ = alignment.measure(probe, data['validation'])
    config = {'initialization': str(source), 'initialization_sha256': sha256_file(source),
        'initial_validation_mae': initial['mae'], 'epochs': 3}
    a = tmp_path/'baseline'
    baseline, expected = alignment.fit(config, data, 'both', 11, a, time.monotonic()+60)
    original = alignment.save_resume

    class Interrupted(Exception):
        pass

    def stop(*args):
        original(*args)
        raise Interrupted()

    monkeypatch.setattr(alignment, 'save_resume', stop)
    b = tmp_path/'resumed'
    with pytest.raises(Interrupted):
        alignment.fit(config, data, 'both', 11, b, time.monotonic()+60)
    monkeypatch.setattr(alignment, 'save_resume', original)
    resumed, actual = alignment.fit(config, data, 'both', 11, b, time.monotonic()+60)
    assert np.array_equal(expected, actual)
    assert resumed['best'] == baseline['best']
    x = torch.load(a/'resume.pt', weights_only=False)['model_state']
    y = torch.load(b/'resume.pt', weights_only=False)['model_state']
    assert all(torch.equal(x[k], y[k]) for k in x)
