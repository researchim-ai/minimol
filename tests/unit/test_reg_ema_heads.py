import time

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.tracking import sha256_file
from minimol.training import reg_ema_heads as engine
from minimol.training.checkpoint import save_checkpoint
from minimol.training.reg_head_alignment import AlignedReadout, measure


def test_ema_averages_only_heads_and_exports_one_unchanged_size_network():
    model = AlignedReadout('both').eval()
    ema = engine.EMAHeads(model, .75)
    before = {k: v.clone() for k, v in model.primary.encoder.state_dict().items()}
    old = model.residual[-1].bias.detach().clone()
    with torch.no_grad():
        model.residual[-1].bias.add_(4.)
    ema.update(model)
    torch.testing.assert_close(ema.residual[-1].bias, old+1.)
    assert int(ema.updates) == 1
    assert not any('encoder' in k for k in ema.state_dict())
    ema.export_to(model)
    assert all(torch.equal(before[k], v) for k, v in model.primary.encoder.state_dict().items())
    assert sum(p.numel() for p in model.parameters()) == 1819506


def test_full_head_ema_fit_interrupted_resume_preserves_student_average_and_best(tmp_path, monkeypatch):
    torch.manual_seed(17)
    model = AlignedReadout('both').eval()
    data = {k: {'x': torch.randn(n,144), 'y': torch.randn(n,3)} for k,n in [('train',260),('validation',32)]}
    scaler = LabelScaler().fit(np.zeros((2,3)), np.ones((2,3),bool))
    source = tmp_path/'source.pt'
    save_checkpoint(source, model, None, {'test_labels_used': False, 'scaler': scaler.state_dict()})
    initial, _ = measure(model,data['validation'])
    config = {'initialization': str(source), 'initialization_sha256': sha256_file(source),
        'initial_validation_mae': initial['mae'], 'epochs': 3, 'ema_decay': .999}
    _, a, _ = engine.fit(config, data, 11, tmp_path/'baseline', time.monotonic()+90)
    original = engine.save_resume

    class Interrupted(Exception):
        pass

    def stop(*args):
        original(*args)
        raise Interrupted()

    monkeypatch.setattr(engine,'save_resume',stop)
    with pytest.raises(Interrupted):
        engine.fit(config,data,11,tmp_path/'resumed',time.monotonic()+90)
    monkeypatch.setattr(engine,'save_resume',original)
    _, b, _ = engine.fit(config,data,11,tmp_path/'resumed',time.monotonic()+90)
    assert all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters(),strict=True))
    x = torch.load(tmp_path/'baseline/resume.pt',weights_only=False)['model_state']
    y = torch.load(tmp_path/'resumed/resume.pt',weights_only=False)['model_state']
    assert all(torch.equal(x[k],y[k]) for k in x)
