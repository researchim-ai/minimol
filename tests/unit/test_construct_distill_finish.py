import time

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.training import construct_distill_finish as engine
from minimol.training.checkpoint import save_checkpoint


def test_ema_time_constant_is_independent_of_batch_and_short_final_batch():
    assert engine.ema_decay(512) == pytest.approx(.999**4)
    assert engine.ema_decay(128)**4 == pytest.approx(engine.ema_decay(512))
    assert engine.ema_decay(32) > engine.ema_decay(512)


def test_fast_finish_interruption_restores_all_states_and_best_export(tmp_path,monkeypatch):
    rng = np.random.default_rng(9)
    ar = {'codes':rng.integers(0,5,(4,200),dtype=np.uint8),'lengths':np.full(4,200,np.int32),
        'y':rng.normal(size=(4,3)).astype(np.float32),'mask':np.ones((4,3),bool),
        'sequence_hash':np.array(['a','b','c','d']),'locus_group':np.array(['a','b','c','d'])}
    ar['teacher_mu'] = ar['y']*.5
    scaler = LabelScaler().fit(ar['y'],ar['mask'])
    flanks = ['ACGT'*75,'TGCA'*75]
    source = tmp_path/'source.pt'
    save_checkpoint(source,ConstructRegV2(flanks=flanks),None,
                    {'scaler':scaler.state_dict(),'test_labels_used':False})
    config = {'distillation_weight':.5,'source':str(source),'flanks':flanks,'device':'cpu','seed':11,'epochs':2,
        'batch_size':2,'lr':3e-5,'precision':'fp32','save_steps':1,'patience':3,
        'reference':{'mae':1.,'per_cell_mae':[1.]*3,'strata_mae':dict.fromkeys(['weak','moderate','strong'],1.)},
        'validation_target':0.}
    arrays = {'train':ar,'validation':ar}
    direct = tmp_path/'direct'
    a = engine.refine(config,arrays,direct,time.monotonic()+180)
    original = engine.save_resume

    class Interrupted(Exception):
        pass

    def stop(*args):
        original(*args)
        raise Interrupted()

    resumed = tmp_path/'resumed'
    monkeypatch.setattr(engine,'save_resume',stop)
    with pytest.raises(Interrupted):
        engine.refine(config,arrays,resumed,time.monotonic()+180)
    monkeypatch.setattr(engine,'save_resume',original)
    b = engine.refine(config,arrays,resumed,time.monotonic()+180)
    assert a['best'] == b['best'] and b['steps'] == 4
    x = torch.load(direct/'resume.pt',weights_only=False)['model_state']
    y = torch.load(resumed/'resume.pt',weights_only=False)['model_state']
    assert all(torch.equal(x[k],y[k]) for k in x)
    assert b['best']['mae'] <= b['initial']['mae']
    assert not b['test_opened'] and not b['three_seed_confirmation']
