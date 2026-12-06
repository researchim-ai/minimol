import time

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.training import construct_reg_train as engine


def test_schedule_profile_resume_cannot_restart_warmup_or_shorten_horizon():
    lr=[engine.learning_rate(i,10,60,.0003) for i in range(600)]
    assert lr[0]==pytest.approx(.00003)
    assert lr[9]==pytest.approx(.0003)
    assert lr[10]==pytest.approx(.0003)
    assert lr[-1]==pytest.approx(0)
    assert all(a>=b for a,b in zip(lr[10:],lr[11:]))
    report=engine.campaign_admission({'construct_2m':300,'construct_4m':700},86400,60)
    assert report['status']=='PASS' and report['recipes']==['construct_2m']
    assert not report['horizon_cut'] and report['winner_encoder_seeds']==[11,23,47]


def test_active_exposure_preserves_every_row_and_exact_boundary_without_rc_label_changes():
    ar={'codes':np.zeros((4,20),np.uint8),'lengths':np.full(4,20,np.int32),
        'y':np.array([[0.,0.,0.],[.5,0.,0.],[0.,2.,0.],[-1.,0.,0.]],np.float32),'mask':np.ones((4,3),bool)}
    scaler=LabelScaler().fit(ar['y'],ar['mask'])
    ds=engine.ActiveExposureDataset(ar,scaler)
    assert np.bincount(ds.ids).tolist()==[1,2,2,1]
    batch=ds.collate(list(range(6)))
    np.testing.assert_array_equal(batch['y_raw'].numpy(),ar['y'][ds.ids])
    assert batch['full_length_batch']


def test_construct_mid_epoch_resume_matches_complete_training_and_keeps_60_style_schedule(tmp_path,monkeypatch):
    rng=np.random.default_rng(9)
    ar={'codes':rng.integers(0,5,(4,200),dtype=np.uint8),'lengths':np.full(4,200,dtype=np.int32),
        'y':rng.normal(size=(4,3)).astype(np.float32),'mask':np.ones((4,3),bool),
        'sequence_hash':np.array(['a','b','c','d']),'locus_group':np.array(['a','b','c','d'])}
    arrays={'train':ar,'validation':ar}
    config={'device':'cpu','flanks':['ACGT'*75,'TGCA'*75],'epochs':3,'minimum_epochs':2,'patience':12,
        'batch_size':2,'lr':.0003,'ema_decay':.999,'save_steps':1}
    a=tmp_path/'baseline'
    full=engine.trial(config,arrays,'construct_2m',11,a,time.monotonic()+120)
    original=engine.save_resume

    class Interrupted(Exception):
        pass

    def stop(*args):
        original(*args)
        raise Interrupted()

    b=tmp_path/'recovered'
    monkeypatch.setattr(engine,'save_resume',stop)
    with pytest.raises(Interrupted):
        engine.trial(config,arrays,'construct_2m',11,b,time.monotonic()+120)
    monkeypatch.setattr(engine,'save_resume',original)
    resumed=engine.trial(config,arrays,'construct_2m',11,b,time.monotonic()+120)
    assert resumed['full_training_completed'] and resumed['updates']==6
    assert resumed['best']==full['best']
    x=torch.load(a/'resume.pt',weights_only=False)['model_state']
    y=torch.load(b/'resume.pt',weights_only=False)['model_state']
    assert all(torch.equal(x[k],y[k]) for k in x)
    c=tmp_path/'profile_then_full'
    profile=engine.trial(config,arrays,'construct_2m',11,c,time.monotonic()+120,stop_after_epochs=1)
    assert not profile['full_training_completed'] and profile['updates']==2
    final=engine.trial(config,arrays,'construct_2m',11,c,time.monotonic()+120)
    assert final['best']==full['best']
    z=torch.load(c/'resume.pt',weights_only=False)['model_state']
    assert all(torch.equal(x[k],z[k]) for k in x)
