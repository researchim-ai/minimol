import numpy as np
import pytest
import torch
from torch import nn

from minimol.evaluation.reg_ensemble_metrics import (
    event_calibration,
    event_metrics,
    paired_interval,
    regression_metrics,
    win_summary,
)
from minimol.models.own_reg_ensemble import OwnRegEnsemble


def test_regression_directions_and_stratum_denominators_are_correct():
    rng = np.random.default_rng(19)
    y = rng.uniform(-1,4,(90,3))
    better = regression_metrics(y,y)
    worse = regression_metrics(y+rng.normal(size=y.shape),y)
    assert better['macro_mae']==0 and better['macro_rmse']==0
    wins = win_summary(better,worse)
    assert all(wins['macro_and_choice'].values())
    assert sum(v['rows'] for v in better['strata'].values())==len(y)
    with pytest.raises(ValueError,match='finite matching'):
        regression_metrics(y[:89],y)


def test_event_calibration_and_paired_interval_keep_probability_and_metric_semantics():
    rng = np.random.default_rng(31)
    y = rng.uniform(-1,4,(80,3))
    p = y+rng.normal(0,.2,y.shape)
    calibration = event_calibration(p,y)
    report,brier,nll = event_metrics(p,y,calibration)
    assert 0<=report['brier']<=1 and report['nll']>=0
    assert report['brier']==pytest.approx(brier.mean())
    assert report['nll']==pytest.approx(nll.mean())
    ci = paired_interval(brier,brier,np.array([str(i//2) for i in range(80)]))
    assert ci['descriptive_locus_bootstrap_CI95']==[0.,0.]
    assert ci['candidate_minus_reference']==0


def test_ensemble_mean_uses_point_predictions_and_forwards_the_same_mask():
    class Model(nn.Module):
        def __init__(self,offset,tuple_output=False):
            super().__init__()
            self.offset = nn.Parameter(torch.tensor(float(offset)))
            self.tuple_output = tuple_output

        def forward(self,x,pad_mask=None):
            assert pad_mask is mask
            out = x+self.offset
            return (out,torch.ones_like(out)) if self.tuple_output else out

    mask = torch.ones(2,3,dtype=torch.bool)
    model = OwnRegEnsemble(Model(1),Model(3,True)).eval()
    x = torch.zeros(2,3)
    torch.testing.assert_close(model(x,mask),x+2)
    assert model.parameter_count==2
