import numpy as np
import pytest
import torch

from minimol.training.reg_head_alignment import AlignedReadout
from minimol.training.reg_median_finish import eligible, fit_intercept, fold_intercept


def test_train_intercept_is_lad_median_robust_to_outlier_and_ignores_missing_target():
    mu = np.zeros((5, 3))
    y = np.array([[1., -2., 3.], [1., -2., 3.], [1., -2., 3.], [1., -2., np.nan], [1000., -200., 4.]])
    mask = np.isfinite(y)
    actual = fit_intercept(mu, y, mask)
    np.testing.assert_array_equal(actual, [1., -2., 3.])
    for alternative in [-1., 0., 2., 200.]:
        assert np.abs(y[:, 0]-actual[0]).sum() <= np.abs(y[:, 0]-alternative).sum()
    with pytest.raises(ValueError):
        fit_intercept(mu, y, np.ones_like(mask))


def test_bias_fold_changes_only_existing_three_biases_and_preserves_scale():
    torch.manual_seed(16)
    model = AlignedReadout('both').eval()
    x = torch.nn.functional.one_hot(torch.randint(0, 5, (4, 30)), 5).permute(0, 2, 1).float()
    old = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        mu, scale = model(x)
    fold_intercept(model, [.02, -.04, .03])
    with torch.no_grad():
        after, after_scale = model(x)
    torch.testing.assert_close(after, mu+torch.tensor([.02, -.04, .03]), atol=1e-6, rtol=1e-6)
    assert torch.equal(scale, after_scale)
    changed = [k for k, v in model.state_dict().items() if not torch.equal(old[k], v)]
    assert changed == ['residual.2.bias']
    assert sum(p.numel() for p in model.parameters()) == 1819506


def test_correction_cannot_bypass_weak_guard_or_calibrated_control():
    base = {'mae': .4, 'per_cell_mae': [.4]*3, 'strata_mae': {'weak': .25, 'moderate': .38, 'strong': .84}}
    good = {'mae': .39, 'per_cell_mae': [.39]*3, 'strata_mae': {'weak': .25, 'moderate': .37, 'strong': .82}}
    assert eligible(good, base, base, [-.02, -.01], [-.02, -.01])
    assert not eligible(good | {'strata_mae': dict(good['strata_mae'], weak=.26)}, base, base,
                        [-.02, -.01], [-.02, -.01])
    assert not eligible(good, good | {'mae': .38}, base, [-.02, -.01], [-.02, -.01])
