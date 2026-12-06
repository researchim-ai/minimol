import numpy as np

from minimol.evaluation.reg_validation_gap import crossfit_affine, diagnose, grouped_folds


def test_group_folds_and_affine_remove_known_bias_without_training_on_held():
    rng = np.random.default_rng(16)
    own = rng.normal(size=(1000, 3))
    y = own*1.2+.35
    groups = np.repeat(np.arange(500), 2)
    folds = grouped_folds(groups)
    assert np.all(folds[::2] == folds[1::2])
    calibrated, fits = crossfit_affine(own, y, groups)
    assert np.abs(calibrated-y).mean() < 1e-5
    assert all(f['fit_rows']+f['score_rows'] == len(y) for f in fits)
    # Changing targets only in fold0 must not change coefficients scored on fold0.
    changed = y.copy()
    changed[folds == 0] += .5
    other, _ = crossfit_affine(own, changed, groups)
    assert np.array_equal(calibrated[folds == 0], other[folds == 0])


def test_strata_gap_contributions_reconstruct_total():
    rng = np.random.default_rng(77)
    y = rng.normal(size=(1000, 3))*2
    ref = y+rng.normal(size=y.shape)*.3
    own = y+rng.normal(size=y.shape)*.5
    report = diagnose(own, ref, y, np.arange(len(y)))
    assert abs(sum(r['contribution_to_total_gap'] for r in report['max_activity_strata'])
               - report['raw_mae_gap']) < 1e-12
    assert report['raw_mae_gap'] > 0
    assert report['test_labels_read'] is False
