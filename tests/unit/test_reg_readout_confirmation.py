from minimol.training.reg_readout_confirmation import qualified


def test_qualification_requires_gain_and_cell_guard():
    baseline, cells = .4, [.4, .4, .4]
    assert qualified({'mae': .39, 'per_cell_mae': [.39, .39, .39]}, baseline, cells)
    assert not qualified({'mae': .399, 'per_cell_mae': [.399]*3}, baseline, cells)
    assert not qualified({'mae': .39, 'per_cell_mae': [.41, .38, .38]}, baseline, cells)
