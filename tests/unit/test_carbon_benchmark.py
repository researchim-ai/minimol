import numpy as np
import pytest
from scipy.special import expit

from minimol.evaluation.carbon_benchmark import (
    fit_temperature,
    object_errors,
    paired_summary,
    prompt,
)


def test_masked_object_brier_and_invalid_probabilities():
    y = np.array([[0., np.nan, 0.], [2., 2., 2.]])
    mask = np.array([[True, False, False], [True, True, True]])
    p = np.full((2, 3, 4), .5)
    np.testing.assert_allclose(object_errors(p, y, mask), [.25, .25])
    p[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='finite probabilities'):
        object_errors(p, y, mask)


def test_calibration_and_paired_comparison():
    y, mask = np.zeros((3, 3)), np.ones((3, 3), bool)
    logits = np.full((3, 3, 4), -1.)
    t = fit_temperature(logits, y, mask)
    assert object_errors(expit(logits/t), y, mask).mean() < .1
    out = paired_summary(np.full(3, .1), np.full(3, .2), ['a', 'b', 'c'])
    assert out['candidate_minus_minimol_delta'] == pytest.approx(-.1)
    assert out['descriptive_group_ci95'][1] < 0


def test_prompt_contains_sequence_and_task_only():
    text = prompt('ACGT', 'K562', .75)
    assert '<dna>ACGT</dna>' in text
    assert '.75' in text
    assert 'Yes or No' in text
