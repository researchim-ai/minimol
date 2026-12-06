import json

import numpy as np
import pytest

from minimol import bbb_linear_inference as linear
from minimol import research_bbb as bbb
from minimol.tracking import sha256_file


def manifest(tmp_path):
    return dict(schema="minimol_bbb_linear_bundle_v1", train_prior=.72,
                code_sha256=sha256_file(linear.__file__), feature_code_sha256=sha256_file(bbb.__file__),
                weights_sha256=sha256_file(tmp_path / "linear.npz"))


def test_logistic_bundle_has_no_dependency_on_reference_labels(tmp_path):
    np.savez(tmp_path / "linear.npz", coefficient=np.zeros((1, 2048)), intercept=np.zeros(1))
    (tmp_path / "report.json").write_text(json.dumps(manifest(tmp_path)))
    result = linear.predict(tmp_path, [dict(smiles="CCO"), dict(smiles="invalid")])
    assert result[0]["probability"] == .5 and result[1]["probability"] == .72
    (tmp_path / "linear.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        linear.predict(tmp_path, [dict(smiles="CCO")])


def test_reference_molecules_or_labels_rejected_even_with_matching_hash(tmp_path):
    np.savez(tmp_path / "linear.npz", coefficient=np.zeros((1, 2048)), intercept=np.zeros(1),
             train_y=np.array([0, 1]))
    (tmp_path / "report.json").write_text(json.dumps(manifest(tmp_path)))
    with pytest.raises(ValueError, match="only coefficients"):
        linear.predict(tmp_path, [dict(smiles="CCO")])
