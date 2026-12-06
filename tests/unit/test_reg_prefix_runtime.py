import json

import numpy as np
import pytest

from minimol.models.construct_prefix import ConstructPrefixReg
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.reg_gated import GatedReg
from minimol.reg_ensemble_runtime import predict_sequences
from minimol.reg_prefix_runtime import load_prefix
from minimol.tracking import sha256_file
from minimol.training.checkpoint import save_checkpoint


def test_prefix_artifact_is_self_contained_and_variable_length_batch_matches_single(tmp_path):
    model = ConstructPrefixReg(
        ConstructRegV2(flanks=["ACGT" * 75, "TGCA" * 75]), GatedReg().encoder
    ).eval()
    path = tmp_path / "compact.pt"
    save_checkpoint(
        path, model, None, {"test_labels_used": False, "model_family": "construct_donor_prefix"}
    )
    manifest = {
        "schema": "minimol_reg_prefix_research_v1",
        "components": {"compact": {"path": "compact.pt", "sha256": sha256_file(path)}},
        "parameters": 2039033,
    }
    meta = tmp_path / "manifest.json"
    meta.write_text(json.dumps(manifest))
    loaded, _ = load_prefix(meta)
    sequences = ["A", "ACGT" * 25 + "N", "ACGT" * 50]
    together = predict_sequences(loaded, sequences, 3)
    separately = predict_sequences(loaded, sequences, 1)
    assert np.isfinite(together).all() and np.allclose(together, separately, atol=1e-5)
    manifest["components"]["compact"]["sha256"] = "0" * 64
    meta.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA256"):
        load_prefix(meta)
