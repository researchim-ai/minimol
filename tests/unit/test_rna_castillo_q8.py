import copy

import numpy as np
import pandas as pd
import pytest
import torch

from minimol import rna_castillo_inference as native
from minimol import rna_castillo_q8 as q8
from minimol.research_rna_castillo_q8 import gate


def test_q8_error_bound_and_unchanged_norms_biases_gates(tmp_path):
    state = native.Network().state_dict()
    state["stem.0.weight"][0].zero_()
    packed = q8.pack(state)
    path = tmp_path / "q8.pt"
    torch.save(packed, path)
    restored = q8.unpack(torch.load(path, weights_only=True))
    for name, old in state.items():
        value = packed["state"][name]
        if isinstance(value, dict):
            assert value["q"].dtype == torch.int8
            assert value["q"].ne(-128).all()
            bound = value["scale"].reshape((-1,) + (1,) * (old.ndim - 1)) / 2 + 1e-7
            assert ((restored[name] - old).abs() <= bound).all()
        else:
            torch.testing.assert_close(restored[name], old, atol=0, rtol=0)
    assert torch.all(restored["stem.0.weight"][0] == 0)
    assert sum(t.numel() for t in restored.values()) == 37153


@pytest.mark.parametrize(
    "bad", ["nan_scale", "negative_scale", "shape", "dtype", "minus128", "missing", "float_nan"]
)
def test_q8_rejects_malformed_or_nonfinite_payload(bad):
    state = q8.pack(native.Network().state_dict())
    matrix = state["state"]["head.1.weight"]
    if bad == "nan_scale":
        matrix["scale"][0] = float("nan")
    elif bad == "negative_scale":
        matrix["scale"][0] = -1
    elif bad == "shape":
        matrix["q"] = matrix["q"][:, :1]
    elif bad == "dtype":
        matrix["q"] = matrix["q"].float()
    elif bad == "minus128":
        matrix["q"][0, 0] = -128
    elif bad == "missing":
        del state["state"]["gates"]
    elif bad == "float_nan":
        state["state"]["gates"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        q8.unpack(state)


def test_gate_requires_each_cohort_and_each_seed_not_only_pooled_mean():
    frame = pd.DataFrame(dict(value=np.linspace(1.0, 3.0, 20), cohort=["n25"] * 10 + ["n50"] * 10))
    original = {
        name: frame.value.to_numpy() + 0.5 for name in ["seed11", "seed29", "seed47", "ensemble"]
    }
    changed = copy.deepcopy(original)
    c = dict(
        max_relative_mae_degradation=0.005, max_p99_prediction_drift=0.05, max_storage_ratio=0.4
    )
    assert gate(c, frame, original, changed, 0.3)["passed"]
    changed["seed29"][:10] += 0.003
    changed["seed29"][10:] -= 0.003
    assert not gate(c, frame, original, changed, 0.3)["passed"]
    assert not gate(c, frame, original, original, 0.41)["passed"]


def test_public_prediction_requires_passed_gate_and_exact_context(monkeypatch):
    monkeypatch.setattr(
        q8, "manifest", lambda *args: (None, dict(validation_gate_status="FAIL"), None)
    )
    with pytest.raises(ValueError, match="gates"):
        q8.predict("/unused", dict(context=native.CONTEXT, sequences=["A" * 25]))
    with pytest.raises(ValueError, match="context"):
        q8.predict(
            "/unused", dict(context={**native.CONTEXT, "cell": "HepG2"}, sequences=["A" * 25])
        )
