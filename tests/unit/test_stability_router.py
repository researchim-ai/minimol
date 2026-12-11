import json

import numpy as np
import pytest
import torch

from minimol import stability_router as router
from minimol.agent_rna import sha
from minimol.stability_candidates import additive_network


@pytest.fixture
def bundle(tmp_path):
    model = additive_network()
    for p in model.parameters():
        p.data.zero_()
    model.site[-1].bias.data.fill_(1)
    for seed in [11, 29, 47]:
        torch.save(model.state_dict(), tmp_path / f"additive_seed{seed}.pt")
    np.savez(
        tmp_path / "ridge.npz",
        coefficient=np.zeros(601),
        intercept=np.asarray(5),
        mean=np.zeros(601),
        scale=np.ones(601),
    )
    (tmp_path / "SOURCE_NOTICE.md").write_text("Fixture notice")
    (tmp_path / "LICENSE-WEIGHTS").write_text("Fixture weights")
    (tmp_path / "model.json").write_text(
        json.dumps(
            dict(
                schema="minimol_stability_router_v1",
                runtime_sha256={router.__file__: sha(router.__file__)},
                seeds=[11, 29, 47],
                scale=2,
                neural_parameters=95235,
                linear_parameters=602,
                total_parameters=95837,
                units="processed stability score",
            )
        )
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(files={p.name: sha(p) for p in tmp_path.iterdir() if p.is_file()}))
    )
    return tmp_path


def test_routes_on_inputs_preserving_order_and_parameter_counts(bundle):
    ref = "ACDEFGHIKLMNPQRSTVWY" * 2
    rows = [
        dict(id="double", reference=ref, variant="VY" + ref[2:]),
        dict(id="single", reference=ref, variant="V" + ref[1:]),
        dict(id="wt", reference=ref, variant=ref),
    ]
    result = router.predict(bundle, rows)
    assert [v["id"] for v in result] == ["double", "single", "wt"]
    assert [v["stability_score"] for v in result] == [5, 2, 0]
    assert [v["branch"] for v in result] == ["ridge", "additive_mean", "wt_zero"]
    assert [v["evaluated_parameters"] for v in result] == [602, 95235, 0]
    assert all(v["model_parameters"] == 95837 for v in result)
    assert all(v["research_only"] and v["exploratory_post_outcome_hypothesis"] for v in result)
    assert all(not v["test_assessed"] for v in result)


def test_unsupported_variant_refused(bundle):
    ref = "ACDEFGHIKLMNPQRSTVWY" * 2
    with pytest.raises(ValueError, match="two substitutions"):
        router.predict(bundle, [dict(id="triple", reference=ref, variant="VVV" + ref[3:])])
    with pytest.raises(ValueError, match="length"):
        router.predict(bundle, [dict(id="short", reference="ACD", variant="VCD")])


def test_changed_router_weight_is_rejected(bundle):
    (bundle / "additive_seed11.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="payload changed"):
        router.predict(bundle, [dict(id="x", reference="A" * 40, variant="V" + "A" * 39)])
