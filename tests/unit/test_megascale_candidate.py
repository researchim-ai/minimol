import json

import numpy as np
import pytest
import torch

from minimol import megascale_candidate as candidate
from minimol.megascale_cv import residual_network


@pytest.fixture
def package(tmp_path):
    net = residual_network()
    for p in net.parameters():
        p.data.zero_()
    net.site[-1].bias.data.fill_(1)
    for seed in [11, 29, 47]:
        torch.save(net.state_dict(), tmp_path / f"residual_seed{seed}.pt")
    np.savez(
        tmp_path / "ridge.npz",
        mean=np.zeros(601),
        scale=np.ones(601),
        coefficient=np.zeros(601),
        intercept=np.asarray(5),
    )
    (tmp_path / "quality.json").write_text(json.dumps(dict(test_assessed=False)))
    (tmp_path / "SOURCE_NOTICE.md").write_text("fixture notice")
    (tmp_path / "LICENSE-WEIGHTS").write_text("fixture licence")
    (tmp_path / "model.json").write_text(
        json.dumps(
            dict(
                schema="minimol_megascale_candidate_v1",
                id="fixture-model",
                method="residual0.5",
                seeds=[11, 29, 47],
                strength=0.5,
                scale=2,
                parameters=42077,
                runtime_sha256=candidate.module_hashes(),
                quality_sha256=candidate.sha(tmp_path / "quality.json"),
                units="raw ddG regression score",
                scope="development only",
            )
        )
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            dict(files={p.name: candidate.sha(p) for p in tmp_path.iterdir() if p.is_file()})
        )
    )
    return tmp_path


def test_native_correction_and_no_test_claim(package):
    ref = "ACDEFGHIKLMNPQRSTVWY" * 2
    rows = [
        dict(id="single", reference=ref, variant="V" + ref[1:]),
        dict(id="double", reference=ref, variant="VY" + ref[2:]),
    ]
    result = candidate.predict(package, rows)
    assert [r["stability_score"] for r in result] == [6, 7]
    assert [r["id"] for r in result] == ["single", "double"]
    assert all(
        r["parameters"] == 42077 and not r["new_test_assessed"] and r["research_only"]
        for r in result
    )
    assert all(r["seed_disagreement"] == 0 for r in result)


def test_untrained_wt_contract_and_changed_payload_rejected(package):
    ref = "A" * 40
    with pytest.raises(ValueError, match="one or two"):
        candidate.predict(package, [dict(id="wt", reference=ref, variant=ref)])
    (package / "residual_seed11.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="payload changed"):
        candidate.predict(package, [dict(id="x", reference=ref, variant="V" + ref[1:])])
