import pytest
import torch

from minimol import research_rna_compact_ensemble as ensemble
from minimol.hub import core
from minimol.hub.core import read_json, write_json
from minimol.tracking import sha256_file


def test_equal_mean_parameters_and_no_parent_weights_needed(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)

    def forbidden(*args):
        raise AssertionError("old initialization weights must not be loaded at serving")

    monkeypatch.setattr(ensemble.models, "load_source", forbidden)
    members = []
    for seed, offset in zip([11, 29, 47], [1.0, 2.0, 3.0], strict=True):
        root = tmp_path / f"artifacts/member_{seed}"
        root.mkdir(parents=True)
        model = ensemble.models.FullGated()
        for p in model.parameters():
            p.data.zero_()
        model.head[-1].bias.data.fill_(offset)
        torch.save(model.state_dict(), root / "model.pt")
        write_json(root / "normalization.json", dict(mean=3.0, scale=2.0, fit_split="train"))
        write_json(
            root / "report.json",
            dict(
                schema="minimol_rna_pretrained_model_v1",
                family="gated63k",
                seed=seed,
                parameters=62753,
                completed_epochs=90,
                code_sha256=sha256_file(ensemble.models.__file__),
                dependencies=ensemble.models.dependencies(),
                files={p.name: sha256_file(p) for p in root.iterdir()},
            ),
        )
        members.append(dict(path=str(root), report_sha256=sha256_file(root / "report.json")))
    root = tmp_path / "artifacts/ensemble"
    write_json(
        root / "report.json",
        dict(
            schema="minimol_rna_compact_ensemble_v1",
            family="gated63k",
            members=members,
            weights=[1 / 3] * 3,
            parameters=188259,
            code_sha256=sha256_file(ensemble.__file__),
            model_runtime_sha256=sha256_file(ensemble.models.__file__),
        ),
    )
    r = ensemble.predict(root, [dict(sequence="A" * 25, assay_id=ensemble.ASSAY)])
    assert r[0]["prediction"] == 7.0
    report = read_json(root / "report.json")
    report["weights"] = [0.5, 0.25, 0.25]
    write_json(root / "report.json", report)
    with pytest.raises(ValueError, match="fixed ensemble/runtime"):
        ensemble.runtime(root)
