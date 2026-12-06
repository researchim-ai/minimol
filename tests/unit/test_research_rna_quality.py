import copy

import pandas as pd
import pytest
from test_research_rna_masked import dataset as dataset

from minimol import research_rna_quality as quality
from minimol.hub.core import digest, write_json
from minimol.tracking import sha256_file


def test_quality_matrix_pins_no_target_parsing_and_summary_recheck(dataset, monkeypatch):
    root, workspace, _ = dataset
    validation = pd.read_parquet(root / "validation.parquet")
    models = {f: {} for f in quality.FAMILIES}
    jobs = []
    gjobs = []
    reports = {}
    for family, offset in [
        ("fixed16", 0.4),
        ("projected16", 0.3),
        ("reference", 0.2),
        ("grouped16", 0.1),
    ]:
        module = quality.grouped if family == "grouped16" else quality.continuation
        for seed in quality.SEEDS:
            cfg = workspace / f"configs/{family}_{seed}.json"
            spec = (
                dict(
                    schema_version="minimol_rna_grouped_experiment_v1",
                    data=str(root),
                    data_report_sha256=sha256_file(root / "report.json"),
                    family=family,
                    seed=seed,
                    batch=1024,
                    epochs=90,
                )
                if family == "grouped16"
                else dict(
                    schema_version="minimol_rna_convergence_experiment_v1",
                    parent="artifacts/parent",
                    parent_report_sha256="0" * 64,
                    parent_checkpoint_sha256="0" * 64,
                    family=family,
                    seed=seed,
                )
            )
            spec = module.Experiment.model_validate(spec).model_dump()
            write_json(cfg, spec)
            job = dict(family=family, seed=seed, config=str(cfg), config_sha256=sha256_file(cfg))
            (gjobs if family == "grouped16" else jobs).append(job)
            out = workspace / f"artifacts/{family}_{seed}"
            out.mkdir(parents=True)
            write_json(out / "experiment.json", spec)
            report = dict(
                family=family,
                seed=seed,
                completed_epochs=90,
                epochs=90,
                batch=1024,
                data=str(root),
                data_report_sha256=sha256_file(root / "report.json"),
                parameters=714681 if family == "reference" else 31681,
                best_epoch=70,
            )
            write_json(out / "report.json", report)
            reports[str(out)] = report
            pd.DataFrame(
                dict(
                    record_id=validation.record_id,
                    target=validation.value,
                    prediction=validation.value + offset,
                )
            ).to_parquet(out / "validation_predictions.parquet", index=False)
            models[family][str(seed)] = dict(path=str(out), sha256=sha256_file(out / "report.json"))
    pins = {}
    for key, items in [("convergence_protocol", jobs), ("grouped_protocol", gjobs)]:
        path = workspace / f"configs/{key}.json"
        p = dict(
            jobs=items,
            epochs=90,
            data_report_sha256=sha256_file(root / "report.json"),
            heldout_scoring=False,
            human_fit=False,
        )
        p["identity"] = digest(p)
        write_json(path, p)
        pins[key] = dict(path=str(path), sha256=sha256_file(path))
    collection = workspace / "configs/matrix.json"
    write_json(collection, dict(schema="minimol_rna_quality_collection_v1", models=models, **pins))

    def runtime(path):
        return None, dict(mean=3.0, scale=1.0, fit_split="train"), reports[str(path)]

    monkeypatch.setattr(quality.grouped, "runtime", runtime)
    monkeypatch.setattr(quality.continuation, "runtime", runtime)
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert not path.name.endswith("_labels.parquet")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    out = workspace / "artifacts/summary"
    r = quality.summarize(collection, out)
    assert r["development_win"] and r["all_seed_pairs_lower_mae"]
    assert r["relative_mean_mae_gain"] == pytest.approx(0.5)
    assert not r["heldout_labels_parsed_this_stage"] and r["prior_test_already_viewed"]
    bad = copy.deepcopy(r)
    bad["development_win"] = False
    write_json(out / "report.json", bad)
    with pytest.raises(ValueError, match="summary changed"):
        quality.verify(out)
    write_json(out / "report.json", r)
    reports[models["grouped16"]["11"]["path"]]["completed_epochs"] = 89
    with pytest.raises(ValueError, match="complete matched90epoch"):
        quality.compute(collection)


def test_incomplete_family_matrix_rejected_before_outputs(tmp_path):
    path = tmp_path / "collection.json"
    write_json(path, dict(schema="minimol_rna_quality_collection_v1", models={}))
    with pytest.raises(ValueError, match="fixed4family"):
        quality.summarize(path, tmp_path / "never")
    assert not (tmp_path / "never").exists()
