import io
import re
import stat
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch

from minimol.research_rna_castillo_eval import interval, score_cohort
from minimol.research_rna_castillo_source import RangeReader, entries


class Response:
    def __init__(self, data, start, end, total, status=206):
        self.status_code = status
        self.headers = {"Content-Range": f"bytes {start}-{end}/{total}"}
        self.raw = io.BytesIO(data)
        self.closed = False

    def close(self):
        self.closed = True


class Session:
    def __init__(self, data, status=206):
        self.data, self.status = data, status
        self.calls = []

    def get(self, url, headers, **kwargs):
        a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", headers["Range"]).groups())
        r = Response(self.data[a : b + 1], a, b, len(self.data), self.status)
        self.calls.append(r)
        return r


def test_range_reader_opens_zip_without_full_download_and_obeys_budget():
    out = io.BytesIO()
    rng = np.random.default_rng(11)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("unneeded.bin", rng.bytes(200000))
        z.writestr("wanted.csv", "UTR,MRL\nACGT,2.0\n")
    data = out.getvalue()
    session = Session(data)
    reader = RangeReader("https://example.test/archive", len(data), 100000, session)
    with zipfile.ZipFile(reader) as z:
        assert len(entries(z)) == 2
        assert z.read("wanted.csv") == b"UTR,MRL\nACGT,2.0\n"
    assert reader.transferred < len(data) / 2
    assert all(r.closed for r in session.calls)
    with pytest.raises(ValueError, match="budget"):
        reader.seek(0)
        reader.read(100001)


def test_ignored_http_range_refused_before_body_read():
    session = Session(b"123456", status=200)
    reader = RangeReader("https://example.test/archive", 6, 10, session)
    with pytest.raises(ValueError, match="206"):
        reader.read(2)
    assert session.calls[0].raw.tell() == 0
    assert session.calls[0].closed


@pytest.mark.parametrize(
    "name,symlink", [("../escape.csv", False), ("/absolute.csv", False), ("link", True)]
)
def test_archive_paths_and_symlinks_are_refused(name, symlink):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        i = zipfile.ZipInfo(name)
        if symlink:
            i.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(i, b"x")
    with (
        zipfile.ZipFile(io.BytesIO(out.getvalue())) as z,
        pytest.raises(ValueError, match="unsafe"),
    ):
        entries(z)


def test_metadata_parser_does_not_select_outcomes(tmp_path, monkeypatch):
    from minimol import research_rna_castillo_inputs as data

    path = tmp_path / "Fig_S14.csv"
    path.write_text(
        "UTR,Reads,MRL\n" + "A" * 50 + ",100,DO_NOT_DECODE\n" + "N" * 50 + ",101,DO_NOT_DECODE\n"
    )
    original = pd.read_csv

    def restricted(path, **kwargs):
        assert set(kwargs["usecols"]) == {"UTR", "Reads"}
        return original(path, **kwargs)

    monkeypatch.setattr(data.pd, "read_csv", restricted)
    f = data.metadata_frame(tmp_path, "n50")
    assert f.valid.tolist() == [True, False]
    assert not {"MRL", "value"} & set(f)


def test_cluster_delta_is_paired_micro_mae():
    y = np.zeros(4)
    r = interval(y, np.ones(4), np.ones(4) * 2, np.array(["a", "a", "a", "b"]))
    assert r["delta"] == -1.0
    assert r["ci95"] == [-1.0, -1.0]
    assert r["groups"] == 2


def test_cohort_scoring_reports_all_seeds_and_predeclared_label_qc():
    n = 1230
    y = np.linspace(1.0, 6.0, n)
    f = pd.DataFrame(dict(group_id=[str(i // 2) for i in range(n)]))
    pred = {}
    for family, offset in [("gated63k", 0.1), ("reference", 0.3)]:
        for seed in [11, 29, 47]:
            pred[f"{family}_{seed}"] = y + offset
        pred[family + "_ensemble"] = y + offset
    labels = y.copy()
    labels[:10] = np.nan
    r = score_cohort(f, pred, labels)
    assert r["nonfinite_targets_excluded"] == 10
    assert len(r["metrics"]) == 8
    assert r["compact_primary_superiority_supported"]
    labels[:100] = np.nan
    with pytest.raises(ValueError, match="finite measured"):
        score_cohort(f, pred, labels)


def test_prediction_phase_cannot_read_raw_target_tables(tmp_path, monkeypatch):
    from minimol import research_rna_castillo_eval as evaluation
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    c = dict(
        models=[dict(family=f, seed=s) for f in ["gated63k", "reference"] for s in [11, 29, 47]],
        batch=512,
        transfer_context="explicit_cross_leader_test",
    )
    monkeypatch.setattr(evaluation, "protocol", lambda _: c)
    monkeypatch.setattr(
        evaluation,
        "inputs",
        lambda *_: pd.DataFrame(dict(sequence=["A" * 25, "C" * 50], record_id=["a", "b"])),
    )

    class Net(torch.nn.Module):
        def forward(self, x, mask):
            return torch.ones(len(x), device=x.device)

    monkeypatch.setattr(evaluation, "model", lambda *_: (Net(), dict(mean=2.0, scale=3.0)))

    def forbidden(*args, **kwargs):
        raise AssertionError("raw targets opened in prediction phase")

    monkeypatch.setattr(evaluation.pd, "read_csv", forbidden)
    r = evaluation.predict("unused", tmp_path / "artifacts/prediction")
    assert r["outcomes_numerically_decoded"] is False
    assert r["status"] == "ALL_PREDICTIONS_SAVED_BEFORE_TARGETS"
    with np.load(tmp_path / "artifacts/prediction/n50_predictions.npz") as z:
        np.testing.assert_array_equal(z["gated63k_ensemble"], [5.0, 5.0])


def test_reserved_group_roles_are_sequence_only_and_consistent():
    from minimol.research_rna_castillo_partition import role

    groups = [f"group{i}" for i in range(1000)]
    mapping = {g: role(g) for g in groups}
    assert mapping == {g: role(g) for g in reversed(groups)}
    assert set(mapping.values()) == {"transfer", "development", "future_test"}
    assert 150 < sum(v == "transfer" for v in mapping.values()) < 250
    assert 50 < sum(v == "future_test" for v in mapping.values()) < 150


def test_only_allocated_transfer_rows_are_numerically_decoded(tmp_path, monkeypatch):
    from minimol import research_rna_castillo_assess as evaluation
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(evaluation, "protocol", lambda _: dict())
    frame = pd.DataFrame(
        dict(record_id=["a", "b"], source_row=[0, 2], sequence=["A" * 25, "C" * 25])
    )
    monkeypatch.setattr(
        evaluation,
        "cohorts",
        lambda _: (dict(source="unused"), dict(n50=(frame, {}), n25=(frame, {}))),
    )
    monkeypatch.setattr(evaluation, "source_verify", lambda _: (tmp_path, {}))

    def raw(path, **kwargs):
        field = "MRL" if path.name == "Fig_S14.csv" else "MRL_avg"
        return pd.DataFrame(
            dict(
                UTR=["A" * 25, "G" * 25, "C" * 25],
                **{field: ["1.0", "DO_NOT_DECODE_FUTURE", "3.0"]},
            )
        )

    monkeypatch.setattr(evaluation.pd, "read_csv", raw)
    original = pd.to_numeric
    calls = []

    def decode(values, **kwargs):
        assert values.tolist() == ["1.0", "3.0"]
        calls.append(len(values))
        return original(values, **kwargs)

    monkeypatch.setattr(evaluation.pd, "to_numeric", decode)
    monkeypatch.setattr(
        evaluation, "score_cohort", lambda *_: dict(compact_primary_superiority_supported=False)
    )
    r = evaluation.assess("unused", tmp_path / "artifacts/assessment")
    assert calls == [2, 2]
    assert r["future_test_rows_scored"] == 0
    assert r["future_test_targets_numerically_decoded"] is False
    assert pd.read_parquet(
        tmp_path / "artifacts/assessment/n50_transfer_labels.parquet"
    ).value.tolist() == [1.0, 3.0]


def test_training_data_decodes_only_development_and_blocks_future_loader(tmp_path, monkeypatch):
    import json

    from minimol import research_rna_castillo_data as data
    from minimol.hub import core
    from minimol.tracking import sha256_file

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(data, "WORKSPACE", tmp_path)
    monkeypatch.setattr(data, "verify", lambda _: (tmp_path, {}))
    choices = {}
    for i in range(1000):
        g = f"group{i}"
        if data.allocated_role(g) == "development":
            choices.setdefault(data.training_role(g), g)
    root = tmp_path / "artifacts/partition"
    root.mkdir(parents=True)
    for cohort, length in [("n50", 50), ("n25", 25)]:
        f = pd.DataFrame(
            dict(
                record_id=[cohort + "a", cohort + "b"],
                source_row=[0, 2],
                sequence=["A" * length, "C" * length],
                cohort=[cohort] * 2,
                group_id=[choices["train"], choices["validation"]],
                role=["development"] * 2,
            )
        )
        f.to_parquet(root / f"{cohort}_development_inputs.parquet", index=False)
        pd.DataFrame(
            dict(
                record_id=[cohort + "closed"],
                source_row=[1],
                sequence=["G" * length],
                cohort=[cohort],
                group_id=["closed"],
                role=["future_test"],
            )
        ).to_parquet(root / f"{cohort}_future_test_inputs.parquet", index=False)
    (root / "report.json").write_text(
        json.dumps(dict(files={p.name: sha256_file(p) for p in root.glob("*.parquet")}))
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            dict(
                schema="minimol_rna_castillo_training_data_protocol_v1",
                partition="artifacts/partition",
                source="unused",
                pins={},
            )
        )
    )

    def raw(path, **kwargs):
        length, field = (50, "MRL") if path.name == "Fig_S14.csv" else (25, "MRL_avg")
        return pd.DataFrame(
            dict(
                UTR=["A" * length, "G" * length, "C" * length],
                **{field: ["1.0", "DO_NOT_DECODE_FUTURE", "3.0"]},
            )
        )

    monkeypatch.setattr(data.pd, "read_csv", raw)
    original = pd.to_numeric

    def decode(values, **kwargs):
        assert values.tolist() == ["1.0", "3.0"]
        return original(values, **kwargs)

    monkeypatch.setattr(data.pd, "to_numeric", decode)
    r = data.prepare(config, tmp_path / "artifacts/task")
    assert r["future_test_targets_numerically_decoded"] is False
    assert not (tmp_path / "artifacts/task/future_test_labels.parquet").exists()
    _, parts = data.load("artifacts/task")
    assert not set(parts["train"].group_id) & set(parts["validation"].group_id)
    with pytest.raises(ValueError, match="future test"):
        data.load("artifacts/task", ("future_test",))
