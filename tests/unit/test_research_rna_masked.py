import numpy as np
import pandas as pd
import pytest
import torch

from minimol import research_rna_masked as masked
from minimol import research_rna_variable as data_runtime
from minimol.hub import core
from minimol.hub.core import digest, write_json
from minimol.tracking import sha256_file


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    rng = np.random.default_rng(11)
    raw = pd.DataFrame(
        [
            dict(
                utr="".join(rng.choice(list("ACGT"), 25 + i % 76)),
                set="random",
                total_reads=100,
                total=0.01,
                rl=3.0 + i / 200,
                len=25 + i % 76,
                **{str(j): 100 if j == 0 else 0 for j in range(13)},
            )
            for i in range(100)
        ]
    )
    frame, _ = data_runtime.assemble(raw, [])
    for split in ["train", "validation"]:
        frame[frame.split.eq(split)].to_parquet(root / f"{split}.parquet", index=False)
    for split, prefix in [("test", "test"), ("human_transfer_inputs", "human_transfer")]:
        p = frame[frame.split.eq(split)]
        p.drop(columns="value").to_parquet(root / f"{prefix}_inputs.parquet", index=False)
        p[["record_id", "value"]].to_parquet(root / f"{prefix}_labels.parquet", index=False)
    frame.iloc[:0].to_parquet(root / "quarantine.parquet", index=False)
    write_json(root / "task.json", dict(training=False, evaluation=False, publication=False))
    write_json(root / "length_coverage.json", {})
    report = dict(
        schema="minimol_rna_variable_data_v1",
        code_sha256=sha256_file(data_runtime.__file__),
        dependencies=data_runtime.dependencies(),
        files={p.name: sha256_file(p) for p in root.iterdir()},
    )
    report["identity"] = digest(report)
    write_json(root / "report.json", report)

    def config(family, seed=11, batch=512):
        path = tmp_path / f"configs/{family}_{seed}_{batch}.json"
        write_json(
            path,
            dict(
                schema_version="minimol_rna_masked_experiment_v1",
                data=str(root),
                data_report_sha256=sha256_file(root / "report.json"),
                family=family,
                seed=seed,
                batch=batch,
            ),
        )
        return path

    return root, tmp_path, config


@pytest.mark.parametrize("family,count", [("masked_gated", 30081), ("masked_optimus", 714681)])
def test_architecture_counts_and_padding_invariance_gradient(family, count):
    masked.setup("cpu")
    torch.manual_seed(11)
    model = masked.network(family).eval()
    assert sum(p.numel() for p in model.parameters()) == count
    x, m = masked.tensors(["A" * 25, "C" * 100], "cpu")
    dirty = x.clone()
    dirty[~m.expand_as(x)] = float("nan")
    assert torch.equal(model(x, m), model(dirty, m))
    invalid = m.clone()
    invalid[0, 0, -1] = False
    with pytest.raises(ValueError, match="contiguous CDS-aligned"):
        model(x, invalid)
    x.requires_grad_()
    model(x, m).sum().backward()
    assert (x.grad[~m.expand_as(x)] == 0).all()
    assert x.grad[m.expand_as(x)].abs().sum() > 0
    with pytest.raises(ValueError, match="mask required"):
        model(x[:, :, :50], m[:, :, :50])


def test_cpu_resume_is_identical_and_no_heldout_targets_opened(dataset, monkeypatch):
    root, workspace, config = dataset
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert not path.name.endswith("_labels.parquet")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    cfg = config("masked_gated", 29)
    full = workspace / "artifacts/full"
    a = masked.train(cfg, full, seconds=25)
    partial = workspace / "artifacts/partial"
    masked.train(cfg, partial, seconds=25, epoch_budget=7)
    resumed = workspace / "artifacts/resumed"
    b = masked.train(cfg, resumed, seconds=25, resume=partial / "checkpoint.pt")
    assert a["completed_epochs"] == b["completed_epochs"] == 30 and a["history"] == b["history"]
    x = torch.load(full / "model.pt", weights_only=True)
    y = torch.load(resumed / "model.pt", weights_only=True)
    assert all(torch.equal(x[k], y[k]) for k in x)
    assert masked.verify(resumed)["rows"] == len(original(root / "validation.parquet"))
    records = [
        dict(sequence="A" * 25, assay_id="GSM4084997|HEK293T|eGFP|chemistry_inferred_unmodified_U")
    ]
    assert np.isfinite(masked.predict(resumed, records)[0]["prediction"])
    records[0]["assay_id"] = "GSM3130435"
    with pytest.raises(ValueError, match="matched"):
        masked.predict(resumed, records)
    (resumed / "model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        masked.runtime(resumed)


def test_reference_finite_loss_replay_and_resume_rejects_batch_change(dataset):
    _, workspace, config = dataset
    out = workspace / "artifacts/reference"
    result = masked.train(config("masked_optimus"), out, seconds=25, epoch_budget=2)
    assert result["status"] == "INCOMPLETE_BUDGET" and np.isfinite(result["validation"]["mae"])
    assert masked.verify(out)["max_prediction_difference"] == 0
    with pytest.raises(ValueError, match="identical unfinished"):
        masked.train(
            config("masked_optimus", batch=1024),
            workspace / "artifacts/never",
            seconds=25,
            resume=out / "checkpoint.pt",
        )
    assert not (workspace / "artifacts/never").exists()


def test_training_rejects_changed_data_before_output(dataset):
    root, workspace, config = dataset
    cfg = config("masked_gated")
    (root / "train.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        masked.train(cfg, workspace / "artifacts/never")
    assert not (workspace / "artifacts/never").exists()
    with pytest.raises(ValueError, match="GPU0"):
        masked.setup("cuda:1")


def test_agent_gpu0_optin_is_scoped_and_gpu1_rejected(dataset, monkeypatch):
    from minimol import research

    _, workspace, config = dataset
    monkeypatch.setattr(research, "WORKSPACE", workspace)
    observed = []

    class Process:
        def wait(self, timeout):
            return 0

    def launch(*args, **kwargs):
        observed.append(kwargs["env"]["CUDA_VISIBLE_DEVICES"])
        return Process()

    monkeypatch.setattr(research.subprocess, "Popen", launch)
    cfg = config("masked_gated")
    for device, expected in [("cpu", ""), ("cuda:0", "0")]:
        request = dict(
            operation="rna.masked.train", parameters={"config": str(cfg), "device": device}
        )
        receipt = research.execute(
            request, workspace / f"artifacts/agent_{device.replace(':', '_')}"
        )
        assert receipt["device"] == device and observed[-1] == expected
    with pytest.raises(ValueError, match="GPU0"):
        research.prepare(
            dict(operation="rna.masked.train", parameters={"config": str(cfg), "device": "cuda:1"}),
            workspace / "artifacts/never",
        )
