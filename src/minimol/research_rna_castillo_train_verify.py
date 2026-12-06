"""Verify all fresh RNA fits and CPU replay using TRAIN/validation only."""

import argparse

import numpy as np
import torch

from minimol import research_rna_castillo_fast as fast
from minimol import research_rna_castillo_models as models
from minimol import research_rna_castillo_train as train
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rna_castillo_data import load
from minimol.tracking import sha256_file


def artifact(path):
    root = (WORKSPACE / path).resolve()
    if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("local fresh-training artifact required")
    return root


def verify(config, out):
    c = read_json(config)
    if c["schema"] != "minimol_rna_castillo_fresh_verification_v1":
        raise ValueError("fixed six-fit verification required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("verification dependency changed")
    protocol = WORKSPACE / c["protocol"]
    p = train.protocol(protocol)
    _, parts = load(p["data"], ("train", "validation"))
    tr, val = parts["train"], parts["validation"]
    state = dict(
        mean=float(tr.value.mean()),
        scale=max(float(tr.value.to_numpy(float).std()), 1e-6),
        fit_split="train",
    )
    expected = {(family, seed) for family in p["families"] for seed in p["seeds"]}
    if len(c["runs"]) != 6:
        raise ValueError("all six fixed fits required;no best-seed filtering")
    seen = set()
    rows = []
    predictions = {}
    models.setup("cpu")
    ids = np.concatenate([np.flatnonzero(val.cohort.eq(cohort))[:16] for cohort in ["n25", "n50"]])
    sample = val.iloc[ids].reset_index(drop=True)
    x, lengths = train.arrays(sample, "cpu")
    steps = 30 * sum(
        (int(tr.sequence.str.len().eq(length).sum()) + p["batch"] - 1) // p["batch"]
        for length in [25, 50]
    )
    for path in c["runs"]:
        root = artifact(path)
        r = read_json(root / "report.json")
        key = (r["family"], r["seed"])
        if key not in expected or key in seen or r["status"] != "COMPLETED_FRESH_TRAINING":
            raise ValueError("complete unique fixed model required")
        seen.add(key)
        if (
            r["protocol_sha256"] != sha256_file(protocol)
            or r["completed_epochs"] != 30
            or r["optimizer_steps"] != steps
        ):
            raise ValueError("all complete epochs and matched updates required")
        if (
            r["future_test_labels_read"]
            or r["transfer_data_used"]
            or r["old_sample2019_weights_or_data_imported"]
        ):
            raise ValueError("fresh-only scope violated")
        for name, digest in r["files"].items():
            if "/" in name or name.startswith(".") or sha256_file(root / name) != digest:
                raise ValueError("training file changed")
        if read_json(root / "normalization.json") != state:
            raise ValueError("TRAIN-only normalization mismatch")
        if [h["epoch"] for h in r["history"]] != list(range(1, 31)):
            raise ValueError("incomplete epoch history")
        best = min(r["history"], key=lambda h: h["mae"])
        if r["best_epoch"] != best["epoch"]:
            raise ValueError("complete-epoch validation selection mismatch")
        with np.load(root / "validation_predictions.npz", allow_pickle=False) as data:
            if not np.array_equal(data["record_id"], val.record_id.to_numpy(str)):
                raise ValueError("prediction alignment mismatch")
            pred = data["prediction"].copy()
        score = train.scores(val, pred)
        if score != r["validation"] or score != {k: v for k, v in best.items() if k != "epoch"}:
            raise ValueError("validation metrics mismatch")
        net = fast.build(r["family"], r["seed"])
        net.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
        if sum(t.numel() for t in net.parameters()) != r["parameters"]:
            raise ValueError("parameter count mismatch")
        cpu = train.predictions(net, x, lengths, state)
        error = float(np.max(np.abs(cpu - pred[ids])))
        if error > 2e-5:
            raise ValueError("CPU replay failed")
        predictions[key] = pred
        rows.append(
            dict(
                family=r["family"],
                seed=r["seed"],
                run=str(root.relative_to(WORKSPACE)),
                model_sha256=r["files"]["model.pt"],
                report_sha256=sha256_file(root / "report.json"),
                parameters=r["parameters"],
                best_epoch=r["best_epoch"],
                fit_seconds=r["fit_seconds"],
                validation=score,
                cpu_replay_max_absolute_error=error,
            )
        )
    if seen != expected:
        raise ValueError("missing fixed model")
    ensembles = {}
    for family in p["families"]:
        pred = np.mean([predictions[(family, seed)] for seed in p["seeds"]], axis=0)
        ensembles[family] = train.scores(val, pred)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "verification.json", c)
    result = dict(
        schema="minimol_rna_castillo_fresh_verified_series_v1",
        status="PASS_FRESH_SIX_FITS_CPU_REPLAY",
        models=rows,
        validation_fixed_ensembles=ensembles,
        train_mean_control=train.scores(val, np.full(len(val), state["mean"])),
        total_fit_seconds=sum(row["fit_seconds"] for row in rows),
        cpu_replay_rows_per_model=len(ids),
        protocol_sha256=sha256_file(protocol),
        future_test_labels_read=False,
        transfer_labels_read=False,
        quality_scope="validation only;no independent quality promotion",
        weights_published=False,
        old_weights_rights_changed=False,
        verifier_sha256=sha256_file(__file__),
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    verify(args.config, args.out)


if __name__ == "__main__":
    main()
