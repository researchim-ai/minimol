"""Replay frozen Rank scores/choices without opening heldout outcomes."""

import argparse

import numpy as np
import pandas as pd

from minimol import research_assay_rank as rank
from minimol import research_assay_rank_eval as ensemble
from minimol import research_rank_linear as linear
from minimol.hub.core import read_json, write_json
from minimol.tracking import sha256_file


def verify(device):
    rank.setup(device)
    root, dr = rank.load("artifacts/assay_rank_v1/data")
    data = np.load(root / "features.npz")
    x, mass = data["fingerprints"], data["mass"]
    validation = pd.read_parquet(root / "validation_inputs.parquet")
    arrays = rank.packed(validation, x, mass)
    rows = []
    for seed in rank.SEEDS:
        run = f"artifacts/assay_rank_v1/seed{seed}"
        model, _ = rank.runtime(run)
        cpu = rank.infer(model, arrays)
        other = rank.infer(model.to(device), arrays, device)
        valid = arrays[2]
        error = float(abs(cpu[valid] - other[valid]).max())
        saved = np.load(f"{run}/validation_scores.npz")["scores"]
        saved_error = float(abs(cpu[valid] - saved[valid]).max())
        assert error <= 1e-5 and saved_error <= 1e-5
        rows.append(dict(seed=seed, cpu_device_max_abs=error, saved_validation_max_abs=saved_error))
    f = pd.read_parquet(root / "test_inputs.parquet")
    entities = read_json(root / "entities.json")
    records = []
    for row in f.itertuples():
        q = rank.queries()[row.query_index]
        records.append(
            dict(
                candidates=[entities[int(i)]["smiles"] for i in row.indices],
                weights=dict(zip(rank.ASSAYS, q["weights"], strict=True)),
                max_mw=q["max_mw"],
            )
        )
    native = ensemble.predict("artifacts/assay_rank_v1/ensemble", records)
    small = linear.predict("artifacts/assay_rank_v1/linear_inference", records)
    saved = np.load("artifacts/assay_rank_v1/assessment/predictions_before_labels.npz")
    packed = rank.packed(f, x, mass)
    maximum = 0.0
    choice_disagreements = 0
    linear_disagreements = 0
    for i, rec in enumerate(native):
        valid = np.array(rec["eligible"])
        n = len(valid)
        if valid.any():
            maximum = max(
                maximum,
                float(
                    abs(
                        np.array(rec["scores"])[valid].astype(float)
                        - saved["ensemble"][i, :n][valid]
                    ).max()
                ),
            )
            choice_disagreements += int(
                rec["option_index"]
                != np.where(packed[2][i], saved["ensemble"][i], -np.inf).argmax()
            )
            linear_disagreements += int(
                small[i]["option_index"]
                != np.where(packed[2][i], saved["linear"][i], -np.inf).argmax()
            )
    assert maximum <= 1e-5 and choice_disagreements == 0 and linear_disagreements == 0
    abstain = ensemble.predict(
        "artifacts/assay_rank_v1/ensemble",
        [
            dict(
                candidates=["C" * 50],
                weights=dict(zip(rank.ASSAYS, [-1, -1, 0], strict=True)),
                max_mw=500.0,
            )
        ],
    )[0]
    assert abstain["abstain"] and abstain["option_index"] == -1
    return dict(
        schema="minimol_assay_rank_native_replay_v1",
        status="PASS",
        device=device,
        validation=rows,
        native_score_max_abs=maximum,
        test_choice_disagreements=choice_disagreements,
        linear_choice_disagreements=linear_disagreements,
        records=len(records),
        all_ineligible_abstention=True,
        test_labels_read=False,
        tolerance=1e-5,
        code_sha256=sha256_file(__file__),
        scope=dr["scope"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    r = verify(a.device)
    write_json(a.out, r)
    print(r["status"])
