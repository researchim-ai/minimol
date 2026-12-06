"""Frozen RetroRank CPU/GPU and public-state inference replay without private labels."""

import argparse
from pathlib import Path

import numpy as np

from minimol import research_retro_eval as ensemble
from minimol import research_retro_train as train
from minimol.hub.core import read_json, write_json
from minimol.tracking import sha256_file


def verify(device="cpu"):
    train.setup(device)
    _, root, _ = train.protocol("configs/research/retro_rank_protocol_v1.json")
    arrays, _ = train.partition(root, "validation")
    checks = []
    for kind in ["retro_rank", "linear"]:
        for seed in train.SEEDS:
            run = f"artifacts/retro_rank_v1/{kind}_seed{seed}"
            model, _ = train.runtime(run)
            cpu = train.infer(model, arrays)
            other = train.infer(model.to(device), arrays, device)
            valid = arrays[-1]
            with np.load(run + "/validation_scores.npz", allow_pickle=False) as f:
                saved = f["scores"]
            maximum = float(abs(cpu[valid] - other[valid]).max())
            replay = float(abs(cpu[valid] - saved[valid]).max())
            if maximum > 1e-5 or replay > 1e-5:
                raise ValueError("CPU/device validation mismatch")
            checks.append(
                dict(
                    kind=kind,
                    seed=seed,
                    cpu_device_max_abs=maximum,
                    saved_validation_max_abs=replay,
                )
            )
    states = [s for s in read_json(root / "states.json") if s["role"] == "holdout"]
    records = [
        dict(task=s["task"], product=s["product"], depth=s["depth"], options=s["options"])
        for s in states
    ]
    # Serving must not open original TRAIN references,corpus,or prepared training/holdout labels.
    original = Path.open

    def guarded(path, *args, **kwargs):
        if (
            "tasks-private" in path.parts
            or path.name == "reactions.jsonl.gz"
            or path.is_relative_to(root)
        ):
            raise AssertionError("private/training data dependency at serving")
        return original(path, *args, **kwargs)

    Path.open = guarded
    try:
        out = ensemble.predict("artifacts/retro_rank_v1/ensemble", records)
    finally:
        Path.open = original
    with np.load(
        "artifacts/retro_rank_v1/internal_assessment/predictions_before_labels.npz",
        allow_pickle=False,
    ) as f:
        saved = f["ensemble"]
        ids = f["record_ids"]
    if ids.tolist() != [s["record_id"] for s in states]:
        raise ValueError("native state order mismatch")
    flips = 0
    maximum = 0.0
    for row, s, state in zip(out, saved, states, strict=True):
        n = len(state["options"])
        nonnan = np.isfinite(s[:n])
        prob = np.zeros(n)
        v = s[:n][nonnan]
        weight = np.exp(v - v.max())
        prob[nonnan] = weight / weight.sum()
        maximum = max(maximum, float(abs(prob - np.array(row["choice_probability"])).max()))
        flips += int(row["option_index"] != int(s.argmax()))
    if maximum > 1e-5 or flips:
        raise ValueError("native ensemble probability replay mismatch")
    return dict(
        schema="minimol_retro_native_parity_v1",
        status="PASS",
        validation=checks,
        native_states=len(records),
        native_max_abs=maximum,
        choice_disagreements=flips,
        no_private_or_training_files_at_serving=True,
        holdout_labels_read=False,
        device=device,
        tolerance=1e-5,
        code_sha256=sha256_file(__file__),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    r = verify(a.device)
    write_json(a.out, r)
    print(r["status"])
