"""Independently replay nine stability checkpoints, controls and TRAIN/VAL decisions."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from minimol import research_rna_stability as study


@threadpool_limits.wrap(limits=2)
def verify(config, prepared, training, out):
    c = study.protocol(config)
    training = Path(training)
    r = study.previous.checked_run(training)
    f, maps, mask, numeric = study.data(prepared)
    if r["protocol_sha256"] != study.portable.sha(config):
        raise ValueError("training protocol differs")
    if r["prepared_report_sha256"] != study.portable.sha(Path(prepared) / "report.json"):
        raise ValueError("training/prepared binding differs")
    if f.groupby("group").role.nunique().max() != 1:
        raise ValueError("connected group split leakage")
    if f.assign(symbol=f.gene.str.casefold()).groupby("symbol").role.nunique().max() != 1:
        raise ValueError("casefold gene split leakage")
    tr = np.flatnonzero(f.role.to_numpy() == "train")
    va = np.flatnonzero(f.role.to_numpy() == "validation")
    tasks = f.task.to_numpy(np.int64)
    y = np.full(len(f), np.nan)
    y[tr] = study.labels(prepared, f, "train")
    y[va] = study.labels(prepared, f, "validation")
    state = json.loads((training / "normalization.json").read_text())
    for t in [0, 1]:
        ids = tr[tasks[tr] == t]
        exact = [
            np.array_equal(numeric[ids].mean(0), state["mean"][t]),
            np.array_equal(np.maximum(numeric[ids].std(0), 1e-6), state["scale"][t]),
            y[ids].mean() == state["target_mean"][t],
            max(y[ids].std(), 1e-6) == state["target_scale"][t],
        ]
        if not all(exact):
            raise ValueError("TRAIN-only normalization differs")
    with np.load(training / "validation_predictions.npz", allow_pickle=False) as z:
        cached = {k: z[k] for k in z.files if k != "rows"}
        if not np.array_equal(z["rows"], va):
            raise ValueError("VAL row order differs")
    x = study.regions.flat(maps[va], mask[va], numeric[va])
    errors = {}
    for t in [0, 1]:
        which = tasks[va] == t
        with np.load(training / f"controls{t}.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        for method in ["constant", "linear", "extra_trees"]:
            p = study.portable.numeric_predict(arrays, x[which], method, False)
            errors[f"{method}{t}"] = float(np.max(np.abs(p - cached[method][which])))
    torch.set_num_threads(2)
    separate = np.empty(len(va))
    for family, active in [("joint", [0, 1]), ("human", [0]), ("mouse", [1])]:
        chosen = np.isin(tasks[va], active)
        ids = va[chosen]
        values = []
        for seed in c["seeds"]:
            run = training / family / f"seed{seed}"
            rr = study.previous.checked_run(run)
            history = json.loads((run / "history.json").read_text())
            best = min(history, key=lambda h: h["macro_standardized_mae"])
            if best["epoch"] != rr["best_epoch"] or len(history) != rr["complete_epochs"]:
                raise ValueError("checkpoint selection differs")
            net = study.native.Network()
            net.load_state_dict(
                torch.load(run / "weights.pt", map_location="cpu", weights_only=True)
            )
            p = study.native.predict(net, maps[ids], mask[ids], numeric[ids], tasks[ids], state)
            with np.load(run / "validation.npz", allow_pickle=False) as z:
                if not np.array_equal(z["rows"], ids):
                    raise ValueError("checkpoint VAL rows differ")
                errors[f"{family}{seed}"] = float(np.max(np.abs(p - z["prediction"])))
            score = np.mean(
                [
                    study.mae(y[ids][tasks[ids] == t], p[tasks[ids] == t])
                    / state["target_scale"][t]
                    for t in active
                ]
            )
            if score != best["macro_standardized_mae"]:
                raise ValueError("checkpoint best score differs")
            values.append(p)
            if family == "joint":
                errors[f"cached_seed{seed}"] = float(np.max(np.abs(p - cached[f"seed{seed}"])))
        mean = np.mean(values, axis=0)
        if family == "joint":
            errors["ensemble"] = float(np.max(np.abs(mean - cached["ensemble"])))
        else:
            separate[chosen] = mean
    errors["separate_ensemble"] = float(np.max(np.abs(separate - cached["separate_ensemble"])))
    if any(v != 0 for v in errors.values()):
        raise ValueError(f"native prediction replay differs: {errors}")
    scores = {
        str(t): {k: study.mae(y[va][tasks[va] == t], p[tasks[va] == t]) for k, p in cached.items()}
        for t in [0, 1]
    }
    if scores != r["validation_mae"]:
        raise ValueError("VAL metric replay differs")
    selected = [
        min(["constant", "linear", "extra_trees", "separate_ensemble"], key=scores[str(t)].get)
        for t in [0, 1]
    ]
    baseline = float(
        np.mean([scores[str(t)][selected[t]] / state["target_scale"][t] for t in [0, 1]])
    )
    candidate = float(
        np.mean([scores[str(t)]["ensemble"] / state["target_scale"][t] for t in [0, 1]])
    )
    gain = 1 - candidate / baseline
    gate = bool(
        gain >= 0.01
        and all(scores[str(t)]["ensemble"] <= 1.01 * scores[str(t)][selected[t]] for t in [0, 1])
    )
    if selected != r["selected_controls"] or gate != r["development_gate_pass"]:
        raise ValueError("comparator selection or development gate differs")
    if (
        dict(candidate=candidate, reference=baseline, relative_gain=gain)
        != r["macro_standardized_mae"]
    ):
        raise ValueError("macro decision replay differs")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="PASS_NINE_CHECKPOINTS_CONTROLS_NORMALIZATION_AND_GATE_EXACT",
        prediction_max_errors=errors,
        development_gate_pass=gate,
        test_target_floats_decoded=False,
        protocol_sha256=study.portable.sha(config),
        training_report_sha256=study.portable.sha(training / "report.json"),
    )
    study.previous.write(out / "report.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/research/rna_stability_v1.json")
    p.add_argument("--prepared", default="artifacts/rna_multitask_v1/prepared")
    p.add_argument("--training", default="artifacts/rna_multitask_v1/training")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    def forbidden(*args, **kwargs):
        raise ValueError("no raw target decoding in development verification")

    with patch.object(study.sealed, "float32_bits", forbidden):
        print(json.dumps(verify(a.config, a.prepared, a.training, a.out), indent=2))


if __name__ == "__main__":
    main()
