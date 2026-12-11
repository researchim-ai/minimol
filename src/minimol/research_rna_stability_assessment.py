"""One frozen grouped holdout assessment after the two-species development gate."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from minimol import research_rna_stability as study

ROOT = study.ROOT


def protocol(config):
    c = json.loads(Path(config).read_text())
    if c["schema"] != "minimol_rna_stability_assessment_v1" or c["bootstrap_draws"] != 2000:
        raise ValueError("frozen one-time assessment protocol required")
    for name, digest in c["pins"].items():
        if study.portable.sha(ROOT / name) != digest:
            raise ValueError("assessment dependency changed")
    study.protocol(ROOT / c["training_protocol"])
    r = study.previous.checked_run(ROOT / c["training"])
    v = json.loads((ROOT / c["verification"] / "report.json").read_text())
    if (
        not r["development_gate_pass"]
        or v["status"] != "PASS_NINE_CHECKPOINTS_CONTROLS_NORMALIZATION_AND_GATE_EXACT"
    ):
        raise ValueError("development gate and independent replay required")
    if v["training_report_sha256"] != study.portable.sha(ROOT / c["training"] / "report.json"):
        raise ValueError("verification/training binding differs")
    return c, r


@threadpool_limits.wrap(limits=2)
def predict(config, out):
    c, r = protocol(config)
    training = ROOT / c["training"]
    f, maps, mask, numeric = study.data(ROOT / c["prepared"])
    ids = np.flatnonzero(f.role.to_numpy() == "test")
    tasks = f.task.to_numpy(np.int64)[ids]
    maps, mask, numeric = maps[ids], mask[ids], numeric[ids]
    x = study.regions.flat(maps, mask, numeric)
    values = {
        k: np.empty(len(ids)) for k in ["constant", "linear", "extra_trees", "separate_ensemble"]
    }
    for t in [0, 1]:
        with np.load(training / f"controls{t}.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        which = tasks == t
        for method in ["constant", "linear", "extra_trees"]:
            values[method][which] = study.portable.numeric_predict(arrays, x[which], method, False)
    state = json.loads((training / "normalization.json").read_text())
    torch.set_num_threads(2)
    for family, active in [("joint", [0, 1]), ("human", [0]), ("mouse", [1])]:
        which = np.isin(tasks, active)
        predictions = []
        for seed in [11, 29, 47]:
            net = study.native.Network()
            net.load_state_dict(
                torch.load(
                    training / family / f"seed{seed}" / "weights.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            p = study.native.predict(
                net, maps[which], mask[which], numeric[which], tasks[which], state
            )
            predictions.append(p)
            if family == "joint":
                values[f"seed{seed}"] = p
        if family == "joint":
            values["ensemble"] = np.mean(predictions, axis=0)
        else:
            values["separate_ensemble"][which] = np.mean(predictions, axis=0)
    values["reference"] = np.array(
        [values[r["selected_controls"][int(t)]][i] for i, t in enumerate(tasks)]
    )
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("nonfinite heldout predictions")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "predictions.npz", **values)
    np.savez_compressed(
        out / "cohort.npz",
        frame_rows=ids,
        source_rows=f.source_row.to_numpy(int)[ids],
        groups=f.group.to_numpy(int)[ids],
        tasks=tasks,
    )
    result = dict(
        status="ALL_FROZEN_HELDOUT_PREDICTIONS_SAVED_BEFORE_TARGETS",
        assessment_protocol_sha256=study.portable.sha(config),
        selected_controls=r["selected_controls"],
        target_floats_decoded=False,
        files={p.name: study.portable.sha(p) for p in out.iterdir()},
    )
    study.previous.write(out / "report.json", result)
    return result


def score(y, values, tasks, groups, scales):
    if (
        not np.isfinite(y).all()
        or len(set(tasks)) != 2
        or y.shape != tasks.shape
        or groups.shape != y.shape
    ):
        raise ValueError("finite paired two-species outcomes required")
    for p in values.values():
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError("finite paired method predictions required")
    _, inverse = np.unique(groups, return_inverse=True)
    n = int(inverse.max()) + 1
    counts = np.zeros((n, 2))
    sums = np.zeros((n, 2))
    delta = np.abs(y - values["ensemble"]) - np.abs(y - values["reference"])
    metrics = {}
    for t in [0, 1]:
        which = tasks == t
        if len(set(groups[which])) < 200:
            raise ValueError("insufficient predeclared groups")
        counts[:, t] = np.bincount(inverse[which], minlength=n)
        sums[:, t] = np.bincount(inverse[which], weights=delta[which], minlength=n)
        metrics[str(t)] = {
            k: dict(
                mae=study.mae(y[which], p[which]),
                rmse=float(np.sqrt(np.mean((y[which] - p[which]) ** 2))),
                spearman=float(spearmanr(y[which], p[which]).statistic)
                if np.ptp(p[which]) > 0 and np.ptp(y[which]) > 0
                else None,
            )
            for k, p in values.items()
        }
    rng = np.random.default_rng(202612071)
    draws = []
    for _ in range(2000):
        chosen = rng.integers(0, n, n)
        denominator = counts[chosen].sum(0)
        if not (denominator > 0).all():
            raise ValueError("bootstrap omitted a context")
        draws.append(sums[chosen].sum(0) / denominator)
    draws = np.asarray(draws)
    macro = (draws / np.asarray(scales)).mean(1)
    interval = np.percentile(macro, [2.5, 97.5]).tolist()
    head_intervals = {str(t): np.percentile(draws[:, t], [1.25, 98.75]).tolist() for t in [0, 1]}
    candidate = float(np.mean([metrics[str(t)]["ensemble"]["mae"] / scales[t] for t in [0, 1]]))
    reference = float(np.mean([metrics[str(t)]["reference"]["mae"] / scales[t] for t in [0, 1]]))
    gain = 1 - candidate / reference
    return dict(
        rows=len(y),
        joint_groups=n,
        per_context=metrics,
        macro_standardized_mae=dict(candidate=candidate, reference=reference, relative_gain=gain),
        primary_delta_ci95=interval,
        per_context_delta_ci97_5=head_intervals,
        primary_quality_gate_pass=bool(interval[1] < 0 and gain >= 0.01),
        bootstrap="2000 joint connected-group draws; paired; seed202612071",
        independent_lab_confirmation=False,
        original_saluki_comparison=False,
    )


def assess(config, predictions, out):
    c, _ = protocol(config)
    root = Path(predictions)
    receipt = study.previous.checked_run(root)
    if (
        receipt["assessment_protocol_sha256"] != study.portable.sha(config)
        or receipt["status"] != "ALL_FROZEN_HELDOUT_PREDICTIONS_SAVED_BEFORE_TARGETS"
    ):
        raise ValueError("persisted pre-target prediction receipt required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    study.previous.write(
        out / "assessment_lock.json",
        dict(
            prediction_report_sha256=study.portable.sha(root / "report.json"),
            assessment_protocol_sha256=study.portable.sha(config),
        ),
    )
    with np.load(root / "cohort.npz", allow_pickle=False) as z:
        rows, tasks, groups = z["source_rows"], z["tasks"], z["groups"]
    y = np.empty(len(rows))
    original = study.protocol(ROOT / c["training_protocol"])
    for t in [0, 1]:
        which = tasks == t
        with np.load(ROOT / c["prepared"] / f"sealed{t}.npz", allow_pickle=False) as z:
            y[which] = study.sealed.select_float(z["bits"], z["valid"], rows[which])
        arrow = pd.read_parquet(
            ROOT / original["sources"][t]["path"], columns=["target"]
        ).target.to_numpy()[rows[which]]
        if not np.array_equal(y[which], arrow):
            raise ValueError("selected seal/independent Arrow target decode differs")
    state = json.loads((ROOT / c["training"] / "normalization.json").read_text())
    with np.load(root / "predictions.npz", allow_pickle=False) as z:
        result = score(y, {k: z[k] for k in z.files}, tasks, groups, state["target_scale"])
    np.savez_compressed(out / "labels.npz", target=y)
    result.update(
        status="COMPLETE_ONCE_GROUPED_STABILITY_HOLDOUT_CONSUMED",
        target_decoder_crosscheck="EXACT",
        future_test_hpo=False,
        assessment_protocol_sha256=study.portable.sha(config),
        prediction_report_sha256=study.portable.sha(root / "report.json"),
        files={p.name: study.portable.sha(p) for p in out.iterdir()},
    )
    study.previous.write(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["predict", "assess"])
    p.add_argument("--config", required=True)
    p.add_argument("--predictions")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.phase == "assess" and not a.predictions:
        p.error("--predictions required")
    r = predict(a.config, a.out) if a.phase == "predict" else assess(a.config, a.predictions, a.out)
    print(json.dumps({k: v for k, v in r.items() if k != "files"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
