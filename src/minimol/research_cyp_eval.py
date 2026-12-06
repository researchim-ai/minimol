"""Frozen CYP archived-test predictions before labels;paired scaffold-bootstrap comparisons."""

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from minimol import cyp_inference as native
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_cyp_train import metrics
from minimol.research_cyp_verify import files
from minimol.tracking import sha256_file


def protocol(config):
    c = read_json(config)
    if (
        c["schema"] != "minimol_cyp_assessment_protocol_v1"
        or list(c["runs"]) != native.ENDPOINTS
        or c["bootstrap_draws"] != 2000
        or c["bootstrap_seed"] != 20261206
    ):
        raise ValueError("prospective six-endpoint CYP assessment required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen assessment dependency changed")
    verified = read_json(WORKSPACE / c["development_verification"])
    if verified["status"] != "PASS_18_MODELS_AND_12_CONTROLS":
        raise ValueError("all complete verified models required")
    return c


def test_inputs(c, endpoint):
    root = WORKSPACE / c["data"] / endpoint
    r = read_json(root / "report.json")
    frame = root / "test_rows.parquet"
    arrays = root / "test_features.npz"
    for p in [frame, arrays]:
        if sha256_file(p) != r["files"][p.name]:
            raise ValueError("test inputs changed")
    f = pd.read_parquet(frame)
    if "Y" in f:
        raise ValueError("input-only test cache required")
    with np.load(arrays, allow_pickle=False) as z:
        x = z["x"].copy()
        valid = z["valid"].copy()
    return r, f, x, valid


def predict(config, out):
    c = protocol(config)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    torch.set_num_threads(2)
    endpoints = {}
    for endpoint, path in c["runs"].items():
        root = WORKSPACE / path
        r = read_json(root / "report.json")
        files(root, r)
        if r["status"] != "COMPLETED_THREE_SEEDS_AND_CONTROLS" or r["test_targets_read"]:
            raise ValueError("completed pretest fit required")
        dr, f, x, valid = test_inputs(c, endpoint)
        state = read_json(root / "normalization.json")
        nx = native.normalize(x, state)
        with np.load(root / "controls.npz", allow_pickle=False) as z:
            arrays = {k: z[k].copy() for k in z.files}
        values = native.control_predictions(arrays, nx)
        for value in values.values():
            value[~valid] = state["train_positive_prior"]
        values["train_prior"] = np.full(len(x), state["train_positive_prior"])
        for seed in native.SEEDS:
            net = native.Network()
            net.load_state_dict(
                torch.load(root / f"seed{seed}/weights.pt", map_location="cpu", weights_only=True)
            )
            values[f"seed{seed}"] = native.probabilities(net, nx, state, valid)
        values["ensemble"] = np.mean([values[f"seed{s}"] for s in native.SEEDS], axis=0)
        dest = out / endpoint
        dest.mkdir()
        f.to_parquet(dest / "inputs.parquet", index=False)
        np.savez_compressed(dest / "predictions.npz", record_id=f.record_id.to_numpy(str), **values)
        endpoints[endpoint] = dict(
            primary=dr["primary"],
            selected_control=r["selected_control"],
            rows=len(f),
            invalid_fallback_rows=int((~valid).sum()),
            source=dr["source"],
            source_test_sha256=dr["source_test_sha256"],
        )
    result = dict(
        schema="minimol_cyp_test_predictions_v1",
        status="ALL_SIX_TEST_PREDICTIONS_SAVED_BEFORE_LABELS",
        endpoints=endpoints,
        test_targets_read=False,
        files={str(p.relative_to(out)): sha256_file(p) for p in out.rglob("*") if p.is_file()},
        automatic_publication=False,
    )
    write_json(out / "report.json", result)
    return result


def bootstrap(y, a, b, groups, primary, draws=2000, seed=20261206):
    fn = roc_auc_score if primary == "auroc" else average_precision_score
    _, index = np.unique(groups, return_inverse=True)
    n = int(index.max()) + 1
    rng = np.random.default_rng(seed)
    delta = []
    for _ in range(draws):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[index]
        if (weights * y).sum() == 0 or (weights * (1 - y)).sum() == 0:
            continue
        delta.append(float(fn(y, a, sample_weight=weights) - fn(y, b, sample_weight=weights)))
    return dict(
        delta=float(fn(y, a) - fn(y, b)),
        ci95=np.quantile(delta, [0.025, 0.975]).tolist() if len(delta) >= 1000 else None,
        ci_bonferroni_six=np.quantile(delta, [0.05 / 12, 1 - 0.05 / 12]).tolist()
        if len(delta) >= 1000
        else None,
        requested_draws=draws,
        valid_draws=len(delta),
        groups=n,
        scope="conditional on frozen models/archive;pairedscaffoldclusters;approxpercentileCI,notindependentstudy",
    )


def score(frame, values, y, primary, selected):
    scores = {name: metrics(y, value) for name, value in values.items()}
    ci = bootstrap(y, values["ensemble"], values[selected], frame.group.to_numpy(str), primary)
    interval = ci["ci_bonferroni_six"]
    return dict(
        rows=len(y),
        primary=primary,
        selected_control=selected,
        metrics=scores,
        ensemble_minus_control=ci,
        adjusted_primary_gain_supported=interval is not None and interval[0] > 0,
        all_seed_pairs_above_control=all(
            scores[f"seed{s}"][primary] > scores[selected][primary] for s in native.SEEDS
        ),
    )


def saved(run):
    root = (WORKSPACE / run).resolve()
    if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("local fixed predictions required")
    r = read_json(root / "report.json")
    files(root, r)
    if (
        r["schema"] != "minimol_cyp_test_predictions_v1"
        or r["status"] != "ALL_SIX_TEST_PREDICTIONS_SAVED_BEFORE_LABELS"
        or r["test_targets_read"]
    ):
        raise ValueError("all predictions must precede labels")
    c = protocol(root / "protocol.json")
    return root, r, c


def arrays(root, endpoint):
    f = pd.read_parquet(root / endpoint / "inputs.parquet")
    with np.load(root / endpoint / "predictions.npz", allow_pickle=False) as z:
        if not np.array_equal(z["record_id"], f.record_id.to_numpy(str)):
            raise ValueError("test prediction alignment mismatch")
        values = {name: z[name].copy() for name in z.files if name != "record_id"}
    if set(values) != {
        "ensemble",
        "seed11",
        "seed29",
        "seed47",
        "logistic",
        "extra_trees",
        "train_prior",
    }:
        raise ValueError("all models required")
    np.testing.assert_array_equal(
        values["ensemble"], np.mean([values[f"seed{s}"] for s in native.SEEDS], axis=0)
    )
    return f, values


def assess(run, out):
    root, r, c = saved(run)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    results = {}
    for endpoint in native.ENDPOINTS:
        meta = r["endpoints"][endpoint]
        f, values = arrays(root, endpoint)
        p = WORKSPACE / meta["source"] / "test_reference.csv"
        if sha256_file(p) != meta["source_test_sha256"]:
            raise ValueError("original archived test bytes changed")
        raw = pd.read_csv(p, dtype=str, keep_default_na=False)
        if not np.array_equal(raw.Drug, f.Drug) or not np.array_equal(
            f.source_row, np.arange(len(raw))
        ):
            raise ValueError("full original test order required")
        y = pd.to_numeric(raw.Y, errors="raise").to_numpy(float)
        pd.DataFrame(dict(record_id=f.record_id, value=y)).to_parquet(
            out / f"{endpoint}_labels.parquet", index=False
        )
        results[endpoint] = score(f, values, y, meta["primary"], meta["selected_control"])
    result = dict(
        schema="minimol_cyp_assessment_v1",
        status="COMPLETED_SIX_ARCHIVED_TEST_ASSESSMENTS",
        results=results,
        prediction_run=str(root.relative_to(WORKSPACE)),
        prediction_report_sha256=sha256_file(root / "report.json"),
        test_now_consumed=True,
        predictions_saved_before_labels=True,
        all_endpoint_results_retained=True,
        independent_study=False,
        official_leaderboard_protocol=False,
        limitations=[
            "pinnedlocalarchive,notfreshlyauthenticatedupstream",
            "ownrepairedinnerTRAIN/VAL,3seeds,notofficialTDCtrainingrecipe",
            "publictest/legacyprojectsourceQCnotnewblindcohort",
            "same-labelduplicatesretained;scaffoldbootstrapnotfullchemicalsimilarityproof",
            "probabilitiesuncalibrated,notclinicalrisks",
        ],
        automatic_publication=False,
        files={p.name: sha256_file(p) for p in out.iterdir()},
    )
    write_json(out / "report.json", result)
    return result


def verify(run, out):
    root = (WORKSPACE / run).resolve()
    if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("local assessment required")
    r = read_json(root / "report.json")
    files(root, r)
    if r["schema"] != "minimol_cyp_assessment_v1":
        raise ValueError("completed CYP assessment required")
    pred, pr, c = saved(r["prediction_run"])
    if sha256_file(pred / "report.json") != r["prediction_report_sha256"]:
        raise ValueError("prediction receipt changed")
    for endpoint in native.ENDPOINTS:
        f, values = arrays(pred, endpoint)
        labels = pd.read_parquet(root / f"{endpoint}_labels.parquet")
        if not np.array_equal(labels.record_id, f.record_id):
            raise ValueError("cached test labels changed")
        result = score(
            f,
            values,
            labels.value.to_numpy(float),
            pr["endpoints"][endpoint]["primary"],
            pr["endpoints"][endpoint]["selected_control"],
        )
        if result != r["results"][endpoint]:
            raise ValueError("test metrics/interval recomputation mismatch")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    result = dict(
        schema="minimol_cyp_assessment_verified_v1",
        status="PASS_SIX_CACHED_TEST_RECOMPUTATIONS",
        assessment_report_sha256=sha256_file(root / "report.json"),
        raw_test_labels_reread=False,
        all18seeds_and_controls_retained=True,
        automatic_publication=False,
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["predict", "assess", "verify"])
    p.add_argument("input")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    globals()[args.command](args.input, args.out)


if __name__ == "__main__":
    main()
