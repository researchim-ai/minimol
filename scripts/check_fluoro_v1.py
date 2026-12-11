"""Independent cached metric, feature/native replay and deterministic control export audit."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import CONFIG, SOURCE, reconstruct, selected_table
from minimol.fluoro_model import feature, predict
from minimol.lab_runtime import forest_arrays, numeric_predict

ROOT = Path("artifacts/fluoro_transfer_v1")


def correlation(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def identity(a, b):
    scores = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    scores[:, 0] = -2 * np.arange(len(a) + 1)
    scores[0, :] = -2 * np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            scores[i, j] = max(
                scores[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1),
                scores[i - 1, j] - 2,
                scores[i, j - 1] - 2,
            )
    i, j = len(a), len(b)
    matches = columns = 0
    while i or j:
        if i and j and scores[i, j] == scores[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1):
            matches += a[i - 1] == b[j - 1]
            i -= 1
            j -= 1
        elif i and scores[i, j] == scores[i - 1, j] - 2:
            i -= 1
        else:
            j -= 1
        columns += 1
    return matches / columns


def main():
    data, run = ROOT / "data", ROOT / "run"
    r = json.loads((run / "report.json").read_text())
    c = json.loads(CONFIG.read_text())
    for path, digest in r["source_sha256"].items():
        if sha(path) != digest:
            raise ValueError("executed source changed")
    prepared = json.loads((data / "report.json").read_text())
    for name, digest in prepared["files"].items():
        if sha(data / name) != digest:
            raise ValueError("prepared data changed")
    cold_rows = json.loads((data / "cold_rows.json").read_text())
    paths = [v["path"] for v in json.loads((SOURCE / "downloads.json").read_text())["files"]]
    target = selected_table(paths, [c["cold_assay"]], ["DMS_id", "mutant", "DMS_score"])
    labels = {v.mutant: float(v.DMS_score) for v in target.itertuples()}
    cy = np.array([labels[v["mutant"]] for v in cold_rows])
    vy = np.load(data / "validation_raw_targets.npy")
    va = np.load(data / "validation_assays.npy")
    with np.load(run / "cold_predictions.npz", allow_pickle=False) as p:
        for method in p.files:
            if abs(correlation(cy, p[method]) - r["cold_spearman"][method]) > 1e-12:
                raise ValueError("cold metric replay mismatch")
    with np.load(run / "validation_predictions.npz", allow_pickle=False) as p:
        for method in p.files:
            values = [correlation(vy[va == a], p[method][va == a]) for a in np.unique(va)]
            if abs(np.mean(values) - r["validation"][method]["macro_spearman"]) > 1e-12:
                raise ValueError("inner validation replay mismatch")
    if sha(run / "cold_predictions.npz") != r["cold_prediction_sha256_before_label_request"]:
        raise ValueError("frozen cold predictions changed")
    examples = []
    refs = {k: v["target_seq"] for k, v in c["assays"].items()}
    x = np.load(data / "cold_features.npy", mmap_mode="r")
    for i, row in enumerate(cold_rows[:32]):
        sequence, _ = reconstruct(refs[row["assay"]], row["mutant"])
        if not np.array_equal(feature(refs[row["assay"]], sequence), x[i]):
            raise ValueError("native feature replay mismatch")
        examples.append(dict(assay_id=row["assay"], mutated_sequence=sequence))
    native = predict(run / "bundle", examples)
    with np.load(run / "cold_predictions.npz") as predictions:
        error = float(
            np.max(np.abs(np.array([p["rank_score"] for p in native]) - predictions["neural"][:32]))
        )
    if error > 1e-5:
        raise ValueError("CPU/native vs original CUDA prediction mismatch")
    for name, value in [
        ("example.input.json", examples[:3]),
        ("example.predictions.json", native[:3]),
    ]:
        path = ROOT / name
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError("existing native example changed")
        else:
            write(path, value)
    # Exactly fixed control replay, not new selection or HPO; retain portable numerical arrays.
    tx = np.load(data / "train_features.npy")
    ty = np.load(data / "train_targets.npy")
    vx = np.load(data / "validation_features.npy")
    with np.load(run / "normalization.npz") as n:
        mean, scale = n["mean"], n["scale"]
    nt = (tx - mean) / scale
    controls = ROOT / "control_replay"
    if controls.exists():
        previous = json.loads((ROOT / "verification.json").read_text())
        arrays = {}
        for name, digest in previous["control_files"].items():
            if sha(controls / name) != digest:
                raise ValueError("cached control export changed")
            with np.load(controls / name, allow_pickle=False) as archive:
                arrays[Path(name).stem] = {k: archive[k].copy() for k in archive.files}
    else:
        controls.mkdir()
        with threadpool_limits(limits=2):
            ridge = Ridge(alpha=10, solver="lsqr", tol=1e-4, max_iter=500).fit(nt, ty)
            trees = ExtraTreesRegressor(
                n_estimators=64,
                max_depth=12,
                min_samples_leaf=8,
                max_features=0.5,
                n_jobs=2,
                random_state=11,
            ).fit(nt, ty)
        arrays = {
            "ridge": dict(coefficient=ridge.coef_, intercept=np.asarray(ridge.intercept_)),
            "extra_trees": forest_arrays(trees, False),
        }
    control_errors = {}
    with np.load(run / "validation_predictions.npz") as original:
        for name, values in arrays.items():
            values.update(mean=mean, scale=scale)
            restored = numeric_predict(
                values, vx, "linear" if name == "ridge" else "extra_trees", False
            )
            delta = float(np.max(np.abs(restored - original[name])))
            if delta > 1e-5:
                raise ValueError("control replay/export mismatch")
            if not (controls / f"{name}.npz").exists():
                np.savez_compressed(controls / f"{name}.npz", **values)
            control_errors[name] = delta
    names = list(refs)
    pairs = {
        f"{a}__{b}": identity(refs[a], refs[b]) for i, a in enumerate(names) for b in names[i + 1 :]
    }
    write(
        ROOT / "verification_v2.json",
        dict(
            status="PASS_CACHED_METRICS_FEATURE_NATIVE_AND_CONTROL_REPLAY",
            independent_rank_metric_replay=True,
            native_cpu_cuda_max_abs_error=error,
            control_export_max_abs_error=control_errors,
            pair_global_alignment_identity=pairs,
            alignment="Needleman-Wunsch match2 mismatch-1 gap-2; identity matches/alignment columns; homologous family, not disjoint families",
            cold_not_used_for_selection=True,
            independent_study=False,
            heldout_family=False,
            source_sha256=sha(__file__),
            report_sha256=sha(run / "report.json"),
            control_files={p.name: sha(p) for p in controls.iterdir()},
        ),
    )


if __name__ == "__main__":
    main()
