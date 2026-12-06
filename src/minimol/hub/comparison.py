"""Fixed CPU tree benchmark against the v1 linear baseline, development only."""

import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import minimol.hub.learning as linear
from minimol.hub.assembly import load_assembly
from minimol.hub.core import cache_destination, environment, write_json
from minimol.tracking import sha256_file


def read_development(assembly, pactivity):
    root, manifest = load_assembly(assembly)
    train = pd.read_parquet(root/"train.parquet")
    val = pd.read_parquet(root/"validation.parquet")
    if set(train.entity_id) & set(val.entity_id) or set(train.group_id) & set(val.group_id):
        raise ValueError("train/validation leakage")
    source = manifest["source"]
    if len(manifest["units"]) != 1:
        raise ValueError("one unit required")
    y, vy = train.value.to_numpy(float), val.value.to_numpy(float)
    units = manifest["units"][0]
    if pactivity:
        if source["adapter"] != "chembl" or units != "nM" or (y <= 0).any() or (vy <= 0).any():
            raise ValueError("positive equality nM binding records required")
        y, vy, units = 9-np.log10(y), 9-np.log10(vy), "p"+source["endpoint"]
    if source["domain"] == "molecule_target" and (
        set(train.assay_id) != {source["assay_id"]} or set(val.assay_id) != {source["assay_id"]}
        or set(train.target_id) != {source["target_id"]} or set(val.target_id) != {source["target_id"]}
    ):
        raise ValueError("single known target and assay required")
    return manifest, train, val, y, vy, units


def train_trees(assembly, out, *, seed=11, pactivity=False):
    out = cache_destination(out, "artifacts")
    manifest, train, val, y, vy, units = read_development(assembly, pactivity)
    source = manifest["source"]
    x, vx = linear.encode(train, source["domain"]), linear.encode(val, source["domain"])
    binary = source["kind"] == "binary"
    if binary and (set(y) != {0.,1.} or not set(vy) <= {0.,1.}):
        raise ValueError("two-class binary training required")
    cls = ExtraTreesClassifier if binary else ExtraTreesRegressor
    model = cls(n_estimators=256, min_samples_leaf=2, max_features=1., random_state=seed, n_jobs=2)
    start = time.perf_counter()
    model.fit(x, y)
    train_seconds = time.perf_counter()-start
    prediction = model.predict_proba(vx)[:,1] if binary else model.predict(vx)
    if not np.isfinite(prediction).all():
        raise ValueError("finite output required")
    if binary:
        metrics = dict(auroc=float(roc_auc_score(vy,prediction)) if len(np.unique(vy)) == 2 else None,
                       auprc=float(average_precision_score(vy,prediction)) if vy.any() else None,
                       brier=float(brier_score_loss(vy,prediction)))
        constant = np.full(len(vy),y.mean())
        losses, baseline_losses = (vy-prediction)**2, (vy-constant)**2
        metric = "brier"
    else:
        corr = float(spearmanr(vy,prediction).statistic) if np.std(vy) and np.std(prediction) else None
        metrics = dict(mae=float(np.abs(vy-prediction).mean()), rmse=float(np.sqrt(np.mean((vy-prediction)**2))), spearman=corr)
        constant = np.full(len(vy),np.median(y))
        losses, baseline_losses = np.abs(vy-prediction), np.abs(vy-constant)
        metric = "mae"
    out.mkdir(parents=True)
    joblib.dump(dict(model=model,source=source,pactivity=pactivity,
                     feature_schema="morganR2_1024_or_hashDNA3_4_edit_plus_assay_v1"),out/"model.joblib")
    pd.DataFrame(dict(record_id=val.record_id,entity_id=val.entity_id,group_id=val.group_id,
                      prediction=prediction,target=vy)).to_parquet(out/"validation_predictions.parquet",index=False)
    key = {"roc-auc":"auroc","pr-auc":"auprc"}.get(source["metric"],source["metric"])
    report = dict(
        schema="minimol_baseline_v1", status="COMPLETED_DEVELOPMENT_BASELINE", family="ExtraTrees256",
        source_id=source["id"], domain=source["domain"], units=units, seed=seed,
        assembly_identity=manifest["identity"], train_rows=len(train), validation_rows=len(val),
        train_groups=int(train.group_id.nunique()), validation_groups=int(val.group_id.nunique()),
        low_validation_power=val.group_id.nunique() < 20, metrics=metrics,
        configured_primary_metric=source["metric"], primary_metric_key=key,primary_metric_value=metrics.get(key),
        constant_baseline_metric=metric, constant_baseline_loss=float(baseline_losses.mean()),
        comparison=linear.bootstrap_delta(losses,baseline_losses,val.group_id.to_numpy(),seed),
        test_labels_read=False, model_selection="one fixed forest recipe, no validation search",
        code_sha256=sha256_file(linear.__file__), trainer_code_sha256=sha256_file(__file__),
        forest_nodes=int(sum(t.tree_.node_count for t in model.estimators_)),
        learned_parameters=None,serialized_bytes=(out/"model.joblib").stat().st_size,
        train_seconds=train_seconds,environment=environment(),binding_scope=manifest["binding_scope"],
        scope="CPU tree baseline, not tiny-neural parameter count or official leaderboard",
        files={f:sha256_file(out/f) for f in ["model.joblib","validation_predictions.parquet"]},
    )
    write_json(out/"report.json",report)
    return report


def compare(assembly, out, *, seed=11, pactivity=False):
    out = cache_destination(out,"artifacts")
    out.mkdir(parents=True)
    a = linear.train_baseline(assembly,out/"linear",seed=seed,pactivity=pactivity)
    b = train_trees(assembly,out/"trees",seed=seed,pactivity=pactivity)
    first = pd.read_parquet(out/"linear/validation_predictions.parquet")
    second = pd.read_parquet(out/"trees/validation_predictions.parquet")
    if not first[["record_id","entity_id","group_id","target"]].equals(second[["record_id","entity_id","group_id","target"]]):
        raise ValueError("paired benchmark cohort mismatch")
    y = first.target.to_numpy(float)
    if a["constant_baseline_metric"] == "brier":
        la, lb = (first.prediction-y)**2, (second.prediction-y)**2
    else:
        la, lb = np.abs(first.prediction-y), np.abs(second.prediction-y)
    result = dict(
        schema="minimol_fixed_cpu_comparison_v1", status="COMPLETED_DEVELOPMENT_COMPARISON",
        assembly_identity=a["assembly_identity"], source_id=a["source_id"], units=a["units"],
        models=dict(linear=a["metrics"], trees=b["metrics"]),
        primary_metric=a["configured_primary_metric"], paired_loss_metric=a["constant_baseline_metric"],
        trees_minus_linear=linear.bootstrap_delta(np.asarray(lb),np.asarray(la),first.group_id.to_numpy(),seed),
        primary_metric_selects_dataset=False,test_labels_read=False,
        reports={"linear":sha256_file(out/"linear/report.json"),"trees":sha256_file(out/"trees/report.json")},
        scope="one seed/fixed recipes/development only; no automatic winner deployment or test evaluation",
    )
    write_json(out/"report.json",result)
    return result
