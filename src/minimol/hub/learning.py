"""CPU training baseline from verified assemblies; labels remain task-specific."""

import hashlib
import json
import math
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
)

from minimol.hub.assembly import load_assembly
from minimol.hub.core import cache_destination, environment, write_json
from minimol.tracking import sha256_file


def encode(frame, domain, width=1024):
    if domain in {"molecule", "molecule_target"}:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator

        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=width)
    rows, cols, values = [], [], []
    for i, row in enumerate(frame.to_dict("records")):
        if domain in {"molecule", "molecule_target"}:
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None:
                raise ValueError("invalid structure in assembled dataset")
            bits = np.zeros(width, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), bits)
            features = {int(j): 1. for j in np.flatnonzero(bits)}
        else:
            sequence = row["sequence"]
            features = Counter()
            for k in [3, 4]:
                for start in range(len(sequence)-k+1):
                    token = sequence[start:start+k]
                    index = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % width
                    features[index] += 1 / max(1, len(sequence)-k+1)
            if "mutation_position" in row:
                features[width] = float(row["mutation_position"])/max(1, len(sequence)-1)
                for offset, field in [(1, "mutation_ref"), (6, "mutation_alt")]:
                    features[width+offset+"ACGTN".index(row[field])] = 1.
        for j, value in features.items():
            rows.append(i)
            cols.append(j)
            values.append(value)
        if not row.get("assay_id"):
            raise ValueError("explicit assay context required")
        assay_bin = int(hashlib.sha256(row["assay_id"].encode()).hexdigest()[:8], 16) % width
        rows.append(i)
        cols.append(width+11+assay_bin)
        values.append(1.)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(frame), 2*width+11), dtype=np.float64)


def bootstrap_delta(a, b, groups, seed=11):
    _, index = np.unique(groups, return_inverse=True)
    n = np.bincount(index)
    sums = np.bincount(index, weights=a-b)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(1000):
        draw = rng.integers(0, len(n), len(n))
        samples.append(float(sums[draw].sum()/n[draw].sum()))
    return dict(candidate_minus_constant=float((a-b).mean()), groups=len(n),
                descriptive_CI95=np.quantile(samples, [.025, .975]).tolist(), replicates=1000)


def train_baseline(assembly, out, *, seed=11, pactivity=False):
    root, manifest = load_assembly(assembly)
    out = cache_destination(out, "artifacts")
    # Only the named development partitions are read, even if a sealed test file exists.
    train = pd.read_parquet(root/"train.parquet")
    validation = pd.read_parquet(root/"validation.parquet")
    if set(train.entity_id) & set(validation.entity_id) or set(train.group_id) & set(validation.group_id):
        raise ValueError("training/development identity or group leakage")
    if len(train) < 2 or len(validation) < 2:
        raise ValueError("nonempty training/development groups required")
    source = manifest["source"]
    if source["domain"] == "molecule_target" and (train.assay_id.nunique() != 1 or validation.assay_id.nunique() != 1):
        raise ValueError("first binding baseline supports one known target and assay only")
    y, vy = train.value.to_numpy(float), validation.value.to_numpy(float)
    units = manifest["units"]
    if len(units) != 1:
        raise ValueError("cannot pool different measurement units")
    if pactivity:
        if source["adapter"] != "chembl" or units != ["nM"] or (y <= 0).any() or (vy <= 0).any():
            raise ValueError("explicit positive nM ChEMBL binding labels required for pActivity")
        y, vy = 9-np.log10(y), 9-np.log10(vy)
        output_units = "p"+source["endpoint"]
    else:
        output_units = units[0]
    x, vx = encode(train, source["domain"]), encode(validation, source["domain"])
    if source["kind"] == "binary":
        if len(np.unique(y)) != 2 or not set(y) <= {0., 1.}:
            raise ValueError("binary training labels require both classes")
        model = LogisticRegression(C=1., solver="liblinear", max_iter=1000, random_state=seed)
        model.fit(x, y)
        prediction = model.predict_proba(vx)[:, 1]
        constant = np.full(len(vy), y.mean())
        metrics = dict(auroc=float(roc_auc_score(vy, prediction)) if len(np.unique(vy)) == 2 else None,
                       auprc=float(average_precision_score(vy, prediction)) if vy.any() else None,
                       brier=float(brier_score_loss(vy, prediction)))
        losses, baseline_losses = (prediction-vy)**2, (constant-vy)**2
        comparison_metric = "brier"
    else:
        model = Ridge(alpha=1., solver="lsqr", tol=1e-6)
        model.fit(x, y)
        prediction = model.predict(vx)
        constant = np.full(len(vy), np.median(y))
        correlation = spearmanr(vy, prediction).statistic if np.std(vy) and np.std(prediction) else None
        metrics = dict(mae=float(mean_absolute_error(vy, prediction)), rmse=float(np.sqrt(np.mean((vy-prediction)**2))),
                       spearman=float(correlation) if correlation is not None and math.isfinite(correlation) else None)
        losses, baseline_losses = np.abs(prediction-vy), np.abs(constant-vy)
        comparison_metric = "mae"
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite baseline output")
    out.mkdir(parents=True)
    joblib.dump(dict(model=model, source=source, pactivity=pactivity,
                     feature_schema="morganR2_1024_or_hashDNA3_4_edit_plus_assay_v1"), out/"model.joblib")
    pd.DataFrame(dict(record_id=validation.record_id, entity_id=validation.entity_id,
                      group_id=validation.group_id, prediction=prediction, target=vy)).to_parquet(out/"validation_predictions.parquet", index=False)
    metric_key = {"roc-auc":"auroc", "pr-auc":"auprc"}.get(source["metric"], source["metric"])
    report = dict(schema="minimol_baseline_v1", status="COMPLETED_DEVELOPMENT_BASELINE",
                  source_id=source["id"], domain=source["domain"], units=output_units, seed=seed,
                  assembly_identity=manifest["identity"], train_rows=len(train), validation_rows=len(validation),
                  train_groups=int(train.group_id.nunique()), validation_groups=int(validation.group_id.nunique()),
                  low_validation_power=validation.group_id.nunique() < 20,
                  learned_parameters=int(model.coef_.size+np.asarray(model.intercept_).size),
                  metrics=metrics, configured_primary_metric=source["metric"],
                  primary_metric_key=metric_key, primary_metric_value=metrics.get(metric_key),
                  constant_baseline_metric=comparison_metric, constant_baseline_loss=float(baseline_losses.mean()),
                  comparison=bootstrap_delta(losses, baseline_losses, validation.group_id.to_numpy(), seed),
                  test_labels_read=False, model_selection="fixed one baseline, no hyperparameter search",
                  code_sha256=sha256_file(__file__), binding_scope=manifest["binding_scope"],
                  environment=environment(),
                  source_terms=source["license"], scope="development result, not an official leaderboard or release approval",
                  files={name: sha256_file(out/name) for name in ["model.joblib", "validation_predictions.parquet"]})
    write_json(out/"report.json", report)
    return report


def predict_baseline(run, records):
    """Predict new public inputs using a verified locally produced baseline."""
    from pathlib import Path

    root = Path(run)
    report = json.loads((root/"report.json").read_text())
    if sha256_file(root/"model.joblib") != report["files"]["model.joblib"]:
        raise ValueError("trained model hash mismatch")
    if sha256_file(__file__) != report["code_sha256"]:
        raise ValueError("feature code changed; use the pinned code or rebuild model")
    blob = joblib.load(root/"model.joblib")
    source = blob["source"]
    if not records:
        raise ValueError("nonempty input required")
    prepared = []
    for record in records:
        if source["domain"] in {"molecule", "molecule_target"}:
            from minimol.hub.assembly import molecule

            smiles, _, _ = molecule(record["smiles"])
            if source["domain"] == "molecule_target" and record.get("target_id") != source["target_id"]:
                raise ValueError("single-target model cannot predict an unknown protein")
            known_assay = source["assay_id"] or source["endpoint"]
            if record.get("assay_id", known_assay) != known_assay:
                raise ValueError("model was fitted for a different assay")
            prepared.append(dict(smiles=smiles, assay_id=source["assay_id"] or source["endpoint"]))
        else:
            sequence = record["sequence"].strip().upper()
            position = record["mutation_position"]
            if (not sequence or set(sequence)-set("ACGTN") or not record.get("assay_id") or type(position) is not int
                    or len(record["mutation_ref"]) != 1 or len(record["mutation_alt"]) != 1
                    or not 0 <= position < len(sequence) or record["mutation_ref"] not in "ACGTN"
                    or record["mutation_alt"] not in "ACGTN" or sequence[position] != record["mutation_alt"]
                    or record["mutation_ref"] == record["mutation_alt"]):
                raise ValueError("valid alternative DNA and explicit edit fields required")
            prepared.append(dict(record, sequence=sequence))
    features = encode(pd.DataFrame(prepared), source["domain"])
    model = blob["model"]
    values = model.predict_proba(features)[:, 1] if source["kind"] == "binary" else model.predict(features)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite prediction")
    return [dict(id=str(r.get("id", i)), prediction=float(v), units=report["units"],
                 endpoint=source["endpoint"] or "variant_effect", source_id=source["id"],
                 kind="uncalibrated_model_probability" if source["kind"] == "binary" else "model_prediction_not_measurement") for i,(r,v) in enumerate(zip(records,values,strict=True))]
