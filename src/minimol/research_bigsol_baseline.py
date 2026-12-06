"""One fixed context-aware Ridge baseline on measured log-mole-fraction TRAIN/VAL."""

import argparse
import json

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import Ridge

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_continuous_checks import metrics
from minimol.research_bigsol_data import load
from minimol.tracking import sha256_file


def features(records):
    if not records:
        raise ValueError("nonempty context records required")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512, includeChirality=True)
    cache = {}
    x = np.zeros((len(records), 1026), np.float32)
    for i, row in enumerate(records):
        if row.get("solubility_type") != "equilibrium" or row.get("phase_change_observed") != "none" or row.get("solid_phase_control") not in {"xrd_before_after", "dsc_before_after"}:
            raise ValueError("reviewed equilibrium/stable-phase context required")
        t = float(row["temperature_K"])
        if not np.isfinite(t) or not 200 <= t <= 500:
            raise ValueError("temperature must be200..500K")
        for offset, field in [(0, "solute_smiles"), (512, "solvent_smiles")]:
            s = row[field]
            if not isinstance(s, str) or not 1 <= len(s) <= 8192:
                raise ValueError("bounded SMILES required")
            if s not in cache:
                with rdBase.BlockLogs():
                    mol = Chem.MolFromSmiles(s)
                if mol is None or not 0 < mol.GetNumAtoms() <= 256:
                    raise ValueError("valid structure up to256atoms required")
                value = np.zeros(512, np.float32)
                DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), value)
                cache[s] = value
            x[i, offset:offset+512] = cache[s]
        x[i, 1024:] = [(t-300)/50, 300/t-1]
    return x


def train(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_bigsol_baseline_config_v1":
        raise ValueError("fixed context baseline protocol required")
    for path, digest in c["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen context code changed")
    if sha256_file(WORKSPACE / c["data"] / "report.json") != c["data_report_sha256"]:
        raise ValueError("prepared contract changed")
    report, parts = load(c["data"], ("train", "validation"))
    train, val = parts["train"], parts["validation"]
    x, vx = features(train.to_dict("records")), features(val.to_dict("records"))
    y = train.value.to_numpy(np.float64)
    state = dict(mean=float(y.mean()), scale=max(float(y.std()), 1e-6), train_median=float(np.median(y)))
    model = Ridge(alpha=10., solver="lsqr", tol=1e-6, max_iter=500)
    model.fit(x, ((y-state["mean"])/state["scale"]).astype(np.float32))
    values = model.predict(vx).astype(float)*state["scale"]+state["mean"]
    numeric = (vx @ model.coef_ + model.intercept_).astype(float)*state["scale"]+state["mean"]
    if not np.allclose(numeric, values, atol=1e-7, rtol=0):
        raise ValueError("numeric linear export parity failed")
    median = np.full(len(val), state["train_median"])
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    np.savez(out / "coefficients.npz", coefficient=model.coef_, intercept=np.array(model.intercept_))
    np.savez(out / "validation_predictions.npz", prediction=values, median=median, record_id=val.record_id.to_numpy(str))
    result = dict(schema="minimol_bigsol_baseline_v1", state=state, parameters=1027,
        protocol=c, data_counts=report["counts"], endpoint="equilibrium_stable_phase_log10_mole_fraction",
        validation=metrics(val.value.to_numpy(float), values), median_validation=metrics(val.value.to_numpy(float), median),
        status="DEVELOPMENT_BASELINE_NOT_RELEASED_NEURAL_EXPERT", fit_rows=len(train),
        feature_inputs=["solute_smiles", "solvent_smiles", "temperature_K"],
        form_scope="stable phase declarations retained;polymorph identity not encoded,not form-specific predictor",
        holdout_inputs_read=False, holdout_labels_read=False, source_study_disjoint=False,
        files={p.name: sha256_file(p) for p in out.iterdir()}, automatic_publication=False)
    write_json(out / "report.json", result)
    return result


def predict(run, records):
    root = WORKSPACE / run
    r = read_json(root / "report.json")
    if r.get("schema") != "minimol_bigsol_baseline_v1":
        raise ValueError("context baseline required")
    for path, digest in r["protocol"]["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("context runtime changed")
    path = root / "coefficients.npz"
    if sha256_file(path) != r["files"][path.name]:
        raise ValueError("linear payload changed")
    x = features(records)
    with np.load(path, allow_pickle=False) as arrays:
        values = (x @ arrays["coefficient"] + arrays["intercept"]).astype(float)*r["state"]["scale"]+r["state"]["mean"]
    return [dict(value=float(v), units="log10(solute mole fraction)", research_baseline=True) for v in values]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(train(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
