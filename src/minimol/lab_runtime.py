"""Numeric-only CSV lab model bundles; no pickle, sklearn or training-data dependency."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    import csv
    import io

    p = Path(path)
    if p.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("CSV limit is 64MiB; prepare a smaller task-specific file")
    raw = p.read_bytes()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header = next(reader, [])
    if not header or any(not h.strip() for h in header) or len(set(header)) != len(header):
        raise ValueError("CSV needs unique nonempty column names")
    if any(len(row) != len(header) for row in reader):
        raise ValueError("every CSV row must match the header column count")
    frame = pd.read_csv(io.BytesIO(raw), keep_default_na=False)
    if not 1 <= len(frame) <= 50000:
        raise ValueError("CSV must have 1..50000 rows; no automatic subsampling")
    return frame, hashlib.sha256(raw).hexdigest()


def features(frame, spec):
    """Return features plus chemical identities/scaffolds, or exact numeric-row identities."""
    if spec["mode"] not in {"numeric", "molecule"}:
        raise ValueError("unknown input representation")
    if spec["mode"] == "numeric":
        names = spec["features"]
        if not names or len(set(names)) != len(names) or len(names) > 256:
            raise ValueError("choose 1..256 unique numeric feature columns")
        x = frame[names].apply(pd.to_numeric, errors="raise").to_numpy(np.float64)
        # Equal signed-zero rows must not end up in different partitions.
        x[x == 0] = 0
        identities = [hashlib.sha256(row.astype("<f8").tobytes()).hexdigest() for row in x]
        groups = identities
    else:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import Descriptors, rdFingerprintGenerator
        from rdkit.Chem.Scaffolds import MurckoScaffold

        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=1024, includeChirality=True
        )
        rows, identities, groups = [], [], []
        for i, value in enumerate(frame[spec["smiles"]]):
            if not isinstance(value, str) or not 1 <= len(value) <= 8192:
                raise ValueError(f"invalid SMILES at CSV row {i + 2}")
            mol = Chem.MolFromSmiles(value)
            if mol is None or mol.GetNumHeavyAtoms() == 0:
                raise ValueError(f"invalid SMILES at CSV row {i + 2}")
            canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            identities.append(canonical)
            groups.append(scaffold or canonical)
            bits = np.zeros(1024, np.float64)
            DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), bits)
            rows.append(
                np.r_[
                    bits,
                    [
                        Descriptors.MolWt(mol),
                        Descriptors.MolLogP(mol),
                        Descriptors.TPSA(mol),
                        Descriptors.NumHDonors(mol),
                        Descriptors.NumHAcceptors(mol),
                        Descriptors.NumRotatableBonds(mol),
                        Descriptors.RingCount(mol),
                        Descriptors.FractionCSP3(mol),
                    ],
                ]
            )
        x = np.asarray(rows, np.float64)
    if not np.isfinite(x).all():
        raise ValueError("feature values must be finite; missing values are not silently imputed")
    return x, identities, groups


def forest_arrays(model, binary):
    arrays = {k: [] for k in ["left", "right", "feature", "threshold", "value"]}
    roots, offset = [], 0
    for estimator in model.estimators_:
        t = estimator.tree_
        roots.append(offset)
        for key, values in [("left", t.children_left), ("right", t.children_right)]:
            arrays[key].append(np.where(values < 0, -1, values + offset).astype(np.int64))
        arrays["feature"].append(t.feature)
        arrays["threshold"].append(t.threshold)
        values = t.value[:, 0, :]
        arrays["value"].append(values[:, 1] / values.sum(1) if binary else values[:, 0])
        offset += t.node_count
    return {k: np.concatenate(v) for k, v in arrays.items()} | {"roots": np.array(roots, np.int64)}


def numeric_predict(a, x, kind, binary):
    z = (x - a["mean"]) / a["scale"]
    if kind == "constant":
        result = np.full(len(x), a["constant"].item())
    elif kind == "linear":
        result = z @ a["coefficient"] + a["intercept"].item()
        if binary:
            result = 1 / (1 + np.exp(-np.clip(result, -700, 700)))
    elif kind == "extra_trees":
        # sklearn tree traversal converts inputs to float32 before threshold comparisons.
        z = z.astype(np.float32)
        result = np.zeros(len(x), float)
        for root in a["roots"]:
            nodes = np.full(len(x), root, np.int64)
            for _ in range(len(a["left"]) + 1):
                active = np.flatnonzero(a["left"][nodes] >= 0)
                if not len(active):
                    break
                current = nodes[active]
                branch = z[active, a["feature"][current]] <= a["threshold"][current]
                nodes[active] = np.where(branch, a["left"][current], a["right"][current])
            else:
                raise ValueError("invalid tree cycle")
            result += a["value"][nodes]
        result /= len(a["roots"])
    else:
        raise ValueError("unknown model kind")
    if not np.isfinite(result).all() or (binary and np.any((result < 0) | (result > 1))):
        raise ValueError("model produced invalid predictions")
    return result


def load_bundle(bundle):
    root = Path(bundle).resolve()
    m = json.loads((root / "model.json").read_text())
    if m["schema"] != "minimol_csv_lab_model_v1" or m["runtime_sha256"] != sha(__file__):
        raise ValueError("model schema or frozen CSV runtime changed")
    p = root / "model.npz"
    if p.is_symlink() or sha(p) != m["arrays_sha256"]:
        raise ValueError("model array integrity mismatch")
    with np.load(p, allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    n = m["feature_count"]
    if (
        arrays["mean"].shape != (n,)
        or arrays["scale"].shape != (n,)
        or np.any(arrays["scale"] <= 0)
    ):
        raise ValueError("invalid normalization shape/scale")
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("nonfinite model arrays")
    if m["kind"] == "linear" and (
        arrays["coefficient"].shape != (n,) or arrays["intercept"].shape != ()
    ):
        raise ValueError("invalid linear coefficient/intercept shape")
    if m["kind"] == "constant" and arrays["constant"].shape != ():
        raise ValueError("invalid constant shape")
    if m["kind"] == "extra_trees":
        size = len(arrays["left"])
        if size == 0 or len(arrays["roots"]) == 0:
            raise ValueError("empty forest")
        if any(arrays[k].shape != (size,) for k in ["right", "feature", "threshold", "value"]):
            raise ValueError("incompatible forest arrays")
        for k in ["roots", "left", "right", "feature"]:
            if arrays[k].dtype.kind not in "iu":
                raise ValueError("integer tree indices required")
        if np.any((arrays["roots"] < 0) | (arrays["roots"] >= size)):
            raise ValueError("invalid tree root")
        internal = arrays["left"] >= 0
        indexes = np.arange(size)
        if np.any((arrays["right"] >= 0) != internal):
            raise ValueError("inconsistent leaf children")
        for k in ["left", "right"]:
            if np.any((arrays[k][internal] <= indexes[internal]) | (arrays[k][internal] >= size)):
                raise ValueError("invalid tree child or cycle")
        if np.any((arrays["feature"][internal] < 0) | (arrays["feature"][internal] >= n)):
            raise ValueError("invalid split feature")
    return m, arrays


def predict(bundle, frame):
    m, arrays = load_bundle(bundle)
    x, _, _ = features(frame, m["input"])
    if x.shape[1] != m["feature_count"]:
        raise ValueError("prediction feature count differs from model")
    return numeric_predict(arrays, x, m["kind"], m["task"] == "binary")
