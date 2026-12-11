"""Frozen external-study evaluation of Fluoro85k; input-only freeze -> predict -> assess."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import reconstruct, selected_table
from minimol.fluoro_model import feature

CONFIG = Path("configs/research/fluoro_external_v2.json")


def pins(config):
    for path, digest in config["frozen_files"].items():
        if sha(path) != digest:
            raise ValueError("frozen model/control/runtime changed")
    receipts = json.loads(Path(config["source_receipts"]).read_text())
    for row in receipts["files"]:
        if sha(row["path"]) != row["sha256"]:
            raise ValueError("raw source changed")
    return [r["path"] for r in receipts["files"]]


def freeze(out):
    c = json.loads(CONFIG.read_text())
    paths = pins(c)
    assay = c["assay"]["DMS_id"]
    frame = selected_table(paths, [assay], ["DMS_id", "target_seq", "mutant", "mutated_sequence"])
    if len(frame) != int(c["assay"]["DMS_total_number_mutants"]) or frame.mutant.duplicated().any():
        raise ValueError("publisher row count or unique mutation QC mismatch")
    import hashlib

    hashes = [hashlib.sha256(s.encode()).hexdigest() for s in frame.mutated_sequence]
    if len(set(hashes)) != len(frame):
        raise ValueError("duplicate external full sequence")
    previous = set()
    for role in ["train", "validation", "cold"]:
        prior = json.loads(Path(f"artifacts/fluoro_transfer_v1/data/{role}_rows.json").read_text())
        previous.update(r["sequence_sha256"] for r in prior)
    keep = np.array([h not in previous for h in hashes])
    excluded = frame.loc[~keep, "mutant"].tolist()
    if len(excluded) != c["expected_excluded_rows"] or int(keep.sum()) != c["expected_scored_rows"]:
        raise ValueError("label-independent exclusion count differs from frozen audit")
    frame = frame.loc[keep].reset_index(drop=True)
    reference = c["assay"]["target_seq"]
    rows = []
    features = []
    for r in frame.itertuples():
        sequence, positions = reconstruct(reference, r.mutant)
        if r.target_seq != reference or r.mutated_sequence != sequence:
            raise ValueError("external reference/mutant reconstruction failed")
        rows.append(dict(mutant=r.mutant, mutation_count=len(positions)))
        features.append(feature(reference, sequence))
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    np.save(root / "features.npy", np.stack(features))
    write(root / "rows.json", rows)
    write(
        root / "lock.json",
        dict(
            schema="minimol_fluoro_external_lock_v1",
            config=c,
            config_sha256=sha(CONFIG),
            runner_sha256=sha(__file__),
            rows=len(rows),
            reference_reconstruction_exact=True,
            exact_prior_sequence_overlap=False,
            excluded_prior_mutants=excluded,
            original_publisher_rows=int(c["assay"]["DMS_total_number_mutants"]),
            numeric_labels_requested=False,
            files={n: sha(root / n) for n in ["features.npy", "rows.json"]},
        ),
    )


def locked(root):
    root = Path(root)
    lock = json.loads((root / "lock.json").read_text())
    if (
        lock["schema"] != "minimol_fluoro_external_lock_v1"
        or sha(CONFIG) != lock["config_sha256"]
        or sha(__file__) != lock["runner_sha256"]
    ):
        raise ValueError("external protocol/runtime lock changed")
    for name, digest in lock["files"].items():
        if sha(root / name) != digest:
            raise ValueError("frozen external inputs changed")
    pins(lock["config"])
    return root, lock


def predict(root):
    import torch

    from minimol.fluoro_model import network
    from minimol.lab_runtime import numeric_predict

    root, lock = locked(root)
    if (root / "prediction.json").exists() or (root / "assessment.json").exists():
        raise ValueError("preserve existing external predictions/assessment")
    c = lock["config"]
    x = np.load(root / "features.npy", mmap_mode="r")
    torch.set_num_threads(2)
    net = network().eval()
    net.load_state_dict(torch.load(c["checkpoint"], map_location="cpu", weights_only=True))
    with np.load(c["normalization"]) as n:
        mean, scale = n["mean"], n["scale"]
    p = []
    with torch.inference_mode():
        for start in range(0, len(x), 2048):
            z = (x[start : start + 2048] - mean) / scale
            p.append(net(torch.from_numpy(z.astype(np.float32))).squeeze(-1).numpy())
    values = dict(negative_mutation_count=-x[:, -5], neural=np.concatenate(p))
    for method in ["ridge", "extra_trees"]:
        with np.load(
            Path(c["control_directory"]) / (method + ".npz"), allow_pickle=False
        ) as arrays:
            values[method] = numeric_predict(
                dict(arrays), x, "linear" if method == "ridge" else "extra_trees", False
            )
    if any(v.shape != (lock["rows"],) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("finite full-coverage predictions required")
    np.savez_compressed(root / "predictions.npz", **values)
    write(
        root / "prediction.json",
        dict(
            status="ALL_METHODS_PREDICTED_BEFORE_EXTERNAL_TARGET_REQUEST",
            lock_sha256=sha(root / "lock.json"),
            predictions_sha256=sha(root / "predictions.npz"),
            methods=sorted(values),
            rows=lock["rows"],
            new_training=False,
            numeric_labels_requested=False,
        ),
    )


def correlation(a, b):
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def score(y, values, counts):
    result = {}
    for method, p in values.items():
        groups = {
            str(int(n)): dict(
                rows=int(np.sum(counts == n)), spearman=correlation(y[counts == n], p[counts == n])
            )
            for n in np.unique(counts)
            if np.sum(counts == n) >= 50
        }
        finite = [r["spearman"] for r in groups.values() if r["spearman"] is not None]
        result[method] = dict(
            spearman=correlation(y, p),
            within_count=groups,
            within_count_macro_spearman=float(np.mean(finite)) if finite else None,
        )
    return result


def assess(root):
    root, lock = locked(root)
    if (root / "assessment.json").exists():
        raise ValueError("external cohort already assessed; preserve results")
    proof = json.loads((root / "prediction.json").read_text())
    if proof["lock_sha256"] != sha(root / "lock.json") or proof["predictions_sha256"] != sha(
        root / "predictions.npz"
    ):
        raise ValueError("all-method prediction lock changed before labels")
    c = lock["config"]
    paths = pins(c)
    target = selected_table(paths, [c["assay"]["DMS_id"]], ["DMS_id", "mutant", "DMS_score"])
    mapping = {r.mutant: float(r.DMS_score) for r in target.itertuples()}
    rows = json.loads((root / "rows.json").read_text())
    if len(mapping) != lock["original_publisher_rows"] or set(mapping) != (
        {r["mutant"] for r in rows} | set(lock["excluded_prior_mutants"])
    ):
        raise ValueError("external numeric target alignment differs")
    y = np.array([mapping[r["mutant"]] for r in rows])
    if not np.isfinite(y).all():
        raise ValueError("finite measured external targets required")
    with np.load(root / "predictions.npz", allow_pickle=False) as values:
        if set(values.files) != set(c["methods"]):
            raise ValueError("all predeclared methods required")
        results = score(y, values, np.array([r["mutation_count"] for r in rows]))
    write(
        root / "assessment.json",
        dict(
            status="COMPLETE_FROZEN_EXTERNAL_STUDY_ASSESSMENT",
            assay=c["assay"]["DMS_id"],
            rows=len(rows),
            scores=results,
            neural_minus_extra_trees=results["neural"]["spearman"]
            - results["extra_trees"]["spearman"],
            source_study_different=True,
            independent_lab=False,
            heldout_family=False,
            private_or_contamination_free_test=False,
            new_training=False,
            external_used_for_selection=False,
            cohort_now_consumed=True,
            prediction_sha256=proof["predictions_sha256"],
            lock_sha256=sha(root / "lock.json"),
            runner_sha256=sha(__file__),
        ),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--out", required=True)
    for name in ["predict", "assess"]:
        cmd = sub.add_parser(name)
        cmd.add_argument("run")
    a = p.parse_args(argv)
    if a.command == "freeze":
        freeze(a.out)
    elif a.command == "predict":
        predict(a.run)
    else:
        assess(a.run)
    print(json.dumps(dict(status="COMPLETE", stage=a.command)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
