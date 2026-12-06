"""Six licensed archived CYP tasks;prepare development and outcome-blind test features."""

import argparse
import hashlib

import numpy as np
import pandas as pd

from minimol import cyp_inference as native
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_canonical import identity
from minimol.research_rights import check
from minimol.tracking import sha256_file


def group(smiles):
    key, scaffold = identity(smiles)
    return key, (
        "scaffold:" + scaffold if scaffold else "acyclic:" + key
    ) if key else "invalid:" + hashlib.sha256(smiles.encode()).hexdigest()


def prepare(config, out):
    c = read_json(config)
    if c["schema"] != "minimol_cyp_data_protocol_v1" or c["endpoints"] != native.ENDPOINTS:
        raise ValueError("exact six CYP endpoints required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("CYP source dependency changed")
    source = (WORKSPACE / c["source"]).resolve()
    if not source.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("prepared archive task required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    endpoints = {}
    for endpoint in native.ENDPOINTS:
        root = source / endpoint
        r = read_json(root / "report.json")
        rights = check(dict(endpoint=endpoint, data=str(root)))
        if r["endpoint"] != endpoint or r["primary_metric"] not in {"pr-auc", "roc-auc"}:
            raise ValueError("matched binary endpoint required")
        frames = {}
        arrays = {}
        sizes = {}
        for split, file in [
            ("train", "train.csv"),
            ("validation", "validation.csv"),
            ("test", "test_inputs.csv"),
        ]:
            p = root / file
            if sha256_file(p) != r["files"][file]:
                raise ValueError("prepared selected input changed")
            f = pd.read_csv(p, keep_default_na=False)
            if split == "test" and "Y" in f:
                raise ValueError("outcome-free test input file required")
            x, valid = native.features(f.Drug.tolist())
            if split != "test":
                if not valid.all() or set(np.unique(f.Y.to_numpy(float))) != {0.0, 1.0}:
                    raise ValueError("valid structures and both development classes required")
                keys = [group(s) for s in f.Drug]
                if [a for a, b in keys] != f.canonical.tolist() or [
                    b for a, b in keys
                ] != f.group.tolist():
                    raise ValueError("development identity/group schema mismatch")
            else:
                keys = [group(s) for s in f.Drug]
                f["canonical"] = [a or "" for a, b in keys]
                f["group"] = [b for a, b in keys]
            f["record_id"] = [endpoint + ":" + split + ":" + str(i) for i in f.source_row]
            frames[split] = f
            arrays[split] = dict(x=x, valid=valid)
            sizes[split] = dict(
                rows=len(f), invalid_features=int((~valid).sum()), groups=f.group.nunique()
            )
        for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
            for col in ["canonical", "group"]:
                if (set(frames[left][col]) - {""}) & (set(frames[right][col]) - {""}):
                    raise ValueError("CYP entity/scaffold overlap")
        dest = out / endpoint
        dest.mkdir()
        for split in frames:
            frames[split].to_parquet(dest / f"{split}_rows.parquet", index=False)
            np.savez_compressed(dest / f"{split}_features.npz", **arrays[split])
        report = dict(
            schema="minimol_cyp_prepared_endpoint_v1",
            endpoint=endpoint,
            primary="auroc" if r["primary_metric"] == "roc-auc" else "average_precision",
            source=str(root.relative_to(WORKSPACE)),
            source_report_sha256=sha256_file(root / "report.json"),
            source_test_sha256=r["source_pins"]["test.csv"],
            rights=rights,
            splits=sizes,
            test_targets_read=False,
            test_inputs_fallback="TRAIN positive prior for invalidfeatures;keepalltestrows",
            official_test_row_order_preserved=True,
            official_training_protocol=False,
            files={p.name: sha256_file(p) for p in dest.iterdir()},
        )
        write_json(dest / "report.json", report)
        endpoints[endpoint] = dict(
            path=str(dest.relative_to(WORKSPACE)), report_sha256=sha256_file(dest / "report.json")
        )
    result = dict(
        schema="minimol_cyp_preparation_v1",
        status="READY_SIX_DEVELOPMENT_TASKS_TEST_TARGETS_CLOSED",
        endpoints=endpoints,
        no_test_labels_copied=True,
        new_fits=0,
        source_scope="pinned local TDC archive,own repairedinner split;not fresh independent cohort/officialleaderboard",
        automatic_publication=False,
    )
    write_json(out / "report.json", result)
    return result


def load(run, endpoint, roles=("train", "validation")):
    root = (WORKSPACE / run).resolve()
    if (
        not root.is_relative_to((WORKSPACE / "artifacts").resolve())
        or endpoint not in native.ENDPOINTS
    ):
        raise ValueError("local CYP endpoint required")
    manifest = read_json(root / "report.json")
    if (
        manifest["schema"] != "minimol_cyp_preparation_v1"
        or sha256_file(root / endpoint / "report.json")
        != manifest["endpoints"][endpoint]["report_sha256"]
    ):
        raise ValueError("prepared endpoint identity changed")
    r = read_json(root / endpoint / "report.json")
    parts = {}
    check(dict(endpoint=endpoint, data=r["source"]))
    for role in roles:
        if role not in {"train", "validation"}:
            raise ValueError("training loader cannot open test targets or inputs")
        files = [root / endpoint / f"{role}_rows.parquet", root / endpoint / f"{role}_features.npz"]
        for p in files:
            if sha256_file(p) != r["files"][p.name]:
                raise ValueError("development cache changed")
        f = pd.read_parquet(files[0])
        with np.load(files[1], allow_pickle=False) as z:
            x = z["x"].copy()
            valid = z["valid"].copy()
        if not valid.all() or len(x) != len(f):
            raise ValueError("valid aligned development features required")
        parts[role] = (x, f.Y.to_numpy(float), f)
    return r, parts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    prepare(args.config, args.out)


if __name__ == "__main__":
    main()
