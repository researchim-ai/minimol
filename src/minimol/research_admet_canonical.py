"""Recover archived ADMET test bytes; repair development only, without test scoring."""

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

from minimol.hub.core import WORKSPACE, cache_destination, environment, read_json, write_json
from minimol.tracking import sha256_file

# Endpoint metrics from the primary TDC ADMET Group overview, reviewed 2026-12-04.
METRICS = {
    "ames": "roc-auc", "bbb_martins": "roc-auc", "bioavailability_ma": "roc-auc",
    "caco2_wang": "mae", "clearance_hepatocyte_az": "spearman",
    "clearance_microsome_az": "spearman", "cyp2c9_substrate_carbonmangels": "pr-auc",
    "cyp2c9_veith": "pr-auc", "cyp2d6_substrate_carbonmangels": "pr-auc",
    "cyp2d6_veith": "pr-auc", "cyp3a4_substrate_carbonmangels": "roc-auc",
    "cyp3a4_veith": "pr-auc", "dili": "roc-auc", "half_life_obach": "spearman",
    "herg": "roc-auc", "hia_hou": "roc-auc", "ld50_zhu": "mae",
    "lipophilicity_astrazeneca": "mae", "pgp_broccatelli": "roc-auc",
    "ppbr_az": "mae", "solubility_aqsoldb": "mae", "vdss_lombardo": "spearman",
}
PRIMARY_SOURCE = "https://tdcommons.ai/benchmark/admet_group/overview/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def local_source(path):
    path = (WORKSPACE / path).resolve()
    if not path.is_file() or not path.is_relative_to((WORKSPACE / "data/raw").resolve()):
        raise ValueError("existing raw-cache source required")
    return path


def rows(payload):
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
    if reader.fieldnames != ["Drug_ID", "Drug", "Y"]:
        raise ValueError("unexpected archived TDC columns")
    result = list(reader)
    if not result or any(set(row) != {"Drug_ID", "Drug", "Y"} or
                         any(v is None for v in row.values()) for row in result):
        raise ValueError("empty or malformed source table")
    return result


def identity(smiles):
    # Full molecule, isomeric identity. No salt stripping, neutralization or label repair.
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None, None
    canonical = Chem.MolToSmiles(molecule, isomericSmiles=True)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=False)
    return canonical, scaffold


def role(group, seed):
    number = int(sha(f"admet-inner-v1:{seed}:{group}".encode())[:16], 16)
    return "validation" if number % 5 == 0 else "train"


def repair(train_payload, test_payload, metric, seed=11):
    """Test labels are retained as opaque CSV strings, never decoded or used."""
    if metric not in {"roc-auc", "pr-auc", "mae", "spearman"}:
        raise ValueError("unsupported primary metric")
    development, test = rows(train_payload), rows(test_payload)
    test_keys, test_scaffolds, invalid_test = set(), set(), []
    test_inputs = []
    for index, row in enumerate(test):
        key, scaffold = identity(row["Drug"])
        test_inputs.append(dict(source_row=index, Drug_ID=row["Drug_ID"], Drug=row["Drug"]))
        if key is None:
            invalid_test.append(index)
        else:
            test_keys.add(key)
            if scaffold:
                test_scaffolds.add(scaffold)
    prepared, targets = [], defaultdict(set)
    for index, row in enumerate(development):
        key, scaffold = identity(row["Drug"])
        value = float(row["Y"])
        if not math.isfinite(value) or (metric in {"roc-auc", "pr-auc"} and value not in {0, 1}):
            raise ValueError("invalid development label")
        if key is not None:
            targets[key].add(value)
        prepared.append(dict(source_row=index, **row, canonical=key, scaffold=scaffold))
    output = dict(train=[], validation=[], quarantine=[])
    reasons = Counter()
    for row in prepared:
        key = row["canonical"]
        reason = ("invalid_smiles" if key is None else
                  "test_identity_overlap" if key in test_keys else
                  "conflicting_development_labels" if len(targets[key]) > 1 else None)
        if reason:
            reasons[reason] += 1
            output["quarantine"].append(dict(**row, reason=reason))
        else:
            # Empty scaffolds do not collapse all acyclic molecules into one giant group.
            group = "scaffold:" + row["scaffold"] if row["scaffold"] else "acyclic:" + key
            output[role(group, seed)].append(dict(**row, group=group))
    sets = {split: {row["canonical"] for row in output[split]} for split in ("train", "validation")}
    if sets["train"] & sets["validation"] or (sets["train"] | sets["validation"]) & test_keys:
        raise ValueError("canonical identity leakage after repair")
    groups = {split: {row["group"] for row in output[split]} for split in ("train", "validation")}
    if groups["train"] & groups["validation"]:
        raise ValueError("inner scaffold group leakage")
    dev_scaffolds = {row["scaffold"] for split in ("train", "validation")
                     for row in output[split] if row["scaffold"]}
    report = dict(
        source_train_val_rows=len(development), source_test_rows=len(test),
        counts={key: len(value) for key, value in output.items()},
        quarantine_reasons=dict(reasons), invalid_test_rows=invalid_test,
        duplicate_test_identities=len(test) - len(invalid_test) - len(test_keys),
        test_nonempty_scaffold_overlap=len(test_scaffolds & dev_scaffolds),
        remaining_development_test_identity_overlap=0,
        remaining_inner_identity_overlap=0, remaining_inner_scaffold_group_overlap=0,
        ready_for_bounded_development=bool(output["train"] and output["validation"]),
        full_test_inference_requires_invalid_policy=bool(invalid_test),
        # A local pinned archive does not establish a fresh independent dataset or leaderboard parity.
        original_test_bytes_preserved=True, test_labels_decoded=False, test_scored=False,
        official_test_row_order_preserved=True, official_training_protocol=False,
        split="own deterministic scaffold-group inner split of repaired archived train_val",
        primary_metric=metric,
    )
    return output, test_inputs, report


def write_rows(path, records, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def prepare(config, out):
    config = read_json(config)
    expected = {"schema", "archive", "archive_sha256", "seed", "endpoints"}
    if set(config) != expected or config["schema"] != "minimol_admet_canonical_config_v1":
        raise ValueError("strict canonical preparation config required")
    endpoints = config["endpoints"]
    if not endpoints or len(set(endpoints)) != len(endpoints) or set(endpoints) - set(METRICS):
        raise ValueError("unique known endpoint names required")
    if type(config["seed"]) is not int:
        raise ValueError("integer split seed required")
    source = local_source(config["archive"])
    if sha256_file(source) != config["archive_sha256"]:
        raise ValueError("archive pin changed")
    out = cache_destination(out, "artifacts")
    # Preflight all requested local files and archive members before writing results.
    payloads = {}
    with zipfile.ZipFile(source) as archive:
        for endpoint in endpoints:
            payloads[endpoint] = {}
            for name in ("train_val.csv", "test.csv"):
                member = f"admet_group/{endpoint}/{name}"
                info = archive.getinfo(member)
                if info.file_size > 32_000_000:
                    raise ValueError("unexpected source member size")
                payload = archive.read(member)
                path = local_source(str(source.parent / member))
                if sha256_file(path) != sha(payload):
                    raise ValueError("raw source differs from pinned archive")
                payloads[endpoint][name] = payload
    out.mkdir(parents=True)
    reports = []
    for endpoint in endpoints:
        payload = payloads[endpoint]
        tables, test_inputs, result = repair(payload["train_val.csv"], payload["test.csv"],
                                             METRICS[endpoint], config["seed"])
        root = out / endpoint
        root.mkdir()
        (root / "test_reference.csv").write_bytes(payload["test.csv"])
        write_rows(root / "test_inputs.csv", test_inputs, ["source_row", "Drug_ID", "Drug"])
        fields = ["source_row", "Drug_ID", "Drug", "Y", "canonical", "scaffold"]
        for split, records in tables.items():
            write_rows(root / f"{split}.csv", records,
                       fields + (["reason"] if split == "quarantine" else ["group"]))
        result.update(endpoint=endpoint,
                      source_pins={name: sha(data) for name, data in payload.items()},
                      files={p.name: sha256_file(p) for p in sorted(root.iterdir())})
        write_json(root / "report.json", result)
        reports.append(result)
    result = dict(
        schema="minimol_admet_canonical_preparation_v1", config=config,
        endpoints=reports, endpoint_count=len(reports),
        files={str(p.relative_to(out)): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()},
        code_sha256=sha256_file(__file__), runtime=environment(), primary_metric_source=PRIMARY_SOURCE,
        status="ARCHIVED_TEST_RESTORED_DEVELOPMENT_REPAIRED_NOT_NEW_QUALITY_RESULT",
        rights="LOCAL_USE inherited per-dataset terms; no redistribution or publication permission",
        limitations=["Original archive provenance is inherited, not freshly authenticated upstream.",
                     "Public test labels may have been scored by historical work; not a new independent cohort.",
                     "Test labels copied as opaque strings, not decoded or used for filtering or fitting.",
                     "Full isomeric canonical identity only; no salt/tautomer/near-duplicate equivalence guarantee.",
                     "Same-label development repeats retained in one group, not independent observations.",
                     "Nonempty development/test scaffold overlaps are reported, not silently removed."],
    )
    write_json(out / "report.json", result)
    return result


def verify(run):
    root = Path(run).resolve()
    if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("artifact cache required")
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_admet_canonical_preparation_v1":
        raise ValueError("canonical preparation required")
    for name, pin in report["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != pin:
            raise ValueError("prepared file changed")
    for endpoint in report["endpoints"]:
        if sha256_file(root / endpoint["endpoint"] / "test_reference.csv") != endpoint["source_pins"]["test.csv"]:
            raise ValueError("original test bytes changed")
    return dict(status="PASS", endpoint_count=report["endpoint_count"], test_scored=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("config")
    build.add_argument("--out", required=True)
    check = commands.add_parser("verify")
    check.add_argument("run")
    args = parser.parse_args(argv)
    result = prepare(args.config, args.out) if args.command == "prepare" else verify(args.run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
