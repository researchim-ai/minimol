"""Pinned author B3DB data acquisition and label-free prior-BBB overlap audit."""

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_canonical import identity
from minimol.tracking import sha256_file

FILES = {"LICENSE", "README.md", "B3DB/B3DB_classification.tsv", "B3DB/B3DB_regression.tsv",
         "B3DB/B3DB_classification_external.tsv"}


def blob_sha(payload):
    return hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()


def fetch(config_path, out):
    config = read_json(config_path)
    if config.get("schema") != "minimol_b3db_source_v1" or config["repository"] != "https://github.com/theochem/B3DB":
        raise ValueError("author B3DB source config required")
    if not re.fullmatch(r"[0-9a-f]{40}", config["revision"]) or config["license"] != "CC0-1.0":
        raise ValueError("exact revision and reviewed CC0 source required")
    if len(config["files"]) != len(FILES) or {f["path"] for f in config["files"]} != FILES:
        raise ValueError("only five reviewed data/license files allowed")
    for file in config["files"]:
        if not (0 < file["size"] <= 4_000_000) or not re.fullmatch(r"[0-9a-f]{40}", file["sha"]):
            raise ValueError("bounded file size and Git blob pin required")
    raw = cache_destination(WORKSPACE / config["raw_directory"], "data/raw")
    out = cache_destination(out, "artifacts")
    raw.mkdir(parents=True)
    pins = {}
    for file in config["files"]:
        url = f"https://raw.githubusercontent.com/theochem/B3DB/{config['revision']}/{file['path']}"
        request = urllib.request.Request(url, headers={"User-Agent": "Minimol-pinned-source/1.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read(file["size"] + 1)
        if len(payload) != file["size"] or blob_sha(payload) != file["sha"]:
            raise ValueError("author data file size/blob hash changed")
        path = raw / file["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        pins[file["path"]] = dict(sha256=sha256_file(path), git_blob_sha1=file["sha"], bytes=len(payload))
    if "CC0 1.0 Universal" not in (raw / "LICENSE").read_text():
        raise ValueError("reviewed CC0 license statement missing")
    if "materials and data under this repo" not in (raw / "README.md").read_text():
        raise ValueError("explicit data-scope statement missing")
    descriptor = dict(schema="minimol_b3db_raw_v1", config=config, files=pins,
                      license="CC0-1.0 author data statement", code_sha256=sha256_file(__file__),
                      automatic_publication=False, author_code_or_weights_executed=False)
    write_json(raw / "source.json", descriptor)
    result = dict(status="FETCHED_AND_VERIFIED", raw=str(raw), source_sha256=sha256_file(raw / "source.json"),
                  total_bytes=sum(f["bytes"] for f in pins.values()), model_trained=False)
    write_json(out, result)
    return result


def verify(run):
    root = Path(run).resolve()
    if not root.is_relative_to((WORKSPACE / "data/raw").resolve()):
        raise ValueError("raw source cache required")
    descriptor = read_json(root / "source.json")
    if descriptor.get("schema") != "minimol_b3db_raw_v1" or set(descriptor["files"]) != FILES:
        raise ValueError("reviewed B3DB data descriptor required")
    for name, pin in descriptor["files"].items():
        file = root / name
        if file.is_symlink() or file.stat().st_size != pin["bytes"] or sha256_file(file) != pin["sha256"]:
            raise ValueError("pinned B3DB source changed")
    return root, descriptor


def structure_sets(smiles):
    values = [identity(value) for value in smiles]
    return values, {k for k, _ in values if k is not None}, {s for _, s in values if s}


def audit(run, out):
    root, descriptor = verify(run)
    out = cache_destination(out, "artifacts")
    previous = WORKSPACE / "data/raw/tdc_admet/admet_group/bbb_martins"
    old = []
    prior_pins = {}
    for name in ["train_val.csv", "test.csv"]:
        file = previous / name
        prior_pins[name] = sha256_file(file)
        old.extend(pd.read_csv(file, usecols=["Drug"], keep_default_na=False).Drug.tolist())
    _, old_keys, old_scaffolds = structure_sets(old)
    reports, memberships = {}, {}
    for name in sorted(FILES):
        if not name.endswith(".tsv"):
            continue
        file = root / name
        columns = pd.read_csv(file, sep="\t", nrows=0).columns.tolist()
        molecule_column = next((c for c in columns if c.lower() == "smiles"), None)
        if molecule_column is None:
            raise ValueError("explicit SMILES column required")
        metadata_columns = [c for c in columns if c.lower() in {"smiles", "ref", "reference", "references", "group"}]
        # Outcome columns, including class/logBB, are never parsed by this audit.
        frame = pd.read_csv(file, sep="\t", usecols=metadata_columns, keep_default_na=False)
        values, keys, _ = structure_sets(frame[molecule_column].tolist())
        memberships[name] = keys
        invalid = [i for i, (k, _) in enumerate(values) if k is None]
        fresh_scaffold = {k for k, s in values if k and k not in old_keys and (not s or s not in old_scaffolds)}
        reports[name] = dict(rows=len(frame), columns=columns, parsed_columns=metadata_columns,
                            valid_unique_identities=len(keys), invalid_structure_rows=invalid,
                            duplicate_valid_identity_rows=len(frame) - len(invalid) - len(keys),
                            exact_old_bbb_identity_overlap=len(keys & old_keys),
                            nonempty_old_bbb_scaffold_overlap_rows=sum(bool(s) and s in old_scaffolds for _, s in values),
                            fresh_exact_identities=len(keys - old_keys),
                            fresh_exact_and_no_nonempty_old_scaffold_overlap=len(fresh_scaffold),
                            reference_field_available=any("ref" in c.lower() for c in metadata_columns),
                            confidence_group_not_assumed_study_or_split_id=True)
    result = dict(schema="minimol_b3db_structure_audit_v1", source_revision=descriptor["config"]["revision"],
                  source_sha256=sha256_file(root / "source.json"), datasets=reports,
                  previous_bbb_unique_identities=len(old_keys), previous_bbb_file_pins=prior_pins,
                  pair_identity_overlaps=[dict(datasets=[a, b], identities=len(memberships[a] & memberships[b]))
                    for i, a in enumerate(sorted(memberships)) for b in sorted(memberships)[i + 1:]],
                  labels_decoded=False, model_trained=False, split_selected=False,
                  independent_cohort_claimed=False, automatic_publication=False,
                  code_sha256=sha256_file(__file__), identity_code_sha256=sha256_file(identity.__code__.co_filename),
                  next="Freeze endpoint/source-aware split and outcome handling before training;overlap counts alone do not prove independence")
    write_json(out, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    transfer = commands.add_parser("fetch")
    transfer.add_argument("config")
    transfer.add_argument("--out", required=True)
    inventory = commands.add_parser("audit")
    inventory.add_argument("run")
    inventory.add_argument("--out", required=True)
    check = commands.add_parser("verify")
    check.add_argument("run")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        result = fetch(args.config, args.out)
    elif args.command == "audit":
        result = audit(args.run, args.out)
    else:
        _, descriptor = verify(args.run)
        result = dict(status="PASS", revision=descriptor["config"]["revision"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
