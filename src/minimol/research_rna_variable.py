"""Reviewed variable-length RNA data preparation; no trainer or target scoring.

Sequence groups are derived CDS-proximal suffix components, NOT gene annotations.
Raw inputs are never cropped, padded with bases, reverse-complemented or pooled.
"""

import argparse
import hashlib
import json
import time
import urllib.request
from collections import defaultdict
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from minimol import research_rna_designed as prior
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4084nnn/GSM4084997/"
    "suppl/GSM4084997_varying_length_25to100.csv.gz"
)
PAYLOAD_SHA = "067dafb970278953cad66c5e5caa0cd97e235cef04f5aff36b2d32bfffa1e36c"
PAYLOAD_BYTES = 15437518
NOTEBOOK_SHA = "14ad1a7d37464ce80eafeac0b1889d1aa2c0fb7855b4b71af0e5269d88b6c145"
SOURCE_ID = "geo.sample2019_variable_length"
SETS = {"random", "human", "controls", "with_uaugs", "no_uaugs"}


class Protocol(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_rna_variable_protocol_v1"]
    raw: str
    payload_sha256: Literal[PAYLOAD_SHA]
    annotation_notebook: str
    annotation_sha256: Literal[NOTEBOOK_SHA]
    metadata: str
    metadata_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    review: Literal["LICENSES/Sample2019_Variable_Length_Review.md"]
    minimum_reads: Literal[100] = 100
    split_seed: Literal[11] = 11
    fit_on_human: Literal[False] = False
    source_labels_read: Literal[False] = False
    publication: Literal[False] = False


def dependencies():
    return dict(prior_runtime=sha256_file(prior.__file__))


def fetch(out):
    out = cache_destination(out, "data/raw")
    out.mkdir(parents=True)
    temporary = out / "download.part"
    target = out / URL.rsplit("/", 1)[1]
    size, started = 0, time.monotonic()
    try:
        with urllib.request.urlopen(URL, timeout=30) as response, temporary.open("wb") as handle:
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > PAYLOAD_BYTES or time.monotonic() - started > 120:
                    raise ValueError("pinned source download limit exceeded")
                handle.write(block)
        if size != PAYLOAD_BYTES or sha256_file(temporary) != PAYLOAD_SHA:
            raise ValueError("variable-length source revision changed")
        temporary.rename(target)
    finally:
        temporary.unlink(missing_ok=True)
    report = dict(
        source_id=SOURCE_ID,
        url=URL,
        bytes=size,
        sha256=PAYLOAD_SHA,
        rights="LOCAL_USE reviewed data only;no redistribution/model release approval",
    )
    write_json(out / "acquisition.json", report)
    return report


def encode(sequences):
    """Right-align exact 25..100nt ACGT with explicit position mask; no added bases."""
    sequences = list(sequences)
    if not sequences or any(
        not isinstance(s, str) or not 25 <= len(s) <= 100 or set(s) - set("ACGT") for s in sequences
    ):
        raise ValueError("nonempty exact25..100nt directional ACGT required")
    x = np.zeros((len(sequences), 4, 100), dtype=np.float32)
    mask = np.zeros((len(sequences), 1, 100), dtype=bool)
    alphabet = {base: i for i, base in enumerate("ACGT")}
    for i, sequence in enumerate(sequences):
        start = 100 - len(sequence)
        x[i, [alphabet[b] for b in sequence], np.arange(start, 100)] = 1
        mask[i, 0, start:] = True
    return x, mask


def raw_frame(raw):
    required = {"utr", "set", "total_reads", "total", "rl", "len", *map(str, range(13))}
    if not required <= set(raw):
        raise ValueError("reviewed variable-length columns required")
    if not raw.utr.str.fullmatch("[ACGT]{25,100}").all():
        raise ValueError("exact25..100nt ACGT UTR required; no crop/pad/repair")
    if not np.array_equal(raw.utr.str.len(), raw["len"]):
        raise ValueError("declared len differs from actual sequence length")
    if not raw["set"].isin(SETS).all():
        raise ValueError("unreviewed cohort annotation")
    counts = raw[[str(i) for i in range(13)]].to_numpy(float)
    reads = pd.to_numeric(raw.total_reads, errors="coerce").to_numpy(float)
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or not np.equal(counts, np.floor(counts)).all()
        or not np.array_equal(counts.sum(1), reads)
    ):
        raise ValueError("total_reads must equal raw integer fraction counts0..12")
    return pd.DataFrame(
        dict(
            sequence=raw.utr,
            cohort=raw["set"],
            length=raw["len"],
            value=pd.to_numeric(raw.rl, errors="coerce"),
            total_reads=reads,
        )
    )


def suffix_index(anchors):
    left, right = defaultdict(list), defaultdict(list)
    for anchor in sorted(set(anchors)):
        if len(anchor) != 25 or set(anchor) - set("ACGT"):
            raise ValueError("exact25nt anchor required")
        left[anchor[:12]].append(anchor)
        right[anchor[12:]].append(anchor)
    return left, right


def neighbors(anchor, index):
    left, right = index
    return {
        other
        for other in [*left.get(anchor[:12], ()), *right.get(anchor[12:], ())]
        if sum(a != b for a, b in zip(anchor, other, strict=True)) <= 1
    }


def suffix_groups(sequences, source_sequences):
    """Conservative 3'-aligned suffix25 exact/Hamming1 components + source exclusion.

    This is stricter than full-sequence overlap for long UTRs, but is NOT an
    internal-substring/indel/global-homology or gene-family proof.
    """
    sequences, source_sequences = list(sequences), list(source_sequences)
    if any(
        not isinstance(s, str) or len(s) < 25 or set(s) - set("ACGT")
        for s in sequences + source_sequences
    ):
        raise ValueError("directional ACGT sequences >=25nt required")
    anchors = sorted({s[-25:] for s in sequences})
    parent = {s: s for s in anchors}

    def find(s):
        while s != parent[s]:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    target_index = suffix_index(anchors)
    for anchor in anchors:
        for other in neighbors(anchor, target_index):
            union(anchor, other)
    source_anchors = {s[-25:] for s in source_sequences}
    source_index = suffix_index(source_anchors)
    direct = {a for a in anchors if neighbors(a, source_index)}
    blocked = {find(a) for a in direct}
    group_ids = [
        "suffix25:" + hashlib.sha256(find(s[-25:]).encode()).hexdigest() for s in sequences
    ]
    excluded = [find(s[-25:]) in blocked for s in sequences]
    audit = dict(
        target_unique_anchors=len(anchors),
        target_components=len({find(a) for a in anchors}),
        source_unique_anchors=len(source_anchors),
        direct_source_neighbor_anchors=len(direct),
        blocked_components=len(blocked),
        scope="CDS-aligned suffix25 exact/Hamming1;all target rows before QC;no source labels",
        biological_gene_ids_available=False,
        limitation="no internal-substring/indel/homology proof;not gene-heldout testing",
    )
    return group_ids, np.asarray(excluded, dtype=bool), audit


def split_for(group):
    bucket = int(hashlib.sha256(("rna-variable-v1:11:" + group).encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def assemble(raw, source_sequences):
    frame = raw_frame(raw)
    group_ids, blocked, grouping = suffix_groups(frame.sequence, source_sequences)
    frame["group_id"] = group_ids
    # Duplicate targets/cohorts cannot be silently averaged or reassigned.
    conflicts = frame.groupby("sequence").agg(
        labels=("value", "nunique"), cohorts=("cohort", "nunique")
    )
    ambiguous = set(conflicts.index[(conflicts > 1).any(axis=1)])
    quality = np.isfinite(frame.value) & frame.total_reads.ge(100)
    eligible = quality & ~blocked & ~frame.sequence.isin(ambiguous)
    selected = frame[eligible].drop_duplicates("sequence").copy()
    random = selected.cohort.eq("random")
    human = selected.cohort.eq("human")
    selected["split"] = "excluded_control"
    selected.loc[random, "split"] = selected.loc[random, "group_id"].map(split_for)
    # A target component shared with ANY human/control row may not enter random fit.
    nonrandom_groups = set(frame.loc[frame.cohort.ne("random"), "group_id"])
    cross_cohort = random & selected.group_id.isin(nonrandom_groups)
    selected.loc[cross_cohort, "split"] = "quarantine_cross_cohort"
    selected.loc[human, "split"] = "human_transfer_inputs"
    selected["record_id"] = selected.sequence.map(
        lambda s: "GSM4084997:" + hashlib.sha256(s.encode()).hexdigest()
    )
    audit = dict(
        raw_rows=len(frame),
        raw_cohorts=frame.cohort.value_counts().to_dict(),
        quality_rejected=int((~quality).sum()),
        minimum_total_reads=100,
        read_depth="total_reads=sum(raw0..12);NOT normalized total",
        finite_mrl_only=True,
        range_clipping=False,
        source_excluded_rows=int(blocked.sum()),
        source_excluded_by_cohort=frame.loc[blocked].cohort.value_counts().to_dict(),
        ambiguous_sequences=len(ambiguous),
        grouping=grouping,
        selected_rows=len(selected),
        split_counts=selected.split.value_counts().to_dict(),
        cross_cohort_random_quarantined=int(cross_cohort.sum()),
        source_labels_parsed=False,
        model_outputs_seen=False,
        split_rule="hash11 of suffix25 Hamming1 connected component;80/10/10 random only",
        quality_not_used_for_grouping=True,
        labels_not_used_for_split=True,
    )
    return selected.reset_index(drop=True), audit


def source_inputs():
    # Frozen helper checks the bytes/format of435/436 and reads ONLY utr.
    sequences = prior.prior_inputs()
    path = workspace_path("data/raw/rna_designed_v1/GSM3130443_designed_library.csv.gz", "data/raw")
    if sha256_file(path) != prior.PAYLOAD_SHA:
        raise ValueError("prior designed input bytes changed")
    raw = pd.read_csv(path, usecols=["utr", "mother"])
    for field in ["utr", "mother"]:
        if not raw[field].str.fullmatch("[ACGT]{50}").all():
            raise ValueError("prior designed UTR/mother format changed")
        sequences.update(raw[field])
    return sequences


def prepare(config, out):
    protocol = Protocol.model_validate(read_json(config))
    raw_path = workspace_path(protocol.raw, "data/raw")
    notebook = workspace_path(protocol.annotation_notebook, "artifacts")
    metadata = workspace_path(protocol.metadata, "artifacts")
    if (
        sha256_file(raw_path) != protocol.payload_sha256
        or sha256_file(notebook) != protocol.annotation_sha256
        or sha256_file(metadata) != protocol.metadata_sha256
    ):
        raise ValueError("reviewed source/annotation/metadata changed")
    sources = source_inputs()
    frame, audit = assemble(pd.read_csv(raw_path, low_memory=False), sources)
    for name in ["train", "validation", "test"]:
        part = frame[frame.split.eq(name)]
        if len(part) < 2 or part.group_id.nunique() < 2:
            raise ValueError("insufficient uncontaminated random split groups")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    for name in ["train", "validation"]:
        frame[frame.split.eq(name)].to_parquet(out / f"{name}.parquet", index=False)
    for split, prefix in [("test", "test"), ("human_transfer_inputs", "human_transfer")]:
        part = frame[frame.split.eq(split)]
        part.drop(columns="value").to_parquet(out / f"{prefix}_inputs.parquet", index=False)
        part[["record_id", "value"]].to_parquet(out / f"{prefix}_labels.parquet", index=False)
    frame[frame.split.isin(["excluded_control", "quarantine_cross_cohort"])].to_parquet(
        out / "quarantine.parquet", index=False
    )
    counts = frame.groupby(["split", "length"]).size().unstack(fill_value=0)
    write_json(
        out / "length_coverage.json",
        {
            str(k): {str(n): int(v) for n, v in row.items()}
            for k, row in counts.to_dict("index").items()
        },
    )
    contract = dict(
        schema="minimol_rna_variable_task_v1",
        source_id=SOURCE_ID,
        target="rl;ribosomes_per_mRNA;experimental_fit",
        context="HEK293T;eGFP;unmodified_U inferred from study methods,not sampletag",
        inputs="exact directional ACGT25..100;no raw sequence cropping/padding/RC",
        tensor_contract="right-aligned4x100zero tensor + explicit1x100valid mask",
        primary="random heldout test:MAE;RMSE/Spearman/Pearsonr2/determinationR2 separately",
        length_reporting="each length25..100 and ranges25-44/45-64/65-84/85-100;coverage required",
        human_scope="secondary sequence-family transfer;no gene/transcript IDs or gene-heldout claim",
        normalization="TRAIN-only target statistics;none fitted on validation/test/human",
        test_labels_separated=True,
        human_labels_separated=True,
        train_status="DATA_READY_TRAINER_NOT_IMPLEMENTED",
        training=False,
        evaluation=False,
        publication=False,
        no_model_selected=True,
        source_rights="LOCAL_USE;no redistribution/model release approval",
    )
    write_json(out / "task.json", contract)
    report = dict(
        schema="minimol_rna_variable_data_v1",
        protocol=protocol.model_dump(),
        audit=audit,
        source_unique_sequences=len(sources),
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        official_author_split=False,
        independent_laboratory=False,
        files={p.name: sha256_file(p) for p in out.iterdir()},
    )
    report["identity"] = digest(report)
    write_json(out / "report.json", report)
    return report


def verify(run):
    root = workspace_path(run, "artifacts")
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_rna_variable_data_v1"
        or report.get("identity") != digest({k: v for k, v in report.items() if k != "identity"})
        or report["code_sha256"] != sha256_file(__file__)
        or report["dependencies"] != dependencies()
    ):
        raise ValueError("variable task identity/runtime changed")
    expected = {
        "train.parquet",
        "validation.parquet",
        "test_inputs.parquet",
        "test_labels.parquet",
        "human_transfer_inputs.parquet",
        "human_transfer_labels.parquet",
        "quarantine.parquet",
        "length_coverage.json",
        "task.json",
    }
    if set(report["files"]) != expected:
        raise ValueError("variable task file set changed")
    for name, sha in report["files"].items():
        if sha256_file(root / name) != sha:
            raise ValueError("variable task artifact changed")
    # Verify inputs and TRAIN/validation only: do not open heldout target tables.
    frames = [
        pd.read_parquet(root / name)
        for name in [
            "train.parquet",
            "validation.parquet",
            "test_inputs.parquet",
            "human_transfer_inputs.parquet",
        ]
    ]
    seen_sequences, seen_groups = set(), set()
    for part in frames:
        if seen_sequences.intersection(part.sequence) or seen_groups.intersection(part.group_id):
            raise ValueError("sequence family crosses splits")
        seen_sequences.update(part.sequence)
        seen_groups.update(part.group_id)
        if len(part):
            x, mask = encode(part.sequence)
            if not np.array_equal(mask.sum((1, 2)), part.length) or not np.array_equal(
                x.sum(1), mask[:, 0]
            ):
                raise ValueError("length/mask tensor contract changed")
    combined = pd.concat(frames[:3], ignore_index=True)
    if not combined.cohort.eq("random").all():
        raise ValueError("nonrandom records in primary training/evaluation splits")
    for part, name in zip(frames[:3], ["train", "validation", "test"], strict=True):
        if not part.group_id.map(split_for).eq(name).all():
            raise ValueError("deterministic group split changed")
    task = read_json(root / "task.json")
    if task["training"] or task["evaluation"] or task["publication"]:
        raise ValueError("data preparation cannot claim model training/evaluation/release")
    return dict(
        status="VERIFIED_VARIABLE_LENGTH_DATA_CONTRACT",
        random_train=len(frames[0]),
        random_validation=len(frames[1]),
        random_test=len(frames[2]),
        human_inputs=len(frames[3]),
        test_labels_parsed=False,
        human_labels_parsed=False,
        training=False,
        evaluation=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--out", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p = sub.add_parser("verify")
    p.add_argument("run")
    args = parser.parse_args(argv)
    try:
        result = (
            fetch(args.out)
            if args.command == "fetch"
            else prepare(args.config, args.out)
            if args.command == "prepare"
            else verify(args.run)
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"rna-variable: {error}\n")


if __name__ == "__main__":
    main()
