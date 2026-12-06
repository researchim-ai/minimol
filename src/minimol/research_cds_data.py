"""Real reference-annotation CDS windows;separate second-species inputs and targets."""

import argparse
import gzip
import json
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

WIDTH = 1024
EDGE = 129


def text(path):
    with gzip.open(path, "rb") as handle:
        body = handle.read(20000001)
    if len(body) > 20000000:
        raise ValueError("expanded reference exceeds byte budget")
    return body.decode("ascii")


def fasta(content):
    records = {}
    name = None
    for line in content.splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0]
            if name in records:
                raise ValueError("duplicate contig identifier")
            records[name] = []
        elif line.strip():
            if name is None or set(line.strip()) - set("ACGTNRYKMSWBDHV"):
                raise ValueError("canonical FASTA/IUPAC lines required")
            records[name].append(line.strip())
    return {name: "".join(parts) for name, parts in records.items()}


def annotate(sequence, contig, gff):
    labels = np.zeros((2, len(sequence)), np.uint8)
    genes = {}
    features = 0
    for line in gff.splitlines():
        if not line or line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) != 9:
            raise ValueError("nine-column GFF required")
        if columns[2] != "CDS":
            continue
        seqid, _, _, start, end, _, strand, phase, attributes = columns
        start, end = int(start) - 1, int(end)
        if (
            seqid != contig
            or strand not in ["+", "-"]
            or phase not in ["0", "1", "2"]
            or not 0 <= start < end <= len(sequence)
        ):
            raise ValueError("unreviewed contig/strand/phase/circular interval;no silent clipping")
        fields = {
            unquote(k): unquote(v)
            for part in attributes.split(";")
            if "=" in part
            for k, v in [part.split("=", 1)]
        }
        parent = fields.get("Parent", fields.get("ID"))
        if not parent:
            raise ValueError("CDS identity required to prevent boundary-gene leakage")
        labels[0 if strand == "+" else 1, start:end] = 1
        left, right = genes.get(parent, (start, end))
        genes[parent] = (min(left, start), max(right, end))
        features += 1
    if not features:
        raise ValueError("reference has no CDS annotations")
    return labels, genes, features


def windows(sequence, labels, starts):
    lut = np.full(256, 4, np.uint8)
    lut[np.frombuffer(b"ACGT", np.uint8)] = np.arange(4, dtype=np.uint8)
    codes = lut[np.frombuffer(sequence.encode("ascii"), np.uint8)]
    starts = np.asarray(list(starts), np.int64)
    if not len(starts):
        raise ValueError("nonempty fixed-width regions required")
    x = np.stack([codes[s : s + WIDTH] for s in starts])
    y = np.stack([labels[:, s : s + WIDTH] for s in starts])
    if x.shape[1] != WIDTH or y.shape[1:] != (2, WIDTH):
        raise ValueError("full windows required;no padding source sequence")
    mask = x < 4
    mask[:, :EDGE] = False
    mask[:, -EDGE:] = False
    return dict(codes=x, labels=y, mask=mask, starts=starts)


def prepare(source, out):
    source = workspace_path(source, "data/raw")
    r = read_json(source / "report.json")
    if r.get("schema") != "minimol_refseq_cds_payload_v1" or r["rights"] != "LOCAL_USE":
        raise ValueError("pinned real RefSeq source required")
    for name, pin in r["files"].items():
        if Path(name).name != name or sha256_file(source / name) != pin["sha256"]:
            raise ValueError("reference source changed")
    if [s["id"] for s in r["sources"]] != ["bsub168", "blichen_dsm13"]:
        raise ValueError("fixed two reference assemblies required")
    prepared = {}
    summaries = []
    for i, src in enumerate(r["sources"]):
        fna = next(p["filename"] for p in src["files"] if p["filename"].endswith(".fna.gz"))
        gff = next(p["filename"] for p in src["files"] if p["filename"].endswith(".gff.gz"))
        records = fasta(text(source / fna))
        if len(records) != 1:
            raise ValueError("one reviewed chromosome per assembly required")
        contig, sequence = next(iter(records.items()))
        labels, genes, features = annotate(sequence, contig, text(source / gff))
        summary = dict(
            assembly=src["assembly"],
            contig=contig,
            length=len(sequence),
            CDS_features=features,
            CDS_parent_groups=len(genes),
            unknown_bases=sum(base not in "ACGT" for base in sequence),
        )
        if i == 0:
            cut = 3 * len(sequence) // 4
            crossing = [(a, b) for a, b in genes.values() if a < cut < b]
            left = min([cut - 4096] + [a - 4096 for a, _ in crossing])
            right = max([cut + 4096] + [b + 4096 for _, b in crossing])
            if left <= WIDTH or right + WIDTH >= len(sequence):
                raise ValueError("boundary quarantine consumes source regions")
            prepared["train"] = windows(sequence, labels, range(0, left - WIDTH + 1, WIDTH))
            prepared["validation"] = windows(
                sequence, labels, range(right, len(sequence) - WIDTH + 1, WIDTH)
            )
            if any(a < left and b > right for a, b in genes.values()):
                raise ValueError("CDS parent spans train/validation regions")
            summary.update(
                train_validation_cut=cut, quarantine=[left, right], crossing_genes=len(crossing)
            )
        else:
            # Fixed systematic sample,not an outcome-filtered whole-genome claim.
            prepared["test"] = windows(
                sequence, labels, range(0, len(sequence) - WIDTH + 1, 8 * WIDTH)
            )
            summary["test_stride"] = 8 * WIDTH
        summaries.append(summary)
    hashes = []
    import hashlib

    for role, arrays in prepared.items():
        encoded = {hashlib.sha256(row.tobytes()).hexdigest() for row in arrays["codes"]}
        if any(encoded & prior for prior in hashes):
            raise ValueError("exact input-window overlap across source roles")
        hashes.append(encoded)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    counts = {}
    for role, arrays in prepared.items():
        counts[role] = dict(
            windows=len(arrays["codes"]),
            valid_center_bases=int(arrays["mask"].sum()),
            groups_32kb=int(np.unique(arrays["starts"] // 32768).size),
        )
        if role == "test":
            np.savez_compressed(
                out / "test_inputs.npz", **{k: v for k, v in arrays.items() if k != "labels"}
            )
            np.savez_compressed(out / "test_labels.npz", labels=arrays["labels"])
        else:
            np.savez_compressed(out / f"{role}.npz", **arrays)
    report = dict(
        schema="minimol_cds_reference_data_v1",
        sources=summaries,
        counts=counts,
        width=WIDTH,
        edge=EDGE,
        source_report_sha256=sha256_file(source / "report.json"),
        code_sha256=sha256_file(__file__),
        files={p.name: sha256_file(p) for p in out.iterdir()},
        rights="LOCAL_USE",
        teacher_used=False,
        label_kind="reference_CDS_annotation_not_independent_wet_lab_truth",
        scope="one training chromosome with region/gene-boundary quarantine;second species sampled transfer,not gene-family holdout or full gene finder",
        publication=False,
    )
    write_json(out / "report.json", report)
    return report


def load(root):
    root = workspace_path(root, "artifacts")
    r = read_json(root / "report.json")
    if r.get("schema") != "minimol_cds_reference_data_v1":
        raise ValueError("real CDS dataset required")
    for name, sha in r["files"].items():
        if Path(name).name != name or sha256_file(root / name) != sha:
            raise ValueError("CDS data identity changed")
    return root, r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    print(json.dumps(prepare(args.source, args.out), indent=2))


if __name__ == "__main__":
    main()
