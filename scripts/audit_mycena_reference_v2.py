"""RefSeq audit and local CDS-phase targets; partial status retained separately, no complete-gene claim."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from minimol.agent_rna import sha
from minimol.carbon_training_data import write


def phase_values(start, end, strand, phase, left, right):
    if strand not in {"+", "-"} or phase not in {0, 1, 2} or not start <= left <= right <= end:
        raise ValueError("valid clipped CDS coordinates, strand and GFF phase required")
    positions = np.arange(left, right)
    distance = positions - start if strand == "+" else end - 1 - positions
    return (1 + ((3 - phase + distance) % 3)).astype(np.uint8)


def merge_phase(existing, incoming):
    return np.where(existing == 0, incoming, np.where(existing == incoming, existing, 255)).astype(
        np.uint8
    )


def chain_valid(features):
    if not features or len({(f["seqid"], f["strand"]) for f in features}) != 1:
        return False
    ordered = sorted(features, key=lambda x: x["start"], reverse=features[0]["strand"] == "-")
    for i, f in enumerate(ordered):
        if f["phase"] not in {0, 1, 2} or f["exception"] or f["table"] != 1:
            return False
        if i:
            prev = ordered[i - 1]
            if prev["start"] < f["end"] and f["start"] < prev["end"]:
                return False
            if (prev["phase"] - (prev["end"] - prev["start"])) % 3 != f["phase"]:
                return False
    return True


def audit(root, reference):
    root, reference = Path(root), Path(reference)
    out = root / "reference_audit_v2"
    out.mkdir(exist_ok=False)
    receipts = json.loads((reference / "reference_downloads.json").read_text())
    sums = {}
    for line in (reference / "md5checksums.txt").read_text().splitlines():
        value, name = line.split(maxsplit=1)
        sums[name.removeprefix("./")] = value
    for receipt in receipts:
        path = Path(receipt["path"])
        if sha(path) != receipt["sha256"]:
            raise ValueError("reference snapshot changed")
        if (
            path.name != "md5checksums.txt"
            and hashlib.md5(path.read_bytes()).hexdigest() != sums[path.name]
        ):
            raise ValueError("reference does not match publisher MD5")
    fasta_path = next(reference.glob("*_genomic.fna.gz"))
    genome, current = {}, None
    with gzip.open(fasta_path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                current = line[1:].split()[0]
                if current in genome:
                    raise ValueError("duplicate reference accession")
                genome[current] = []
            else:
                genome[current].append(line.strip().upper())
    genome = {name: "".join(seq) for name, seq in genome.items()}
    prefix_map = {name.split(".")[0]: name for name in genome}
    if len(prefix_map) != len(genome):
        raise ValueError("ambiguous reference accession prefix")
    selection = json.loads((root / "selection.json").read_text())
    assembly_report = next(reference.glob("*_assembly_report.txt")).read_text()
    if "GCF_014461135.1" not in assembly_report:
        raise ValueError("expected assembly report required")
    listed = {
        line.split("\t")[6]
        for line in assembly_report.splitlines()
        if line and not line.startswith("#")
    }
    if not set(prefix_map.values()) <= listed:
        raise ValueError("FASTA accessions absent from assembly report")
    features, by_parent, partial_parents = defaultdict(list), defaultdict(list), set()
    with gzip.open(next(reference.glob("*_genomic.gff.gz")), "rt") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            c = line.rstrip().split("\t")
            if len(c) != 9:
                raise ValueError("nine-column GFF required")
            attrs = dict(piece.split("=", 1) for piece in c[8].split(";") if "=" in piece)
            if c[2] == "mRNA" and attrs.get("partial") == "true":
                partial_parents.add(attrs.get("ID"))
            if c[2] != "CDS":
                continue
            parents = [unquote(x) for x in attrs.get("Parent", "").split(",") if x]
            f = dict(
                seqid=c[0],
                start=int(c[3]) - 1,
                end=int(c[4]),
                strand=c[6],
                phase=int(c[7]) if c[7] in {"0", "1", "2"} else None,
                parents=parents,
                exception=bool(attrs.get("exception")),
                partial=attrs.get("partial") == "true",
                table=int(attrs.get("transl_table", "1")),
            )
            if (
                f["strand"] not in {"+", "-"}
                or f["seqid"] not in genome
                or not 0 <= f["start"] < f["end"] <= len(genome[f["seqid"]])
            ):
                raise ValueError("CDS outside reference coordinate contract")
            features[f["seqid"]].append(f)
            for parent in parents:
                by_parent[parent].append(f)
    valid_parents = {p for p, fs in by_parent.items() if chain_valid(fs)}
    data = root / "data"
    dr = json.loads((data / "report.json").read_text())
    for name, digest in dr["files"].items():
        if sha(data / name) != digest:
            raise ValueError("prepared validation changed")
    codes = np.load(data / "validation_codes.npy", mmap_mode="r")
    labels = np.load(data / "validation_labels.npy", mmap_mode="r")
    phase = np.zeros_like(labels)
    partial_mask = np.zeros_like(labels, dtype=bool)
    audit_rows, sequence_mismatches, label_mismatches = [], 0, 0
    lookup = np.full(256, 255, np.uint8)
    lookup[np.frombuffer(b"ACGTN", np.uint8)] = np.arange(5)
    for i, selected in enumerate(selection["chosen"]):
        name = prefix_map[selected["prefix"]]
        start, end = selected["metadata"]["start"], selected["metadata"]["end"]
        reference_codes = lookup[np.frombuffer(genome[name][start:end].encode(), np.uint8)]
        if reference_codes.shape != codes[i].shape:
            raise ValueError("reference window length mismatch")
        sequence_difference = int(np.count_nonzero(codes[i] != reference_codes))
        binary = np.zeros_like(labels[i])
        for f in features[name]:
            left, right = max(start, f["start"]), min(end, f["end"])
            if left >= right:
                continue
            strand = 0 if f["strand"] == "+" else 1
            a, b = left - start, right - start
            binary[strand, a:b] = 1
            if f["partial"] or any(p in partial_parents for p in f["parents"]):
                partial_mask[i, strand, a:b] = True
            eligible = bool(f["parents"]) and all(p in valid_parents for p in f["parents"])
            incoming = (
                phase_values(f["start"], f["end"], f["strand"], f["phase"], left, right)
                if eligible
                else np.full(right - left, 255, np.uint8)
            )
            phase[i, strand, a:b] = merge_phase(phase[i, strand, a:b], incoming)
        disagreement = binary != labels[i]
        sequence_mismatches += sequence_difference
        label_mismatches += int(disagreement.sum())
        phase[i, disagreement] = 255
        phase[i, :, codes[i] == 4] = 255
        if sequence_difference:
            phase[i] = 255
        audit_rows.append(
            dict(
                prefix=selected["prefix"],
                reference_accession=name,
                start=start,
                sequence_mismatched_bases=sequence_difference,
                binary_cds_mismatched_strand_bases=int(disagreement.sum()),
            )
        )
    np.savez_compressed(
        out / "coding_phase_targets.npz", phase4_local=phase, partial_transcript_or_cds=partial_mask
    )
    write(out / "rows.json", audit_rows)
    write(
        out / "report.json",
        dict(
            status="REFERENCE_SEQUENCE_AND_BINARY_CDS_AUDITED_WITH_PHASE_TARGET_EXPORT",
            assembly="GCF_014461135.1",
            organism="Mycena indigotica",
            selected_rows=len(codes),
            mapped_source_prefixes=len({r["reference_accession"] for r in audit_rows}),
            sequence_mismatched_bases=sequence_mismatches,
            binary_cds_mismatched_strand_bases=label_mismatches,
            transcript_chains=len(by_parent),
            eligible_phase_chains=len(valid_parents),
            partial_mrna_chains=len(partial_parents),
            partial_policy="local explicit CDS phases retained even if transcript/CDS partial; partial mask separately exported; not complete-gene paths",
            phase_target_counts={str(x): int((phase == x).sum()) for x in np.unique(phase)},
            phase_schema="0 nonCDS,1/2/3 CDS codon position0/1/2 along translation;255 ignore conflict/exception/unknown/disagreement; partial status separate mask",
            phase_scope="development-only4state coding phase, not7state gene paths or structured decoder; nonCDS merges intergenic/intron",
            targets_sha256=sha(out / "coding_phase_targets.npz"),
            selection_sha256=sha(root / "selection.json"),
            data_report_sha256=sha(data / "report.json"),
            source_receipt_sha256=sha(reference / "reference_downloads.json"),
            independent_test=False,
            training_permitted_for_this_cohort=False,
            reserved_assessment_opened=False,
            homology_audited=False,
            runner_sha256=sha(__file__),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="artifacts/mycena_development_v1")
    parser.add_argument("--reference", default="data/raw/mycena_provenance_v1")
    args = parser.parse_args()
    audit(args.root, args.reference)
