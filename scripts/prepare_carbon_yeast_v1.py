"""Input-selected short-window diagnostic on the documented Carbon-A yeast example."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_carbon_cds_v1 import prepare, sha, write

from minimol.research_cds_data import fasta


def build(source, out):
    source, out = Path(source), Path(out)
    expected = {
        "GCF_000146045.2_R64_genomic.fna": "fe42735d3e6242f8c40b457a232940e34ef15eb4502717e54a34ed118face4c1",
        "genomic.gff": "b96a0c177bad15c7d81147178aab28a4ba8535e5ebdca0d7ac04604321645abc",
    }
    if any(sha(source / k) != v for k, v in expected.items()):
        raise ValueError("exact documented yeast reference bytes required")
    out.mkdir(parents=True, exist_ok=False)
    content = (source / "GCF_000146045.2_R64_genomic.fna").read_text()
    # RefSeq soft masking uses lower-case nucleotides; retain coordinates and
    # normalize only nucleotide case, without changing FASTA identifiers.
    records = fasta(
        "\n".join(line if line.startswith(">") else line.upper() for line in content.splitlines())
    )
    headers = {line[1:].split()[0]: line for line in content.splitlines() if line.startswith(">")}
    selection, codes = [], []
    for name in sorted(records):
        if "mitochond" in headers[name].lower():
            continue
        seq = records[name]
        start = (len(seq) - 1024) // 2
        window = seq[start : start + 1024]
        if len(window) != 1024 or set(window) - set("ACGT"):
            raise ValueError(
                "exact canonical nuclear midpoints required; no outcome-based replacement"
            )
        selection.append(dict(contig=name, start_zero_based=start, length=1024))
        codes.append(["ACGT".index(c) for c in window])
    if len(selection) != 16:
        raise ValueError("exact16 nuclear chromosomes required")
    # Persist all candidate coordinates before reading any GFF label intervals.
    write(out / "candidate-input-selection.json", dict(rows=selection, label_selection=False))
    labels = np.zeros((16, 2, 1024), np.uint8)
    index = {x["contig"]: i for i, x in enumerate(selection)}
    for line in (source / "genomic.gff").read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        c = line.split("\t")
        if len(c) != 9:
            raise ValueError("nine-column GFF required")
        if c[2] != "CDS" or c[0] not in index:
            continue
        if c[6] not in {"+", "-"} or c[7] not in {"0", "1", "2"}:
            raise ValueError("strand and phase required")
        i = index[c[0]]
        offset = selection[i]["start_zero_based"]
        left, right = max(0, int(c[3]) - 1 - offset), min(1024, int(c[4]) - offset)
        if right > left:
            labels[i, 0 if c[6] == "+" else 1, left:right] = 1
    # Synthetic offsets carry only distinct-chromosome grouping for the generic
    # input selector. Real genomic coordinates are in candidate-input-selection.
    mask = np.zeros((16, 1024), bool)
    mask[:, 129:-129] = True
    np.savez_compressed(
        out / "evaluation.npz",
        codes=np.asarray(codes, np.uint8),
        labels=labels,
        mask=mask,
        starts=np.arange(16) * 10**9,
    )
    prepare(out / "evaluation.npz", out / "benchmark")
    path = out / "benchmark/protocol.json"
    p = json.loads(path.read_text())
    p.update(
        split="author eval/seen yeast example; eight of16 nuclear chromosome midpoint windows",
        scope="Short-context eukaryotic diagnostic, author seen evaluation assembly; not novel blind test, full98kb Carbon-A pipeline, or superiority proof",
        source_genome_sha256=expected,
        preparation_sha256=sha(__file__),
        candidate_selection_sha256=sha(out / "candidate-input-selection.json"),
        nucleotide_case_normalization="uppercase soft-masked bases; no coordinate changes",
        annotation_reference_prepared_before_inference=True,
        genetic_code="standard nuclear; mitochondrion excluded",
        grouping="one midpoint window per selected chromosome, not eight independent genomes",
    )
    path.write_text(json.dumps(p, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    build(a.source, a.out)
