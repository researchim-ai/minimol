"""Sequence-only novelty auditing, without inferred vector trimming or assay labels."""

import hashlib
from collections import Counter

COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def sequence_hashes(sequence):
    dna = sequence.strip().upper()
    if not dna or set(dna) - set("ACGTN"):
        raise ValueError("nonempty DNA input required; no implicit trimming")
    reverse = dna.translate(COMPLEMENT)[::-1]
    return (
        hashlib.sha256(min(dna, reverse).encode()).hexdigest(),
        hashlib.sha256(dna.encode()).hexdigest(),
        hashlib.sha256(reverse.encode()).hexdigest(),
    )


def parse_fasta(text):
    sequences = {}
    name, parts = None, []

    def finish():
        if name is None:
            return
        dna = "".join(parts).upper()
        sequence_hashes(dna)
        if name in sequences:
            raise ValueError("duplicate FASTA identifiers need explicit resolution")
        sequences[name] = dna

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            finish()
            name = line[1:].split()[0] if line[1:].strip() else ""
            if not name:
                raise ValueError("empty FASTA identifier")
            parts = []
        else:
            if name is None:
                raise ValueError("sequence before FASTA identifier")
            parts.append(line)
    finish()
    return sequences


def audit_inputs(rows, sequences, known, approved_forward, known_ids):
    counts = Counter()
    lengths = Counter()
    novel_projects = Counter()
    seen_ids, seen_sequences = set(), set()
    novel = []
    for row in rows:
        name = row["ID"]
        if name in seen_ids:
            raise ValueError("duplicate attributes identifier")
        seen_ids.add(name)
        if name not in sequences:
            counts["missing_fasta_id"] += 1
            continue
        counts["joined_ids"] += 1
        dna = sequences[name]
        lengths[len(dna)] += 1
        canonical, forward, reverse = sequence_hashes(dna)
        if not 1 <= len(dna) <= 200:
            counts["needs_layout_reconstruction"] += 1
            continue
        if canonical in seen_sequences:
            counts["duplicate_canonical_sequence"] += 1
            continue
        seen_sequences.add(canonical)
        overlaps = [split for split, values in known.items() if canonical in values]
        for split in overlaps:
            counts["overlap_" + split] += 1
        if forward in approved_forward or reverse in approved_forward:
            counts["approved_train_overlap"] += 1
        elif overlaps:
            counts["raw_input_overlap_not_approved_train"] += 1
        elif name in known_ids:
            counts["known_id_with_changed_sequence"] += 1
        else:
            counts["sequence_novel_to_all_raw_inputs"] += 1
            novel_projects[row.get("project", "")] += 1
            novel.append(
                {
                    "ID": name,
                    "canonical_sha256": canonical,
                    "length": len(dna),
                    "project": row.get("project", ""),
                    "chr": row.get("chr", ""),
                }
            )
    return {
        "counts": dict(counts),
        "length_histogram": dict(lengths),
        "attributes_ids": len(seen_ids),
        "fasta_ids": len(sequences),
        "unmatched_fasta_ids": len(set(sequences) - seen_ids),
        "unique_comparable_canonical_sequences": len(seen_sequences),
        "novel_by_project": dict(novel_projects),
        "novel_candidates": novel,
        "training_eligible": False,
        "novelty_scope": "exact/RC only; no near-sequence/parent/QC eligibility claim",
    }
