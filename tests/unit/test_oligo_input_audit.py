import pytest

from minimol.data.oligo_input_audit import audit_inputs, parse_fasta, sequence_hashes


def test_multiline_fasta_and_reverse_complement_identity():
    records = parse_fasta(">a comment\nAA\nAC\n>b\nGTTT\n")
    assert (
        records["a"] == "AAAC"
        and sequence_hashes(records["a"])[0] == sequence_hashes(records["b"])[0]
    )
    with pytest.raises(ValueError, match="duplicate"):
        parse_fasta(">a\nACGT\n>a\nACGT\n")
    with pytest.raises(ValueError, match="DNA"):
        parse_fasta(">bad\nACGX\n")


def test_novelty_separates_approved_qc_removed_held_and_unreconstructed_inputs():
    rows = [
        {"ID": x, "project": "fixture", "chr": "synth"}
        for x in ["approved", "qc", "held", "new", "long", "changed"]
    ]
    dna = {
        "approved": "AAAC",
        "qc": "CCCA",
        "held": "AGTC",
        "new": "AAAA",
        "long": "A" * 201,
        "changed": "CTAG",
    }
    known = {
        "train": {sequence_hashes(dna[k])[0] for k in ["approved", "qc"]},
        "validation": {sequence_hashes(dna["held"])[0]},
        "test": set(),
    }
    report = audit_inputs(
        rows,
        dna,
        known,
        {sequence_hashes(dna["approved"])[1]},
        {"approved", "qc", "held", "changed"},
    )
    assert report["counts"]["approved_train_overlap"] == 1
    assert report["counts"]["raw_input_overlap_not_approved_train"] == 2
    assert report["counts"]["sequence_novel_to_all_raw_inputs"] == 1
    assert report["counts"]["needs_layout_reconstruction"] == 1
    assert report["counts"]["known_id_with_changed_sequence"] == 1
    assert not report["training_eligible"]


def test_duplicate_dna_is_not_independent_novel_measurement_and_missing_join_is_counted():
    rows = [{"ID": x} for x in ["a", "b", "missing"]]
    report = audit_inputs(
        rows,
        {"a": "AAAC", "b": "GTTT"},
        dict(train=set(), validation=set(), test=set()),
        set(),
        set(),
    )
    assert report["counts"]["sequence_novel_to_all_raw_inputs"] == 1
    assert report["counts"]["duplicate_canonical_sequence"] == 1
    assert report["counts"]["missing_fasta_id"] == 1
