"""Input-only admission audit for prospective external RNA model confirmation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol.tracking import sha256_file

CONTEXT = dict(
    cell="HEK293T",
    reporter="eGFP",
    chemistry="unmodified_U",
    leader="CastilloHair2024_fully_random_end",
)
SEEN_LINEAGES = {"Sample2019_GSE114002", "CastilloHair2024_11398662"}
INPUT_COLUMNS = {
    "persist": ["transcript_id", "sequence", "cds"],
    "sugimoto": ["gene", "sequence", "cds"],
}


def inputs(frame, source):
    """Use published codon-start markers, never a search for the first ATG or a crop."""
    id_column = "transcript_id" if source["kind"] == "persist" else "gene"
    rows = []
    for i, record in enumerate(frame.to_dict("records")):
        sequence = record["sequence"]
        markers = np.asarray(record["cds"])
        reason = None
        if not isinstance(sequence, str) or not sequence or set(sequence) - set("ACGT"):
            reason = "noncanonical_or_missing_sequence"
        elif (
            markers.ndim != 1 or len(markers) != len(sequence) or not np.isin(markers, [0, 1]).all()
        ):
            reason = "invalid_codon_marker_track"
        else:
            positions = np.flatnonzero(markers)
            if (
                not len(positions)
                or (np.diff(positions) != 3).any()
                or positions[-1] + 3 > len(sequence)
            ):
                reason = "missing_or_nontriplet_cds_annotation"
        if reason:
            rows.append(
                dict(
                    source_row=i,
                    record_id=f"{source['id']}:{i}",
                    sequence_id=str(record[id_column]),
                    input_valid=False,
                    reason=reason,
                    utr5_sequence=None,
                    utr5_length=None,
                    full_sequence_sha256=None,
                    cds_sha256=None,
                    utr3_length=None,
                )
            )
            continue
        start, end = int(positions[0]), int(positions[-1] + 3)
        utr = sequence[:start]
        rows.append(
            dict(
                source_row=i,
                record_id=f"{source['id']}:{i}",
                sequence_id=str(record[id_column]),
                input_valid=True,
                reason=None,
                utr5_sequence=utr,
                utr5_length=len(utr),
                full_sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
                cds_sha256=hashlib.sha256(sequence[start:end].encode()).hexdigest(),
                utr3_length=len(sequence) - end,
            )
        )
    return pd.DataFrame(rows)


def audit_source(root, source, out, minimum_groups):
    raw = root / source["file"]
    if sha256_file(raw) != source["sha256"]:
        raise ValueError("pinned external source changed")
    if source["kind"] not in INPUT_COLUMNS:
        raise ValueError("known explicit input-column schema required")
    # Column projection is intentional: no target columns are passed to the Parquet decoder.
    columns = INPUT_COLUMNS[source["kind"]]
    frame = pd.read_parquet(raw, columns=columns)
    extracted = inputs(frame, source)
    accepted = extracted[extracted.input_valid]
    supported = accepted[accepted.utr5_length.isin([25, 50])]
    reasons = []
    if set(source["lineage"]) & SEEN_LINEAGES:
        reasons.append("previously_used_original_study_or_redistribution")
    if source["context"] != CONTEXT:
        reasons.append("context_not_exactly_supported_by_frozen_model")
    if source["endpoint"] != "mean_ribosome_load":
        reasons.append("different_measurement_endpoint")
    if not source["complete_utr_prefix_verified"]:
        reasons.append("distributed_prefix_completeness_not_verified")
    unique = supported.utr5_sequence.nunique()
    if unique < minimum_groups:
        reasons.append("insufficient_exact_25_50nt_input_groups")
    if source.get("public_label_preview_seen", False):
        reasons.append("not_strictly_blind_public_viewer_preview_seen")
    if not reasons:
        # A matching source still needs the predeclared full overlap firewall and prospective predictions.
        reasons.append("cross_source_overlap_firewall_not_yet_completed")
    extracted.to_parquet(out / (source["kind"] + "_inputs.parquet"), index=False)
    lengths = accepted.utr5_length.dropna().to_numpy(int)
    return dict(
        id=source["id"],
        rows=len(frame),
        input_columns_read=columns,
        target_columns_read=[],
        source_sha256=source["sha256"],
        lineage=source["lineage"],
        source_context=source["context"],
        input_valid_rows=len(accepted),
        invalid_rows=len(frame) - len(accepted),
        invalid_reasons=extracted.reason.dropna().value_counts().to_dict(),
        exact_length_rows=len(supported),
        unique_exact_length_sequences=int(unique),
        utr5_length_min=int(lengths.min()) if len(lengths) else None,
        utr5_length_max=int(lengths.max()) if len(lengths) else None,
        utr5_length_25_rows=int(sum(lengths == 25)),
        utr5_length_50_rows=int(sum(lengths == 50)),
        source_sequence_ids=int(frame[columns[0]].nunique()),
        confirmation_ready=False,
        prediction_allowed=False,
        blocked_reasons=reasons,
        numerical_targets_decoded_by_audit=False,
        model_calls=0,
        new_fits=0,
    )


def audit(config, out, workspace=None):
    root = Path(workspace).resolve() if workspace else Path(__file__).resolve().parents[2]
    c = json.loads(Path(config).read_text())
    if c["schema"] != "minimol_rna_external_admission_v1" or c["minimum_groups"] != 200:
        raise ValueError("fixed prospective source admission protocol required")
    for name, digest in c["pins"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("frozen model, source card or audit dependency changed")
    target = Path(out)
    target.mkdir(parents=True, exist_ok=False)
    results = [audit_source(root, s, target, c["minimum_groups"]) for s in c["sources"]]
    report = dict(
        schema="minimol_rna_external_input_audit_v1",
        status="INPUT_AUDIT_COMPLETE_NO_CONFIRMATION_COHORT",
        confirmation_ready=False,
        results=results,
        protocol_sha256=sha256_file(config),
        model_calls=0,
        new_fits=0,
        numerical_target_columns_decoded=False,
        independent_quality_gain_established=False,
    )
    (target / "protocol.json").write_text(json.dumps(c, indent=2) + "\n")
    (target / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (target / "manifest.json").write_text(
        json.dumps(
            dict(files={p.name: sha256_file(p) for p in target.iterdir() if p.is_file()}), indent=2
        )
        + "\n"
    )
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p.add_argument("--workspace")
    a = p.parse_args(argv)
    try:
        print(json.dumps(audit(a.config, a.out, a.workspace), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
