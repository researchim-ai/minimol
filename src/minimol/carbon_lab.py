"""Local Carbon-A research tasks: native CDS tracks, controls and training artifacts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from minimol.lab_runtime import sha

MAX_CONTEXT = 98304
OVERLAP = 6144
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
SCENARIOS = {
    "cds_tracks": (
        "implemented",
        "FASTA to two strand-specific CDS probability tracks and threshold BED intervals",
    ),
    "reference_benchmark": (
        "implemented",
        "F1/Brier/AUPRC/AUROC against separate binary reference arrays",
    ),
    "rc_consistency": (
        "implemented",
        "Reverse-complement equivariance diagnostic and two-pass averaged tracks",
    ),
    "context_sensitivity": (
        "implemented",
        "Matched central core with and without surrounding sequence",
    ),
    "substitution_scan": (
        "implemented",
        "Equal-length reference/alternate substitutions; changes in model scores",
    ),
    "pseudo_labels": (
        "implemented",
        "High-confidence masked CDS targets for explicitly TRAIN-only sequences",
    ),
    "hard_examples": (
        "implemented",
        "Rank fixed-size reference-disagreement blocks for TRAIN-only error analysis",
    ),
    "genome_gene_models": (
        "upstream_pipeline",
        "Full gene/transcript/CDS structures and CDS/protein FASTA via upstream decoder",
    ),
    "gene_reference_evaluation": (
        "upstream_pipeline",
        "Nucleotide/exon/gene evaluation through upstream reference evaluator",
    ),
    "busco_completeness": (
        "upstream_pipeline",
        "Optional upstream BUSCO workflow with separate lineage dependencies",
    ),
    "compact_distillation": (
        "prepared_targets_only",
        "Masked training targets available; student fitting is a separate experiment",
    ),
    "lora_adaptation": (
        "planned",
        "Requires verified TRAIN labels and adapter/gradient validation; not implemented here",
    ),
}


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_records(path, max_bases=196608):
    """Strict FASTA or JSON records; never silently truncate or change RNA to DNA."""
    path = Path(path)
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("input file limit16MiB")
    if not 1 <= max_bases <= 2_000_000:
        raise ValueError("max_bases must be1..2000000")
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        records = data["records"]
    else:
        records = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                records.append(
                    dict(id=line[1:].split()[0] if line[1:].strip() else "", sequence="")
                )
            elif records:
                records[-1]["sequence"] += line
            else:
                raise ValueError("FASTA header required")
    if not isinstance(records, list) or not 1 <= len(records) <= 64:
        raise ValueError("1..64 records required")
    seen, total, result = set(), 0, []
    for r in records:
        name, seq = r["id"], r["sequence"].upper()
        if (
            not isinstance(name, str)
            or not name
            or name in seen
            or len(name) > 200
            or any(c.isspace() for c in name)
        ):
            raise ValueError("unique nonempty record IDs required (max200characters)")
        if not seq or set(seq) - set("ACGTN"):
            raise ValueError("DNA must contain only A/C/G/T/N")
        total += len(seq)
        if total > max_bases:
            raise ValueError("input exceeds explicit max_bases; no automatic subsampling")
        seen.add(name)
        reference_start = r.get("reference_start0", 0)
        reference_id = r.get("reference_id", name)
        if (
            not isinstance(reference_start, int)
            or reference_start < 0
            or not isinstance(reference_id, str)
            or not reference_id
        ):
            raise ValueError("reference_start0 must be nonnegative and reference_id nonempty")
        result.append(
            dict(
                id=name,
                sequence=seq,
                split=r.get("split", "unspecified"),
                reference_start0=reference_start,
                reference_id=reference_id,
            )
        )
    return result


def reverse_complement(sequence):
    return sequence.translate(COMPLEMENT)[::-1]


def tiles(length):
    if length <= 0:
        raise ValueError("nonempty sequence required")
    for start in range(0, length, MAX_CONTEXT - OVERLAP):
        end = min(start + MAX_CONTEXT, length)
        yield start, end
        if end == length:
            break


def canonical_mask(sequence):
    """Unknown-containing sixmers, including padded final tokens, are unscored."""
    padded = sequence + "N" * (-len(sequence) % 6)
    return np.repeat([set(padded[i : i + 6]) <= set("ACGT") for i in range(0, len(padded), 6)], 6)[
        : len(sequence)
    ]


def predict_record(sequence, predict_window):
    scores = np.zeros((2, len(sequence)), dtype=np.float64)
    counts = np.zeros(len(sequence), dtype=np.int32)
    for start, end in tiles(len(sequence)):
        window = sequence[start:end]
        padded = window + "N" * (-len(window) % 6)
        p = np.asarray(predict_window(padded))[:, : len(window)]
        if p.shape != (2, len(window)) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("native base probabilities [2,length] in[0,1] required")
        mask = canonical_mask(window)
        scores[:, start:end] += p * mask
        counts[start:end] += mask
    valid = counts > 0
    scores /= np.maximum(counts, 1)
    scores[:, ~valid] = 0
    return scores.astype(np.float32), valid


def inspect_model(model_path, snapshot):
    root = Path(model_path).resolve()
    spec = json.loads(Path(snapshot).read_text())
    if spec["schema"] != "minimol_carbon_a_snapshot_v1":
        raise ValueError("Carbon-A snapshot manifest required")
    required = {
        "config.json",
        "configuration_generanno.py",
        "modeling_generanno.py",
        "tokenizer.py",
        "tokenizer_config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "vocab.txt",
        "provenance.json",
    }
    if set(spec["files"]) != required:
        raise ValueError("complete pinned local snapshot required")
    for name, digest in spec["files"].items():
        if sha(root / name) != digest:
            raise ValueError(f"local snapshot mismatch: {name}")
    c = json.loads((root / "config.json").read_text())
    if (
        c["k"] != 6
        or c["num_prediction_heads"] != 2
        or c["label2id"] != {"NON_CODING": 0, "CDS": 1}
    ):
        raise ValueError("native Carbon-A CDS contract required")
    return dict(
        model_path=str(root),
        snapshot_sha256=sha(snapshot),
        files=spec["files"],
        upstream_repository=spec["upstream_repository"],
        license=spec["license"],
        local_provenance=spec["local_source_provenance"],
    )


class CarbonPredictor:
    def __init__(self, path, device="cuda:0"):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        if (
            not device.startswith("cuda:")
            or not device[5:].isdigit()
            or not torch.cuda.is_available()
        ):
            raise ValueError("explicit available CUDA device required for native inference")
        self.torch, self.device = torch, torch.device(device)
        if torch.cuda.mem_get_info(self.device)[0] < 8 * 1024**3:
            raise ValueError(
                "at least8GiB free CUDA memory required; full context may require more"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=True
        )
        self.model = (
            AutoModelForTokenClassification.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
        )
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.calls = 0

    def __call__(self, sequence):
        torch = self.torch
        encoded = self.tokenizer(sequence, add_special_tokens=False, return_tensors="pt")
        ids = encoded["input_ids"].to(self.device)
        if ids.shape != (1, len(sequence) // 6):
            raise ValueError("exact non-overlapping sixmer coverage required")
        with torch.inference_mode():
            logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
            if logits.shape != (1, 2 * len(sequence), 2):
                raise ValueError(
                    "native two-strand per-base logits required; no repeat-token expansion"
                )
            p = logits.float().softmax(-1)[0, :, 1].reshape(2, len(sequence)).cpu().numpy()
        self.calls += 1
        return p


def intervals(probabilities, valid, threshold):
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between0and1")
    rows = []
    for strand, scores in zip(["+", "-"], probabilities, strict=True):
        active = (scores >= threshold) & valid
        edges = np.diff(np.r_[False, active, False].astype(np.int8))
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            rows.append(
                dict(
                    start=int(start),
                    end=int(end),
                    strand=strand,
                    mean_score=float(scores[start:end].mean()),
                )
            )
    return rows


def binary_metrics(scores, labels, mask):
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, p = labels[:, mask].reshape(-1), scores[:, mask].reshape(-1)
    if not len(y):
        raise ValueError("no scorable bases")
    positive = p >= 0.5
    tp, fp, fn = (
        int(np.sum(positive & (y == 1))),
        int(np.sum(positive & (y == 0))),
        int(np.sum(~positive & (y == 1))),
    )
    two_classes = len(np.unique(y)) == 2
    return dict(
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        brier=float(np.mean((p - y) ** 2)),
        auroc=float(roc_auc_score(y, p)) if two_classes else None,
        average_precision=float(average_precision_score(y, p)) if two_classes else None,
        known_strand_bases=len(y),
        tp=tp,
        fp=fp,
        fn=fn,
    )


def reference_labels(path, records):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {r["id"] for r in records}:
            raise ValueError("reference NPZ keys must match all input record IDs exactly")
        labels = {r["id"]: data[r["id"]] for r in records}
    for r in records:
        y = labels[r["id"]]
        if y.shape != (2, len(r["sequence"])) or not np.isin(y, [0, 1]).all():
            raise ValueError("reference arrays must be binary[2,length], plus then minus")
    return labels


def validate_task(records, scenario, labels=None, variants=None, threshold=0.5, confidence=0.95):
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between0and1")
    if scenario not in SCENARIOS or SCENARIOS[scenario][0] != "implemented":
        raise ValueError("choose an implemented scenario")
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be between0.5and1")
    if scenario in {"pseudo_labels", "hard_examples"} and any(
        r["split"] != "train" for r in records
    ):
        raise ValueError("training artifacts require explicit split=train on every record")
    if scenario in {"reference_benchmark", "hard_examples"} and labels is None:
        raise ValueError("separate reference labels required")
    if scenario == "substitution_scan" and not variants:
        raise ValueError("variant JSON required")
    if scenario == "substitution_scan":
        if not isinstance(variants, list) or len(variants) > 32:
            raise ValueError("1..32 substitutions required")
        by_id = {r["id"]: r for r in records}
        for v in variants:
            if v["record_id"] not in by_id:
                raise ValueError("unknown variant record")
            seq = by_id[v["record_id"]]["sequence"]
            pos, ref, alt = v["position0"], v["ref"], v["alt"]
            if (
                not isinstance(pos, int)
                or pos < 0
                or not ref
                or len(ref) != len(alt)
                or set(ref + alt) - set("ACGT")
                or seq[pos : pos + len(ref)] != ref
                or ref == alt
            ):
                raise ValueError(
                    "exact 0-based REF and distinct equal-length ACGT ALT required; no indels"
                )


def execute(
    records, scenario, predictor, out, *, labels=None, variants=None, threshold=0.5, confidence=0.95
):
    """Pure task executor, independently testable with deterministic predictors."""
    validate_task(records, scenario, labels, variants, threshold, confidence)
    summary, bed_rows, ranking = {}, [], []
    for index, r in enumerate(records):
        seq = r["sequence"]
        p, mask = predict_record(seq, predictor)
        arrays = dict(probabilities=p, valid_mask=mask)
        result = dict(
            record_id=r["id"],
            length=len(seq),
            scorable_bases=int(mask.sum()),
            sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
            split=r["split"],
            reference_id=r.get("reference_id", r["id"]),
            reference_start0=r.get("reference_start0", 0),
        )
        if scenario == "rc_consistency":
            q, qm = predict_record(reverse_complement(seq), predictor)
            q, qm = q[::-1, ::-1], qm[::-1]
            both = mask & qm
            if not both.any():
                raise ValueError("no jointly scorable RC bases")
            delta = np.abs(p[:, both] - q[:, both])
            result.update(
                mean_absolute_rc_difference=float(delta.mean()),
                max_absolute_rc_difference=float(delta.max()),
            )
            arrays.update(rc_average=(p + q) / 2, rc_valid_mask=both)
        elif scenario == "context_sensitivity":
            # Sixmer-aligned crop and core preserve tokenizer phase exactly.
            n = len(seq) // 6 * 6
            width = min(1020, n // 3 // 6 * 6)
            if width < 6:
                raise ValueError("context scenario needs at least18bases")
            start = ((n - width) // 2) // 6 * 6
            q, qm = predict_record(seq[start : start + width], predictor)
            both = qm & mask[start : start + width]
            if not both.any():
                raise ValueError("no matched scorable context core")
            delta = np.abs(q[:, both] - p[:, start : start + width][:, both])
            result.update(
                core_start0=start,
                core_end0=start + width,
                mean_absolute_context_difference=float(delta.mean()),
            )
            arrays.update(core_only_probabilities=q, core_valid_mask=both)
        elif scenario == "substitution_scan":
            result["variants"] = []
            for v in variants:
                if v["record_id"] != r["id"]:
                    continue
                start = v["position0"]
                end = start + len(v["ref"])
                alternate = seq[:start] + v["alt"] + seq[end:]
                q, qm = predict_record(alternate, predictor)
                both = mask & qm
                if not both.any():
                    raise ValueError("no matched scorable variant bases")
                delta = q - p
                local = both[start:end]
                result["variants"].append(
                    dict(
                        **v,
                        mean_absolute_score_change=float(np.abs(delta[:, both]).mean()),
                        max_absolute_score_change=float(np.abs(delta[:, both]).max()),
                        substituted_site_mean_delta=[
                            float(x) for x in delta[:, start:end][:, local].mean(1)
                        ]
                        if local.any()
                        else None,
                    )
                )
        elif scenario == "pseudo_labels":
            target = np.full(p.shape, 255, dtype=np.uint8)
            target[(p >= confidence) & mask[None, :]] = 1
            target[(p <= 1 - confidence) & mask[None, :]] = 0
            arrays["pseudo_labels"] = target
            result.update(
                selected_strand_bases=int(np.sum(target != 255)),
                positive_confidence=confidence,
                negative_confidence=1 - confidence,
                ignore_value=255,
                biological_ground_truth=False,
            )
        if scenario in {"reference_benchmark", "hard_examples"}:
            y = labels[r["id"]]
            result["metrics"] = binary_metrics(p, y, mask)
            if scenario == "hard_examples":
                for start in range(0, len(seq), 1020):
                    end = min(start + 1020, len(seq))
                    m = mask[start:end]
                    if m.any():
                        ranking.append(
                            dict(
                                record_id=r["id"],
                                start=start,
                                end=end,
                                brier=float(
                                    np.mean((p[:, start:end][:, m] - y[:, start:end][:, m]) ** 2)
                                ),
                            )
                        )
        np.savez_compressed(out / f"record_{index:03d}.npz", **arrays)
        result["array_file"] = f"record_{index:03d}.npz"
        summary[r["id"]] = result
        bed_rows.extend(dict(record_id=r["id"], **row) for row in intervals(p, mask, threshold))
    with (out / "cds_intervals.bed").open("x") as stream:
        for i, row in enumerate(bed_rows):
            stream.write(
                f"{row['record_id']}\t{row['start']}\t{row['end']}\tCDS_mask_{i}\t{min(1000, round(row['mean_score'] * 1000))}\t{row['strand']}\n"
            )
    if scenario == "hard_examples":
        write(
            out / "hard_examples.json",
            sorted(ranking, key=lambda r: (-r["brier"], r["record_id"], r["start"])),
        )
    return summary


def prepare_reference(input_path, gff_path, out, max_bases=196608):
    """Export clipped original-GFF CDS unions in reference-forward coordinates."""
    import gzip

    records = read_records(input_path, max_bases)
    labels = {r["id"]: np.zeros((2, len(r["sequence"])), dtype=np.uint8) for r in records}
    by_reference = {}
    for r in records:
        by_reference.setdefault(r["reference_id"], []).append(r)
    found, intersections = set(), 0
    inputs = {str(Path(p).resolve()): sha(p) for p in [input_path, gff_path]}
    opener = gzip.open if str(gff_path).endswith(".gz") else open
    with opener(gff_path, "rt") as stream:
        for line in stream:
            if line.startswith("##FASTA"):
                break
            if not line.strip() or line.startswith("#"):
                continue
            row = line.rstrip("\n").split("\t")
            if len(row) != 9:
                raise ValueError("GFF requires9tab-separated columns")
            if row[0] not in by_reference:
                continue
            found.add(row[0])
            if row[2] != "CDS":
                continue
            start, end = int(row[3]) - 1, int(row[4])
            if start < 0 or end <= start or row[6] not in {"+", "-"}:
                raise ValueError("CDS requires valid1-based inclusive coordinates and strand")
            for r in by_reference[row[0]]:
                offset = r["reference_start0"]
                a, b = max(start, offset) - offset, min(end, offset + len(r["sequence"])) - offset
                if a < b:
                    labels[r["id"]][0 if row[6] == "+" else 1, a:b] = 1
                    intersections += 1
    if found != set(by_reference):
        raise ValueError("every selected reference_id must appear in GFF; check contig names")
    if any(sha(p) != digest for p, digest in inputs.items()):
        raise ValueError("reference inputs changed during preparation")
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(root / "labels.npz", **labels)
    write(
        root / "report.json",
        dict(
            schema="minimol_carbon_lab_reference_v1",
            source_sha256=inputs,
            labels_sha256=sha(root / "labels.npz"),
            cds_feature_window_intersections=intersections,
            source_code_sha256=sha(__file__),
            records=[{k: v for k, v in r.items() if k != "sequence"} for r in records],
            coordinates="input windows0-based half-open; GFF1-based inclusive converted and clipped",
            target="binary CDS union, plus/minus; phase not encoded",
            independent_test=False,
            limitations="GFF coordinate consistency only; FASTA/original assembly sequence identity and homology are not checked",
        ),
    )
    return dict(
        status="COMPLETED",
        labels=str((root / "labels.npz").resolve()),
        reference_report=str((root / "report.json").resolve()),
    )


def verify_run(run):
    root = Path(run).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema"] != "minimol_carbon_lab_integrity_v1":
        raise ValueError("completed Carbon lab integrity manifest required")
    expected = manifest["files"]
    if not {"report.json", "status.json", "cds_intervals.bed"} <= set(expected):
        raise ValueError("incomplete run")
    actual = {p.name for p in root.iterdir() if p.is_file()} - {"manifest.json"}
    if actual != set(expected):
        raise ValueError("unexpected or missing run files")
    for name, digest in expected.items():
        path = root / name
        if (
            Path(name).name != name
            or path.is_symlink()
            or not path.resolve().is_relative_to(root)
            or sha(path) != digest
        ):
            raise ValueError("run payload integrity mismatch")
    report = json.loads((root / "report.json").read_text())
    if (
        report["status"] != "COMPLETED"
        or json.loads((root / "status.json").read_text())["status"] != "COMPLETED"
    ):
        raise ValueError("completed run required")
    return dict(
        status="PASS",
        scenario=report["scenario"],
        verified_files=len(expected),
        report_sha256=sha(root / "report.json"),
        scope="local run payload; not biological accuracy or original model revalidation",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scenarios")
    prepare = sub.add_parser("prepare-reference")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--gff", required=True)
    prepare.add_argument("--out", required=True)
    prepare.add_argument("--max-bases", type=int, default=196608)
    verify = sub.add_parser("verify")
    verify.add_argument("run")
    inspect = sub.add_parser("inspect")
    run = sub.add_parser("run")
    for p in [inspect, run]:
        p.add_argument("--model", required=True)
        p.add_argument("--snapshot", required=True)
    run.add_argument("--input", required=True)
    run.add_argument(
        "--scenario",
        choices=[k for k, v in SCENARIOS.items() if v[0] == "implemented"],
        default="cds_tracks",
    )
    run.add_argument("--out", required=True)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--max-bases", type=int, default=196608)
    run.add_argument("--labels")
    run.add_argument("--variants")
    run.add_argument("--threshold", type=float, default=0.5)
    run.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args(argv)
    if args.command == "scenarios":
        print(
            json.dumps(
                {k: dict(status=v[0], description=v[1]) for k, v in SCENARIOS.items()}, indent=2
            )
        )
        return 0
    if args.command == "prepare-reference":
        print(
            json.dumps(prepare_reference(args.input, args.gff, args.out, args.max_bases), indent=2)
        )
        return 0
    if args.command == "verify":
        print(json.dumps(verify_run(args.run), indent=2))
        return 0
    if args.command == "inspect":
        print(json.dumps(inspect_model(args.model, args.snapshot), indent=2))
        return 0
    # Validate inexpensive input and reference contracts before loading any GPU weights.
    records = read_records(args.input, args.max_bases)
    labels = reference_labels(args.labels, records) if args.labels else None
    variants = json.loads(Path(args.variants).read_text()) if args.variants else None
    validate_task(records, args.scenario, labels, variants, args.threshold, args.confidence)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    tick = time.monotonic()
    executed_source_sha256 = sha(__file__)
    write(out / "status.json", dict(status="RUNNING"))
    try:
        inputs = {
            str(Path(x).resolve()): sha(x)
            for x in [args.input, args.snapshot, args.labels, args.variants]
            if x
        }
        inventory = inspect_model(args.model, args.snapshot)
        predictor = CarbonPredictor(args.model, args.device)
        result = execute(
            records,
            args.scenario,
            predictor,
            out,
            labels=labels,
            variants=variants,
            threshold=args.threshold,
            confidence=args.confidence,
        )
        # Fail rather than report success if an input was edited while inference ran.
        if sha(__file__) != executed_source_sha256:
            raise ValueError("backend source changed during inference")
        if any(sha(p) != digest for p, digest in inputs.items()):
            raise ValueError("input changed during inference")
        write(
            out / "report.json",
            dict(
                schema="minimol_carbon_lab_v1",
                status="COMPLETED",
                scenario=args.scenario,
                records=result,
                model=inventory,
                inputs_sha256=inputs,
                invocation=vars(args),
                parameters=predictor.parameters,
                forward_calls=predictor.calls,
                device=args.device,
                precision="bfloat16 weights, float32 softmax; SDPA",
                context=MAX_CONTEXT,
                overlap=OVERLAP,
                coordinate_system="0-based half-open within each input window; reference-forward; arrays plus then minus; add reference_start0 for genomic coordinates",
                mask_policy="whole6mer unknown/padded tokens excluded, overlap valid contributions averaged",
                threshold=args.threshold,
                fit=False,
                independent_test=False,
                automatic_publication=False,
                limitations="CDS mask intervals are not exon/gene models; score deltas are not pathogenicity or expression effects; reference NPZ does not establish assembly independence",
                source_sha256=executed_source_sha256,
                elapsed_seconds=time.monotonic() - tick,
            ),
        )
        (out / "status.json").unlink()
        write(out / "status.json", dict(status="COMPLETED"))
        write(
            out / "manifest.json",
            dict(
                schema="minimol_carbon_lab_integrity_v1",
                files={p.name: sha(p) for p in out.iterdir() if p.is_file()},
            ),
        )
    except Exception as error:
        (out / "status.json").unlink()
        write(out / "status.json", dict(status="FAILED", error_type=type(error).__name__))
        raise
    print(
        json.dumps(dict(status="COMPLETED", report=str((out / "report.json").resolve())), indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
