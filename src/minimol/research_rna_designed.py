"""Frozen-model, zero-shot evaluation on the reviewed Sample2019 designed library.

This explicit transfer adapter does not weaken the public matched-assay predictor.
No fitting, target rescaling, architecture selection or annotation-code execution.
"""

import argparse
import hashlib
import json
from typing import Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field

from minimol import research_rna_confirmation as confirmation
from minimol import research_rna_development as development
from minimol import research_rna_rank as frozen
from minimol import research_rna_transfer as transfer
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

PAYLOAD_SHA = "b72ac298cb0f4d21f911d330c0def06f8d94f15d9f8cc22f3a50ae87a7ef7ee5"
NOTEBOOK_SHA = "6cbb9d2eb2adbe272b3b475304371e507c8005a9663c1e617ea92517ca3e02f4"
SOURCE_FILES = (
    (
        "data/raw/rna_transfer_v1/GSM3130435_egfp_unmod_1.csv.gz",
        "23bbd468ff6c6905f11e7dfdd7509601730e0f99c8ad2a78f37f3dfe99c31719",
        50,
    ),
    (
        "data/raw/hub_rna_v1/GSM3130436_egfp_unmod_2.csv.gz",
        "0a067d1a053bd39ccdd12515205138fcd2365e703a01292e8dc40cc78188d85f",
        59,
    ),
)
PRIMARY = "human_reference"
SEEDS = [11, 29, 47]
FAMILIES = ["gated37k", "optimus_style"]
ELIGIBLE = "eligible_unseen_distance_at_least_two"


class Protocol(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_rna_designed_protocol_v2"]
    raw: str
    payload_sha256: Literal[PAYLOAD_SHA]
    acquisition_lock: str
    acquisition_lock_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    annotation_notebook: str
    annotation_sha256: Literal[NOTEBOOK_SHA]
    review: Literal["LICENSES/Sample2019_Designed_Evaluation_Review.md"]
    minimum_reads: Literal[100] = 100
    primary: Literal["human_reference"] = PRIMARY
    fit_on_target: Literal[False] = False
    calibrate_on_target: Literal[False] = False
    ensemble: Literal[False] = False
    publication: Literal[False] = False


def dependencies():
    return {
        name: sha256_file(module.__file__)
        for name, module in dict(
            confirmation=confirmation, development=development, rank=frozen, transfer=transfer
        ).items()
    }


def checked_file(path, sha, area):
    path = workspace_path(path, area)
    if sha256_file(path) != sha:
        raise ValueError("pinned input changed")
    return path


def load_model(path, sha, family, seed):
    root = workspace_path(path, "artifacts")
    if sha256_file(root / "report.json") != sha:
        raise ValueError("frozen model report changed")
    schema = read_json(root / "report.json").get("schema")
    loader = {
        "minimol_rna_development_model_v1": development.runtime,
        "minimol_rna_confirmation_model_v1": confirmation.runtime,
    }.get(schema)
    if loader is None:
        raise ValueError("unsupported frozen model")
    model, stats, report = loader(root)
    if (
        report["architecture"] != family
        or report["seed"] != seed
        or report["completed_epochs"] != 30
        or stats.get("fit_split") != "train"
    ):
        raise ValueError("matched completed three-seed models and TRAIN scaler required")
    return model, stats, report


def preflight(config):
    protocol = Protocol.model_validate(read_json(config))
    raw = checked_file(protocol.raw, protocol.payload_sha256, "data/raw")
    checked_file(protocol.annotation_notebook, protocol.annotation_sha256, "artifacts")
    lock_path = checked_file(
        protocol.acquisition_lock, protocol.acquisition_lock_sha256, "artifacts"
    )
    lock = read_json(lock_path)
    unsigned = {k: v for k, v in lock.items() if k != "identity"}
    if (
        lock.get("identity") != digest(unsigned)
        or lock.get("schema") != "minimol_rna_designed_acquisition_lock_v1"
        or lock.get("source_id") != "geo.sample2019_designed_library"
        or not lock.get("no_target_fit")
        or not lock.get("no_target_calibration")
        or lock.get("target_labels_read") is not False
        or lock.get("best_seed_selected") is not False
        or lock.get("ensemble") is not False
        or set(lock["models"]) != set(FAMILIES)
        or any(len(lock["models"][f]) != 3 for f in FAMILIES)
    ):
        raise ValueError("six models must be locked before target acquisition")
    for family in FAMILIES:
        for path, seed in zip(lock["models"][family], SEEDS, strict=True):
            load_model(path, lock["report_pins"][path], family, seed)
    return protocol, raw, lock


def prior_inputs():
    result = set()
    for name, sha, length in SOURCE_FILES:
        path = checked_file(name, sha, "data/raw")
        seq = pd.read_csv(path, usecols=["utr"]).utr
        if not seq.str.fullmatch("[ACGT]{" + str(length) + "}").all():
            raise ValueError("prior source sequence schema changed")
        if length == 59 and not seq.str.endswith("ATGGGCGAA").all():
            raise ValueError("reviewed replicate2 CDS suffix changed")
        result.update(seq.str[:50])
    return result


def normalize(raw, source_sequences):
    """Use authentic table labels; quarantine ambiguity, then exclude whole genes.

    Family exclusion covers mapped target families with exact/Hamming1 source
    hits, not arbitrary homology or gene identities absent from random sources.
    """
    required = {
        "utr",
        "total",
        "rl",
        "id",
        "info1",
        "info2",
        "info3",
        "info4",
        "library",
        "mother",
        "designed",
        *[str(i) for i in range(14)],
    }
    if not required <= set(raw):
        raise ValueError("reviewed designed-library columns required")
    if not raw.utr.str.fullmatch("[ACGT]{50}").all():
        raise ValueError("exact directional50nt ACGT UTR required; no crop/pad/RC")
    if not raw.mother.str.fullmatch("[ACGT]{50}").all():
        raise ValueError("authentic exact50nt mother mapping required")
    counts = raw[[str(i) for i in range(14)]].to_numpy(float)
    reads = pd.to_numeric(raw.total, errors="coerce").to_numpy(float)
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or not np.equal(counts, np.floor(counts)).all()
        or not np.array_equal(counts.sum(1), reads)
    ):
        raise ValueError("total must equal integer fraction read counts, not relative mass")
    if raw.designed.dtype != bool:
        raise ValueError("explicit boolean designed annotation required")
    # In SNV rows, mother is the reference sequence, including intentional variants.
    snv_variant = raw.library.eq("snv") & raw.info4.eq("variant")
    exact_reference = raw.designed & ~snv_variant
    if not raw.loc[exact_reference, "utr"].eq(raw.loc[exact_reference, "mother"]).all():
        raise ValueError("designed reference records must match their annotated mother")
    point_variants = raw.designed & snv_variant & raw.info3.eq("snv")
    distances = [
        sum(a != b for a, b in zip(s, m, strict=True))
        for s, m in zip(
            raw.loc[point_variants, "utr"], raw.loc[point_variants, "mother"], strict=True
        )
    ]
    if any(d != 1 for d in distances):
        raise ValueError("annotated designed SNVs must differ from mother by exactly one base")
    frame = raw.copy()
    frame["cohort"] = "not_scored"
    human = frame.library.eq("human_utrs")
    mapped = frame.info1.fillna("").str.fullmatch(r"ENSG\d+") & frame.info2.fillna(
        ""
    ).str.fullmatch(r"ENST\d+")
    frame.loc[human & mapped & frame.designed, "cohort"] = PRIMARY
    snv = frame.library.eq("snv") & frame.designed & frame.id.notna()
    frame.loc[snv & frame.info4.eq("normal"), "cohort"] = "snv_reference"
    frame.loc[snv & frame.info4.eq("variant") & frame.info3.eq("snv"), "cohort"] = "snv_variant"
    engineered = frame.library.str.startswith(("target_", "step_")) & frame.designed
    frame.loc[engineered, "cohort"] = "engineered:" + frame.loc[engineered, "library"]
    # Gene mapping for synthesis-error neighbors comes ONLY from their annotated mother.
    gene_rows = frame[human & mapped & frame.designed]
    genes = gene_rows.groupby("utr").info1.agg(lambda s: sorted(set(s)))
    genes = genes[genes.map(len).eq(1)].map(lambda s: "gene:" + s[0]).to_dict()
    frame["group_id"] = "design:" + frame.library.astype(str) + ":" + frame.mother
    frame.loc[human, "group_id"] = frame.loc[human, "mother"].map(genes)
    frame.loc[frame.library.eq("snv"), "group_id"] = (
        "variant_reference:" + frame.loc[frame.library.eq("snv"), "mother"]
    )
    frame["overlap"] = transfer.exclude_neighbors(frame.utr, source_sequences)
    frame["mother_overlap"] = transfer.exclude_neighbors(frame.mother, source_sequences)
    contaminated = set(
        frame.loc[
            frame.overlap.ne(ELIGIBLE) | frame.mother_overlap.ne(ELIGIBLE), "group_id"
        ].dropna()
    )
    values = pd.to_numeric(frame.rl, errors="coerce")
    frame["value"] = values
    frame["sequence"] = frame.utr
    # Conflicting targets, cohort membership or gene assignments are not averaged.
    duplicate = frame.groupby("sequence").agg(
        labels=("value", "nunique"), cohorts=("cohort", "nunique"), groups=("group_id", "nunique")
    )
    ambiguous = set(duplicate.index[(duplicate > 1).any(axis=1)])
    quality = np.isfinite(values) & (reads >= 100)
    eligible = (
        quality
        & frame.cohort.ne("not_scored")
        & frame.group_id.notna()
        & ~frame.group_id.isin(contaminated)
        & ~frame.sequence.isin(ambiguous)
    )
    selected = frame[eligible].drop_duplicates("sequence").copy()
    selected["record_id"] = selected.sequence.map(
        lambda s: "GSM3130443:" + hashlib.sha256(s.encode()).hexdigest()
    )
    columns = [
        "record_id",
        "sequence",
        "value",
        "cohort",
        "group_id",
        "total",
        "library",
        "id",
        "info1",
        "info2",
        "info3",
        "info4",
        "mother",
        "designed",
    ]
    audit = dict(
        raw_rows=len(raw),
        raw_library_counts=raw.library.value_counts().to_dict(),
        overlap=frame.overlap.value_counts().to_dict(),
        mother_overlap=frame.mother_overlap.value_counts().to_dict(),
        contaminated_target_groups=len(contaminated),
        quality_rejected=int((~quality).sum()),
        ambiguous_sequences=len(ambiguous),
        unscored_annotation_or_cohort=int(frame.cohort.eq("not_scored").sum()),
        family_excluded_rows=int(frame.group_id.isin(contaminated).sum()),
        selected_rows=len(selected),
        selected_cohorts=selected.cohort.value_counts().to_dict(),
        minimum_reads=100,
        read_depth_field="total=sum(raw fractions0..13)",
        label="rl=MRL; original ribosomes_per_mRNA; finite, no range clipping",
        source_inputs="ALL raw replicate1+2 identities, labels never opened",
        grouping="human ENSG via authentic mother; SNV authentic reference mother; engineered library+mother",
        limitation="Hamming<=1 only; no indel/homology proof or source gene-heldout claim",
        target_fit=False,
        target_calibration=False,
    )
    return selected[columns].reset_index(drop=True), audit


def prepare(config, out):
    protocol, raw, models = preflight(config)
    source = prior_inputs()
    frame, audit = normalize(pd.read_csv(raw, low_memory=False), source)
    if len(frame[frame.cohort.eq(PRIMARY)]) < 2:
        raise ValueError("insufficient verified human-reference evaluation rows")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    frame.drop(columns="value").to_parquet(out / "inputs.parquet", index=False)
    frame[["record_id", "value"]].to_parquet(out / "labels.parquet", index=False)
    report = dict(
        schema="minimol_rna_designed_data_v2",
        protocol=protocol.model_dump(),
        acquisition=models,
        audit=audit,
        source_unique_inputs=len(source),
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        primary_metric="MAE, arithmetic mean of three single-model MAEs",
        independent_laboratory=False,
        official_author_benchmark=False,
        chemistry="unmodified_U inferred from study IVT methods; sample lacks explicit tag",
        context="HEK293T;eGFP;50nt insert;25nt fixed leader and CDS not model inputs",
        files={p.name: sha256_file(p) for p in out.iterdir()},
    )
    report["identity"] = digest(report)
    write_json(out / "report.json", report)
    return report


def checked_data(run):
    root = workspace_path(run, "artifacts")
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_rna_designed_data_v2"
        or report.get("identity") != digest({k: v for k, v in report.items() if k != "identity"})
        or report["code_sha256"] != sha256_file(__file__)
        or report["dependencies"] != dependencies()
    ):
        raise ValueError("designed evaluation identity/runtime changed")
    if set(report["files"]) != {"inputs.parquet", "labels.parquet"}:
        raise ValueError("exact locked input and label files required")
    for name, sha in report["files"].items():
        if sha256_file(root / name) != sha:
            raise ValueError("designed data changed")
    return root, report


def grouped_delta(delta, groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(11)
    draws = []
    for _ in range(1000):
        sample = rng.integers(0, len(unique), len(unique))
        draws.append(float(sums[sample].sum() / counts[sample].sum()))
    return dict(
        candidate_minus_reference=float(np.mean(delta)),
        ci95=[float(v) for v in np.quantile(draws, [0.025, 0.975])],
        groups=len(unique),
        draws=1000,
        seed=11,
        scope="conditional on six frozen models; human gene cluster bootstrap",
    )


def summarize(frame):
    result = {}
    for cohort, part in frame.groupby("cohort", sort=True):
        families = {}
        errors = {}
        for family in FAMILIES:
            reports = [
                frozen.metrics(part.value.to_numpy(float), part[f"{family}_{s}"].to_numpy(float))
                for s in SEEDS
            ]
            families[family] = dict(
                per_seed=dict(zip(map(str, SEEDS), reports, strict=True)),
                mean_mae=float(np.mean([r["mae"] for r in reports])),
                sample_std_mae=float(np.std([r["mae"] for r in reports], ddof=1)),
            )
            errors[family] = np.mean(
                [
                    abs(part.value.to_numpy(float) - part[f"{family}_{s}"].to_numpy(float))
                    for s in SEEDS
                ],
                0,
            )
        item = dict(
            rows=len(part),
            groups=part.group_id.nunique(),
            families=families,
            relative_mean_mae_gain=(
                1 - families["gated37k"]["mean_mae"] / families["optimus_style"]["mean_mae"]
            )
            if families["optimus_style"]["mean_mae"]
            else None,
        )
        if cohort == PRIMARY:
            item["paired_mean_seed_error"] = grouped_delta(
                errors["gated37k"] - errors["optimus_style"], part.group_id.to_numpy()
            )
        result[cohort] = item
    return result


def predict_inputs(inputs, lock):
    torch.set_num_threads(2)
    x = frozen.encoder.encode(inputs.sequence)
    result = inputs.copy()
    for family in FAMILIES:
        for path, seed in zip(lock["models"][family], SEEDS, strict=True):
            model, stats, _ = load_model(path, lock["report_pins"][path], family, seed)
            result[f"{family}_{seed}"] = frozen.outputs(model, x, stats, "cpu")
    return result


def evaluate(run, out):
    root, data = checked_data(run)
    out = cache_destination(out, "artifacts")
    inputs = pd.read_parquet(root / "inputs.parquet")
    predictions = predict_inputs(inputs, data["acquisition"])
    # Open labels only AFTER all six prediction arrays were generated.
    labels = pd.read_parquet(root / "labels.parquet")
    frame = predictions.merge(labels, on="record_id", validate="one_to_one", how="left")
    if len(frame) != len(labels) or not np.isfinite(frame.value).all():
        raise ValueError("label alignment changed")
    out.mkdir(parents=True)
    frame.to_parquet(out / "predictions.parquet", index=False)
    report = dict(
        schema="minimol_rna_designed_evaluation_v2",
        data=str(root),
        data_report_sha256=sha256_file(root / "report.json"),
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        cohorts=summarize(frame),
        primary=PRIMARY,
        target_fit=False,
        target_calibration=False,
        ensemble=False,
        best_seed_selected=False,
        publication=False,
        independent_laboratory=False,
        official_author_benchmark=False,
        files={"predictions.parquet": sha256_file(out / "predictions.parquet")},
    )
    write_json(out / "report.json", report)
    return report


def verify(run):
    out = workspace_path(run, "artifacts")
    report = read_json(out / "report.json")
    if (
        report.get("schema") != "minimol_rna_designed_evaluation_v2"
        or report.get("code_sha256") != sha256_file(__file__)
        or report.get("dependencies") != dependencies()
        or any(
            report.get(k) is not False
            for k in [
                "target_fit",
                "target_calibration",
                "ensemble",
                "best_seed_selected",
                "publication",
            ]
        )
    ):
        raise ValueError("evaluation runtime/scope changed")
    root, data = checked_data(report["data"])
    if sha256_file(root / "report.json") != report["data_report_sha256"]:
        raise ValueError("evaluation data report changed")
    if report["files"] != {"predictions.parquet": sha256_file(out / "predictions.parquet")}:
        raise ValueError("evaluation predictions changed")
    saved = pd.read_parquet(out / "predictions.parquet")
    replay = predict_inputs(pd.read_parquet(root / "inputs.parquet"), data["acquisition"])
    expected = replay.merge(
        pd.read_parquet(root / "labels.parquet"), on="record_id", validate="one_to_one"
    )
    pd.testing.assert_frame_equal(saved, expected, check_exact=True)
    if summarize(saved) != report["cohorts"] or report["primary"] != PRIMARY:
        raise ValueError("evaluation aggregates changed")
    return dict(
        status="VERIFIED_ZERO_SHOT_SIX_MODELS",
        rows=len(saved),
        models=6,
        cohorts=len(report["cohorts"]),
        target_fit=False,
        target_calibration=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["prepare", "evaluate", "verify"]:
        p = sub.add_parser(name)
        p.add_argument("config" if name == "prepare" else "run")
        if name != "verify":
            p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        result = (
            prepare(args.config, args.out)
            if args.command == "prepare"
            else evaluate(args.run, args.out)
            if args.command == "evaluate"
            else verify(args.run)
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"rna-designed: {error}\n")


if __name__ == "__main__":
    main()
