"""Frozen research-only Sugimoto -> PERSIST transfer; never overrides public context."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from minimol import lab_runtime as portable
from minimol import mrna_runtime as native
from minimol import parquet_sealed as sealed
from minimol import research_mrna_context as original
from minimol import rna_cohort

ROOT = Path(__file__).resolve().parents[2]
METHODS = ["constant", "linear", "extra_trees", "seed11", "seed29", "seed47", "ensemble"]


def components(records):
    """Transitive same-role nonempty exact-region groups, including singleton rows."""
    parent = list(range(len(records)))
    seen = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, record in enumerate(records):
        for region in native.REGIONS:
            value = record[region]
            if not value:
                continue
            key = (region, value)
            if key in seen:
                a, b = find(i), find(seen[key])
                parent[max(a, b)] = min(a, b)
            else:
                seen[key] = i
    return np.array([find(i) for i in range(len(records))], dtype=np.int64)


def protocol(config):
    c = json.loads(Path(config).read_text())
    if (
        c["schema"] != "minimol_mrna_transfer_v1"
        or c["seeds"] != [11, 29, 47]
        or c["primary"] != "descriptive_spearman"
        or c["selected_control"] != "extra_trees"
        or c["minimum_independent_groups"] != 20
        or c["target_column"] != "target_ribosome_load"
        or c["target_context"]["study"] != "Leppek2022_PERSIST"
    ):
        raise ValueError("fixed research transfer protocol required")
    for name, digest in c["pins"].items():
        if portable.sha(ROOT / name) != digest:
            raise ValueError("transfer protocol dependency changed")
    original.protocol(ROOT / c["original_protocol"])
    return c


def predict(config, out):
    c = protocol(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    # Only annotated input tracks enter the decoder before persistence of predictions.
    frame = pd.read_parquet(ROOT / c["source"], columns=["transcript_id", "sequence", "cds"])
    audit = rna_cohort.inputs(frame, dict(id="rna.persist2022", kind="persist"))
    ids = audit.index[audit.input_valid].to_numpy(int)
    records = []
    for i in ids:
        sequence = frame.sequence.iloc[i]
        start = int(audit.utr5_length.iloc[i])
        end = len(sequence) - int(audit.utr3_length.iloc[i])
        records.append(dict(utr5=sequence[:start], cds=sequence[start:end], utr3=sequence[end:]))
    groups = components(records)
    old = original.protocol(ROOT / c["original_protocol"])
    _, source_frame, _, _, source_numeric = original.data(ROOT / old["data"])
    source_sequences = set(source_frame[native.REGIONS].agg("".join, axis=1))
    overlap = sum("".join(r[k] for k in native.REGIONS) in source_sequences for r in records)
    if len(records) != c["expected_rows"] or overlap:
        raise ValueError("prospective cohort changed or exact source transcript overlap")
    train = source_frame.role.to_numpy() == "train"
    known_regions = {k: set(source_frame.loc[train, k]) for k in native.REGIONS}
    region_overlap = {
        k: sum(r[k] in known_regions[k] for r in records if r[k]) for k in native.REGIONS
    }
    maps, mask, numeric = native.encode(records)
    controls = ROOT / old["controls"]
    cr = original.checked_run(controls)
    if cr["selected"] != c["selected_control"]:
        raise ValueError("original VAL control selection changed")
    with np.load(controls / "controls.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    x = native.flat(maps, mask, numeric)
    values = {k: portable.numeric_predict(arrays, x, k, False) for k in METHODS[:3]}
    state = json.loads((controls / "normalization.json").read_text())
    torch.set_num_threads(2)
    for seed in c["seeds"]:
        run = ROOT / old["runs"][str(seed)]
        original.checked_run(run)
        net = native.Network()
        net.load_state_dict(torch.load(run / "weights.pt", map_location="cpu", weights_only=True))
        values[f"seed{seed}"] = native.neural_predict(net, maps, mask, numeric, state)
    values["ensemble"] = np.mean([values[f"seed{s}"] for s in c["seeds"]], axis=0)
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("nonfinite frozen predictions")
    np.savez_compressed(out / "predictions.npz", **values)
    np.savez_compressed(out / "cohort.npz", source_rows=ids, groups=groups)
    train_num = source_numeric[train]
    original.write(
        out / "input_audit.json",
        dict(
            rows=len(ids),
            input_exclusions=len(frame) - len(ids),
            target_columns_read=[],
            exact_transcript_overlaps_all_source=overlap,
            same_role_region_overlaps_source_train=region_overlap,
            independent_connected_groups=len(set(groups)),
            largest_group=int(np.unique(groups, return_counts=True)[1].max()),
            numeric_features_outside_source_train_minmax=np.mean(
                (numeric < train_num.min(0)) | (numeric > train_num.max(0)), axis=0
            ).tolist(),
        ),
    )
    result = dict(
        status="ALL_FROZEN_PREDICTIONS_SAVED_BEFORE_TARGET_DECODE",
        source_context=native.CONTEXT,
        target_context=c["target_context"],
        public_runtime_context_overridden=False,
        research_only=True,
        new_fits=0,
        target_calibration=False,
        protocol_sha256=portable.sha(config),
        files={p.name: portable.sha(p) for p in out.iterdir()},
    )
    original.write(out / "report.json", result)
    return result


def metrics(y, values, groups):
    if (
        set(values) != set(METHODS)
        or not np.isfinite(y).all()
        or y.ndim != 1
        or len(y) < 2
        or groups.shape != y.shape
    ):
        raise ValueError("all frozen methods and finite targets required")
    scores = {}
    for name, prediction in values.items():
        prediction = np.asarray(prediction)
        if prediction.shape != y.shape or not np.isfinite(prediction).all():
            raise ValueError("prediction shape or finiteness mismatch")
        rho = (
            float(spearmanr(y, prediction).statistic)
            if np.ptp(prediction) > 0 and np.ptp(y) > 0
            else None
        )
        scores[name] = dict(
            spearman=rho,
            raw_mae=float(np.mean(np.abs(y - prediction))),
            raw_rmse=float(np.sqrt(np.mean((y - prediction) ** 2))),
            prediction_mean=float(prediction.mean()),
        )
    return dict(
        primary="descriptive_spearman",
        rows=len(y),
        groups=int(len(set(groups))),
        scores=scores,
        target_summary=dict(mean=float(y.mean()), min=float(y.min()), max=float(y.max())),
        confidence_intervals=None,
        significance_claim=False,
        cross_study_quality_confirmed=False,
        model_selection_from_this_cohort=False,
        raw_errors_interpretation="uncalibrated cross-assay source-unit diagnostic only",
    )


def assess(config, prediction_root, out):
    c = protocol(config)
    prediction_root = Path(prediction_root)
    receipt = original.checked_run(prediction_root)
    if (
        receipt["protocol_sha256"] != portable.sha(config)
        or receipt["status"] != "ALL_FROZEN_PREDICTIONS_SAVED_BEFORE_TARGET_DECODE"
    ):
        raise ValueError("pre-target prediction receipt required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    original.write(
        out / "assessment_lock.json",
        dict(
            protocol_sha256=portable.sha(config),
            prediction_report_sha256=portable.sha(prediction_root / "report.json"),
        ),
    )
    with np.load(prediction_root / "cohort.npz", allow_pickle=False) as z:
        rows, groups = z["source_rows"], z["groups"]
    bits, valid = sealed.float32_bits(ROOT / c["source"], c["target_column"])
    y = sealed.select_float(bits, valid, rows).astype(float)
    # Independent decoder check is after all method predictions are immutable on disk.
    arrow_y = pd.read_parquet(ROOT / c["source"], columns=[c["target_column"]]).iloc[rows, 0]
    if not np.array_equal(y, arrow_y.to_numpy()):
        raise ValueError("sealed target/Arrow decoding mismatch")
    with np.load(prediction_root / "predictions.npz", allow_pickle=False) as z:
        result = metrics(y, {k: z[k] for k in z.files}, groups)
    np.savez_compressed(out / "labels.npz", target=y)
    result.update(
        status="COMPLETE_DESCRIPTIVE_TRANSFER_NOT_INDEPENDENT_CONFIRMATION",
        formal_admission_pass=len(set(groups)) >= c["minimum_independent_groups"],
        target_decoder_crosscheck="EXACT",
        public_label_preview_previously_seen=True,
        target_cohort_consumed=True,
        further_tuning_on_this_cohort=False,
        protocol_sha256=portable.sha(config),
        prediction_report_sha256=portable.sha(prediction_root / "report.json"),
        files={p.name: portable.sha(p) for p in out.iterdir()},
    )
    original.write(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["predict", "assess"])
    p.add_argument("--config", required=True)
    p.add_argument("--predictions")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.phase == "assess" and not a.predictions:
        p.error("assessment requires persisted --predictions")
    result = (
        predict(a.config, a.out) if a.phase == "predict" else assess(a.config, a.predictions, a.out)
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
