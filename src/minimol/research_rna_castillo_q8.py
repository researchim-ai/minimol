"""One fixed weight-storage compression check on development data;no test/HPO."""

import argparse
import shutil

import numpy as np
import torch

from minimol import rna_castillo_inference as native
from minimol import rna_castillo_q8 as q8
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rna_castillo_data import load
from minimol.research_rna_castillo_train import scores
from minimol.research_rna_castillo_train_verify import artifact
from minimol.tracking import sha256_file


def protocol(config):
    c = read_json(config)
    if (
        c["schema"] != "minimol_rna_castillo_q8_protocol_v1"
        or c["max_relative_mae_degradation"] != 0.005
        or c["max_p99_prediction_drift"] != 0.05
        or c["max_storage_ratio"] != 0.4
    ):
        raise ValueError("single fixed storage-only compression protocol required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen Q8 dependency changed")
    return c


def gate(c, frame, fp32, quantized, ratio):
    result = {}
    passed = ratio <= c["max_storage_ratio"]
    for name in ["seed11", "seed29", "seed47", "ensemble"]:
        base = scores(frame, fp32[name])
        other = scores(frame, quantized[name])
        details = {}
        for cohort in ["n25", "n50"]:
            ids = frame.cohort.eq(cohort).to_numpy()
            degradation = other["cohorts"][cohort]["mae"] / base["cohorts"][cohort]["mae"] - 1.0
            drift = float(np.quantile(np.abs(quantized[name][ids] - fp32[name][ids]), 0.99))
            ok = (
                degradation <= c["max_relative_mae_degradation"]
                and drift <= c["max_p99_prediction_drift"]
            )
            passed = passed and ok
            details[cohort] = dict(
                relative_mae_degradation=degradation,
                p99_absolute_prediction_drift=drift,
                passed=bool(ok),
            )
        result[name] = dict(fp32=base, q8=other, cohort_checks=details)
    return dict(passed=bool(passed), storage_ratio=ratio, models=result)


def original_predictions(m, frame):
    values = {}
    if sorted(row["seed"] for row in m["origins"]) != [11, 29, 47]:
        raise ValueError("all fixed parent seeds required")
    for row in m["origins"]:
        root = artifact(row["run"])
        r = read_json(root / "report.json")
        if (
            r["status"] != "COMPLETED_CONTINUATION"
            or r["old_sample2019_weights_or_data_imported"]
            or r["future_test_labels_read"]
        ):
            raise ValueError("frozen fresh-only parent required")
        p = root / "validation_predictions.npz"
        if sha256_file(p) != r["files"][p.name]:
            raise ValueError("parent validation predictions changed")
        with np.load(p, allow_pickle=False) as data:
            if not np.array_equal(data["record_id"], frame.record_id.to_numpy(str)):
                raise ValueError("validation alignment mismatch")
            values[f"seed{row['seed']}"] = data["prediction"].copy()
    values["ensemble"] = np.mean([values[f"seed{s}"] for s in [11, 29, 47]], axis=0)
    return values


def build(config, out):
    c = protocol(config)
    original = artifact(c["original_bundle"])
    m = read_json(original / "manifest.json")
    _, parts = load(c["data"], ("validation",))
    frame = parts["validation"]
    ids = np.concatenate(
        [np.flatnonzero(frame.cohort.eq(cohort))[:16] for cohort in ["n25", "n50"]]
    )
    native.predict(
        original, dict(context=native.CONTEXT, sequences=frame.sequence.iloc[ids].tolist()), True
    )
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    bundle = out / "bundle"
    bundle.mkdir()
    write_json(out / "protocol.json", c)
    for name in ["normalization.json", "LICENSE-WEIGHTS", "SOURCE_NOTICE.md"]:
        shutil.copyfile(original / name, bundle / name)
    for seed in [11, 29, 47]:
        state = torch.load(original / f"seed{seed}.pt", map_location="cpu", weights_only=True)
        torch.save(q8.pack(state), bundle / f"seed{seed}.pt")
    (bundle / "MODEL_CARD.md").write_text(
        "# RNA Castillo37k: INT8 storage, FP32 CPU computation\n\n"
        "Same37153parameters/single and111459/three-seedmean;not a smaller architecture. "
        "Five Conv/Linear weight matrices stored as signedINT8 with per-output-channel "
        "FP32 scale;biases,norms,gates stayFP32. Decode once toFP32 before inference; "
        "no claim ofINT8compute,reduced liveRAM or lower latency.\n\n"
        "No training/calibration. Fixed conversion uses weights only. "
        "Acceptance checks use all31612VALIDATION rows,allthree seeds and fixedmean, "
        "bothN25/N50:MAEdegradation<=0.5%,p99predictiondrift<=0.05MRL, "
        "serializedtensorbytes<=40%ofparent. Newtestoutcomes not read. "
        "This is not a new heldout quality claim. ParentFP32testmetrics are NOT "
        "reported as measuredQ8testmetrics.\n\n"
        "Onlyexact25/50ACGT andexplicitHEK293T/eGFP/unmodified_U/"
        "CastilloHair2024_fully_random_end context. Defaultfixed11/29/47mean; "
        "--singlefixed11. ExperimentalMRL,not calibrated probability/generalRNAmodel. "
        "NewderivedownweightsApache2;sourceCCBY4 unchanged;no authorendorsement.\n"
    )
    info = dict(
        schema="minimol_rna_castillo_q8_bundle_v1",
        seeds=[11, 29, 47],
        context=native.CONTEXT,
        compute_dtype="float32",
        storage_dtype="int8_per_output_channel",
        own_weights_license="Apache-2.0",
        source_data_license="CC-BY-4.0",
        single_parameters=37153,
        ensemble_parameters=111459,
        original_bundle_manifest_sha256=sha256_file(original / "manifest.json"),
        runtime_sha256=sha256_file(q8.__file__),
        native_runtime_sha256=sha256_file(native.__file__),
        files={p.name: sha256_file(p) for p in bundle.iterdir()},
        automatic_publication=False,
        validation_gate_status="NOT_EVALUATED",
    )
    write_json(bundle / "manifest.json", info)
    torch.set_num_threads(2)
    predictions = {}
    for seed in [11, 29, 47]:
        net, state = q8.model(bundle, seed)
        predictions[f"seed{seed}"] = q8.infer(net, frame.sequence.tolist(), state)
    predictions["ensemble"] = np.mean([predictions[f"seed{s}"] for s in [11, 29, 47]], axis=0)
    base = original_predictions(m, frame)
    np.savez(
        out / "validation_predictions.npz", record_id=frame.record_id.to_numpy(str), **predictions
    )
    old_bytes = sum((original / f"seed{s}.pt").stat().st_size for s in [11, 29, 47])
    new_bytes = sum((bundle / f"seed{s}.pt").stat().st_size for s in [11, 29, 47])
    checks = gate(c, frame, base, predictions, new_bytes / old_bytes)
    info["validation_gate_status"] = "PASS" if checks["passed"] else "FAIL"
    info["validation_checks"] = checks
    write_json(bundle / "manifest.json", info)
    result = dict(
        schema="minimol_rna_castillo_q8_development_v1",
        status="PASS_STORAGE_AND_VALIDATION_GATES"
        if checks["passed"]
        else "FAIL_STORAGE_OR_VALIDATION_GATES",
        bundle=str(bundle.relative_to(WORKSPACE)),
        bundle_manifest_sha256=sha256_file(bundle / "manifest.json"),
        original_tensor_bytes=old_bytes,
        q8_tensor_bytes=new_bytes,
        checks=checks,
        new_fits=0,
        validation_rows=len(frame),
        future_test_labels_read=False,
        transfer_labels_read=False,
        primary_fp32_bundle_unchanged=True,
        automatic_publication=False,
        files={p.name: sha256_file(p) for p in out.iterdir() if p.is_file()},
    )
    write_json(out / "report.json", result)
    return result


def verify(run, out):
    root = artifact(run)
    r = read_json(root / "report.json")
    if r["schema"] != "minimol_rna_castillo_q8_development_v1":
        raise ValueError("completed Q8 development required")
    for name, digest in r["files"].items():
        if "/" in name or name.startswith(".") or sha256_file(root / name) != digest:
            raise ValueError("Q8 development artifact changed")
    c = protocol(root / "protocol.json")
    bundle = artifact(r["bundle"])
    if sha256_file(bundle / "manifest.json") != r["bundle_manifest_sha256"]:
        raise ValueError("Q8 manifest changed")
    q8.manifest(bundle)
    original = artifact(c["original_bundle"])
    m = read_json(original / "manifest.json")
    _, parts = load(c["data"], ("validation",))
    frame = parts["validation"]
    base = original_predictions(m, frame)
    with np.load(root / "validation_predictions.npz", allow_pickle=False) as data:
        if not np.array_equal(data["record_id"], frame.record_id.to_numpy(str)):
            raise ValueError("cached prediction alignment mismatch")
        values = {k: data[k].copy() for k in data.files if k != "record_id"}
    np.testing.assert_array_equal(
        values["ensemble"], np.mean([values[f"seed{s}"] for s in [11, 29, 47]], axis=0)
    )
    old_bytes = sum((original / f"seed{s}.pt").stat().st_size for s in [11, 29, 47])
    new_bytes = sum((bundle / f"seed{s}.pt").stat().st_size for s in [11, 29, 47])
    checks = gate(c, frame, base, values, new_bytes / old_bytes)
    if (
        checks != r["checks"]
        or old_bytes != r["original_tensor_bytes"]
        or new_bytes != r["q8_tensor_bytes"]
    ):
        raise ValueError("Q8 metrics/size/gate mismatch")
    errors = {}
    ids = np.concatenate(
        [np.flatnonzero(frame.cohort.eq(cohort))[:16] for cohort in ["n25", "n50"]]
    )
    torch.set_num_threads(2)
    for seed in [11, 29, 47]:
        expected = q8.pack(
            torch.load(original / f"seed{seed}.pt", map_location="cpu", weights_only=True)
        )
        actual = torch.load(bundle / f"seed{seed}.pt", map_location="cpu", weights_only=True)
        for name, value in expected["state"].items():
            if isinstance(value, dict):
                for key in ["q", "scale"]:
                    torch.testing.assert_close(
                        value[key], actual["state"][name][key], atol=0, rtol=0
                    )
            else:
                torch.testing.assert_close(value, actual["state"][name], atol=0, rtol=0)
        net, state = q8.model(bundle, seed)
        pred = q8.infer(net, frame.sequence.iloc[ids].tolist(), state)
        error = float(np.max(np.abs(pred - values[f"seed{seed}"][ids])))
        if error > 2e-5:
            raise ValueError("Q8 native replay failed")
        errors[str(seed)] = error
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    result = dict(
        schema="minimol_rna_castillo_q8_verified_v1",
        status="PASS_Q8_DEVELOPMENT_REPLAY",
        acceptance_gate=checks["passed"],
        assessment_report_sha256=sha256_file(root / "report.json"),
        reconstructed_q8_payloads_exact=True,
        replay_rows_per_model=32,
        replay_max_absolute_error=errors,
        future_test_labels_read=False,
        automatic_publication=False,
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["build", "verify"])
    p.add_argument("input")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    (build if args.command == "build" else verify)(args.input, args.out)


if __name__ == "__main__":
    main()
