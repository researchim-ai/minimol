"""Fixed two-candidate storage refinement after rejected all-Q8 tails;VAL only."""

import argparse
import shutil

import numpy as np
import torch

from minimol import rna_castillo_inference as native
from minimol import rna_castillo_q8 as q8
from minimol import rna_castillo_storage as storage
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rna_castillo_data import load
from minimol.research_rna_castillo_q8 import gate, original_predictions
from minimol.research_rna_castillo_train_verify import artifact
from minimol.tracking import sha256_file


def protocol(config):
    c = read_json(config)
    if (
        c["schema"] != "minimol_rna_castillo_storage_protocol_v1"
        or c["recipes"] != storage.RECIPES
        or c["max_relative_mae_degradation"] != 0.005
        or c["max_p99_prediction_drift"] != 0.05
        or c["max_storage_ratio"] != 0.65
    ):
        raise ValueError("fixed two-format storage protocol required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen storage dependency changed")
    return c


def select(candidates):
    eligible = [name for name, r in candidates.items() if r["checks"]["passed"]]
    return (
        min(eligible, key=lambda name: (candidates[name]["tensor_bytes"], name))
        if eligible
        else None
    )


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
    base = original_predictions(m, frame)
    old_bytes = sum((original / f"seed{s}.pt").stat().st_size for s in [11, 29, 47])
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    torch.set_num_threads(2)
    candidates = {}
    for recipe in c["recipes"]:
        root = out / recipe
        root.mkdir()
        bundle = root / "bundle"
        bundle.mkdir()
        for name in ["normalization.json", "LICENSE-WEIGHTS", "SOURCE_NOTICE.md"]:
            shutil.copyfile(original / name, bundle / name)
        for seed in [11, 29, 47]:
            state = torch.load(original / f"seed{seed}.pt", map_location="cpu", weights_only=True)
            torch.save(storage.pack(state, recipe), bundle / f"seed{seed}.pt")
        (bundle / "MODEL_CARD.md").write_text(
            f"# RNA Castillo37k storage variant: {recipe}\n\n"
            "37153parameters/single,111459/three-seedmean;FP32CPUcomputation after decoding. "
            "Storage conversion only,no fit. Bias/norm/gatesFP32;Conv/Linear matrices "
            "FP16 or Q8Conv+FP16Linear. No claim ofINT8compute/reducedliveRAM/latency.\n\n"
            "Fixedall31612VALcheck,allseeds+mean,bothcohorts:MAEdegradation<=0.5%, "
            "p99predictiondrift<=0.05MRL. Artifactbytes<=65%ofparent. Manifestrecords "
            "theactualacceptancedecision;publicpredictrefusesfailedcandidates. "
            "This is not a new heldout assessment:parentFP32testmetrics are not "
            "measured compressed-model testmetrics.\n\n"
            "Onlydirectional25/50ACGT,explicitHEK293T/eGFP/unmodified_U/"
            "CastilloHair2024_fully_random_end context. Default11/29/47mean; "
            "--singleusesfixed11. ExperimentalMRL,notclinical/generalRNAprediction. "
            "OwnweightsApache2,dataCCBY4;noauthorendorsement/noautomaticupload.\n"
        )
        info = dict(
            schema="minimol_rna_castillo_storage_bundle_v1",
            recipe=recipe,
            seeds=[11, 29, 47],
            context=native.CONTEXT,
            compute_dtype="float32",
            single_parameters=37153,
            ensemble_parameters=111459,
            original_bundle_manifest_sha256=sha256_file(original / "manifest.json"),
            own_weights_license="Apache-2.0",
            source_data_license="CC-BY-4.0",
            validation_gate_status="NOT_EVALUATED",
            runtime_sha256=dict(
                storage=sha256_file(storage.__file__),
                q8=sha256_file(q8.__file__),
                native=sha256_file(native.__file__),
            ),
            files={p.name: sha256_file(p) for p in bundle.iterdir()},
            automatic_publication=False,
        )
        write_json(bundle / "manifest.json", info)
        predictions = {}
        for seed in [11, 29, 47]:
            net, state = storage.model(bundle, seed)
            predictions[f"seed{seed}"] = q8.infer(net, frame.sequence.tolist(), state)
        predictions["ensemble"] = np.mean([predictions[f"seed{s}"] for s in [11, 29, 47]], axis=0)
        np.savez(
            root / "validation_predictions.npz",
            record_id=frame.record_id.to_numpy(str),
            **predictions,
        )
        size = sum((bundle / f"seed{s}.pt").stat().st_size for s in [11, 29, 47])
        checks = gate(c, frame, base, predictions, size / old_bytes)
        info.update(
            validation_gate_status="PASS" if checks["passed"] else "FAIL", validation_checks=checks
        )
        write_json(bundle / "manifest.json", info)
        result = dict(
            recipe=recipe,
            status=info["validation_gate_status"],
            checks=checks,
            tensor_bytes=size,
            bundle=str(bundle.relative_to(WORKSPACE)),
            manifest_sha256=sha256_file(bundle / "manifest.json"),
            predictions_sha256=sha256_file(root / "validation_predictions.npz"),
        )
        write_json(root / "report.json", result)
        candidates[recipe] = result
    result = dict(
        schema="minimol_rna_castillo_storage_study_v1",
        status="COMPLETED_FIXED_STORAGE_REFINEMENT",
        candidates=candidates,
        original_tensor_bytes=old_bytes,
        selected=select(candidates),
        validation_rows=len(frame),
        new_fits=0,
        selection="smallest serialized tensor bytes among all-cohort/all-seed gate-passing candidates;tie recipe name",
        future_test_labels_read=False,
        transfer_labels_read=False,
        default_fp32_bundle_unchanged=True,
        automatic_publication=False,
    )
    write_json(out / "report.json", result)
    return result


def equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    elif isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            raise ValueError("precision state key mismatch")
        for key in a:
            equal(a[key], b[key])
    elif a != b:
        raise ValueError("precision state metadata mismatch")


def verify(run, out):
    root = artifact(run)
    r = read_json(root / "report.json")
    if r["schema"] != "minimol_rna_castillo_storage_study_v1":
        raise ValueError("complete storage refinement required")
    c = protocol(root / "protocol.json")
    if set(r["candidates"]) != set(c["recipes"]):
        raise ValueError("all fixed storage candidates required")
    original = artifact(c["original_bundle"])
    m = read_json(original / "manifest.json")
    _, parts = load(c["data"], ("validation",))
    frame = parts["validation"]
    base = original_predictions(m, frame)
    old_bytes = sum((original / f"seed{s}.pt").stat().st_size for s in [11, 29, 47])
    ids = np.concatenate(
        [np.flatnonzero(frame.cohort.eq(cohort))[:16] for cohort in ["n25", "n50"]]
    )
    errors = {}
    torch.set_num_threads(2)
    for recipe, row in r["candidates"].items():
        bundle = artifact(row["bundle"])
        if sha256_file(bundle / "manifest.json") != row["manifest_sha256"]:
            raise ValueError("storage manifest changed")
        _, meta, _ = storage.manifest(bundle)
        p = bundle.parent / "validation_predictions.npz"
        if sha256_file(p) != row["predictions_sha256"]:
            raise ValueError("storage predictions changed")
        with np.load(p, allow_pickle=False) as data:
            if not np.array_equal(data["record_id"], frame.record_id.to_numpy(str)):
                raise ValueError("validation alignment mismatch")
            values = {k: data[k].copy() for k in data.files if k != "record_id"}
        np.testing.assert_array_equal(
            values["ensemble"], np.mean([values[f"seed{s}"] for s in [11, 29, 47]], axis=0)
        )
        size = sum((bundle / f"seed{s}.pt").stat().st_size for s in [11, 29, 47])
        check = gate(c, frame, base, values, size / old_bytes)
        if (
            check != row["checks"]
            or check != meta["validation_checks"]
            or size != row["tensor_bytes"]
            or row["status"] != ("PASS" if check["passed"] else "FAIL")
            or meta["validation_gate_status"] != row["status"]
        ):
            raise ValueError("storage metrics/size/acceptance mismatch")
        for seed in [11, 29, 47]:
            expected = storage.pack(
                torch.load(original / f"seed{seed}.pt", map_location="cpu", weights_only=True),
                recipe,
            )
            actual = torch.load(bundle / f"seed{seed}.pt", map_location="cpu", weights_only=True)
            equal(expected, actual)
            net, state = storage.model(bundle, seed)
            error = float(
                np.max(
                    np.abs(
                        q8.infer(net, frame.sequence.iloc[ids].tolist(), state)
                        - values[f"seed{seed}"][ids]
                    )
                )
            )
            if error > 2e-5:
                raise ValueError("native storage replay failed")
            errors[f"{recipe}_{seed}"] = error
    if old_bytes != r["original_tensor_bytes"] or select(r["candidates"]) != r["selected"]:
        raise ValueError("storage size/selection mismatch")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    result = dict(
        schema="minimol_rna_castillo_storage_verified_v1",
        status="PASS_STORAGE_STUDY_REPLAY",
        study_report_sha256=sha256_file(root / "report.json"),
        selected=r["selected"],
        payload_reconstruction_exact=True,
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
