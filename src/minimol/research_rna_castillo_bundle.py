"""Package the frozen fresh RNA candidate with own-weight license,not source tables."""

import argparse
import shutil

import numpy as np

from minimol import rna_castillo_inference as native
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rna_castillo_data import load
from minimol.research_rna_castillo_fresh_eval import protocol as test_protocol
from minimol.tracking import sha256_file


def build(config, out):
    c = read_json(config)
    if c["schema"] != "minimol_rna_castillo_bundle_protocol_v1":
        raise ValueError("fixed fresh-model package protocol required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen bundle dependency changed")
    test = read_json(WORKSPACE / c["assessment"])
    proof = read_json(WORKSPACE / c["test_verification"])
    if proof["status"] != "PASS_CACHED_TEST_RECOMPUTATION" or proof[
        "assessment_report_sha256"
    ] != sha256_file(WORKSPACE / c["assessment"]):
        raise ValueError("verified frozen test required")
    protocol = test_protocol(WORKSPACE / c["test_protocol"])
    selected = [r for r in protocol["models"] if r["family"] == "gated37k"]
    if sorted(r["seed"] for r in selected) != [11, 29, 47]:
        raise ValueError("fixed three fresh seed models required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    bundle = out / "bundle"
    bundle.mkdir()
    state = None
    origins = []
    for row in selected:
        root = WORKSPACE / row["run"]
        r = read_json(root / "report.json")
        if (
            r["schema"] != "minimol_rna_castillo_continued_model_v1"
            or r["status"] != "COMPLETED_CONTINUATION"
            or r["old_sample2019_weights_or_data_imported"]
            or r["future_test_labels_read"]
        ):
            raise ValueError("fresh-only frozen selected models required")
        if sha256_file(root / "model.pt") != r["files"]["model.pt"]:
            raise ValueError("selected weights changed")
        scaler = read_json(root / "normalization.json")
        if state is not None and state != scaler:
            raise ValueError("same TRAIN scaler required")
        state = scaler
        shutil.copyfile(root / "model.pt", bundle / f"seed{row['seed']}.pt")
        origins.append(
            dict(
                seed=row["seed"],
                run=row["run"],
                model_sha256=r["files"]["model.pt"],
                best_epoch=r["best_epoch"],
            )
        )
    write_json(bundle / "normalization.json", state)
    shutil.copyfile(WORKSPACE / "LICENSE-WEIGHTS", bundle / "LICENSE-WEIGHTS")
    (bundle / "SOURCE_NOTICE.md").write_text(
        "Training data: Castillo-Hair et al., Nature Communications15,5284(2024), "
        "https://doi.org/10.1038/s41467-024-49508-2 . Author DATA "
        "https://zenodo.org/records/11398662 , https://doi.org/10.5281/zenodo.11398662 , "
        "CC-BY-4.0 https://creativecommons.org/licenses/by/4.0/ . No author endorsement.\n\n"
        "Only Fig S13/S14 random-end HEK293T/eGFP/unmodified-U libraries;readQC, "
        "directionalACGT25/50,group allocation,TRAIN normalization and fresh training by Minimol. "
        "No source tables or author weights/code included. Own weights Apache-2.0; "
        "source data remain CC-BY-4.0. No Sample2019 data/pretrained weights used.\n"
    )
    n50 = test["results"]["n50"]
    n25 = test["results"]["n25"]
    (bundle / "MODEL_CARD.md").write_text(
        "# Minimol RNA Castillo37k\n\nSingle fixedseed11:37,153parameters; "
        "default fixed11/29/47 arithmetic mean:111,459parameters. "
        "Predict processed experimental mean ribosome load,ribosomes per mRNA.\n\n"
        "Exact25/50nt directionalACGT only;explicit HEK293T/eGFP/unmodified_U/"
        "CastilloHair2024_fully_random_end context. Not a general RNA design, "
        "clinical,other-cell/chemistry or calibrated probability model.\n\n"
        f"Reserved group test N50 primaryMAE {n50['metrics']['gated37k_ensemble']['mae']:.8f} "
        f"vs local475k reference {n50['metrics']['reference475k_ensemble']['mae']:.8f}; "
        f"paired group delta CI95 {n50['ensemble_mae_delta']['ci95']}. "
        f"N25 secondaryMAE {n25['metrics']['gated37k_ensemble']['mae']:.8f} "
        f"vs {n25['metrics']['reference475k_ensemble']['mae']:.8f}:no superiority.\n\n"
        "90compact vs30reference epochs,both best complete-epochVAL;unequal updates. "
        "Predictions saved before first test label decode. Same study/group/context; "
        "not independent laboratory or original-author weights comparison. "
        "CI conditional on frozen models and observed experiment;groups are sequence-derived. "
        "Test is now consumed;do not tune against it.\n"
    )
    m = dict(
        schema="minimol_rna_castillo_portable_v1",
        seeds=[11, 29, 47],
        context=native.CONTEXT,
        single_parameters=37153,
        ensemble_parameters=111459,
        own_weights_license="Apache-2.0",
        data_license="CC-BY-4.0",
        origins=origins,
        runtime_sha256=sha256_file(native.__file__),
        files={p.name: sha256_file(p) for p in bundle.iterdir()},
        automatic_publication=False,
    )
    write_json(bundle / "manifest.json", m)
    _, parts = load(protocol["data"], ("validation",))
    val = parts["validation"]
    ids = np.concatenate([np.flatnonzero(val.cohort.eq(cohort))[:16] for cohort in ["n25", "n50"]])
    payload = dict(context=native.CONTEXT, sequences=val.sequence.iloc[ids].tolist())
    write_json(out / "probe_input.json", payload)
    errors = {}
    for single in [True, False]:
        pred = np.array([r["mean_ribosome_load"] for r in native.predict(bundle, payload, single)])
        expected = []
        for row in selected:
            if single and row["seed"] != 11:
                continue
            with np.load(
                WORKSPACE / row["run"] / "validation_predictions.npz", allow_pickle=False
            ) as data:
                if not np.array_equal(data["record_id"], val.record_id.to_numpy(str)):
                    raise ValueError("replay validation alignment mismatch")
                expected.append(data["prediction"][ids])
        error = float(np.max(np.abs(pred - np.mean(expected, axis=0))))
        if error > 2e-5:
            raise ValueError("portable selected-weight replay mismatch")
        errors["single" if single else "ensemble"] = error
    result = dict(
        schema="minimol_rna_castillo_bundle_build_v1",
        status="PASS_NATIVE_SINGLE_AND_ENSEMBLE_REPLAY",
        bundle=str(bundle.relative_to(WORKSPACE)),
        manifest_sha256=sha256_file(bundle / "manifest.json"),
        replay_rows=32,
        replay_max_absolute_error=errors,
        own_weights_license="Apache-2.0",
        data_or_training_code_in_bundle=False,
        source_data_or_old_weights_relicensed=False,
        automatic_publication=False,
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    build(args.config, args.out)


if __name__ == "__main__":
    main()
