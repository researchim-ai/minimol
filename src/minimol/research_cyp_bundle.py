"""Package all six fresh CYP experts,including negative comparisons and source notices."""

import argparse
import shutil

import numpy as np

from minimol import cyp_inference as native
from minimol import cyp_runtime as runtime
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_cyp_data import load
from minimol.research_cyp_train import protocol
from minimol.research_cyp_verify import files
from minimol.tracking import sha256_file


def build(config, out):
    c = read_json(config)
    if c["schema"] != "minimol_cyp_bundle_protocol_v1":
        raise ValueError("reviewed six-endpoint bundle protocol required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("CYP package dependency changed")
    p = protocol(WORKSPACE / c["training_protocol"])
    assessment = read_json(WORKSPACE / c["assessment"])
    proof = read_json(WORKSPACE / c["assessment_verification"])
    if proof["status"] != "PASS_SIX_CACHED_TEST_RECOMPUTATIONS" or proof[
        "assessment_report_sha256"
    ] != sha256_file(WORKSPACE / c["assessment"]):
        raise ValueError("verified all-endpoint assessment required")
    if set(c["runs"]) != set(native.ENDPOINTS):
        raise ValueError("retain all six endpoints;no cherry-picked package")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    root = out / "bundle"
    root.mkdir()
    origins = {}
    for endpoint, path in c["runs"].items():
        source = WORKSPACE / path
        r = read_json(source / "report.json")
        files(source, r)
        if (
            r["status"] != "COMPLETED_THREE_SEEDS_AND_CONTROLS"
            or r["endpoint"] != endpoint
            or r["test_targets_read"]
        ):
            raise ValueError("fixed pre-test models required")
        dest = root / endpoint
        dest.mkdir()
        shutil.copyfile(source / "normalization.json", dest / "normalization.json")
        for seed in native.SEEDS:
            shutil.copyfile(source / f"seed{seed}/weights.pt", dest / f"seed{seed}.pt")
        origins[endpoint] = dict(
            training_report_sha256=sha256_file(source / "report.json"),
            primary=r["primary"],
            archived_test=assessment["results"][endpoint],
            train_only_normalizer=True,
        )
    shutil.copyfile(WORKSPACE / "LICENSE-WEIGHTS", root / "LICENSE-WEIGHTS")
    shutil.copyfile(WORKSPACE / c["source_notice"], root / "SOURCE_NOTICE.md")
    (root / "MODEL_CARD.md").write_text(
        "# Minimol CYP207k six-endpoint research experts\n\n"
        "Each endpoint has three fresh207217parameter fingerprint+descriptor gatedMLPs; "
        "defaultfixed11/29/47probabilitymean621651activeparams;--singlefixed11. "
        "Allsixendpointsstored:3729906parameters. Noauthor/base/pretrainedweights.\n\n"
        "CYP2C9/2D6/3A4substrate andVeithinhibition binarysource endpoints,not "
        "physicalclearance/binding constants or calibratedclinicalrisks. "
        "Morgan2048radius2chirality+8RDKitdescriptors;TRAINnormalization only. "
        "WholeSMILES,no silent salt/tautomerrepair;invalidinputs flagged withfixedTRAINprior.\n\n"
        "ArchivedTDCtest,ownrepairedscaffoldinnerTRAIN/VAL,3fixedseeds,notofficial "
        "leaderboard protocol or independentstudy. Logistic/ExtraTrees matchedfeatures; "
        "primarycomparatorchosenbyVAL. PrimaryAPforfive,AUROCfor3A4substrate. "
        "Predictionssavedforallsixbeforetestlabels. All endpointresults inmanifest, "
        "includingnegative2D6inhibition. 4pointwinsvsExtraTrees,2losses; "
        "no positivegain survivesBonferroni6intervals. 2D6inhibition isworse "
        "thanselectedETwithadjustedintervalbelow0. NooverallSOTA/superiorityclaim.\n\n"
        "Test isconsumed:do nottuneagainst it. Source publisherCCBY4 declarations "
        "andownApache2tensors apply onlyreviewedexactidentities;other15TDCholds "
        "unchanged. No rawrows/optimizerstates/forestpickle included.\n"
    )
    m = dict(
        schema="minimol_cyp_binary_bundle_v1",
        endpoints=native.ENDPOINTS,
        seeds=native.SEEDS,
        single_active_parameters=207217,
        ensemble_active_parameters=621651,
        stored_parameters_all_endpoints=3729906,
        own_weights_license="Apache-2.0",
        source_data_license="CC-BY-4.0 publisher declarations",
        origins=origins,
        code_pins=dict(native=sha256_file(native.__file__), runtime=sha256_file(runtime.__file__)),
        files={str(f.relative_to(root)): sha256_file(f) for f in root.rglob("*") if f.is_file()},
        automatic_publication=False,
    )
    write_json(root / "manifest.json", m)
    replay = {}
    examples = {}
    for endpoint, path in c["runs"].items():
        _, parts = load(p["data"], endpoint, ("validation",))
        _, _, frame = parts["validation"]
        records = dict(endpoint=endpoint, smiles=frame.Drug.iloc[:32].tolist())
        examples[endpoint] = records
        with np.load(WORKSPACE / path / "validation_predictions.npz", allow_pickle=False) as z:
            expected = {True: z["seed11"][:32].copy(), False: z["ensemble"][:32].copy()}
        for single in [True, False]:
            actual = np.array([v["probability"] for v in runtime.predict(root, records, single)])
            error = float(np.max(np.abs(actual - expected[single])))
            if error > 1e-5:
                raise ValueError("native CYP replay failed")
            replay[endpoint + ("_single" if single else "_ensemble")] = error
    write_json(out / "probe_inputs.json", examples)
    result = dict(
        schema="minimol_cyp_bundle_built_v1",
        status="PASS_SIX_NATIVE_SINGLE_AND_ENSEMBLE_REPLAYS",
        bundle=str(root.relative_to(WORKSPACE)),
        manifest_sha256=sha256_file(root / "manifest.json"),
        replay_max_absolute_error=replay,
        own_weights_license="Apache-2.0",
        new_quality_evaluation=False,
        parameters_per_single=207217,
        parameters_per_ensemble=621651,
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
