"""Package the fixed shared stability ensemble and replay raw annotated VAL inputs."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from stage_release_source_v1 import archive

from minimol import research_rna_stability_assessment as assessment
from minimol import rna_stability_inference as inference


def build(config, results, verification, out):
    c, _ = assessment.protocol(config)
    study = assessment.study
    result = study.previous.checked_run(results)
    verification = Path(verification)
    vr = json.loads((verification / "report.json").read_text())
    if vr["status"] != "PASS_ALL_PREDICTIONS_METRICS_AND_GROUP_INTERVALS_EXACT" or vr[
        "assessment_report_sha256"
    ] != study.portable.sha(Path(results) / "report.json"):
        raise ValueError("verified cached assessment required")
    training = study.ROOT / c["training"]
    tr = study.previous.checked_run(training)
    original = study.protocol(study.ROOT / c["training_protocol"])
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    bundle = root / "bundle"
    bundle.mkdir()
    for seed in [11, 29, 47]:
        shutil.copyfile(
            training / "joint" / f"seed{seed}" / "weights.pt", bundle / f"seed{seed}.pt"
        )
    shutil.copyfile(training / "normalization.json", bundle / "normalization.json")
    shutil.copyfile(study.ROOT / "LICENSE-WEIGHTS", bundle / "LICENSE-WEIGHTS")
    shutil.copyfile(
        study.ROOT / "LICENSES/RNA_Saluki_2022_Source_v1.md", bundle / "SOURCE_NOTICE.md"
    )
    parameters = original["parameters"]
    card = f"""# Minimol RNA stability: shared two-species research model

{parameters} learned parameters per network; {3 * parameters} for the fixed mean of
seeds11/29/47 serving both contexts. Two matched separate ensembles require
{6 * parameters} total parameters. This compares weight counts, not measured speed.
Own weights Apache-2.0; source data CC-BY-4.0 with attribution in SOURCE_NOTICE.md.

Inputs: explicit saluki_human_pc1 or saluki_mouse_pc1 context; complete observed
uppercase-ACGT UTR5/CDS/UTR3 and a matching full-transcript binary splice track.
The representation is lossy binned trimers, in-frame codon frequencies and splice
locations; no sequence crop. Missing splice data must not be silently invented.
Output is the source species-specific aggregate half-life PC1, NOT hours, MRL,
individual-cell half-life, calibrated uncertainty, therapeutic efficacy or safety.

New joint gene-symbol/exact-region split: human9020TRAIN/1996VAL/1889TEST;
mouse9574TRAIN/2107VAL/2016TEST. Casefold symbols/exact same-role regions are grouped
across species. Full orthology/homology independence is not established.
Fresh 9fit development comparison:3shared fits and3per-species fits each. Same
30epoch/batch512/per-fit120second cap; CPU2threads, AdamW, TRAIN-only species
standardization; earliest best completed-epoch VAL macro-standardized MAE.

Heldout3905rows/2350joint groups: humanMAE {result["per_context"]["0"]["ensemble"]["mae"]:.8f}
vs separate ensemble {result["per_context"]["0"]["reference"]["mae"]:.8f}; mouseMAE
{result["per_context"]["1"]["ensemble"]["mae"]:.8f} vs {result["per_context"]["1"]["reference"]["mae"]:.8f}.
Primary macro-standardized MAE relative gain {100 * result["macro_standardized_mae"]["relative_gain"]:.3f}%;
paired2000joint-group primary95%CI {result["primary_delta_ci95"]}.
Predeclared primary gate passed: {result["primary_quality_gate_pass"]}.
Mouse secondary97.5%interval crosses0; do not claim separately confirmed mouse gain.
All three seeds remain fixed, with seed11 convenience single not selected by TEST.

Within this aggregate task/custom split only: not original Saluki benchmark or
author-model comparison, independent-lab/cell-specific replication, mutation-effect
validation, universal RNA transfer or literature SOTA. The heldout is consumed;
no test-based HPO/calibration/seed selection. Sugimoto/PERSIST data and pretrained
author weights were not used for fitting this model. Public upload is separate.
"""
    (bundle / "MODEL_CARD.md").write_text(card)
    manifest = dict(
        schema="minimol_rna_stability_bundle_v1",
        seeds=[11, 29, 47],
        contexts=study.native.CONTEXTS,
        parameters_per_single=parameters,
        parameters_per_ensemble=3 * parameters,
        quality_status="GROUPED_PRIMARY_MACRO_GAIN"
        if result["primary_quality_gate_pass"]
        else "RESEARCH_PRIMARY_GATE_FAILED",
        assessment_report_sha256=study.portable.sha(Path(results) / "report.json"),
        runtime_sha256={
            "inference": study.portable.sha(inference.__file__),
            "network": study.portable.sha(study.native.__file__),
            "regions": study.portable.sha(study.regions.__file__),
            "numeric": study.portable.sha(study.portable.__file__),
        },
        files={p.name: study.portable.sha(p) for p in bundle.iterdir()},
    )
    study.previous.write(bundle / "manifest.json", manifest)
    f = pd.read_parquet(study.ROOT / c["prepared"] / "partition.parquet")
    val_ids = np.flatnonzero(f.role.to_numpy() == "validation")
    with np.load(training / "validation_predictions.npz", allow_pickle=False) as z:
        cached = {k: z[k] for k in ["ensemble", "seed11"]}
    parity = {}
    for task, source in enumerate(original["sources"]):
        chosen = f.index[(f.role == "validation") & (f.task == task)].to_numpy()[:16]
        raw = pd.read_parquet(
            study.ROOT / source["path"], columns=["gene", "sequence", "cds", "splice"]
        ).iloc[f.loc[chosen, "source_row"].to_numpy(int)]
        a = study.rna_cohort.inputs(raw, dict(id=source["id"], kind="sugimoto"))
        records = []
        for i in range(len(raw)):
            seq = raw.sequence.iloc[i]
            start = int(a.utr5_length.iloc[i])
            end = len(seq) - int(a.utr3_length.iloc[i])
            records.append(
                dict(
                    utr5=seq[:start],
                    cds=seq[start:end],
                    utr3=seq[end:],
                    splice=raw.splice.iloc[i].tolist(),
                )
            )
        payload = dict(context=study.native.CONTEXTS[task], records=records)
        study.previous.write(root / f"input{task}.json", payload)
        for single, method in [(True, "seed11"), (False, "ensemble")]:
            values = inference.predict(bundle, payload, single)
            actual = np.array([v["prediction"] for v in values])
            expected = cached[method][np.searchsorted(val_ids, chosen)]
            error = float(np.max(np.abs(actual - expected)))
            if error > 1e-6:
                raise ValueError("raw annotation API/VAL cache parity differs")
            parity[f"{task}_{method}"] = error
            study.previous.write(root / f"expected{task}_{method}.json", values)
    archive(bundle, root / "minimol-rna-stability25k-v1.tar.gz")
    report = dict(
        status="PASS_RAW_ANNOTATED_VAL_SINGLE_AND_ENSEMBLE_REPLAY",
        parity_max_errors=parity,
        manifest_sha256=study.portable.sha(bundle / "manifest.json"),
        archive_sha256=study.portable.sha(root / "minimol-rna-stability25k-v1.tar.gz"),
        bundle_bytes=sum(p.stat().st_size for p in bundle.iterdir()),
        training_report_sha256=study.portable.sha(training / "report.json"),
        new_fits=tr["new_fits"],
        test_labels_read_by_packager=False,
        public_upload=False,
    )
    study.previous.write(root / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/research/rna_stability_assessment_v1.json")
    p.add_argument("--assessment", default="artifacts/rna_multitask_v1/assessment")
    p.add_argument("--verification", default="artifacts/rna_multitask_v1/assessment_verification")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(build(a.config, a.assessment, a.verification, a.out), indent=2))


if __name__ == "__main__":
    main()
