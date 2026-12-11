"""Package the complete fixed three-seed full-context pilot; preserve all scoped results."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from minimol import mrna_runtime as native
from minimol import research_mrna_context as study


def build(config, assessment, verification, out):
    c = study.protocol(config)
    assessment = Path(assessment)
    v = json.loads((Path(verification) / "report.json").read_text())
    if v["status"] != "PASS_CACHED_ALL_METRICS_AND_GROUP_INTERVALS":
        raise ValueError("independent cached verification required")
    a = json.loads((assessment / "report.json").read_text())
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    files = {}
    for seed in c["seeds"]:
        run = study.ROOT / c["runs"][str(seed)]
        study.checked_run(run)
        shutil.copyfile(run / "weights.pt", root / f"seed{seed}.pt")
    shutil.copyfile(study.ROOT / c["controls"] / "normalization.json", root / "normalization.json")
    shutil.copyfile(study.ROOT / "LICENSE-WEIGHTS", root / "LICENSE-WEIGHTS")
    notice = """Source data: Sugimoto and Ratcliffe2022, doi:10.1038/s41594-022-00819-2; mRNABench/MorrisLab redistribution morrislab/mrl-sugimoto, revision4d7404895e8ca1143d769e7f445972bf7ef4b51d, CC-BY-4.0. Preserve original-study and redistribution attribution. Transformations: observed complete-codon regions, label-independent connected gene/region partition, binned full-region3mer maps. Own trained weights Apache-2.0 by project-owner choice; not relicensing raw data. No author endorsement. No PERSIST target data, oldSample2019 training data or pretrained network weights used. No public upload by packaging.\n"""
    (root / "SOURCE_NOTICE.md").write_text(notice)
    parameters = sum(p.numel() for p in native.Network().parameters())
    card = f"""# Full-context RNA region pilot

Single seed11: {parameters} parameters. Fixed mean11/29/47: {3 * parameters} active parameters.
Source context: Sugimoto kidney-cancer isoform MRL as distributed by mRNABench.
Full observed 5UTR/CDS/3UTR regions are encoded into16-bin3mer maps; this is a lossy
representation, not an exact arbitrary-length nucleotide model or a guarantee of
complete original biological transcripts. No input trimming is performed.

Heldout1340rows/941gene+identity groups: fixed ensembleMAE {a["metrics"]["ensemble"]["mae"]:.8f};
VAL-selected {a["selected_control"]} MAE {a["metrics"][a["selected_control"]]["mae"]:.8f}.
Relative MAE gain {100 * a["relative_mae_gain"]:.3f}%; paired2000group bootstrap deltaCI95
{a["paired_group_ci95"]}. Predeclared quality gate: {a["quality_gate_pass"]}.
All single-seed metrics retained in the assessment; seed11 is a predeclared convenience,
not selected from the heldout result. No test tuning is permitted after this assessment.

This is a new task's within-study gene/identity holdout, NOT independent confirmation
of the old eGFP UTR model, a source-laboratory replication, clinical validation, or
superiority over literature models/Carbon-X/Malinois. Public HF viewer label examples
were disclosed; those genes were forcedTRAIN. Input-QC exclusions were fixed before
target access. No uncertainty calibration or experimental sequence-design validation.
Weights and source notices remain separate from any raw/train/validation/test data.
"""
    (root / "MODEL_CARD.md").write_text(card)
    files = {p.name: native.lab_runtime.sha(p) for p in root.iterdir()}
    manifest = dict(
        schema="minimol_mrna_region_bundle_v1",
        runtime_sha256=native.lab_runtime.sha(native.__file__),
        seeds=c["seeds"],
        context=native.CONTEXT,
        parameters_per_single=parameters,
        parameters_per_ensemble=3 * parameters,
        own_weights_license="Apache-2.0",
        source_data_license="CC-BY-4.0",
        assessment_sha256=native.lab_runtime.sha(assessment / "report.json"),
        quality_gate_pass=a["quality_gate_pass"],
        automatic_publication=False,
        files=files,
    )
    study.write(root / "manifest.json", manifest)
    r, f, maps, mask, numeric = study.data(study.ROOT / c["data"])
    ids = np.flatnonzero(f.role.to_numpy() == "validation")[:32]
    payload = dict(
        context=dict(native.CONTEXT), records=f.iloc[ids][native.REGIONS].to_dict("records")
    )
    errors = {}
    for single in [True, False]:
        actual = np.array([v["prediction"] for v in native.predict(root, payload, single)])
        values = []
        for seed in [11] if single else c["seeds"]:
            with np.load(
                study.ROOT / c["runs"][str(seed)] / "validation_predictions.npz", allow_pickle=False
            ) as z:
                values.append(z["prediction"][:32])
        errors["single" if single else "ensemble"] = float(
            np.max(np.abs(actual - np.mean(values, axis=0)))
        )
    if max(errors.values()) > 1e-5:
        raise ValueError("packaged raw-region inference parity failed")
    report = dict(
        status="PASS_NATIVE_RAW_REGION_SINGLE_AND_ENSEMBLE_REPLAY",
        bundle=str(root),
        manifest_sha256=native.lab_runtime.sha(root / "manifest.json"),
        native_parity_max_errors=errors,
        parameters_per_single=parameters,
        parameters_per_ensemble=parameters * 3,
        payload_bytes=sum(p.stat().st_size for p in root.iterdir()),
        quality_gate_pass=a["quality_gate_pass"],
        automatic_publication=False,
    )
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--assessment", required=True)
    p.add_argument("--verification", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    torch.set_num_threads(2)
    result = build(a.config, a.assessment, a.verification, a.out)
    study.write(Path(a.out).parent / "package_report.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
