"""Dataset-free, relocatable inference for the exact four-site Wu2016 GB1 assay."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from minimol import research_gb1 as gb1
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def export(config_path, out):
    config = read_json(config_path)
    if config.get("schema") != "minimol_gb1_export_config_v1" or config["mode"] not in {"single", "ensemble"}:
        raise ValueError("pinned GB1 export config required")
    loaded = []
    for member in config["members"]:
        root = (WORKSPACE / member["path"]).resolve()
        if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
            raise ValueError("local trained artifacts required")
        if sha256_file(root / "report.json") != member["report_sha256"]:
            raise ValueError("source report changed")
        _, state, report = gb1.runtime(root)
        loaded.append((root, state, report))
    if [r["seed"] for _, _, r in loaded] != [11, 29, 47]:
        raise ValueError("all fixed source seeds required even for seed11 export")
    first = loaded[0][2]
    for _, state, r in loaded:
        if any(r[k] != first[k] for k in ["reference", "sites_zero_based", "protocol_sha256", "data_report_sha256"]):
            raise ValueError("mismatched assay/reference/protocol")
        if state != loaded[0][1]:
            raise ValueError("different TRAIN normalization")
    if len(first["sites_zero_based"]) != 4 or ''.join(first["reference"][j] for j in first["sites_zero_based"] ) != "VDGV":
        raise ValueError("reviewed GB1 reference/sites required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    members = []
    for root, _, r in loaded[:1] if config["mode"] == "single" else loaded:
        name = f"seed{r['seed']}.pt"
        shutil.copyfile(root / "model.pt", out / name)
        members.append(dict(file=name, seed=r["seed"], parameters=r["parameters"]))
    write_json(out / "normalization.json", loaded[0][1])
    result = dict(schema="minimol_gb1_bundle_v1", assay_id=gb1.ASSAY, reference=first["reference"],
                  sites_zero_based=first["sites_zero_based"], paper_sites_one_based=[39, 40, 41, 54],
                  members=members, parameters=sum(m["parameters"] for m in members),
                  runtime_code_sha256=sha256_file(gb1.__file__), inference_code_sha256=sha256_file(__file__),
                  protocol_sha256=first["protocol_sha256"], data_report_sha256=first["data_report_sha256"],
                  units="ProteinGym_DMS_score", aggregation="equal_value_mean", invalid_policy="reject unsupported input;no silent repair",
                  status="LOCAL_SINGLE_PROTEIN_RESEARCH_CANDIDATE", test_previously_consumed=True,
                  scope="one GB1 assay,four variable sites;not other proteins/Kd/probability/clinical effect",
                  uncertainty="seed disagreement only,not calibrated uncertainty",
                  runtime="installed pinned Minimol code,PyTorch,NumPy,pandas,SciPy,scikit-learn;dependencies not vendored",
                  wild_type="VDGV not in imported mutant training table;prediction not a measured WT score",
                  rights_review="LICENSES/ProteinGym_GB1_Release_Review_v1.md", automatic_publication=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", result)
    return result


def load(bundle):
    root = Path(bundle).resolve()
    r = read_json(root / "report.json")
    if r.get("schema") != "minimol_gb1_bundle_v1" or r["assay_id"] != gb1.ASSAY:
        raise ValueError("exact GB1 assay bundle required")
    if r["runtime_code_sha256"] != sha256_file(gb1.__file__) or r["inference_code_sha256"] != sha256_file(__file__):
        raise ValueError("frozen inference code changed")
    if r["aggregation"] != "equal_value_mean" or [m["seed"] for m in r["members"]] not in [[11], [11, 29, 47]]:
        raise ValueError("fixed seed11 single or full three-seed mean required")
    if (len(r["sites_zero_based"]) != 4 or len(set(r["sites_zero_based"])) != 4 or
            any(not isinstance(j, int) or not 0 <= j < len(r["reference"]) for j in r["sites_zero_based"]) or
            ''.join(r["reference"][j] for j in r["sites_zero_based"]) != "VDGV"):
        raise ValueError("valid reference/site coordinates required")
    expected = {f"seed{m['seed']}.pt" for m in r["members"]} | {"normalization.json"}
    if set(r["files"]) != expected:
        raise ValueError("inference-only payload required")
    for name, digest in r["files"].items():
        if (root / name).is_symlink() or sha256_file(root / name) != digest:
            raise ValueError("inference payload changed")
    state = read_json(root / "normalization.json")
    if state.get("fit_split") != "train" or not np.isfinite([state["mean"], state["scale"]]).all() or state["scale"] <= 0:
        raise ValueError("finite positive TRAIN normalization required")
    models = []
    for member in r["members"]:
        if member["file"] != f"seed{member['seed']}.pt":
            raise ValueError("local weight filename required")
        model = gb1.network().eval()
        model.load_state_dict(torch.load(root / member["file"], weights_only=True, map_location="cpu"))
        if sum(p.numel() for p in model.parameters()) != member["parameters"]:
            raise ValueError("parameter count changed")
        models.append(model)
    if sum(m["parameters"] for m in r["members"]) != r["parameters"]:
        raise ValueError("full parameter count changed")
    return r, models, state


def variants(records, report):
    if not isinstance(records, list) or not 1 <= len(records) <= 4096:
        raise ValueError("1..4096 records required")
    result = []
    for row in records:
        if not isinstance(row, dict) or row.get("assay_id") != gb1.ASSAY:
            raise ValueError("explicit matched GB1 assay required")
        if set(row) not in [{"assay_id", "amino_acids"}, {"assay_id", "sequence"}]:
            raise ValueError("exactly one amino_acids or sequence field required")
        if "amino_acids" in row:
            variant = row["amino_acids"]
        else:
            sequence = row["sequence"]
            if not isinstance(sequence, str) or len(sequence) != len(report["reference"]):
                raise ValueError("full reference-length sequence required")
            outside = set(range(len(sequence))) - set(report["sites_zero_based"])
            if any(sequence[j] != report["reference"][j] for j in outside):
                raise ValueError("only four reviewed variable positions supported")
            variant = ''.join(sequence[j] for j in report["sites_zero_based"])
        result.append(variant)
    gb1.codes(result)
    return result


def predict(bundle, records):
    report, models, state = load(bundle)
    values = variants(records, report)
    x = torch.from_numpy(gb1.features(values).toarray())
    predictions = np.array([gb1.infer(model, x, state) for model in models])
    return [dict(prediction=float(mean), assay_id=gb1.ASSAY, units="ProteinGym_DMS_score", model_count=len(models),
                 seed_disagreement_std=float(std) if len(models) > 1 else None,
                 uncertainty_kind="seed disagreement,not calibrated biological uncertainty" if len(models) > 1 else None,
                 wild_type_not_in_training=variant == "VDGV")
            for mean, std, variant in zip(predictions.mean(0), predictions.std(0), values, strict=True)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("export")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    for name in ["verify", "predict"]:
        p = commands.add_parser(name)
        p.add_argument("bundle")
        if name == "predict":
            p.add_argument("--input", required=True)
            p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if args.command == "export":
        result = export(args.config, args.out)
    elif args.command == "predict":
        result = dict(schema="minimol_gb1_predictions_v1", records=predict(args.bundle, read_json(args.input)))
        write_json(cache_destination(args.out, "artifacts"), result)
    else:
        report, _, _ = load(args.bundle)
        result = dict(status="VERIFIED", parameters=report["parameters"], records=predict(
            args.bundle, [dict(assay_id=gb1.ASSAY, amino_acids="VDGV")]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
