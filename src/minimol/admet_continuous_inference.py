"""Relocatable direct-target continuous ADMET neural/Ridge/ExtraTrees bundles."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from minimol import research_admet_continuous as reg
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def export(config, out):
    config = read_json(config)
    if set(config) != {"schema", "kind", "sources"} or config["schema"] != "minimol_admet_continuous_export_v1":
        raise ValueError("strict pinned continuous ADMET export required")
    kind = config["kind"]
    if kind not in {"neural", "ridge", "extra_trees"}:
        raise ValueError("fixed neural/ridge/extra_trees bundle required")
    sources = []
    for member in config["sources"]:
        root = reg.artifact(member["run"])
        if sha256_file(root / "report.json") != member["report_sha256"]:
            raise ValueError("source report changed")
        sources.append(reg.load(root))
    if not sources or any(r[1]["protocol"] != sources[0][1]["protocol"] for r in sources):
        raise ValueError("common frozen protocol required")
    if kind == "neural":
        if any(s[2] is None for s in sources) or [s[1]["seed"] for s in sources] not in [[11], reg.SEEDS]:
            raise ValueError("fixed seed11 single or full three-seed ensemble required")
    elif len(sources) != 1 or sources[0][1]["schema"] != "minimol_admet_continuous_controls_v1":
        raise ValueError("one trained controls source required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    members = []
    if kind == "neural":
        for root, report, _ in sources:
            name = f"seed{report['seed']}.pt"
            shutil.copyfile(root / "weights.pt", out / name)
            members.append(dict(file=name, sha256=sha256_file(out / name), seed=report["seed"]))
        parameters = sum(r[1]["parameters"] for r in sources)
    else:
        with np.load(sources[0][0] / "controls.npz", allow_pickle=False) as data:
            keys = ["coefficient", "intercept"] if kind == "ridge" else [k for k in data.files if k.startswith("forest_")]
            np.savez(out / "weights.npz", **{k: data[k] for k in keys})
        members.append(dict(file="weights.npz", sha256=sha256_file(out / "weights.npz")))
        parameters = 2057 if kind == "ridge" else None
    result = dict(schema="minimol_admet_continuous_bundle_v1", kind=kind, members=members, parameters=parameters,
                  forest_nodes=sources[0][1].get("forest_nodes") if kind == "extra_trees" else None,
                  state=sources[0][1]["state"], endpoint=sources[0][1]["endpoint"],
                  code_sha256=sha256_file(__file__), network_code_sha256=sha256_file(reg.__file__), helper_code_sha256=sha256_file(reg.shared.__file__),
                  source_report_pins=config["sources"], reference_molecules_or_labels_included=False,
                  aggregation="equal_value_mean", invalid_smiles="fixed_train_median",
                  rights="LOCAL_USE; no publication permission", runtime_dependencies="installed Minimol+chem extra; package size excludes runtime")
    write_json(out / "report.json", result)
    return result


def load(bundle):
    root = Path(bundle).resolve()
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_admet_continuous_bundle_v1" or report["kind"] not in {"neural", "ridge", "extra_trees"}:
        raise ValueError("continuous ADMET inference bundle required")
    if report["code_sha256"] != sha256_file(__file__) or report["network_code_sha256"] != sha256_file(reg.__file__) or report["helper_code_sha256"] != sha256_file(reg.shared.__file__):
        raise ValueError("frozen bundle runtime changed")
    if not report["members"]:
        raise ValueError("nonempty bundle required")
    if report["kind"] == "neural" and [m["seed"] for m in report["members"]] not in [[11], reg.SEEDS]:
        raise ValueError("predeclared neural members required")
    for member in report["members"]:
        file = root / member["file"]
        if Path(member["file"]).name != member["file"] or file.is_symlink() or sha256_file(file) != member["sha256"]:
            raise ValueError("bundle weight path or hash changed")
    return root, report


def predict(bundle, records):
    root, report = load(bundle)
    if not records or len(records) > 4096 or any(set(row) != {"smiles"} for row in records):
        raise ValueError("1..4096 records with only smiles required")
    x, valid = reg.features([r["smiles"] for r in records])
    nx, state = reg.normalize(x, report["state"]), report["state"]
    if report["kind"] == "neural":
        predictions = []
        for member in report["members"]:
            model = reg.Network().eval()
            model.load_state_dict(torch.load(root / member["file"], map_location="cpu", weights_only=True))
            with torch.no_grad():
                predictions.append(reg.decode(model(torch.from_numpy(nx)).numpy(), state))
        values = np.mean(predictions, axis=0)
    else:
        with np.load(root / report["members"][0]["file"], allow_pickle=False) as data:
            if report["kind"] == "ridge":
                if set(data.files) != {"coefficient", "intercept"}:
                    raise ValueError("only Ridge coefficients permitted")
                residual = nx @ data["coefficient"] + data["intercept"][0]
            else:
                if set(data.files) != {"forest_left", "forest_right", "forest_feature", "forest_threshold", "forest_value", "forest_roots"}:
                    raise ValueError("only numeric tree arrays permitted")
                residual = reg.shared.forest_predict(data, nx)
            values = reg.decode(residual, state)
    values[~valid] = state["train_median"]
    return [dict(value=float(v), valid_structure=bool(ok), fallback=None if ok else "fixed_train_median",
                 endpoint=report["endpoint"]) for v, ok in zip(values, valid, strict=True)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("export")
    build.add_argument("config")
    build.add_argument("--out", required=True)
    check = commands.add_parser("verify")
    check.add_argument("bundle")
    args = parser.parse_args(argv)
    if args.command == "export":
        result = export(args.config, args.out)
    else:
        _, report = load(args.bundle)
        result = dict(status="PASS", kind=report["kind"], parameters=report["parameters"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
