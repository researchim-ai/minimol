"""Installed-package inference for reviewed bundles; no checkout or training-data paths."""

import argparse
import importlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import rdBase

import minimol
from minimol.tracking import sha256_file

BACKENDS = {
    "minimol_solv_bundle_v1": "minimol.solv_inference",
    "minimol_b3db_bundle_v1": "minimol.b3db_inference",
    "minimol_gb1_rank_bundle_v1": "minimol.gb1_rank_inference",
}


def code_file(relative):
    path = Path(relative)
    if path.parts[:2] != ("src", "minimol") or '..' in path.parts or path.suffix != '.py':
        raise ValueError("only pinned Minimol Python modules supported")
    root = Path(minimol.__file__).resolve().parent
    result = root.joinpath(*path.parts[2:]).resolve()
    if not result.is_relative_to(root):
        raise ValueError("code pin escapes installed package")
    return result


@dataclass
class Bundle:
    report: dict
    models: list
    state: dict | None
    backend: object

    def predict(self, records):
        r, native = self.report, self.backend
        if r["schema"] == "minimol_gb1_rank_bundle_v1":
            variants = native.legacy.variants(records, r)
            codes = torch.from_numpy(native.gb1.codes(variants))
            values = np.array([native.rank.infer(model, codes) for model in self.models])
            return [dict(prediction=float(mean), assay_id=native.gb1.ASSAY, units="ProteinGym_DMS_score",
                model_count=len(self.models), seed_disagreement_std=float(std) if len(self.models)>1 else None,
                uncertainty_kind="seed disagreement,not calibrated uncertainty" if len(self.models)>1 else None,
                wild_type_not_in_training=v == "VDGV")
                for mean, std, v in zip(values.mean(0), values.std(0), variants, strict=True)]
        if not isinstance(records, list) or not 1 <= len(records) <= 4096 or any(not isinstance(x, dict) or set(x) != {"smiles"} for x in records):
            raise ValueError("1..4096 records with only smiles required")
        is_solv = r["schema"] == "minimol_solv_bundle_v1"
        result, indices, smiles = [], [], []
        for i, row in enumerate(records):
            value = row["smiles"]
            with rdBase.BlockLogs():
                info = native.structure(value) if isinstance(value, str) and 1 <= len(value) <= 8192 else None
            reason = "invalid_structure" if info is None else "over_atom_bound" if info[3] > r["max_atoms"] else None
            if is_solv:
                result.append(dict(value=self.state["train_median"], units=r["units"], valid_structure=reason is None,
                                   fallback="fixed_train_median" if reason else None, reason=reason))
            else:
                result.append(dict(probability=None, logbb=None, valid_structure=reason is None, reason=reason))
            if reason is None:
                indices.append(i)
                smiles.append(info[0])
        if indices:
            x, graphs = native.representation(smiles, graphs=r["family"] == "stereo_dmpnn")
            if is_solv:
                x = native.normalize(x, self.state)
                values = np.mean([native.prediction(model, x, graphs, "cpu", self.state) for model in self.models], axis=0)
                for i, value in zip(indices, values, strict=True):
                    result[i]["value"] = float(value)
            else:
                x[:, 2048:] = np.clip((x[:, 2048:] - self.state["descriptor_mean"]) / self.state["descriptor_scale"], -10, 10)
                values = native.numerical_predict(self.models[0], x, graphs, "cpu", float(self.state["regression_mean"]),
                                                   float(self.state["regression_scale"]))
                for i, value in zip(indices, values, strict=True):
                    result[i].update(probability=float(value[0]), logbb=float(value[1]))
        return result


def load_bundle(bundle):
    root = Path(bundle).resolve()
    report = json.loads((root / "report.json").read_text())
    schema = report.get("schema")
    if schema not in BACKENDS:
        raise ValueError("reviewed Solv/B3DB/GB1 rank bundle required")
    native = importlib.import_module(BACKENDS[schema])
    if report["inference_code_sha256"] != sha256_file(native.__file__):
        raise ValueError("frozen backend source changed")
    for path, digest in report["code_pins"].items():
        if sha256_file(code_file(path)) != digest:
            raise ValueError("installed numerical code pin changed")
    if schema == "minimol_b3db_bundle_v1":
        expected = {"weights.pt", "normalization.npz"}
        members = [dict(file="weights.pt", parameters=report["parameters"])]
    else:
        members = report["members"]
        if report["aggregation"] != "equal_value_mean" or [m["seed"] for m in members] not in [[11], [11,29,47]]:
            raise ValueError("fixed seed11 single or full three-seed mean required")
        if any(m["file"] != f"seed{m['seed']}.pt" for m in members):
            raise ValueError("fixed tensor filenames required")
        expected = {m["file"] for m in members}
        if schema == "minimol_solv_bundle_v1":
            expected.add("normalization.json")
    if set(report["files"]) != expected:
        raise ValueError("inference-only payload required")
    for name, digest in report["files"].items():
        path = root / name
        if Path(name).name != name or path.is_symlink() or sha256_file(path) != digest:
            raise ValueError("tensor/normalization payload changed")
    state, models = None, []
    if schema == "minimol_solv_bundle_v1":
        state = json.loads((root / "normalization.json").read_text())
        if (len(state["descriptor_mean"]) != 8 or len(state["descriptor_scale"]) != 8 or
            min(state["descriptor_scale"]) <= 0 or state["target_scale"] <= 0 or
            not np.isfinite(state["descriptor_mean"] + state["descriptor_scale"] +
                            [state["target_mean"],state["target_scale"],state["train_median"]]).all()):
            raise ValueError("finite positive TRAIN normalization required")
    elif schema == "minimol_b3db_bundle_v1":
        with np.load(root / "normalization.npz", allow_pickle=False) as arrays:
            state = {k: arrays[k] for k in arrays.files}
        if any(not np.isfinite(v).all() for v in state.values()) or (state["descriptor_scale"] <= 0).any():
            raise ValueError("invalid normalization")
    else:
        sites = report["sites_zero_based"]
        if (report["assay_id"] != native.gb1.ASSAY or len(sites) != 4 or len(set(sites)) != 4 or
            any(not isinstance(j,int) or not 0 <= j < len(report["reference"]) for j in sites) or
            ''.join(report["reference"][j] for j in sites) != "VDGV"):
            raise ValueError("exact GB1 assay/reference required")
    for member in members:
        if schema == "minimol_solv_bundle_v1":
            model = native.Solv(report["family"], report["size"])
        elif schema == "minimol_b3db_bundle_v1":
            model = native.Model(report["family"], report["size"])
        else:
            model = native.rank.RankNet(report["recipe"])
        model.load_state_dict(torch.load(root / member["file"], weights_only=True, map_location="cpu"))
        model.eval()
        if sum(p.numel() for p in model.parameters()) != member["parameters"]:
            raise ValueError("parameter count mismatch")
        models.append(model)
    if sum(m["parameters"] for m in members) != report["parameters"]:
        raise ValueError("total parameter count mismatch")
    return Bundle(report, models, state, native)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    parser.add_argument("--input", required=True, help="JSON list of input records")
    parser.add_argument("--out", help="New JSON output file;stdout if omitted")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    model = load_bundle(args.bundle)
    result = dict(schema="minimol_portable_predictions_v1", records=model.predict(json.loads(Path(args.input).read_text())))
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.out:
        with Path(args.out).open('x') as handle:
            handle.write(payload)
    else:
        print(payload, end='')


if __name__ == "__main__":
    main()
