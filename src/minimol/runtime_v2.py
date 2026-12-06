"""Unified reviewed Solv/BBB/GB1/RNA inference,with explicit kit profile selection."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from minimol import rna_castillo_inference as rna
from minimol import rna_castillo_storage as storage


@dataclass
class RNABundle:
    root: Path
    report: dict
    backend: object
    single: bool

    def predict(self, records):
        return self.backend.predict(self.root, records, single=self.single)


def load_bundle(bundle, *, single=False):
    if not isinstance(single, bool):
        raise ValueError("single must be an explicit boolean")
    root = Path(bundle).resolve()
    if not (root / "manifest.json").exists():
        if single:
            raise ValueError(
                "single override is only supported for RNA;use the fixed legacy single bundle"
            )
        from minimol.runtime import load_bundle as legacy

        return legacy(root)
    m = json.loads((root / "manifest.json").read_text())
    schema = m.get("schema")
    if schema == "minimol_rna_castillo_storage_bundle_v1":
        _, m, _ = storage.manifest(root)
        if m["recipe"] != "fp16" or m["validation_gate_status"] != "PASS":
            raise ValueError("only accepted FP16 storage is enabled in the unified runtime")
        backend = storage
        representation = "fp16_matrices_fp32_auxiliary"
    elif schema == "minimol_rna_castillo_portable_v1":
        if (
            m["runtime_sha256"] != rna.sha(rna.__file__)
            or set(m["files"]) != storage.q8.FILES
            or m["seeds"] != [11, 29, 47]
            or m["context"] != rna.CONTEXT
        ):
            raise ValueError("fixed native RNA identity required")
        for name, digest in m["files"].items():
            path = root / name
            p = path.resolve()
            if not p.is_relative_to(root) or path.is_symlink() or rna.sha(p) != digest:
                raise ValueError("RNA payload integrity mismatch")
        state = json.loads((root / "normalization.json").read_text())
        if (
            state["fit_split"] != "train"
            or not rna.np.isfinite([state["mean"], state["scale"]]).all()
            or state["scale"] <= 0
        ):
            raise ValueError("finite TRAIN-only normalization required")
        backend = rna
        representation = "float32"
    else:
        raise ValueError("reviewed native RNA manifest required;unknown schemas are not inferred")
    if m["single_parameters"] != 37153 or m["ensemble_parameters"] != 111459:
        raise ValueError("fixed RNA parameter counts required")
    report = dict(
        schema=schema,
        parameters=37153 if single else 111459,
        stored_parameters=111459,
        model_count=1 if single else 3,
        seeds=[11] if single else [11, 29, 47],
        context=rna.CONTEXT,
        units="ribosomes_per_mRNA",
        weight_storage=representation,
        compute_dtype="float32",
        scope="RNAHEK293T/eGFP/random-end only;storage variant has validation precision evidence,not new test metrics",
    )
    return RNABundle(root, report, backend, single)


def load_profile(kit, profile):
    root = Path(kit).resolve()
    m = json.loads((root / "kit_manifest.json").read_text())
    if m.get("schema") != "minimol_research_kit_v2":
        raise ValueError("version2 research kit required")
    entries = m["configurations"]
    if len({e["id"] for e in entries}) != len(entries):
        raise ValueError("unique kit profile IDs required")
    matches = [e for e in entries if e["id"] == profile]
    if len(matches) != 1:
        raise ValueError("unknown kit profile")
    e = matches[0]
    relative = Path(e["directory"])
    folder = (root / relative).resolve()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or relative.parts[:1] != ("models",)
        or not folder.is_relative_to(root / "models")
    ):
        raise ValueError("profile must reference a local kit model directory")
    name = e["manifest_file"]
    if name not in {"manifest.json", "report.json"} or not isinstance(e["single"], bool):
        raise ValueError("fixed profile metadata required")
    key = str(relative / name)
    if (
        m["files"].get(key) != e["bundle_manifest_sha256"]
        or rna.sha(folder / name) != e["bundle_manifest_sha256"]
    ):
        raise ValueError("profile/bundle identity mismatch")
    model = load_bundle(folder, single=e["single"])
    if model.report["parameters"] != e["parameters"]:
        raise ValueError("active parameter count mismatch")
    return model


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle_or_kit")
    p.add_argument("--profile", help="explicit profile ID in a version2 kit")
    p.add_argument("--single", action="store_true", help="standalone RNA only,fixed seed11")
    p.add_argument("--input", required=True)
    p.add_argument("--out")
    args = p.parse_args(argv)
    if args.profile and args.single:
        p.error("profile already fixes model selection;do not add --single")
    model = (
        load_profile(args.bundle_or_kit, args.profile)
        if args.profile
        else load_bundle(args.bundle_or_kit, single=args.single)
    )
    import torch

    torch.set_num_threads(2)
    result = dict(
        schema="minimol_portable_predictions_v2",
        profile=args.profile,
        parameters=model.report["parameters"],
        records=model.predict(json.loads(Path(args.input).read_text())),
    )
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        with Path(args.out).open("x") as stream:
            stream.write(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
