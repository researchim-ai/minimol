"""Inspect/use the small GFP rank prototype; no claim of general protein fluorescence."""

import argparse
import json
from pathlib import Path

from minimol.agent_rna import sha


def inspect(bundle):
    root = Path(bundle).resolve()
    m = json.loads((root / "bundle_manifest.json").read_text())
    if m["schema"] != "minimol_fluoro_bundle_v1":
        raise ValueError("verified fluorescence prototype bundle required")
    for name, digest in m["files"].items():
        if Path(name).name != name or (root / name).is_symlink() or sha(root / name) != digest:
            raise ValueError("fluorescence bundle payload changed")
    actual = {p.name for p in root.iterdir() if p.is_file()} - {"bundle_manifest.json"}
    if actual != set(m["files"]):
        raise ValueError("unexpected or missing fluorescence bundle files")
    model = json.loads((root / "model.json").read_text())
    if model["parameters"] != 85377 or model["runtime_sha256"] != sha(
        Path(__file__).with_name("fluoro_model.py")
    ):
        raise ValueError("frozen fluorescence native runtime/parameters required")
    return dict(
        status="PASS",
        parameters=85377,
        supported_assays=list(model["references"]),
        output_units="uncalibrated_relative_brightness_rank",
        quality=json.loads((root / "quality.json").read_text()),
        input_contract="list of exact assay_id/mutated_sequence records; same length as the selected original reference, canonical amino acids",
        cold_assay=model["cold_assay"],
        tensor_deserialization=False,
        carbon_required=False,
        independent_study=False,
        clinical_use=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["inspect", "predict"]:
        command = sub.add_parser(name)
        command.add_argument("--bundle", default="artifacts/fluoro_transfer_v1/run/bundle")
        if name == "predict":
            command.add_argument("--input", required=True)
            command.add_argument("--out", required=True)
    a = p.parse_args(argv)
    contract = inspect(a.bundle)
    if a.command == "inspect":
        result = contract
    else:
        from minimol.fluoro_model import predict

        if Path(a.out).exists():
            raise ValueError("preserve existing predictions")
        payload = json.loads(Path(a.input).read_text())
        result = dict(
            schema="minimol_fluoro_predictions_v1",
            predictions=predict(a.bundle, payload),
            parameters=85377,
            research_only=True,
            carbon_required=False,
            input_sha256=sha(a.input),
        )
        with Path(a.out).open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
