"""Inspect new RNA bundle contracts and check native prediction replay without targets."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect(bundle):
    root = Path(bundle)
    if root.is_symlink() or (root / "manifest.json").is_symlink():
        raise ValueError("bundle symlinks refused")
    m = json.loads((root / "manifest.json").read_text())
    expected = {
        "manifest.json",
        "normalization.json",
        "MODEL_CARD.md",
        "SOURCE_NOTICE.md",
        "LICENSE-WEIGHTS",
        "seed11.pt",
        "seed29.pt",
        "seed47.pt",
    }
    if {p.name for p in root.iterdir()} != expected or set(m["files"]) != expected - {
        "manifest.json"
    }:
        raise ValueError("exact inference-only bundle files required")
    for name, digest in m["files"].items():
        p = root / name
        if p.is_symlink() or not p.is_file() or sha(p) != digest:
            raise ValueError("RNA bundle integrity mismatch")
    if m["seeds"] != [11, 29, 47]:
        raise ValueError("fixed three-seed payload required")
    here = Path(__file__).parent
    if m["schema"] == "minimol_mrna_region_bundle_v1":
        family = "sugimoto_observed_region_mrl"
        context = dict(
            study="Sugimoto2022", cell="human_kidney_cancer", endpoint="reported_isoform_MRL"
        )
        if m["context"] != context or m["runtime_sha256"] != sha(here / "mrna_runtime.py"):
            raise ValueError("Sugimoto context/runtime mismatch")
        contexts = [context]
        context_schema = dict(const=context)
        units, max_rows = "source_reported_MRL", 50000
        runtime = {"mrna_runtime.py": sha(here / "mrna_runtime.py")}
        properties = {}
    elif m["schema"] == "minimol_rna_stability_bundle_v1":
        family = "saluki_aggregate_stability_pc1"
        contexts = ["saluki_human_pc1", "saluki_mouse_pc1"]
        paths = {
            "inference": "rna_stability_inference.py",
            "network": "rna_stability_runtime.py",
            "regions": "mrna_runtime.py",
            "numeric": "lab_runtime.py",
        }
        if m["contexts"] != contexts or m["runtime_sha256"] != {
            k: sha(here / v) for k, v in paths.items()
        }:
            raise ValueError("stability contexts/runtime mismatch")
        context_schema = dict(type="string", enum=contexts)
        units, max_rows = "species_specific_aggregate_stability_PC1", 512
        runtime = {v: sha(here / v) for v in paths.values()}
        properties = dict(
            splice=dict(type="array", maxItems=75000, items=dict(type="integer", enum=[0, 1]))
        )
    else:
        raise ValueError("unsupported RNA bundle schema")
    for key in ["utr5", "cds", "utr3"]:
        properties[key] = dict(
            type="string", pattern="^[ACGT]*$", maxLength=25000, minLength=1 if key == "cds" else 0
        )
    payload_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["context", "records"],
        "properties": dict(
            context=context_schema,
            records=dict(
                type="array",
                minItems=1,
                maxItems=max_rows,
                items=dict(
                    type="object",
                    additionalProperties=False,
                    required=list(properties),
                    properties=properties,
                ),
            ),
        ),
    }
    return dict(
        schema="minimol_agent_rna_bundle_v1",
        status="PASS",
        family=family,
        contexts=contexts,
        prediction_units=units,
        parameters_single=m["parameters_per_single"],
        parameters_fixed_ensemble=m["parameters_per_ensemble"],
        manifest_sha256=sha(root / "manifest.json"),
        payload_files=m["files"],
        runtime_sha256=runtime,
        input_json_schema=payload_schema,
        runtime_constraints=[
            "CDS length must be a positive multiple of three",
            "splice track, when required, must match concatenated regions; do not invent missing annotations",
        ],
        tensor_deserialization=False,
        numerical_targets_decoded=False,
        source_notice=str(root / "SOURCE_NOTICE.md"),
        model_card=str(root / "MODEL_CARD.md"),
        scope="bundle/input contract and byte consistency only; no new model quality assessment",
    )


def read_predictions(path):
    path = Path(path)
    if path.stat().st_size > 20_000_000:
        raise ValueError("oversized prediction JSON")
    value = json.loads(path.read_text())
    if not isinstance(value, list) or not 1 <= len(value) <= 50000:
        raise ValueError("nonempty bounded native prediction records required")
    for row in value:
        p = row.get("prediction") if isinstance(row, dict) else None
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
            raise ValueError("finite numeric native predictions required")
    return value


def replay(predictions, reference):
    actual, expected = read_predictions(predictions), read_predictions(reference)
    if len(actual) != len(expected):
        raise ValueError("prediction row count differs")
    if any(
        {k: v for k, v in a.items() if k != "prediction"}
        != {k: v for k, v in b.items() if k != "prediction"}
        for a, b in zip(actual, expected, strict=True)
    ):
        raise ValueError("prediction units/model metadata differs")
    error = max(
        abs(a["prediction"] - b["prediction"]) for a, b in zip(actual, expected, strict=True)
    )
    return dict(
        schema="minimol_agent_rna_replay_v1",
        status="PASS" if error <= 1e-6 else "FAIL",
        rows=len(actual),
        max_abs_error=error,
        absolute_tolerance=1e-6,
        exact_match=error == 0,
        prediction_sha256=sha(predictions),
        reference_sha256=sha(reference),
        numerical_targets_decoded=False,
        scope="native API prediction replay, not biological quality",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["inspect", "replay"])
    p.add_argument("--bundle")
    p.add_argument("--predictions")
    p.add_argument("--reference")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.exists() or out.is_symlink():
        p.error("preserve existing output")
    if a.action == "inspect":
        if not a.bundle:
            p.error("--bundle required")
        result = inspect(a.bundle)
    else:
        if not a.predictions or not a.reference:
            p.error("--predictions and --reference required")
        result = replay(a.predictions, a.reference)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
