"""Own compact RNA/CYP series: metadata inspection, checked CPU inference and replay."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from minimol.agent_rna import inspect as inspect_rna
from minimol.agent_rna import sha

DEFAULT_REGISTRY = Path(__file__).resolve().parents[2] / "configs/models/own_series_v1.json"
DEFAULT_ROOT = Path("artifacts/own_series_v1/package")
CYP_ENDPOINTS = [
    "cyp2c9_substrate_carbonmangels",
    "cyp2c9_veith",
    "cyp2d6_substrate_carbonmangels",
    "cyp2d6_veith",
    "cyp3a4_substrate_carbonmangels",
    "cyp3a4_veith",
]


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def local(root, name):
    root = Path(root).resolve()
    rel = Path(name)
    path = root / rel
    if (
        not rel.parts
        or rel.is_absolute()
        or ".." in rel.parts
        or not path.resolve().is_relative_to(root)
    ):
        raise ValueError("local relative payload path required")
    if any(p.is_symlink() for p in [path, *path.parents] if p.is_relative_to(root)):
        raise ValueError("payload symlinks refused")
    return path


def registry(root=DEFAULT_ROOT):
    path = Path(root) / "registry.json"
    if not path.exists():
        path = DEFAULT_REGISTRY
    r = json.loads(path.read_text())
    if r["schema"] != "minimol_own_series_registry_v1" or set(r["families"]) != {
        "mrna",
        "stability",
        "cyp",
    }:
        raise ValueError("own RNA/CYP registry required")
    profiles = r["profiles"]
    expected = {
        f"{name}-{mode}"
        for name in ["mrna", "stability-human", "stability-mouse", *CYP_ENDPOINTS]
        for mode in ["single", "ensemble"]
    }
    if {p["id"] for p in profiles} != expected or len(profiles) != 18:
        raise ValueError("exact eighteen profiles required")
    for p in profiles:
        if not isinstance(p["single"], bool) or p["family"] not in r["families"]:
            raise ValueError("explicit native family/mode required")
    for profile in profiles:
        name = profile["id"]
        mode = name.rsplit("-", 1)[1]
        if profile["single"] != (mode == "single"):
            raise ValueError("profile mode does not match ID")
        base = name.rsplit("-", 1)[0]
        if base == "mrna":
            family, task, context = (
                "mrna",
                "rna-mrl-sugimoto",
                dict(
                    study="Sugimoto2022",
                    cell="human_kidney_cancer",
                    endpoint="reported_isoform_MRL",
                ),
            )
        elif base.startswith("stability-"):
            species = base.split("-", 1)[1]
            family, task, context = (
                "stability",
                "rna-stability-" + species,
                "saluki_" + species + "_pc1",
            )
        else:
            family, task, context = "cyp", base, base
        if (profile["family"], profile["task_id"], profile["context"]) != (family, task, context):
            raise ValueError("profile endpoint/context does not match ID")
    for name, count in [("mrna", 20633), ("stability", 24762), ("cyp", 207217)]:
        if (
            r["families"][name]["single_parameters"] != count
            or r["families"][name]["ensemble_parameters"] != count * 3
        ):
            raise ValueError("fixed family parameter counts required")
    return r


def selected(root, profile_id):
    r = registry(root)
    found = [p for p in r["profiles"] if p["id"] == profile_id]
    if len(found) != 1:
        raise ValueError("unknown own-series profile")
    return r, found[0]


def checked_family(root, family):
    r = registry(root)
    bundle = local(root, r["families"][family]["directory"])
    if family in {"mrna", "stability"}:
        result = inspect_rna(bundle)
        return bundle, result
    m = json.loads((bundle / "manifest.json").read_text())
    if (
        m["schema"] != "minimol_cyp_binary_bundle_v1"
        or m["endpoints"] != CYP_ENDPOINTS
        or m["seeds"] != [11, 29, 47]
    ):
        raise ValueError("six fixed CYP endpoints required")
    expected = {"LICENSE-WEIGHTS", "SOURCE_NOTICE.md", "MODEL_CARD.md"}
    for endpoint in CYP_ENDPOINTS:
        expected.add(endpoint + "/normalization.json")
        expected.update(endpoint + f"/seed{seed}.pt" for seed in [11, 29, 47])
    if (
        set(m["files"]) != expected
        or m["single_active_parameters"] != 207217
        or m["ensemble_active_parameters"] != 621651
    ):
        raise ValueError("CYP payload/parameter contract mismatch")
    for name, digest in m["files"].items():
        if sha(local(bundle, name)) != digest:
            raise ValueError("CYP payload changed")
    here = Path(__file__).parent
    if m["code_pins"] != dict(
        native=sha(here / "cyp_inference.py"), runtime=sha(here / "cyp_runtime.py")
    ):
        raise ValueError("CYP native runtime changed")
    return bundle, dict(
        status="PASS",
        family="cyp",
        parameters_single=207217,
        parameters_fixed_ensemble=621651,
        manifest_sha256=sha(bundle / "manifest.json"),
        tensor_deserialization=False,
        input_json_schema=dict(
            type="object",
            additionalProperties=False,
            required=["endpoint", "smiles"],
            properties=dict(
                endpoint=dict(enum=CYP_ENDPOINTS),
                smiles=dict(
                    type="array",
                    minItems=1,
                    maxItems=4096,
                    items=dict(type="string", maxLength=8192),
                ),
            ),
        ),
    )


def list_profiles(root=DEFAULT_ROOT):
    r = registry(root)
    rows = []
    for p in r["profiles"]:
        f = r["families"][p["family"]]
        bundle = local(root, f["directory"])
        rows.append(
            dict(
                **p,
                active_parameters=f["single_parameters" if p["single"] else "ensemble_parameters"],
                bundle=str(bundle),
                local_manifest_present=(bundle / "manifest.json").is_file(),
                units=f["units"],
                limitations=f["limitations"],
            )
        )
    return dict(
        schema=r["schema"],
        families=3,
        tasks=9,
        inference_profiles=18,
        profiles=rows,
        carbon_required=False,
        availability_scope="manifest presence only; inspect/verify check bytes",
    )


def inspect(root, profile_id):
    r, p = selected(root, profile_id)
    bundle, native = checked_family(root, p["family"])
    return dict(
        profile=p,
        bundle=str(bundle),
        native_contract=native,
        active_parameters=r["families"][p["family"]][
            "single_parameters" if p["single"] else "ensemble_parameters"
        ],
        model_count=1 if p["single"] else 3,
        weights_license="Apache-2.0",
        limitations=r["families"][p["family"]]["limitations"],
        carbon_required=False,
    )


def predict(root, profile_id, payload):
    contract = inspect(root, profile_id)
    p = contract["profile"]
    if p["family"] == "cyp":
        if not isinstance(payload, dict) or payload.get("endpoint") != p["context"]:
            raise ValueError("CYP endpoint must exactly match selected profile")
        from minimol.cyp_runtime import predict as native
    else:
        if not isinstance(payload, dict) or payload.get("context") != p["context"]:
            raise ValueError("RNA experimental/species context must exactly match selected profile")
        if p["family"] == "mrna":
            from minimol.mrna_runtime import predict as native
        else:
            from minimol.rna_stability_inference import predict as native
    records = native(contract["bundle"], payload, single=p["single"])
    return dict(
        schema="minimol_own_series_predictions_v1",
        profile_id=profile_id,
        task_id=p["task_id"],
        context=p["context"],
        active_parameters=contract["active_parameters"],
        model_count=contract["model_count"],
        predictions=records,
        manifest_sha256=contract["native_contract"]["manifest_sha256"],
        research_only=True,
        carbon_required=False,
        input_payload_sha256=hashlib.sha256(
            json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
    )


def verify(root):
    root = Path(root).resolve()
    m = json.loads(local(root, "manifest.json").read_text())
    if m["schema"] != "minimol_own_series_package_v1":
        raise ValueError("own-series package manifest required")
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} - {"manifest.json"}
    if actual != set(m["files"]):
        raise ValueError("unexpected or missing package files")
    for name, digest in m["files"].items():
        if sha(local(root, name)) != digest:
            raise ValueError("package checksum mismatch")
    r = registry(root)
    for name in r["families"]:
        checked_family(root, name)
    return dict(
        status="PASS",
        families=3,
        tasks=9,
        inference_profiles=18,
        files=len(m["files"]),
        bytes=sum(local(root, p).stat().st_size for p in m["files"]),
        stored_seed_models=24,
        stored_parameters=3866091,
        tensor_deserialization=False,
        carbon_required=False,
        scope="package/runtime consistency, not a new quality assessment",
    )


def replay(actual, expected):
    """Native row replay: numeric output tolerance, exact metadata/order including CYP fallback."""
    if len(actual) != len(expected) or not actual:
        raise ValueError("native prediction row count differs")
    largest = 0.0
    for a, b in zip(actual, expected, strict=True):
        key = "prediction" if "prediction" in b else "probability"
        if {k: v for k, v in a.items() if k != key} != {k: v for k, v in b.items() if k != key}:
            raise ValueError("native metadata/order differs")
        for row in [a, b]:
            if (
                isinstance(row.get(key), bool)
                or not isinstance(row.get(key), (int, float))
                or not math.isfinite(row[key])
            ):
                raise ValueError("finite native scalar required")
        largest = max(largest, abs(a[key] - b[key]))
    if largest > 1e-6:
        raise ValueError("native numerical replay mismatch")
    return largest


def examples(root, out):
    root = Path(root).resolve()
    verify(root)
    out = Path(out).resolve()
    if out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError("example output must be separate from bundle")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    executed_source_sha256 = sha(__file__)
    write(out / "status.json", dict(status="RUNNING"))
    jobs = {}
    try:
        for p in registry(root)["profiles"]:
            name = p["id"]
            payload = json.loads(local(root, f"examples/{name}.input.json").read_text())
            expected = json.loads(local(root, f"examples/{name}.reference.json").read_text())
            result = predict(root, name, payload)
            error = replay(result["predictions"], expected)
            write(out / f"{name}.json", result)
            jobs[name] = dict(
                status="PASS", rows=len(result["predictions"]), max_abs_replay_error=error
            )
        if sha(__file__) != executed_source_sha256:
            raise ValueError("series source changed during inference")
        write(
            out / "report.json",
            dict(
                status="PASS",
                jobs=jobs,
                device="cpu",
                threads=2,
                model_fits=0,
                test_targets_decoded=False,
                independent_test=False,
                carbon_required=False,
                source_sha256=executed_source_sha256,
                package_manifest_sha256=sha(root / "manifest.json"),
                elapsed_seconds=time.monotonic() - start,
                scope="Existing example API replay only; no new model quality evidence",
            ),
        )
        (out / "status.json").unlink()
        write(out / "status.json", dict(status="PASS"))
        write(
            out / "manifest.json",
            dict(files={p.name: sha(p) for p in out.iterdir() if p.is_file()}),
        )
    except Exception as error:
        (out / "status.json").unlink()
        write(
            out / "status.json",
            dict(status="FAILED", error_type=type(error).__name__, completed_profiles=list(jobs)),
        )
        raise
    return dict(status="PASS", profiles=len(jobs), report=str(out / "report.json"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["list", "verify", "inspect", "predict", "examples"]:
        cmd = sub.add_parser(name)
        cmd.add_argument("--root", default=str(DEFAULT_ROOT))
        if name in {"inspect", "predict"}:
            cmd.add_argument("profile")
        if name == "predict":
            cmd.add_argument("--input", required=True)
        if name in {"predict", "examples"}:
            cmd.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.command == "list":
        result = list_profiles(args.root)
    elif args.command == "verify":
        result = verify(args.root)
    elif args.command == "inspect":
        result = inspect(args.root, args.profile)
    elif args.command == "predict":
        if Path(args.out).exists():
            raise ValueError("preserve existing predictions")
        result = predict(args.root, args.profile, json.loads(Path(args.input).read_text()))
        write(args.out, result)
    else:
        result = examples(args.root, args.out)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
