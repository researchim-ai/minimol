"""Extended own-series registry and CPU molecule-panel/protein-ranking workflows."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from minimol import own_series as core

DEFAULT_ROOT = Path("artifacts/own_series_v2/package")
DEFAULT_REGISTRY = Path(__file__).resolve().parents[2] / "configs/models/own_series_v2.json"
EXTRAS = {
    "solv-single": ("solv", 381634),
    "solv-ensemble": ("solv", 1144902),
    "bbb-single": ("bbb", 1175491),
    "gb1-single": ("gb1", 19073),
    "gb1-ensemble": ("gb1", 57219),
}
SCHEMAS = {
    "solv": "minimol_solv_bundle_v1",
    "bbb": "minimol_b3db_bundle_v1",
    "gb1": "minimol_gb1_rank_bundle_v1",
}
BACKENDS = {"solv": "solv_inference.py", "bbb": "b3db_inference.py", "gb1": "gb1_rank_inference.py"}


def registry(root):
    path = Path(root) / "registry.json"
    r = json.loads((path if path.exists() else DEFAULT_REGISTRY).read_text())
    if r["schema"] != "minimol_own_series_registry_v2" or set(r["extras"]) != set(EXTRAS):
        raise ValueError("fixed extended own-series registry required")
    for name, (family, parameters) in EXTRAS.items():
        item = r["extras"][name]
        if (
            item["family"] != family
            or item["active_parameters"] != parameters
            or item["directory"] != "models/" + name
        ):
            raise ValueError("extended profile identity mismatch")
    return r


def native_contract(root, profile):
    r = registry(root)
    item = r["extras"][profile]
    folder = core.local(root, item["directory"])
    report = json.loads((folder / "report.json").read_text())
    family = item["family"]
    if report["schema"] != SCHEMAS[family] or report["parameters"] != item["active_parameters"]:
        raise ValueError("native endpoint/parameter contract mismatch")
    code = Path(__file__).parent
    if core.sha(code / BACKENDS[family]) != report["inference_code_sha256"]:
        raise ValueError("native backend changed")
    for relative, digest in report["code_pins"].items():
        rel = Path(relative)
        if rel.parts[:2] != ("src", "minimol") or ".." in rel.parts:
            raise ValueError("local native code pin required")
        if core.sha(code.joinpath(*rel.parts[2:])) != digest:
            raise ValueError("native numerical code changed")
    expected = (
        {"weights.pt", "normalization.npz"}
        if family == "bbb"
        else {m["file"] for m in report["members"]}
    )
    if family == "solv":
        expected.add("normalization.json")
    if set(report["files"]) != expected:
        raise ValueError("exact native tensor/normalization payload required")
    for name, digest in report["files"].items():
        if core.sha(core.local(folder, name)) != digest:
            raise ValueError("native tensor/normalization changed")
    if family != "bbb":
        seeds = [m["seed"] for m in report["members"]]
        if (
            seeds != ([11] if profile.endswith("single") else [11, 29, 47])
            or report["aggregation"] != "equal_value_mean"
        ):
            raise ValueError("fixed seed selection/aggregation required")
    return folder, report


def list_profiles(root=DEFAULT_ROOT):
    r = registry(root)
    base = core.list_profiles(Path(root) / "core")
    rows = base["profiles"]
    for name, item in r["extras"].items():
        folder = core.local(root, item["directory"])
        rows.append(
            dict(
                id=name,
                **item,
                bundle=str(folder),
                local_manifest_present=(folder / "report.json").is_file(),
            )
        )
    return dict(
        schema=r["schema"],
        families=6,
        task_contracts=12,
        inference_profiles=23,
        profiles=rows,
        carbon_required=False,
        note="BBB joint output covers probability and logBB; profiles/modes are not additional architectures; BBB remains an optional research screen",
    )


def inspect(root, profile):
    if profile not in EXTRAS:
        return core.inspect(Path(root) / "core", profile)
    folder, report = native_contract(root, profile)
    item = registry(root)["extras"][profile]
    schema = dict(
        type="array",
        minItems=1,
        maxItems=4096,
        items=dict(
            type="object",
            additionalProperties=False,
            required=["smiles"],
            properties=dict(smiles=dict(type="string", maxLength=8192)),
        ),
    )
    if item["family"] == "gb1":
        schema = dict(
            type="array",
            minItems=1,
            maxItems=4096,
            items=dict(
                type="object",
                additionalProperties=False,
                required=["amino_acids", "assay_id"],
                properties=dict(
                    amino_acids=dict(type="string", minLength=4, maxLength=4),
                    assay_id=dict(const="SPG1_STRSG_Wu_2016"),
                ),
            ),
        )
    return dict(
        profile_id=profile,
        bundle=str(folder),
        active_parameters=report["parameters"],
        native_report_sha256=core.sha(folder / "report.json"),
        input_json_schema=schema,
        units=item["units"],
        scientific_status=item["scientific_status"],
        limitations=item["limitations"],
        tensor_deserialization=False,
        carbon_required=False,
    )


def predict(root, profile, payload):
    if profile not in EXTRAS:
        return core.predict(Path(root) / "core", profile, payload)
    contract = inspect(root, profile)
    import torch

    from minimol.runtime import load_bundle

    torch.set_num_threads(2)
    model = load_bundle(contract["bundle"])
    return dict(
        schema="minimol_own_series_predictions_v2",
        profile_id=profile,
        active_parameters=contract["active_parameters"],
        predictions=model.predict(payload),
        native_report_sha256=contract["native_report_sha256"],
        research_only=True,
        carbon_required=False,
        input_payload_sha256=hashlib.sha256(
            json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
    )


def verify(root):
    root = Path(root).resolve()
    r = registry(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema"] != "minimol_own_series_package_v2":
        raise ValueError("extended package manifest required")
    actual = {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p != root / "manifest.json"
    }
    if actual != set(manifest["files"]):
        raise ValueError("unexpected/missing extended package files")
    for name, digest in manifest["files"].items():
        if core.sha(core.local(root, name)) != digest:
            raise ValueError("extended package checksum mismatch")
    core.verify(root / "core")
    for profile in r["extras"]:
        native_contract(root, profile)
    return dict(
        status="PASS",
        families=6,
        task_contracts=12,
        inference_profiles=23,
        files=len(actual),
        bytes=sum(core.local(root, name).stat().st_size for name in actual),
        tensor_deserialization=False,
        carbon_required=False,
        new_quality_assessment=False,
    )


def compare_rows(actual, expected):
    """All native fields, with numerical tolerance; preserve null/fallback and row order."""
    if len(actual) != len(expected) or not actual:
        raise ValueError("native row count differs")
    error = 0.0
    for a, b in zip(actual, expected, strict=True):
        if a.keys() != b.keys():
            raise ValueError("native field contract differs")
        for key, value in b.items():
            other = a[key]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if (
                    isinstance(other, bool)
                    or not isinstance(other, (int, float))
                    or not math.isfinite(other)
                    or not math.isfinite(value)
                ):
                    raise ValueError("finite native number required")
                error = max(error, abs(other - value))
            elif type(other) is not type(value) or other != value:
                raise ValueError("native metadata/fallback/order differs")
    if error > 1e-6:
        raise ValueError("native numerical replay differs")
    return error


def examples(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    verify(root)
    if out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError("examples must be separate from model package")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    source = core.sha(__file__)
    core.write(out / "status.json", dict(status="RUNNING"))
    jobs = {}
    try:
        for p in list_profiles(root)["profiles"]:
            name = p["id"]
            parent = root if name in EXTRAS else root / "core"
            payload = json.loads(core.local(parent, f"examples/{name}.input.json").read_text())
            expected = json.loads(core.local(parent, f"examples/{name}.reference.json").read_text())
            result = predict(root, name, payload)
            error = compare_rows(result["predictions"], expected)
            core.write(out / f"{name}.json", result)
            jobs[name] = dict(
                status="PASS", rows=len(result["predictions"]), max_abs_replay_error=error
            )
        if core.sha(__file__) != source:
            raise ValueError("extended source changed during inference")
        core.write(
            out / "report.json",
            dict(
                status="PASS",
                jobs=jobs,
                source_sha256=source,
                device="cpu",
                threads=2,
                model_fits=0,
                test_targets_decoded=False,
                carbon_required=False,
                independent_test=False,
                elapsed_seconds=time.monotonic() - start,
            ),
        )
        (out / "status.json").unlink()
        core.write(out / "status.json", dict(status="PASS"))
        core.write(
            out / "manifest.json",
            dict(files={p.name: core.sha(p) for p in out.iterdir() if p.is_file()}),
        )
    except Exception as error:
        (out / "status.json").unlink()
        core.write(
            out / "status.json",
            dict(status="FAILED", error_type=type(error).__name__, completed_profiles=list(jobs)),
        )
        raise
    return dict(status="PASS", profiles=len(jobs), report=str(out / "report.json"))


def panel(root, records, *, ensemble=False, include_bbb=False):
    if not isinstance(ensemble, bool) or not isinstance(include_bbb, bool):
        raise ValueError("explicit boolean panel modes required")
    if not isinstance(records, list) or not 1 <= len(records) <= 4096:
        raise ValueError("1..4096 panel records required")
    if any(
        not isinstance(r, dict)
        or set(r) != {"id", "smiles"}
        or not isinstance(r["id"], str)
        or not r["id"]
        or not isinstance(r["smiles"], str)
        for r in records
    ):
        raise ValueError("exact nonempty id and smiles fields required")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("unique panel IDs required")
    suffix = "ensemble" if ensemble else "single"
    profiles = ["solv-" + suffix] + [e + "-" + suffix for e in core.CYP_ENDPOINTS]
    if include_bbb:
        profiles.append("bbb-single")
    rows = [dict(id=r["id"], smiles=r["smiles"], properties={}) for r in records]
    for profile in profiles:
        payload = (
            [dict(smiles=r["smiles"]) for r in records]
            if profile in EXTRAS
            else dict(endpoint=profile.rsplit("-", 1)[0], smiles=[r["smiles"] for r in records])
        )
        result = predict(root, profile, payload)
        if len(result["predictions"]) != len(rows):
            raise ValueError("panel backend dropped rows")
        for row, prediction in zip(rows, result["predictions"], strict=True):
            row["properties"][profile] = prediction
    return dict(
        schema="minimol_molecule_panel_v1",
        records=rows,
        profiles=profiles,
        includes_unconfirmed_bbb_screen=include_bbb,
        automatic_ranking=False,
        scope="Independent endpoint estimates, not combined drug suitability or clinical risk; native invalid flags/fallback retained",
        carbon_required=False,
    )


def rank_variants(root, records, *, ensemble=False):
    if not isinstance(ensemble, bool):
        raise ValueError("explicit boolean ranking mode required")
    result = predict(root, "gb1-ensemble" if ensemble else "gb1-single", records)
    rows = [
        dict(input_index=i, input=r, **p)
        for i, (r, p) in enumerate(zip(records, result["predictions"], strict=True))
    ]
    if any(not math.isfinite(r["prediction"]) for r in rows):
        raise ValueError("finite GB1 predictions required")
    rows.sort(key=lambda r: (-r["prediction"], r["input_index"]))
    return dict(
        schema="minimol_gb1_ranking_v1",
        ranked=rows,
        profile_id=result["profile_id"],
        scope="Wu2016 GB1 four-site assay only; no other-protein, pathogenicity or calibrated uncertainty claim",
        carbon_required=False,
    )


def main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    # Preserve the frozen v1 interface when an explicit existing v1 package is selected.
    if "--root" in argv:
        root = Path(argv[argv.index("--root") + 1])
        path = root / "registry.json"
        if (
            path.is_file()
            and json.loads(path.read_text()).get("schema") == "minimol_own_series_registry_v1"
        ):
            return core.main(argv)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["list", "inspect", "verify", "predict", "examples", "panel", "rank-variants"]:
        cmd = sub.add_parser(name)
        cmd.add_argument("--root", default=str(DEFAULT_ROOT))
        if name in {"inspect", "predict"}:
            cmd.add_argument("profile")
        if name in {"predict", "panel", "rank-variants"}:
            cmd.add_argument("--input", required=True)
        if name in {"predict", "examples", "panel", "rank-variants"}:
            cmd.add_argument("--out", required=True)
        if name in {"panel", "rank-variants"}:
            cmd.add_argument("--ensemble", action="store_true")
        if name == "panel":
            cmd.add_argument("--include-bbb-screen", action="store_true")
    a = p.parse_args(argv)
    if a.command == "list":
        result = list_profiles(a.root)
    elif a.command == "verify":
        result = verify(a.root)
    elif a.command == "inspect":
        result = inspect(a.root, a.profile)
    elif a.command == "examples":
        result = examples(a.root, a.out)
    else:
        if Path(a.out).exists():
            raise ValueError("preserve existing output")
        payload = json.loads(Path(a.input).read_text())
        if a.command == "predict":
            result = predict(a.root, a.profile, payload)
        elif a.command == "panel":
            result = panel(a.root, payload, ensemble=a.ensemble, include_bbb=a.include_bbb_screen)
        else:
            result = rank_variants(a.root, payload, ensemble=a.ensemble)
        core.write(a.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
