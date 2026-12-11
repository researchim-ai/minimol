"""Check dependencies and run illustrative CPU predictions from local reviewed bundles."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

DEPENDENCIES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "scikit-learn": "sklearn",
    "scipy": "scipy",
    "pydantic": "pydantic",
    "pyyaml": "yaml",
    "tqdm": "tqdm",
    "requests": "requests",
    "torch": "torch",
    "rdkit": "rdkit",
}
PROFILES = [
    "solv-single",
    "solv-ensemble",
    "bbb-single",
    "gb1-single",
    "gb1-ensemble",
    "rna-fp32-single",
    "rna-fp32-ensemble",
    "rna-fp16-single",
    "rna-fp16-ensemble",
]


def doctor():
    """Use package metadata only; do not load models, initialize CUDA or access the network."""
    packages = {}
    for name in DEPENDENCIES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    missing = [k for k, v in packages.items() if v is None]
    return dict(
        schema="minimol_environment_check_v1",
        status="PASS" if not missing and sys.version_info >= (3, 10) else "INCOMPLETE",
        python=platform.python_version(),
        platform=platform.system(),
        architecture=platform.machine(),
        packages=packages,
        missing=missing,
        check_scope="package metadata only; demo run checks actual imports and inference",
        downloads=False,
        cuda_initialized=False,
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local(root, name):
    rel = Path(name)
    target = root / rel
    if (
        rel.is_absolute()
        or ".." in rel.parts
        or not target.resolve().is_relative_to(root)
        or target.is_symlink()
        or any(p.is_symlink() for p in target.parents if p != root.parent)
    ):
        raise ValueError("bundle file must be local and not a symlink")
    return target


def kit_inputs(root):
    m = json.loads((root / "kit_manifest.json").read_text())
    entries = m["configurations"]
    if m["schema"] != "minimol_research_kit_v2" or sorted(e["id"] for e in entries) != sorted(
        PROFILES
    ):
        raise ValueError("reviewed nine-profile research kit required")
    for name, digest in m["files"].items():
        if sha(local(root, name)) != digest:
            raise ValueError("kit file checksum mismatch")
    inputs = {}
    for e in entries:
        name = e["input_example"]
        if name not in m["files"]:
            raise ValueError("input example must be checksummed")
        inputs[e["id"]] = json.loads(local(root, name).read_text())
    return inputs


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(out, *, kit=None, cyp=None):
    """Exercise every supplied profile on illustrative inputs; never fit or score test labels."""
    if kit is None and cyp is None:
        raise ValueError("supply --kit and/or --cyp with existing local weights")
    roots = {k: Path(v).resolve() for k, v in {"kit": kit, "cyp": cyp}.items() if v is not None}
    destination = Path(out).absolute()
    resolved = destination.resolve()
    if any(resolved.is_relative_to(p) or p.is_relative_to(resolved) for p in roots.values()):
        raise ValueError("output must be separate from input bundles")
    # mkdir is exclusive: never overwrite old run receipts, including incomplete runs.
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(
        schema="minimol_first_run_v1",
        status="RUNNING",
        environment=doctor(),
        device="cpu",
        purpose="illustrative API/inference check, not a scientific benchmark",
        model_fits=0,
        test_labels_read=False,
        jobs={},
        files={},
    )
    start = time.perf_counter()
    threads = None
    torch = None
    try:
        import torch

        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        jobs = []
        if "kit" in roots:
            from minimol.runtime_v2 import load_profile

            inputs = kit_inputs(roots["kit"])
            report["kit_manifest_sha256"] = sha(roots["kit"] / "kit_manifest.json")
            for profile in PROFILES:
                jobs.append(
                    (profile, lambda p=profile: load_profile(roots["kit"], p).predict(inputs[p]))
                )
        if "cyp" in roots:
            from minimol import cyp_inference, cyp_runtime

            cyp_runtime.manifest(roots["cyp"])
            report["cyp_manifest_sha256"] = sha(roots["cyp"] / "manifest.json")
            for endpoint in cyp_inference.ENDPOINTS:
                for single in [True, False]:
                    name = endpoint + ("-single" if single else "-ensemble")
                    jobs.append(
                        (
                            name,
                            lambda e=endpoint, s=single: cyp_runtime.predict(
                                roots["cyp"],
                                dict(endpoint=e, smiles=["CCO", "c1ccccc1", ""]),
                                single=s,
                            ),
                        )
                    )
        for name, predict in jobs:
            tick = time.perf_counter()
            try:
                records = predict()
                path = destination / (name + ".json")
                write(path, records)
                report["files"][path.name] = sha(path)
                report["jobs"][name] = dict(status="PASS", rows=len(records))
            except Exception as error:
                report["jobs"][name] = dict(status="FAIL", error_type=type(error).__name__)
            report["jobs"][name]["elapsed_seconds"] = time.perf_counter() - tick
        report["status"] = (
            "PASS"
            if jobs and all(j["status"] == "PASS" for j in report["jobs"].values())
            else "FAIL"
        )
    except Exception as error:
        report["status"] = "FAIL"
        report["error_type"] = type(error).__name__
    finally:
        if torch is not None and threads is not None:
            torch.set_num_threads(threads)
    report["elapsed_seconds"] = time.perf_counter() - start
    report["timing_scope"] = (
        "single-process demonstration; not a throughput or cross-model speed comparison"
    )
    write(destination / "report.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    demo = sub.add_parser("run")
    demo.add_argument("--kit")
    demo.add_argument("--cyp")
    demo.add_argument("--out", required=True)
    args = p.parse_args(argv)
    try:
        result = doctor() if args.command == "doctor" else run(args.out, kit=args.kit, cyp=args.cyp)
    except (OSError, ValueError) as error:
        p.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
