"""One CPU first-run command for all 27 configurations in the unified local release."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from minimol.agent_rna import replay, sha

CASES = {
    "mrna-single": ("mrna", True),
    "mrna-ensemble": ("mrna", False),
    "stability-human-single": ("stability", True),
    "stability-human-ensemble": ("stability", False),
    "stability-mouse-single": ("stability", True),
    "stability-mouse-ensemble": ("stability", False),
}


def checked(root):
    root = Path(root).resolve()
    if (root / "unpacked.json").is_symlink():
        raise ValueError("unpack receipt symlink refused")
    m = json.loads((root / "unpacked.json").read_text())
    if m["schema"] != "minimol_unpacked_release_v2" or m["profiles"] != {
        "kit": 9,
        "cyp": 12,
        "mrna": 2,
        "stability": 4,
    }:
        raise ValueError("complete unified release receipt required")
    for name, digest in m["files"].items():
        rel = Path(name)
        p = root / rel
        if (
            rel.is_absolute()
            or ".." in rel.parts
            or not p.resolve().is_relative_to(root)
            or any(x.is_symlink() for x in [p, *p.parents] if x.is_relative_to(root))
            or sha(p) != digest
        ):
            raise ValueError("unpacked payload checksum/path mismatch")
    examples = json.loads((root / "examples/manifest.json").read_text())
    if examples["schema"] != "minimol_release_examples_v2" or len(examples["cases"]) != 6:
        raise ValueError("six checked new-RNA examples required")
    if {c["id"] for c in examples["cases"]} != set(CASES) or any(
        not isinstance(c["single"], bool) or (c["family"], c["single"]) != CASES[c["id"]]
        for c in examples["cases"]
    ):
        raise ValueError("fixed unique example cases required")
    for name, digest in examples["files"].items():
        if m["files"].get("examples/" + name) != digest:
            raise ValueError("examples/receipt binding mismatch")
    return root, m, examples


def run(directory, out):
    root, m, examples = checked(directory)
    out = Path(out).absolute()
    if out.resolve().is_relative_to(root) or root.is_relative_to(out.resolve()):
        raise ValueError("demo output must be separate from unpacked release")
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(
            str(Path(p).resolve()) for p in env["PYTHONPATH"].split(os.pathsep) if p
        )
    env.update(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2"
    )
    jobs = {}
    start = time.monotonic()

    def invoke(name, args):
        tick = time.monotonic()
        try:
            p = subprocess.run(
                [sys.executable, "-m", *args],
                cwd=out,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            (out / (name + ".stdout.log")).write_text(p.stdout)
            (out / (name + ".stderr.log")).write_text(p.stderr)
            return dict(
                status="PASS" if p.returncode == 0 else "FAIL",
                exit_code=p.returncode,
                seconds=time.monotonic() - tick,
            )
        except subprocess.TimeoutExpired:
            return dict(status="FAIL", error="TIMEOUT", seconds=time.monotonic() - tick)

    legacy = invoke(
        "legacy",
        [
            "minimol.quickstart",
            "run",
            "--kit",
            str(root / "kit"),
            "--cyp",
            str(root / "cyp"),
            "--out",
            str(out / "legacy"),
        ],
    )
    if legacy["status"] == "PASS":
        lr = json.loads((out / "legacy/report.json").read_text())
        if lr["status"] != "PASS" or len(lr["jobs"]) != 21:
            legacy["status"] = "FAIL"
        else:
            jobs.update({"legacy/" + k: v for k, v in lr["jobs"].items()})
    if legacy["status"] != "PASS":
        jobs["legacy_group"] = legacy
    for case in examples["cases"]:
        name = case["id"]
        if (
            name
            not in {
                "mrna-single",
                "mrna-ensemble",
                "stability-human-single",
                "stability-human-ensemble",
                "stability-mouse-single",
                "stability-mouse-ensemble",
            }
            or name in jobs
        ):
            raise ValueError("fixed unique example IDs required")
        module = (
            "minimol.mrna_runtime"
            if case["family"] == "mrna"
            else "minimol.rna_stability_inference"
        )
        input_path = "examples/" + case["input"]
        reference_path = "examples/" + case["reference"]
        if input_path not in m["files"] or reference_path not in m["files"]:
            raise ValueError("input/reference must be checked release files")
        args = [
            module,
            str(root / case["family"]),
            "--input",
            str(root / input_path),
            "--out",
            str(out / (name + ".json")),
        ]
        if case["single"]:
            args.append("--single")
        result = invoke(name, args)
        if result["status"] == "PASS":
            try:
                check = replay(out / (name + ".json"), root / reference_path)
                result.update(
                    status=check["status"],
                    rows=check["rows"],
                    max_abs_error=check["max_abs_error"],
                    exact_match=check["exact_match"],
                )
            except (OSError, ValueError) as error:
                result.update(status="FAIL", error=type(error).__name__)
        jobs[name] = result
    report = dict(
        schema="minimol_unified_release_demo_v2",
        status="PASS"
        if len(jobs) == 27 and all(v["status"] == "PASS" for v in jobs.values())
        else "FAIL",
        jobs=jobs,
        profiles=27,
        wall_seconds=time.monotonic() - start,
        device="cpu",
        threads=2,
        new_fits=0,
        test_targets_decoded=False,
        downloads=False,
        purpose="first-run native API/replay check, not biological quality or throughput benchmark",
        release_manifest_sha256=m["release_manifest_sha256"],
        files={str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()},
    )
    with (out / "report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    r = run(a.directory, a.out)
    print(json.dumps({k: v for k, v in r.items() if k not in {"jobs", "files"}}, indent=2))
    return 0 if r["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
