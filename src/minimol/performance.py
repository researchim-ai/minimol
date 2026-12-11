"""Fresh-process CPU resource measurements for reviewed local inference profiles."""

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from minimol import quickstart


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def expand(payload, size):
    if not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= 4096:
        raise ValueError("batch size must be an integer in 1..4096")
    if isinstance(payload, list):
        if not payload:
            raise ValueError("nonempty illustrative input required")
        return [copy.deepcopy(payload[i % len(payload)]) for i in range(size)]
    if not isinstance(payload, dict):
        raise ValueError("supported list, RNA or CYP input required")
    keys = [k for k in ["sequences", "smiles"] if k in payload]
    if len(keys) != 1 or not isinstance(payload[keys[0]], list) or not payload[keys[0]]:
        raise ValueError("one nonempty sequence/SMILES list required")
    result = copy.deepcopy(payload)
    values = payload[keys[0]]
    result[keys[0]] = [values[i % len(values)] for i in range(size)]
    return result


def quantile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    lo = int(index)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (index - lo)


def measure(predict, payload, batch, *, repeats, warmup):
    inputs = expand(payload, batch)
    expected = None
    times, cpu_times = [], []
    for i in range(warmup + repeats):
        wall, cpu = time.perf_counter(), time.process_time()
        records = predict(inputs)
        seconds, cpu_seconds = time.perf_counter() - wall, time.process_time() - cpu
        # Hashing and serialization are deliberately outside the inference timer.
        if not isinstance(records, list) or len(records) != batch:
            raise ValueError("prediction row count differs from batch")
        current = digest(records)
        if expected is not None and current != expected:
            raise ValueError("same-batch predictions changed during measurement")
        expected = current
        if i >= warmup:
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("invalid elapsed time")
            times.append(seconds)
            cpu_times.append(cpu_seconds)
    median = statistics.median(times)
    return dict(
        batch_size=batch,
        input_sha256=digest(inputs),
        prediction_sha256=expected,
        samples_seconds=times,
        samples_cpu_seconds=cpu_times,
        median_seconds=median,
        p95_seconds=quantile(times, 0.95),
        rows_per_second_at_median=batch / median,
        timer_scope="full native predict call, including feature encoding and any per-call weight checks/loads; excludes output JSON/hash",
    )


def rss_bytes():
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform.startswith("linux"):
        return int(peak * 1024)
    if sys.platform == "darwin":
        return int(peak)
    raise ValueError("peak RSS measurement currently supports Linux and macOS")


def worker(job):
    if job["code_sha256"] != quickstart.sha(__file__):
        raise ValueError("benchmark code changed after protocol creation")
    bundle = Path(job["bundle"])
    manifest_file = bundle / ("kit_manifest.json" if job["backend"] == "kit" else "manifest.json")
    if (
        quickstart.sha(manifest_file) != job["manifest_sha256"]
        or digest(job["input"]) != job["input_sha256"]
    ):
        raise ValueError("pinned model/input changed")
    baseline_rss = rss_bytes()
    tick = time.perf_counter()
    import torch

    torch.set_num_threads(2)
    if job["backend"] == "kit":
        from minimol.runtime_v2 import load_profile

        model = load_profile(bundle, job["profile"])
        predict = model.predict
        parameters = model.report["parameters"]
    else:
        from minimol import cyp_runtime

        cyp_runtime.manifest(bundle)

        def predict(payload):
            return cyp_runtime.predict(bundle, payload, single=job["single"])

        parameters = 207217 if job["single"] else 621651
    load_seconds = time.perf_counter() - tick
    after_load = rss_bytes()
    measurements = [
        measure(predict, job["input"], n, repeats=job["repeats"], warmup=job["warmup"])
        for n in job["batch_sizes"]
    ]
    if torch.cuda.is_initialized():
        raise ValueError("CPU benchmark unexpectedly initialized CUDA")
    return dict(
        schema="minimol_cpu_profile_performance_v1",
        status="PASS",
        id=job["id"],
        active_parameters=parameters,
        worker_pid=os.getpid(),
        cpu_threads=torch.get_num_threads(),
        gpu_initialized=False,
        startup_import_and_profile_open_seconds=load_seconds,
        startup_scope="fresh Python worker; includes torch/runtime import and profile open/verification; filesystem cache not flushed",
        native_loading_scope="RNA/CYP native predict may recheck and reload weights per call; measured as shipped, no hidden persistent-model optimization",
        peak_rss_before_import_bytes=baseline_rss,
        peak_rss_after_open_bytes=after_load,
        peak_rss_total_bytes=rss_bytes(),
        memory_scope="whole worker process high-water RSS, including Python/framework/encoders; not tensor-only or per-batch allocation",
        measurements=measurements,
        stored_profile_payload_bytes=job["stored_profile_payload_bytes"],
        active_tensor_bytes=job["active_tensor_bytes"],
        environment=quickstart.doctor(),
    )


def jobs_for(kit=None, cyp=None):
    jobs = []
    if kit:
        root = Path(kit).resolve()
        inputs = quickstart.kit_inputs(root)
        m = json.loads((root / "kit_manifest.json").read_text())
        for entry in m["configurations"]:
            profile = entry["id"]
            directory = quickstart.local(root, entry["directory"])
            tensors = list(directory.glob("*.pt"))
            if profile.startswith("rna-") and entry["single"]:
                tensors = [directory / "seed11.pt"]
            jobs.append(
                dict(
                    id=profile,
                    backend="kit",
                    bundle=str(root),
                    profile=profile,
                    input=inputs[profile],
                    manifest_sha256=quickstart.sha(root / "kit_manifest.json"),
                    stored_profile_payload_bytes=sum(
                        p.stat().st_size for p in directory.iterdir() if p.is_file()
                    ),
                    active_tensor_bytes=sum(p.stat().st_size for p in tensors),
                )
            )
    if cyp:
        root = Path(cyp).resolve()
        m = json.loads((root / "manifest.json").read_text())
        if m["schema"] != "minimol_cyp_binary_bundle_v1":
            raise ValueError("reviewed CYP bundle required")
        for endpoint in m["endpoints"]:
            # File paths must be present in the pinned manifest, not caller-chosen paths.
            relative = endpoint + "/normalization.json"
            if relative not in m["files"]:
                raise ValueError("missing CYP normalization asset")
            directory = quickstart.local(root, endpoint)
            for single in [True, False]:
                seeds = [11] if single else [11, 29, 47]
                jobs.append(
                    dict(
                        id="cyp." + endpoint + (".single" if single else ".ensemble"),
                        backend="cyp",
                        bundle=str(root),
                        single=single,
                        input=dict(endpoint=endpoint, smiles=["CCO", "c1ccccc1"]),
                        manifest_sha256=quickstart.sha(root / "manifest.json"),
                        stored_profile_payload_bytes=sum(
                            p.stat().st_size for p in directory.iterdir() if p.is_file()
                        ),
                        active_tensor_bytes=sum(
                            (directory / f"seed{s}.pt").stat().st_size for s in seeds
                        ),
                    )
                )
    return jobs


def run(out, *, kit=None, cyp=None, profiles=None, repeats=10, warmup=2, batch_sizes=(1, 32)):
    if (
        not isinstance(repeats, int)
        or not 3 <= repeats <= 100
        or not isinstance(warmup, int)
        or not 1 <= warmup <= 10
    ):
        raise ValueError("repeats must be 3..100, warmup 1..10")
    if not batch_sizes or len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError("nonempty unique batch sizes required")
    for n in batch_sizes:
        expand([{}], n)
    jobs = jobs_for(kit, cyp)
    if profiles is not None:
        if len(set(profiles)) != len(profiles) or not set(profiles) <= {j["id"] for j in jobs}:
            raise ValueError("unique known profile IDs required")
        jobs = [j for j in jobs if j["id"] in profiles]
    if not jobs:
        raise ValueError("supply --kit and/or --cyp with requested profiles")
    root = Path(out).resolve()
    for supplied in [kit, cyp]:
        if supplied and (
            root.is_relative_to(Path(supplied).resolve())
            or Path(supplied).resolve().is_relative_to(root)
        ):
            raise ValueError("output must be separate from bundle directories")
    root.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        schema="minimol_cpu_performance_protocol_v1",
        code_sha256=quickstart.sha(__file__),
        cpu_threads=2,
        gpu=False,
        repeats=repeats,
        warmup=warmup,
        batch_sizes=list(batch_sizes),
        profile_ids=[j["id"] for j in jobs],
        input_purpose="repeated illustrative inputs; not unique-compound/sequence throughput or biological quality",
        inference_order="sequential fresh process per profile; fixed batch order; no automatic retries or winner selection",
    )
    quickstart.write(root / "protocol.json", protocol)
    results = []
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        NUMEXPR_NUM_THREADS="2",
    )
    for i, j in enumerate(jobs):
        j.update(
            repeats=repeats,
            warmup=warmup,
            batch_sizes=list(batch_sizes),
            code_sha256=protocol["code_sha256"],
            input_sha256=digest(j["input"]),
        )
        name = f"profile-{i:02d}"
        job_file = root / (name + ".job.json")
        result_file = root / (name + ".result.json")
        quickstart.write(job_file, j)
        try:
            p = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "minimol.performance",
                    "_worker",
                    "--job",
                    str(job_file),
                    "--out",
                    str(result_file),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            (root / (name + ".stderr.log")).write_text(p.stderr)
            if p.returncode != 0:
                raise RuntimeError("profile worker failed; see saved stderr")
            result = json.loads(result_file.read_text())
            if result["status"] != "PASS" or result["id"] != j["id"]:
                raise ValueError("worker result mismatch")
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            result = dict(id=j["id"], status="FAIL", error_type=type(error).__name__)
        results.append(result)
        print(j["id"] + " " + result["status"], file=sys.stderr, flush=True)
    report = dict(
        schema="minimol_cpu_performance_report_v1",
        status="PASS" if all(r["status"] == "PASS" for r in results) else "FAIL",
        results=results,
        platform=dict(
            system=platform.system(), machine=platform.machine(), logical_cpus=os.cpu_count()
        ),
        protocol_sha256=quickstart.sha(root / "protocol.json"),
        new_fits=0,
        labels_read=False,
        inference_scope="local CPU native API on repeated examples; no SOTA, cross-machine, cold-filesystem, independent-quality or calibrated tail-latency claim",
    )
    quickstart.write(root / "report.json", report)
    quickstart.write(
        root / "manifest.json",
        dict(files={p.name: quickstart.sha(p) for p in root.iterdir() if p.is_file()}),
    )
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    command = sub.add_parser("run")
    command.add_argument("--kit")
    command.add_argument("--cyp")
    command.add_argument("--profiles", nargs="+")
    command.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32])
    command.add_argument("--repeats", type=int, default=10)
    command.add_argument("--warmup", type=int, default=2)
    command.add_argument("--out", required=True)
    child = sub.add_parser("_worker", help=argparse.SUPPRESS)
    child.add_argument("--job", required=True)
    child.add_argument("--out", required=True)
    args = p.parse_args(argv)
    try:
        if args.command == "_worker":
            result = worker(json.loads(Path(args.job).read_text()))
            quickstart.write(Path(args.out), result)
        else:
            result = run(
                args.out,
                kit=args.kit,
                cyp=args.cyp,
                profiles=args.profiles,
                repeats=args.repeats,
                warmup=args.warmup,
                batch_sizes=args.batch_sizes,
            )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["status"] == "PASS" else 1
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
