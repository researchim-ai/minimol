# CPU resource benchmark: shipped inference APIs

7 December 2026. `minimol-benchmark` measures the local models as they are shipped,
without training, label scoring, network access or GPU execution. All nine kit
profiles and twelve CYP single/ensemble modes passed on the development machine.

## Run the same protocol

```bash
minimol-benchmark run --kit /path/to/kit --cyp /path/to/cyp-bundle --batch-sizes 1 32 --repeats 10 --warmup 2 --out artifacts/cpu-benchmark
```

Supply either package or both. Optional `--profiles` selects exact profile IDs;
the protocol records the selected IDs, so a subset is not reported as the complete
portfolio. Output directories must be new and separate from model directories.
Without installation, use `PYTHONPATH=src .venv/bin/python -m minimol.performance`.

Each profile runs in a separate sequential Python subprocess. The worker disables
CUDA visibility and sets PyTorch, OpenMP, MKL/OpenBLAS/NumExpr thread counts to two.
It verifies bundle identity, opens the profile, runs two warmups per batch size,
then measures ten native prediction calls. Input and prediction hashes, every
wall/CPU-time sample, median, interpolated p95 and rows/s at the median are saved.
Repeated calls must reproduce exactly the same prediction hash and row count.

The shipped kit's own illustrative inputs are repeated to make each requested
batch; CYP uses ethanol and benzene. RNA batches repeat the existing 25/50-nt kit
examples. This is not unique-compound/sequence screening throughput. Every native
call still encodes its inputs; there is no prediction-cache optimization.

## What the timer and memory numbers mean

- Startup includes framework/runtime imports and profile opening/verification in
  a fresh worker. Disk caches are not flushed, so this is not cold-storage latency.
- Inference timing includes the entire native predict call, feature encoding,
  and any weight verification/reloading that API performs. Hashing and output JSON
  serialization are outside this timer. RNA/CYP may reload weights per call;
  these are API timings, not isolated neural-forward measurements.
- Peak RSS is the high-water resident memory of the whole worker process:
  Python, framework, encoders, temporary allocations and model. It is not the
  model tensor size or a per-batch allocation figure.
- Ten measurements support a descriptive local median. Their interpolated p95
  does not establish a reliable production tail-latency guarantee.
- Measurements are sequential on one machine, with no request concurrency,
  confidence interval, cross-machine normalization or competitor speed claim.

## Completed local run

Hardware: AMD Ryzen 9 9900X 12-Core Processor; Linux x86_64; Python 3.12.9.
Only two inference threads are requested per worker. The recorded package versions
are included in each worker result; CUDA was not initialized.

Selected descriptive medians for batch size 32:

- Solubility single: approximately 9.09 ms per batch.
- GB1 single: approximately 0.143 ms per batch on the repeated kit example.
- RNA FP32 single: approximately 2.34 ms per batch.
- RNA FP16-storage single: approximately 3.19 ms per batch.
- CYP3A4-inhibition single: approximately 11.96 ms per batch.

These are different tasks/workloads, not a ranking of architectures. FP16 storage
was smaller but did not make this RNA API faster in this run. Tiny parameter counts
also do not imply a tiny runtime: whole-process memory includes the dependencies.
No model quality, biological generalization or Carbon-X/Malinois superiority is
inferred from resource measurements.

Full evidence: `artifacts/cpu_performance_v1/native/report.json`, its protocol,
per-profile jobs/results and checksummed manifest. There are 21 profile modes and
42 profile/batch combinations, not 21 newly trained models. All measured
predictions were stable; no scientific train/validation/test labels were read.

For release readiness and the remaining independent-data/user/agent checks, see
[the release preview](Release_Preview_v1.md).
