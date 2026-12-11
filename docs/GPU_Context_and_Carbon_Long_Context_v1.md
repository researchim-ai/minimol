# GPU visibility and the Carbon-A long-context follow-up

## The GPU was hidden by the execution context

The restricted process saw NVIDIA PCI devices and the loaded kernel driver, but
not `/dev/nvidia0`, `/dev/nvidia1`, `/dev/nvidiactl` or `/dev/nvidia-uvm`.
Consequently both `nvidia-smi` and PyTorch failed there. The same interpreter in
host-capable execution saw both GPUs and working CUDA:

- GPU0: RTX 3090 Ti, 24 GiB, largely free before this job.
- GPU1: RTX 3090, 24 GiB, already occupied by another workload.
- Kernel driver 570.211.01, PyTorch 2.7.0+cu126, two CUDA devices.

This establishes an execution-context visibility problem, not a broken host
driver. No drivers, kernel modules, device permissions or services were changed.
All new GPU inference was restricted to GPU0; GPU1's workload was left alone.
The earlier statement that the host GPU was unavailable was incorrect. Historical
CPU receipts describe their actual restricted context and remain unchanged.

Read-only diagnostics now have a reusable command:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.gpu_diagnostics \
  --out artifacts/my-gpu-check.json
```

`DEVICE_NODES_NOT_VISIBLE` is distinct from a successful `READY` probe. A failure
in one process context is not evidence that the whole host needs driver repair.
Use a host-capable execution context for authorized GPU jobs. Diagnostics never
modify the system. Receipts for both contexts are in
`artifacts/gpu_visibility_07dec/restricted.json` and `host.json`.

## A full-sized context changes the short-window conclusion

The earlier yeast check supplied only 1,020 bases to Carbon-A. This follow-up
uses the model's documented 98,304-base context, while scoring exactly the same
biological cores. Eight nuclear chromosomes, the same source assembly and model
bytes, exact sequence alignment, strand order and six-mer coverage are preserved.
The short core begins at offset 48,642, divisible by six, so the token frame is
unchanged. No context is padded or replaced according to target outcomes.

The original threshold remains 0.5. No training, calibration, seed selection or
prompt changes occur. These annotations have already been assessed: this is a
post-assessment diagnostic, not new independent confirmation.

Carbon-A BF16 inference uses CUDA SDPA with memory-efficient attention backends;
quadratic math-attention fallback is disabled. GPU admission requires at least
12 GiB free; each long worker is capped at 420 seconds. Its eight-window run
took 16.61 seconds including model hashing/load, with 3.14 GB peak allocated
PyTorch GPU memory. These timings are this execution's observations, not a
hardware-normalized speed leaderboard or full-genome throughput measurement.

The directly useful comparison is:

- **Carbon-A, supported 98,304-base context:** interior-base F1 **1.00000**,
  Brier **0.00002572** on these eight cores.
- **Our frozen CDS ensemble, native 1,024-base inputs:** F1 **0.72648**,
  Brier **0.14591** over the exact same interior bases.

Each scored core is 1,020 bases with 129 bases excluded at either end: 762 bases
per strand, 12,192 correlated nucleotide labels overall. This is not 12,192
independent genomes or examples. Carbon-A's perfect score applies only to these
eight already-consumed portions of the public author's yeast example.

The control repeats short windows on the same GPU. Carbon-A's short-window F1
remained **0.48102**; mean absolute prediction change from the old CPU result was
0.0005513. Our exact 1,020-base control retained F1 **0.72144**, with mean change
about 1.04e-7. Thus the large Carbon-A improvement is associated with context,
not an effect that appears merely by moving the short input from CPU to CUDA.

An additional internal experiment fed 98,304 bases to our CNN, yielding F1
0.72654. That exceeds its public 1,024-base input contract and is **exploratory**;
it must not replace the native result or be advertised as supported inference.
The frozen model's native inputs are the appropriate comparison above.

## Reproduce and inspect

The stage is `artifacts/carbon_long_context_v1`. Keep it immutable. To prepare
a fresh instance:

```bash
PYTHONPATH=src .venv/bin/python scripts/benchmark_carbon_long_context_v1.py prepare \
  --short-root artifacts/carbon_yeast_diagnostic_v2/benchmark \
  --genome data/raw/carbon_yeast_eval_v1/GCF_000146045.2_R64_genomic.fna \
  --root artifacts/my-long-context-check
```

Run the `run` subcommand in host-capable execution with `CUDA_VISIBLE_DEVICES=0`,
`PYTHONPATH=src`, offline Hugging Face mode and a writable `HF_MODULES_CACHE`.
Use `--kind carbon_a --model /home/user/workspace/models/Carbon-A-1.2B` for the
native long-context head. The optional `--kind minimol` long-input experiment is
explicitly outside the public contract. Use
`scripts/benchmark_carbon_context_controls_v1.py` for our native 1,024-base
comparison and the same-GPU short-input controls. Run `assess` only after
prediction receipts exist. Existing stage outputs are never overwritten.

The input coordinates/code/model weights and prediction files are checksum-bound.
Results and a cached metric replay are in `artifacts/carbon_long_context_v1/`;
the aggregate receipt is `artifacts/gpu_long_context_07dec/execution_report.json`.

The next substantive comparison is full gene/exon decoding with the author's
pipeline, followed by broader organism/assembly tasks and matched adaptation.
Carbon-X was not rerun with a 98-kb prompt here; its previous forced-option
diagnostic is unchanged. No general Carbon/Minimol superiority is established.
Original releases, scientific models and numerical modules are unchanged.
