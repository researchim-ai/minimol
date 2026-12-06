# Fixed research mixture inference

Manifest: configs/models/reg_dual_research_v1.json. Model: fixed mean of the
own3,703,733-parameter ensemble and published4,107,183-parameter Malinois,
total7,810,916parameters,5forward views. Includes Malinois itself; LOCAL_USE,
research only. No new raw data or weights are committed by this runtime.

The loader validates manifest schema/blend/accounting, optional manifestSHA,
component manifest/checkpointSHA, original published implementation hashes
before loading. load_ensemble also validates both own checkpoint hashes and
training metadata. Published loader uses its pinned canonical local path.
Execute from repository root; source artifacts must already be available.

```bash
PYTHONPATH=src .venv/bin/python scripts/predict_reg_dual.py \
  --input input.jsonl --out artifacts/dual_predictions.jsonl --device cuda:0
```

Input JSONL requires exactly string id and DNA sequence per row. Each sequence
must be1..200ACGTN, no truncation. Output has id and three rawlog2FC activities
K562/HepG2/SK-N-SH. Native actual-length masking and reporter construction are
preserved. Values are point predictions, not calibrated probabilities.
CLI forces FP32/noTF32. Existing outputs are preserved; atomic rename from
.partial only on successful complete inference, sidecar records SHA/units/
context/model size. Optional --manifest-sha256 pins the manifest itself.

Python API: minimol.reg_dual_runtime.load_dual(path, expected_sha256, device).
Use minimol.reg_ensemble_runtime.predict_sequences for batched DNA inference.
The Python loader does not modify global backend flags: caller must disable
cuDNN/matmulTF32 for parity with strict validation.

Fresh validation metrics are saved by scripts/run_reg_dual_full_v1.py in
artifacts/reg_dual_full_v1/teacher_validation.json, with per-row predictions,
all cell/stratum/choice metrics and paired locus bootstrap. This is reused
development validation. Separate fixed public-test benchmark is specified in
docs/Reg_Dual_Public_Benchmark_Protocol.md; no test-based mixture tuning.

## Verified public-test model record

configs/models/reg_dual_benchmarked_v1.json points to the same component
weights and fixed blend; it adds verified public-test evidence hashes. Use
--manifest configs/models/reg_dual_benchmarked_v1.json to load that record.
The default original manifest remains immutable and loads identical weights.
Evidence hashes describe reports; runtime checks weight and implementation
hashes, while benchmark receipt verification audits the evaluation evidence.
See docs/Reg_Dual_Full_Result.md for quality/cost/limitations. The mixture
wins the predeclared test errors/correlations, but absolute per-cell bias is
worse. No universal dominance or independent-holdout claim.
