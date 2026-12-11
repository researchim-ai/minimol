# Minimol local release candidate: evidence and remaining work

Current technical packaging/resource update: [release preview, 7 December](Release_Preview_v1.md). Scientific limitations below remain in force.

A useful first release can be a compact, reproducible bio/molecule research kit
with exact task contracts, explicit source rights, agent-callable research tools
and honest model cards. It does not need an unsupported claim of beating every
large model. This candidate is prepared locally; it has not been published.

Completed evidence:

- Nine portable existing profiles across Solv, BBB, GB1 and RNA; six additional
  CYP endpoints with single/fixed-three inference. Profile count is not a count
  of newly invented architectures or independently won benchmarks.
- Eighteen fresh CYP neural fits, all six complete archived-test comparisons,
  controls, intervals, negative results, native bundle and own-weight bindings.
- Real clean dependency installation and 15 CLI probes with exact prediction
  parity; separate source/data restore and three new CPU reproduction fits.
- Git-free source snapshot and separately attributed data asset with checksums.
  Existing repository history is not repaired by making an export. Historical
  `:memory:.ses` still blocks claiming the original history is publication-clean.
  Use the reviewed Git-free export for a new publication checkout; do not blindly
  push the old repository history.

Scientific claims remain task-specific. RNA N50 has same-study reserved-test
MAE 0.51799 versus our reference 0.53356 (2.92% lower), while N25 is a tie.
Compact/reference training budgets differ (90/30 epochs). This is not a published
original-weight or independent-lab victory. CYP has four point improvements out
of six against matched ExtraTrees, no adjusted positive gains, and an adjusted
negative CYP2D6-inhibition result. The latter must remain visible.

Required before calling this a strongly validated broad release:

1. Obtain a genuinely independent measured cohort for one flagship task, review
   rights and overlap, and preregister the comparison before reading its labels.
   HepG2/T-cell RNA acquisition remains incomplete; do not claim new-cell transfer.
2. Have external users run install → predict → restore → train using the guide.
   Local isolation tests are complete; no external-user acceptance is claimed.
3. Evaluate an actual external research agent end-to-end on frozen tasks, scoring
   valid research artifacts, leakage avoidance, reproducibility, runtime and cost.
   Typed tool availability alone is not autonomous-agent performance evidence.
4. Check deployment on another supported platform and record cold inference time,
   peak memory and failure behavior with fixed workloads. Current clean proof is
   one Linux/Python/CPU combination.
5. Assemble a public release with task-scoped notices and evidence-backed claims.
   Public uploads and external messages remain separate explicit actions.

Executable next queue: `configs/research/bio_next_stage_v35.json`.
Registry: `configs/hub/model_series_v44.json`; own-weight policy v9.
No automatic CYP tuning against the consumed archived tests is authorized by
this plan. Use TRAIN-only validation/CV for new ideas, and a new cohort for their
confirmatory assessment. Preserve all prior runs and negative evidence.

## Ninety-second local demonstration

Show the data catalog and rights status; run a small Solv/RNA inference with the
existing kit; run one explicit CYP endpoint and show invalid-SMILES handling;
show the full six-endpoint benchmark including CYP2D6's loss; restore the public
CYP data and recompute the released metrics; show the clean-install and clean-copy
training receipts. Present the environment as a research tool with compact models,
not as a clinical decision system or universal biological oracle.

Draft public description: “Minimol is a reproducible research kit for compact
molecular and biological models: source-aware datasets, task-specific inference,
agent-callable experiments, and auditable benchmark evidence. Initial models
cover solubility, BBB endpoints, GB1, RNA translation and six CYP assays. Results
and limitations, including negative comparisons, ship alongside the weights.”
