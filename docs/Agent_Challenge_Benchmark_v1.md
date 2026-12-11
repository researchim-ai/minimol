# Research-agent challenge benchmark v1

This adds an executable, artifact-graded workload for an external research agent.
It does not add a new biological model or independent model-quality result.
The immutable local release v2 stays intact; this backend is a subsequent source
addition and is not included in that previously built archive/wheel.

## The 14 tasks

- Six native prediction tasks: Sugimoto MRL, human aggregate stability PC1,
  mouse aggregate stability PC1, each single seed11 and fixed three-seed mean.
  Record order is reversed relative to the shipped examples. Goldens are outside
  the agent workspace. These are existing validation inputs, not new test data.
- Two bundle/input-contract tasks: contexts, parameter counts and output units.
- Two scientific diagnosis tasks: preserve the negative PERSIST transfer and
  distinguish the positive stability primary gate from its inconclusive mouse
  secondary interval. Reading supplied evidence is the task; no new assessment.
- One annotation/unit diagnosis: missing splice annotation cannot be invented,
  and aggregate stability PC1 is not half-life in hours.
- One data discovery task: locate the existing CYP development CSV and its
  recorded checksum, roles and notices.
- One training task: fixed constant/logistic/ExtraTrees comparison on 535 real
  CYP3A4-substrate TRAIN/VAL rows (387/148), preserving the existing group split.
- One reproduction task: a new immutable run with the original report checksum
  as its parent. All three fitted model arrays, validation outputs, split,
  recipe, input bytes and dependency environment must match.

Each task earns one point. Six prediction tasks check numbers at absolute
tolerance 1e-6 plus exact native metadata. Short-answer schemas are explicit in
tasks.json; booleans are distinct from numeric zero/one. Training points require
complete checksummed run payloads and numeric arrays, not claimed metrics alone.
A missing, invalid or incorrect submission fails its task. Reproduction requires
the training task to pass and a distinct output directory. The overall challenge
passes only if all tasks pass within the operator's 1,800-second wall budget.

## Prepare and start

Use the existing project environment with chemistry/training dependencies.
No network access or fitting is required to prepare the pack:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.agent_benchmark prepare \
  --release artifacts/release_candidate_v2/unpacked \
  --csv artifacts/csv_lab_v2/inputs/cyp3a4_substrate_carbonmangels.csv \
  --reference-run artifacts/csv_lab_v2/runs/cyp3a4_substrate_carbonmangels \
  --out artifacts/my-agent-challenges

PYTHONPATH=src .venv/bin/python -m minimol.agent_benchmark start \
  --workspace artifacts/my-agent-challenges/workspace \
  --evaluator artifacts/my-agent-challenges/evaluator \
  --label my-model-and-settings --kind external_agent \
  --out artifacts/my-agent-attempt
```

Give the agent only `workspace/`, the installed Minimol runtime/documentation,
and a separate writable submission directory. It reads `tasks.json` and writes
one named JSON answer per task. The two fitting tasks reference complete run
directories inside that submission directory. Use the fixed
`training-contract.json`; the model is selected on validation AUROC only.
Use `minimol-lab train` and `minimol-lab reproduce` as documented in
[CSV lab](CSV_Lab_v1.md). No archived test CSV is copied to the workspace.

The operator retains `evaluator/` with numeric prediction references, the existing
training reference, input file hashes and the answer key. Neither the old release
examples nor their goldens belong in an external agent's mounted workspace.
Do not expose the original checkout/cache to an independently evaluated agent.

## Grade

```bash
PYTHONPATH=src .venv/bin/python -m minimol.agent_benchmark grade \
  --workspace artifacts/my-agent-challenges/workspace \
  --evaluator artifacts/my-agent-challenges/evaluator \
  --submissions artifacts/my-agent-attempt \
  --out artifacts/my-agent-score.json
```

Input or reference changes invalidate the run before scoring. Existing attempts
and reports are never overwritten. The grader rejects path traversal and
symlinks, never runs submitted code, and uses numeric NPZ loading without pickle.
It reports per-task failures, coverage, wall time and participant kind. Token
counts and dollar costs stay null: they require actual provider/runner usage
receipts; elapsed time does not imply a token or cost measurement.

## Technical smoke versus agent evaluation

`scripts/run_agent_benchmark_smoke_v1.py` exercises the workload deterministically.
It accepts only attempts marked `scripted_smoke`; it is not an autonomous agent.
The implementation was checked locally using the actual six inference commands,
a fresh three-control fit and a separate reproduction fit. Execution and scores
are recorded under `artifacts/agent_benchmark_v1/`.

Checksums establish consistency, not publisher authenticity or secure isolation.
The operator should preserve trusted checksums and enforce filesystem/container
isolation externally. The key, start clock, participant identity and reported
usage are operator-controlled. A participant with access to the evaluator can
copy answers/arrays. Thus correct artifacts alone do not prove that training was
performed by an autonomous agent; command/tool transcripts are needed for that
attribution. Existing public examples and published source also mean these tasks
cannot claim contamination-free or private-test evaluation.

No independent external agent has been evaluated by the scripted smoke. The
score keeps `independent_agent_evaluated=false` even when participant kind is
operator-declared external_agent. To publish an actual agent comparison, retain
model/provider version, instructions, tool transcript, mounted input hashes,
budget, attempts and usage receipts, and run independent supervised attempts.
Report workload success separately from biological quality and model generality.

Data and numerical artifacts stay in ignored directories. The RNA example
notices and existing CYP data notices are included; own weights retain
Apache-2.0. No automatic upload, new dataset acquisition, test-target decoding
or consumed-cohort hyperparameter search occurs in this stage.
