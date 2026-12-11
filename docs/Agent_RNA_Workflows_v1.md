# Agent workflows for the new RNA models

7 December 2026. The typed research interface now includes the Sugimoto observed-region
MRL and two-species Saluki stability families. An external agent can discover source
paths and recorded terms, verify bytes, inspect the model's input schema, run native
predictions and retain execution/replay receipts in a resumable session.

This adds **16 operations**, bringing the interface to **295**. Operation count is
not a count of trained models, completed research questions or scientific wins.
No actor, REINFORCE component or specific LLM provider is required.

## Discover data and model contracts

The new dataset operations write structured `data.json` artifacts:

- `dataset.index` and `dataset.available`: all 58 source/task entries, or entries with
  actual local data files. Metadata receipts alone do not count as data.
- `dataset.show`: explicit local paths, pinned download URLs, hashes and recorded
  license/attribution. Source terms are already stored; no interactive review step.
- `dataset.verify`: check the listed files against their recorded hashes. Missing,
  changed, unpinned or metadata-only data produce `INCOMPLETE` and a failing exit code.
- `dataset.fetch`: retrieve one explicit asset key with SHA256/size checks, or reuse
  an exact cached file. It does not choose training sources or decode targets.

`rna.native.inspect` checks either supported RNA bundle and writes `model.json`:
fixed contexts, units, declared parameter counts, payload/runtime hashes and a
JSON Schema for the input request. Inspection uses only the standard library and
never deserializes tensors. Counts are read from the checked publisher manifest,
not measured by loading a neural network. Hash consistency is not publisher authentication.

Runtime constraints supplement JSON Schema: a positive complete-codon CDS and,
for stability, a real binary splice track matching concatenated UTR5/CDS/UTR3.
Do not silently invent missing splice annotations or change the experiment context.

## Native inference and replay

Four operations expose the existing frozen APIs:

- `rna.mrna.single.predict` / `rna.mrna.ensemble.predict`.
- `rna.stability.single.predict` / `rna.stability.ensemble.predict`.

They take `bundle` and `input` paths and write `predictions.json`. Stability chooses
human or mouse through the explicit input context, giving four species/mode cases.
Together with two Sugimoto modes, the completed workflow checks six cases.
Single always means the predeclared seed11; it is not selected by test quality.

`rna.native.replay` compares native prediction JSON with an explicitly supplied
golden **prediction** file. It checks row count, finite numbers, units and model
metadata, then applies a fixed absolute tolerance of 1e-6. Mismatch produces a
failed process and a `replay.json` result. This checks API reproduction, not
biological accuracy; golden predictions are not experimental targets.

Example request:

```json
{
  "operation": "rna.stability.ensemble.predict",
  "parameters": {
    "bundle": "artifacts/rna_multitask_v1/package/bundle",
    "input": "artifacts/rna_multitask_v1/package/input0.json"
  },
  "wall_seconds": 30
}
```

Save it as `request.json`, then use `minimol-research plan/run request.json --out ...`.
Planning does not create a run or execute a model. Runs need a new artifact path.
All inputs must exist in the runner's allowed local cache; this is a repository
workflow, not a hosted model service.

## Prepare and train through the same interface

The existing frozen scientific CLIs are also registered:

- `rna.mrna.data.prepare`, `rna.mrna.controls`, `rna.mrna.train`.
- `rna.stability.data.prepare`, `rna.stability.train`.

The MRL route uses the pinned Sugimoto protocol, TRAIN/VAL and a requested fixed
seed. The stability route uses the pinned two-species protocol and a prepared
data directory passed as `run`; its nine bounded fits retain the development gate.
The stability operation accepts a runner budget over 300 seconds, up to the existing
1,800-second runner ceiling. CPU uses two threads. A larger wall budget does not
change the frozen per-fit cap, epochs, sources, seeds or test access policy.

```json
{
  "operation": "rna.stability.train",
  "parameters": {
    "config": "configs/research/rna_stability_v1.json",
    "run": "artifacts/rna_multitask_v1/prepared"
  },
  "wall_seconds": 1500
}
```

Use the existing ready models for inference. Repeating fits is for explicit recipe
reproduction, not automatic HPO. The new routes do not expose test assessment.
Older historical research operations and ordinary Python development remain
available; the runner is not a security sandbox or a universal label-access barrier.

## Ready session plans

Source-checkout examples:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research_sessions create \
  configs/research/session_rna_stability_native_v1.json --out artifacts/my-stability-session
PYTHONPATH=src .venv/bin/python -m minimol.research_sessions run artifacts/my-stability-session
PYTHONPATH=src .venv/bin/python -m minimol.research_sessions resume artifacts/my-stability-session
```

`session_rna_stability_native_v1.json` has 16 jobs: catalog/availability, human cached
fetch and verification, mouse verification, bundle inspection, four inference cases
and four prediction replays. `session_mrna_native_v1.json` has 7 jobs covering source
verification, model inspection, two inference modes and two replays. Predicted files
are bound directly into dependent replay jobs; paths are not guessed from stdout.

These plans reference the development cache. Obtain the actual model packages,
source files and annotated input/golden prediction examples, or substitute your
own supported paths before creating a session. The files are not included in Git.
These plans do not automatically download all catalog data or train a new model.
Changing a plan after session creation is rejected; create a new session instead.

The default dataset index is an explicit **implicit input** of the five dataset
tools. Sessions pin its bytes at creation even when a request only names a source
ID. Changes to paths, conditions or hashes stop execution rather than silently
changing the experiment. Source code and literal input files are also pinned.

## Completed checks and limits

- Two real scripted source-checkout sessions: **23/23 jobs succeeded**. All six
  native prediction replays matched exactly. Repeated `resume` kept one attempt
  per completed job. Fetch used an exact cached file; no new network transfer.
- One typed MRL training reproduction: 30 epochs, selected epoch 20, all parameter
  tensors and all 1,450 VAL predictions matched the original seed11 exactly. Even
  the checkpoint file SHA256 matched. It used TRAIN/VAL only, took about 8.5 seconds
  including runner startup, and added no new quality result or selected recipe.
- A newly installed wheel, outside the checkout: **20 CLI checks**, including five
  data actions, two bundle inspections, six native modes, six prediction replays
  and one correctly rejected missing-data verification. Original checkout/data
  opens were blocked. Only a 64,463-byte PERSIST file was copied for byte verification;
  model inference needed no source tables or target decoding.
- Installed adapters reused the prior clean CPU dependency environment. This was
  not a new dependency-resolution test. The complete installed typed session runner
  was not exercised; source-checkout sessions and installed module adapters were.

Evidence: `artifacts/rna_agent_workflows_v1/` and
`artifacts/clean_runtime_v1/rna_agent_adapters_acceptance/report.json`.
These are scripted tool/session checks, not independent-user acceptance or proof
that a separate LLM researcher discovered a biological result. The earlier model
quality results, including the negative Sugimoto→PERSIST transfer, remain unchanged.
No public upload or additional test-label evaluation was performed.
