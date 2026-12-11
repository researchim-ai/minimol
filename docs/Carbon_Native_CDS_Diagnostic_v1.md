# Carbon-A / Carbon-X: actual local CDS diagnostic

The 14-task agent challenge pack evaluates workflow artifacts: data discovery,
contracts, inference, training and reproduction. It has not yet been solved by
an independently supervised LLM agent. Carbon-A is a token classifier, so asking
it to solve that agent workload would not measure its intended capability.

This separate experiment runs both supplied Carbon checkpoints and the existing
117,894-parameter Minimol CDS three-seed ensemble on a shared DNA task.
It adds no training, fine-tuning, calibration or new Minimol weights.

**Superseding follow-up:** [GPU visibility and long-context results](GPU_Context_and_Carbon_Long_Context_v1.md). Host GPUs were healthy but hidden by the restricted execution context. With the documented 98,304bp context, Carbon-A F1 rose to1.0 on these same eight yeast cores; the short-window ordering is not evidence of Minimol superiority.

## Task and two domains

Each input is a 1,020-base DNA window. All models receive that exact window.
Carbon-A produces both strand-specific native CDS tracks; its six-mer token
coverage and head shape/order are checked against the local annotation pipeline.
Minimol produces its native two-strand tracks. Carbon-X answers 16 fixed binary
questions: is base 511 (one-based) coding on the positive/negative strand?
Its score is softmax of the single-token Yes/No logits with thinking disabled,
not free-generation accuracy or a calibrated biological probability.

At the common center point, report accuracy, balanced accuracy, F1 and Brier
for all three models. For the two dense predictors also report nucleotide F1
and Brier over the same interior mask. Do not compare Carbon-X's 16 center
decisions to thousands of dense labels as if they were the same endpoint.
Bases within windows are correlated; there is no significance/SOTA claim.

Two distinct input collections were executed, with no reranking or fitting:

- **Bacterial development:** eight windows from distinct 32-kb blocks of the
  existing Bacillus validation partition. Selection uses SHA256 of input start
  positions, without materializing outcome arrays. This strongly favors the
  locally trained/validation-selected Minimol model. Carbon-A's stated domain
  is eukaryotes, making this an out-of-domain diagnostic, not its native benchmark.
- **Yeast example:** the author's documented RefSeq S288C example,
  GCF_000146045.2, from `eval/seen`. One fixed midpoint window per nuclear
  chromosome forms 16 candidates; the unchanged input-only selector picks eight.
  Real contig coordinates are retained separately; grouping offsets only encode
  chromosome identity. Mitochondrial sequence is excluded. Soft-masked bases are
  uppercased without coordinate changes. CDS intervals use GFF one-based inclusive
  coordinates converted to zero-based half-open intervals, separately by strand.
  Candidate coordinates are persisted before reading CDS intervals. The reference
  NPZ is then prepared before inference; this is not a blind annotation exercise.

The [Carbon-A model card](https://huggingface.co/HuggingFaceBio/Carbon-A-1.2B)
describes eukaryotic annotation, windows of 98,304 bases, and a complete gene
decoding pipeline. Our short-window, raw-head CPU run does **not** reproduce that
published long-context/pipeline evaluation. The bucket name `seen` does not by
itself establish exact training overlap; no novel species/genome claim is made.
The current Minimol CDS model was trained on bacterial reference annotations;
its yeast result measures transfer with those weights unchanged.

## Completed pilot results

On the eight yeast windows, the 16 center-base questions had six positive labels:
Carbon-A answered 12/16 correctly (75%), Minimol 11/16 (68.75%), and Carbon-X
10/16 (62.5%). Carbon-X selected No for every question, matching the all-negative
reference response; its balanced accuracy was 0.5 and positive-class F1 was zero.
No free-generation or prompt-sweep result is implied.

For dense interior nucleotide labels, Minimol F1 was 0.72144 versus Carbon-A
0.48102, and Brier was 0.14618 versus 0.23984. This differs from the center-point
accuracy ordering. On the bacterial development windows the respective dense
F1 values were 0.99047 and 0.12232; that is the domain-mismatched check and should
not be advertised as a Carbon-A benchmark victory.

The mixed yeast metrics, tiny sample and short context do not establish an overall
winner. No calibration/threshold/prompt was changed after viewing these results.
Carbon-X's yeast CPU run took 72.1 seconds including hashing/load; Carbon-A's
and Minimol's full worker timings are in their report receipts. No new GPU timing
or speed superiority is claimed.

## Inputs and runtime

Local model paths are the user-supplied Carbon-X and Carbon-A-1.2B directories
under `/home/user/workspace/models/`. Actual parameter counts are recorded from
loaded tensors. Full weight/config/custom-code SHA256 inventories accompany
each Carbon run. Both CPU workers use BF16, eight threads, local-files-only and
offline Hugging Face mode, with a 360-second worker cap. No packages are installed
or upgraded; existing Transformers 4.57.0 and 5.22.1 interpreters are used.

GPU device nodes were hidden from the restricted execution context used for this historical CPU run. Subsequent host-capable probes found both GPUs healthy; see the linked follow-up.
Timing includes model inventory hashing, load and first inference; it is not a
throughput comparison with equivalent model adaptation. Reported RSS is the
whole worker process high-water mark, not steady model residency or GPU memory.

Raw yeast FASTA/GFF files remain under `data/raw/carbon_yeast_eval_v1/`.
The explicit URLs, SHA256, byte sizes, attribution and recorded source notice are
in `configs/data/carbon_yeast_eval_v1.json` and the cached download receipt.
This is a dedicated benchmark snapshot, not an update to the default data index.
The model's Apache-2.0 declaration does not relicense upstream reference data.
Raw references and third-party weights are not added to a source export or upload.

## Reproduce

Use new output directories; preserve all completed predictions and consumed
annotations. The bacterial run lives in `artifacts/carbon_cds_diagnostic_v1`.
The successfully prepared yeast run lives in
`artifacts/carbon_yeast_diagnostic_v2/benchmark`. The earlier yeast v1 directory
is an aborted preparation: the original FASTA parser rejected soft masking before
any yeast inference. v2 records the explicit nucleotide-case normalization.

```bash
PYTHONPATH=src .venv/bin/python scripts/benchmark_carbon_cds_v1.py prepare \
  --data artifacts/cds_reference_v1/data/validation.npz \
  --root artifacts/my-carbon-bacterial-check

PYTHONPATH=src .venv/bin/python scripts/prepare_carbon_yeast_v1.py \
  --source data/raw/carbon_yeast_eval_v1 --out artifacts/my-carbon-yeast-check
```

For each prepared root, run `scripts/benchmark_carbon_cds_v1.py run` sequentially:
`--kind minimol --model artifacts/cds_reference_v1`, then
`--kind carbon_a --model /home/user/workspace/models/Carbon-A-1.2B`, then
`--kind carbon_x --model /home/user/workspace/models/Carbon-X`.
Use the existing Transformers5 interpreter for Carbon-X. Set `PYTHONPATH=src`,
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
`HF_MODULES_CACHE=/tmp/minimol_carbon_cds_modules_v1`, and eight CPU threads.

Only after all predictions have been persisted, run `assess --root ...`.
Assessment first validates input/prediction receipts and writes its lock, then
materializes the reference labels. Completed reports are never overwritten.
Implementation tests cover label-free selection, distinct input groups, head/
point coordinate alignment, missing predictions, hash tampering, soft-masking,
strand labels and interior masks. Unit fixtures are not biological evidence.

## What remains for a strong comparison

1. Reproduce Carbon-A's documented long-context nucleotide and decoded gene/exon
   evaluation, with the same annotations and full pipeline. This requires a
   working GPU/runtime and a separate bounded protocol.
2. Freeze broader organism/assembly splits and data exposure records. Distinguish
   our matched-training model comparison from frozen pretrained transfer. An
   eight-window public example cannot establish general superiority.
3. Give Carbon-X tasks matching its DNA chat interface and score exact task
   outputs under fixed prompts, budgets and versions. Keep forced-option scores,
   generated answers and tool-using agent workflows as separate tracks.
4. For agent comparisons, run a real external coding/LLM agent against the
   14-task workspace, with transcripts, isolated keys and measured usage.

Actual completed metrics and runtime receipts are recorded in each
`assessment.json`, each model `report.json`, and
`artifacts/carbon_comparison_07dec/execution_report.json`. The historical MPRA
pilot remains unchanged in `artifacts/carbon_benchmark_v3/summary.json`.
