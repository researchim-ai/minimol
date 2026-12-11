# Full gene benchmark and a route to a compact eukaryotic model

## What actually ran

We executed the local Carbon-A annotation pipeline on the complete yeast
chromosome I, `NC_001133.9`: **230,218 bases and 94 reference coding genes**.
The reference is the documented public GCF_000146045.2 `eval/seen` example;
this is not an independent species or reproduction of the complete paper.

Carbon-A uses its native overlapping 98,304bp windows, both CDS tracks, learned
transition network, Viterbi gene grammar and learned gene-confidence network.
The frozen compact bacterial CDS ensemble also traversed the whole chromosome
using 301 native1,024bp windows. The new `minimol.cds_tiling` helper retains valid
interiors, covers chromosome ends and averages genuine overlaps. No labels or
padding are used to choose tile starts. All301windows retain the model's native
input length. There was no training or change to the original model source/weights.

For diagnosis, our probability tracks were fed to **the author's** transition,
Viterbi and confidence components. This is a hybrid, not a fully owned gene
finder. The author networks were trained for Carbon-A outputs, so their
confidence calibration cannot be assumed valid for the compact predictor.
Both the author confidence threshold0.1 and the predeclared all-gene threshold0
are reported; the threshold was not chosen after seeing scores.

## Completed results

At the author's default confidence threshold0.1:

- **Carbon-A:** gene F1 **0.91803**, exon F1 **0.89796**, nucleotide F1 **0.98821**.
  It retained89predicted genes and exactly matched84of94reference genes.
- **Compact bacterial head + author decoder:** gene F1 **0**, exon F1 **0**,
  nucleotide F1 **0.70497**. Only three edge-truncated predictions with missing
  confidence remained at the default filter.

Counting every prediction (threshold0) gives Carbon-A gene F1 **0.90909**,
85exact matches from93predictions. The hybrid has22predictions and still **zero
exact gene matches**. Thus removing the confidence filter does not repair it.
The tiled head traversal itself took0.62seconds in this execution; this is not
a complete head-versus-pipeline speed leaderboard.

The hybrid triggered the author's low-confidence/codon-table warning heuristic.
The warning is retained and its native pipeline gate is **failed**. Scoring the
retained output is a negative diagnostic, not clearing that gate. The source
reference and declared nuclear standard genetic code were not changed to fit
this result. A warning from mismatched probability/confidence models alone is
not proof that yeast uses a different nuclear genetic code.

An independent strand-aware GFF interval calculation reproduced both models'
nucleotide TP/FP/FN counts exactly. The author evaluator was replayed unchanged;
gene matching uses exact CDS sequence on the same record, while exon scores use
exact merged CDS intervals. Do not equate gene exact-match F1 with base accuracy.

## Execution and limitations

GPU0 only, offline Transformers4.57, SDPA rather than the paper's FlashAttention2.
Author pipeline code, codon tables and transition/confidence weights were copied
unchanged into ignored artifacts, with file checksums and source provenance.
The native C++ Viterbi extension could not load against the environment's
`libstdc++` (`GLIBCXX_3.4.32` missing), so the author's supported **Numba reference**
backend was used. No system libraries, compiler or drivers were modified.

The initial wrapper completed Carbon annotation but failed when looking up a
relative source path from the job directory. `benchmark_carbon_gene_pipeline_v2`
continues from the exact retained Carbon outputs, without rerunning that job;
the failed wrapper and its logs remain immutable. Its used time is charged to
the original600second series budget. The hybrid's subsequent warning is retained
separately as a biological diagnostic. `assess_carbon_gene_pipeline_v1.py` scores
that flagged output explicitly, without redoing inference or suppressing warnings.

Receipts:

- `artifacts/carbon_gene_pipeline_v1`: original Carbon outputs and path failure.
- `artifacts/carbon_gene_pipeline_v2`: reused Carbon, compact tracks, warning,
  decode and metric logs.
- `artifacts/carbon_gene_pipeline_v2/assessment/report.json`: all six gene,
  protein, exon, boundary and nucleotide metrics at both thresholds.
- `artifacts/carbon_gene_pipeline_v2/assessment/independent_nucleotide_check.json`.
- `artifacts/full_gene_comparison_07dec/execution_report.json`: aggregate execution.

The source paths/URLs/checksums/notices for all four reference files are in
`configs/data/carbon_yeast_gene_eval_v1.json`. The model's Apache-2.0 license does
not relicense reference data. No third-party weights, copied pipeline or raw
references were added to Git, published, or included in a new public release.

## Can our own model beat Carbon-A?

It is a research objective, not an achieved result or a guarantee. A compact
specialist for a declared clade is a more tractable first goal than beating a
general eukaryotic annotator across all taxa. The current39,298parameter bacterial
CDS head has the wrong training domain and does not model complete eukaryotic
gene structure. Its gene-level failure does not identify parameter count as the
sole cause, nor does adding the author's decoder make it a trained gene model.

The candidate program is **Minimol Gene**, with an initial **at-most5M parameter
budget**. This is a proposed architecture, not a registered/trained model. Begin
with one bounded candidate; only admit1M/20M variants after validation diagnostics.
Measure the actual instantiated parameter count and memory before any full fit.

The [Tiberius primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11645249/)
supports treating gene structure as part of training: it combines a neural
sequence encoder with a differentiable HMM and reports gene/exon improvements
over its ablations. This motivates an experiment; it does not demonstrate that
our proposed architecture will outperform Carbon-A.

Proposed implementation:

1. A local base-resolution convolutional stem plus a coarse long-context branch;
   upsample global features and combine them with local features without losing
   exact nucleotide coordinates. Use per-position normalization, avoiding global
   sequence-length-dependent normalization in the local branch.
2. Strand-specific noncoding, CDS-phase0/1/2 and intron-phase0/1/2 outputs, plus
   start/stop/donor/acceptor boundary heads. Retain the reference transcript/phase
   provenance; do not manufacture experimental biological measurements.
3. Own reading-frame/start-stop/splice constraints with Viterbi decoding. Add
   differentiable structured loss only after a correct supervised baseline;
   neither backend exists in the current compact gene-model implementation.
4. TRAIN-only supervised state and boundary objectives, followed by a controlled
   structured-loss ablation. Optional Carbon-A TRAIN-only distillation is a
   separate, attributed experiment, never a substitute for reference evaluation.

## Data, budgets and proof of improvement

Start with a bounded fungal scope and actual eukaryotic annotations. Record exact
reference files, assembly versions, genetic codes and terms in the data index;
do not infer dataset rights from the model license. Freeze assembly/species
groups before fitting. Longest-isoform choice, partial/pseudogene handling,
overlaps and noncanonical signals require explicit, counted policies.

The current public yeast examples are consumed diagnostics. They may not become
a newly blind final test or select architectures, thresholds, prompts or seeds.
Use separate TRAIN/VAL and reserved assemblies, with sequence/homology leakage
checks appropriate to the declared transfer task. Report any unknown Carbon-A
pretraining overlap; do not claim matched training exposure when it is unknown.

First admit a brief GPU0 profile, then a single at-most20minute training screen
with a fixed seed and validation-only stopping. The model/trainer/data adapters
are **not yet implemented/admitted**. Do not launch an unbounded sweep. Promote
a candidate only if its validation gene/exon results justify further compute;
otherwise retain the negative result and diagnose the failure.

Before final scoring freeze both predictors, decoding, thresholds and cohorts.
The proposed primary target is positive macro gene-F1 improvement over Carbon-A
on the declared reserved assemblies, with paired genome-level uncertainty and
no broad-taxon claim from a small fungal sample. Any tolerated exon/base loss
must be declared in advance. Three-seed confirmation follows a promising
development result; final test remains one-shot.

A much smaller/faster model with slightly lower quality may be useful, but that
is a separate efficiency result and **does not fulfill the quality-win goal**.
The executable work order, dependency gates and acceptance criteria are recorded
in `configs/research/minimol_gene_program_v1.json`.
