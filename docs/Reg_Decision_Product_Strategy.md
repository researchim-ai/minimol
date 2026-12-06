# Compact regulatory models that improve experimental decisions

20November2026. User asks for substantive scientific/product superiority beyond
a single Malinois metric. This is a research strategy, not an achieved result or
a new GPU allocation. Preserve the active full-author run and queued lentiMPRA
experiment, including their frozen data/code/protocols.

## Proposed claim and scope

Target: a compact model that selects more successful regulatory sequence edits
and experiment panels per fixed measurement budget, transfers with fewer labels,
and remains accurate and efficient across several measured datasets.
Initial domain: short human regulatory sequences and known assay/cell contexts.
Do not claim universal genomic regulation, unseen-cell zero-shot prediction from
a cell-name embedding, or superiority over every model on every task.

User example: supply a natural sequence, target cell, measured off-target cell
contexts, allowed changes and panel size. Receive proposed variants, predicted
effects/selectivity, uncertainty and explicit unsupported cases. Measure success
by experimentally observed outcomes, not our model's own score.

Prediction, generation, uncertainty and constrained editing already exist:
- CODA/Malinois: https://doi.org/10.1038/s41586-024-08070-z
- CREsted, including in-vivo enhancer validation:
  https://doi.org/10.1038/s41592-026-03057-2
- SafeEdit-CRE, computational constrained edits/cross-model uncertainty:
  https://doi.org/10.3390/genes17091062
- fastISM, efficient mutagenesis for CNNs:
  https://doi.org/10.1093/bioinformatics/btac135

A feature checklist is not scientific novelty. Our testable hypothesis is that
direct measured edit-effect/ranking supervision and a fast compact mutation
proposal head improve the accuracy/cost of experiment selection across assays.
Novelty requires a targeted literature review before publication.

## Architecture to test after data gates

Keep the current compact encoder as the reference. Candidate shared backbone
with explicit assay/cell context, small adaptation modules and these outputs:

1. Activity and an empirically validated predictive uncertainty estimate.
2. Position×alternative-base edit-effect map conditioned on context.
3. Same-experiment pairwise ranking/selectivity scores.

The edit map proposes effects of all single-base substitutions in one backbone
evaluation. It is a learned approximation, not exact saturation mutagenesis.
Compare with batched exact model differences and accelerated ISM, not merely a
slow Python loop. Re-score top proposals with the full activity model. Re-score
after each accepted edit; do not assume that single-edit effects add for multiple
mutations. Multiple-edit biological claims require measured combinations.

Aim near1M deployment parameters first; a separately declared larger candidate
is acceptable within the already-authorized Malinois-sized ceiling. Measure
parameters, full pipeline latency/memory and offline training cost. An ensemble
of three0.9Mmodels is2.7M total, not a0.9M inference system.

## Learning signals and data

Measured source activity anchors the model. Add measured reference/alternative
deltas from saturation-mutagenesis data, same-experiment ranking, and calibration
on held-out validation. Teacher targets can initialize/regularize, but never
replace experimental test labels. Source-specific targets/scales remain explicit.

Shared cells across Gosai and lentiMPRA(K562/HepG2) support transfer experiments.
Technical assay effects and true biology are not uniquely separable from two
confounded datasets. Matched sequences/cells across assays are needed to test
that hypothesis. Use the lentiMPRA joint library when testing actual three-cell
selectivity; do not fabricate unmeasured off-target activities.

Next critical integration: measured saturation-mutagenesis reference/alternative
examples with complete sequence context, assay, cell and original element ID.
Split whole regulatory elements/loci, not individual correlated mutations.
Then assess SuRE and experimentally measured synthetic libraries for pretraining.
Do not implement a mutation head trained only to copy one teacher and call that
biological superiority.

## Benchmark axes and evidence

- Activity: full predeclared test MAE/Pearson/Spearman per source/cell, with
  matched data/calibration and training-exposure disclosures.
- Mutation effects: measured delta MAE, sign and ranking on held-out elements.
- Decisions: top-K experimental hit rate, realized target/selectivity gain,
  regret relative to the measured feasible optimum, constraint violations and
  diversity, for identical candidate pools/query/panel budgets.
- Transfer: hold out an entire study or cell context; declare zero-shot versus
  adaptation. Learning curves at100/1000/10000labelled support examples, with
  separate adaptation/calibration/query sets and locus/sequence decontamination.
- Reliability: error versus retained coverage and uncertainty calibration on
  each shift. Abstention is scored at matched coverage/cost. Do not promise
  conformal coverage on arbitrary shifted studies.
- Efficiency: full model/system parameters, memory, matched-device inference,
  edit-map runtime and measured labels needed to reach the same quality.

Replay sequential selection on already measured libraries by hiding labels
until acquisition. This tests label efficiency without ordering a new lab assay.
It validates selection within those pools, not the biological activity of newly
generated DNA. New-design functional superiority needs prospective MPRA or an
appropriate independent experiment with an experimental partner.

Comparison set: Malinois, MPRALegNet/MPRAnn and strong dataset-appropriate methods;
for editing add matched-budget greedy/ISM and relevant constrained design methods.
Use identical experimental truth and candidate constraints. Another neural model
can review a design, but is not the sole judge of biological success.

Release evidence must be attached to a specific claim: multiple seeds, paired
locus/parent uncertainty estimates, several datasets and predeclared protocols.
Until those pass, describe capabilities as implemented or hypotheses as tested;
do not claim universal superiority. A real contribution could be better measured
variant selection and transfer at substantially lower deployment/label cost,
even if a much larger model retains an advantage on some other tasks.

## Execution order

1. Finish frozen current full-Gosai comparison and queued lentiMPRA model.
2. Integrate/validate measured saturation-mutagenesis pairs and decision pools.
3. Establish reproducible delta/ranking/selection evaluations for current models.
4. Predeclare one compact multi-task/edit-map candidate and its compute budget;
   compare activity-only versus direct delta/ranking supervision.
5. Add transfer/reliability evaluation and fixed-budget experiment-selection replay.
6. Decide the release claim from results; prospective laboratory validation is
   a separate resource/authorization step, not an assumed completed experiment.
