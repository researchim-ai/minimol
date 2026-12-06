# Second measured source and compact regulatory model family

20November2026. User authorized expanding beyond Malinois and implementing the
data/model/benchmark path. The active full-Gosai run remains source-frozen.

## Pinned sources and rights

Author data: autosome-ru/human_legnet commit
5fc18557bbc86d61b3ba30418131c10e4a664dc9, six datasets/original/*.tsv files.
The author README links the experimental data deposit
https://zenodo.org/records/8219231, whose metadata declares CC-BY-4.0.
Study: https://doi.org/10.1038/s41586-024-08430-9.
GRCh38 coordinates: ENCODE ENCFF631LHA(K562),ENCFF774DYO(HepG2),ENCFF971UBA(WTC11).
Released ENCODE data policy: https://www.encodeproject.org/about/data-use-policy/.
The package is local-use by workflow; this is not a claim that CC-BY prohibits
redistribution. Credit the authors and preserve source terms in any later release.

Nine files391404916bytes downloaded to ignored data/raw/lentimpra_agarwal2025.
Git blob SHA1/byte sizes or ENCODE MD5 validated, additional SHA256 recorded.
Config: configs/data/lentimpra_agarwal2025.json; registry row lentimpra_agarwal2025.
No raw FASTQ, multi-GB model dumps or remote code executed/downloaded.

## What was imported

These are the author model-training tables, not every library in the680k+ study.
Their731550rows contain365775physical measured constructs and365775artificial
full-RC copies labelled rev=1. Validate the copies against rev=0, then discard
them as independent observations. Original measured values stay unchanged.
Physical constructs:196664K562,122926HepG2,46185WTC11;182918element identifiers.
Both measured orientations are retained. Verified15bp adapters are removed from
each230bp input, leaving the true200bp insert; no genomic truncation.

Measured TSV supplies orientation-specific activity. Supplied *_averaged.tsv
targets are kept as published_pair_activity for audit, never as training labels.
Recompute pair_activity only from the measured physical orientations of the
same element. K562/HepG2 agree with the supplied averages. WTC11 has180mismatching
physical rows involving shuffled controls and parent sequences: the supplied
average mixes unrelated constructs in those groups. Our element identifiers keep
shuffled controls separate; incomplete pairs are excluded from paired scoring.
This corrected target definition must not be advertised as exact published-score
replication. Original source files are untouched.

ENCODE BED activity values differ from the pinned training-table values for
some entries. BEDs supply coordinates only; they never overwrite training labels.
The source versions/activities are reported separately. Some GRCh38 intervals
span201–254bp while the measured insert remains200bp; preserve those coordinates
and their full overlap span, rather than cropping or assuming genomic length200.

## Grouping and split

Prepared data: data/processed/lentimpra_v1/{data.parquet,manifest.json}.
Chromosome split aligned with Gosai: test7/13, validation19/21/X, remaining mapped
chromosomes train. Unknown-coordinate controls quarantined. Across all cell
types, connect overlapping genomic intervals and exact/RC insert identities;
purge training/validation members of groups touching a stronger holdout.
Check original Gosai held-out sequence metadata only; never read its activity
columns for this decontamination. No active split shares groups or exact/RC DNA.

Counts:310169train,29332validation,26214test,60quarantined rows. Paired scoring
collapses complete orientation pairs into one element per cell, rather than
counting both correlated rows twice. Author fold1test/fold2validation assignments
are retained separately, together with a group-purged fold view. Main chromosome
results are not directly comparable with the published10fold scores.

## New compact model

ContextRegressor893918parameters: shared GatedReg DNA encoder and explicit
study/assay/cell context head. First contexts are agarwal2025:lentiMPRA:K562,
HepG2,WTC11. Scale/mean are fit independently per context on train only. No blind
pooling of Gosai log2FC and lentiMPRA log2RNA/DNA. First new model is a separate
assay specialist; the existing Gosai model/checkpoint stays available.

Train measured orientation-specific activity with Huber on standardized values,
balanced context sampling, AdamW3e-4, weightdecay0.01,batch128,cosine24epochs,
patience6. Validation metric: mean per-context MAE/trainSTD on complete paired
elements; predictions average the two biological insert orientations. N channel
stays N during RC. Raw per-context MAE/Pearson/Spearman reported on test only after
the validation-selected checkpoint is fixed. The constant train mean is a fit
sanity reference, not a competitive biological baseline. No SOTA claim.

## Execution

scripts/follow_lentimpra_context.py waits for reg_full_author_v1 to complete,
including its fixed full-test Malinois comparison. It validates source receipts
and inherits only the remaining original compute allowance; overlapping wait is
already in parent walltime. No second GPU or concurrent long training job.
Transfer only the completed Gosai encoder into a fresh context head. Profile one
epoch of the fixed24epoch schedule, then require improved validation vs constant
and measured forecast with30% margin. Profile cap600s; continuation3600s. If source,
quality or budget gate fails, record NO_GO without silently expanding allowance.
Outputs: artifacts/lentimpra_context_v1. No automatic next model after completion.

## Candidate generation and inference

scripts/generate_reg_candidates.py creates bounded single-substitution candidates
from train DNA only. Parent group retained, experimental_activity=null,
label_kind=unmeasured_candidate. These are designs, not extra MPRA measurements.
scripts/predict_reg_context.py scores a candidate and its reference, returning
predicted activity and delta with prediction_kind=model_estimate. It does not
claim calibrated activity probabilities or experimental validation.

Example after training:

```bash
PYTHONPATH=src .venv/bin/python scripts/generate_reg_candidates.py --out artifacts/candidates/unmeasured.jsonl
PYTHONPATH=src .venv/bin/python scripts/predict_reg_context.py --checkpoint artifacts/lentimpra_context_v1/run/checkpoint_best.pt --input artifacts/candidates/unmeasured.jsonl --out artifacts/candidates/predictions.jsonl
```

Next independent sources: Kircher saturation-mutagenesis data for measured
reference/alternative effects; SuRE for larger regulatory/variant pretraining.
Pin and inspect those source formats, coordinates, target definitions and rights
before adding them. Never rename teacher scores as experimental measurements.
New lab measurements require an experimental partner; no outreach is authorized.
