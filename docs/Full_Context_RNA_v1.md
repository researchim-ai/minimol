# Full-context RNA: a trained 20k-parameter pilot

7 December 2026. A new task-specific model predicts the reported isoform mean
ribosome load in the Sugimoto2022 distribution from observed 5′UTR, CDS and 3′UTR
regions. It has **20,633 learned parameters** per model and **61,899** for the fixed
three-seed mean. This is separate from the existing 37k HEK293T/eGFP UTR model.

The predeclared primary holdout comparison passed:

- Fixed ensemble MAE: **0.67234315**.
- Validation-selected ExtraTrees MAE: **0.75826016**.
- Relative MAE reduction: **11.33%**.
- Paired group-bootstrap MAE difference: **−0.08591701**;
  95% interval **[−0.11046468, −0.06322746]**, 2,000 draws.
- The predeclared gate required an interval entirely below zero and at least 1%
  relative improvement. It passed. This is conditional on this split and fitted models.

All test methods are retained: constant MAE0.78876310, Ridge1.04973073,
ExtraTrees0.75826016; seed11/29/47 MAE0.67203797/0.67721069/0.67747654.
The ensemble was fixed before assessment; seed11 was not selected using its test
result. Its slightly lower point MAE does not change the default ensemble.
This comparison does not establish superiority over literature models or large LLMs.

**Cross-study diagnostic, completed 7 December:** zero-shot transfer of these fixed
weights to 203 PERSIST records failed: ensemble Spearman −0.14111 versus +0.10357 for
the original ExtraTrees. Only two connected region groups are available, so this
is descriptive evidence, not independent confirmation. The original within-study
result above remains unchanged. [Protocol, all results and next steps](RNA_Context_Transfer_v1.md).

## Which data were used

Source: [Sugimoto and Ratcliffe2022](https://doi.org/10.1038/s41594-022-00819-2),
[mRNABench redistribution](https://huggingface.co/datasets/morrislab/mrl-sugimoto),
revision4d7404895e8ca1143d769e7f445972bf7ef4b51d, CC-BY-4.0.
[Dataset locations and previous input audit](RNA_External_Data_v1.md).

From 11,693 source records, input annotation QC admits 9,278. The excluded 2,415
records have absent coding markers or a terminal incomplete codon in the supplied
representation. They were excluded before numerical target access, not by error,
label magnitude or model prediction. All raw source records remain intact.

Our partition is **6,488 TRAIN / 1,450 VAL / 1,340 TEST** rows, corresponding to
4,472 / 964 / 941 connected groups. Genes and same-role exact nonempty region
identities are joined before label-independent70/15/15 hashing. Empty regions do
not connect all transcripts. Publicly previewed genes DPM1/SCYL3/CFH/FUCA2 and their
connected groups were forcedTRAIN. Gene/region overlap checks passed.

This is our prospectively defined gene/exact-identity holdout within a new study,
not the paper's original benchmark split, a new laboratory replication, a full
sequence-homology split, or confirmation of the older synthetic eGFP model.
The public source viewer had shown a few examples earlier; no strictly blind
source claim is made. Neither PERSIST labels nor earlier RNA data were used.

## Representation and training

Every observed region is retained without cropping. All overlapping3mer starts
are assigned to16relative-position bins; normalized64-channel counts, bin masks,
and per-region length/composition/ATG-count scalars feed a shared24-channel CNN.
A gated dilated block and masked mean/max/learned positional pooling feed a small
regression head. The maps are lossy: this is not a model retaining exact nucleotide
order at arbitrary length, nor proof that source-distributed transcripts include
all original biological bases.

Median, Ridge and ExtraTrees controls receive the same complete flattened
map/mask/numeric inputs. Ridge uses fixedalpha10/LSQR; ExtraTrees uses64trees,
maxdepth16/minleaf2/sqrt. No control tuning or candidate architecture sweep occurred.
The primary comparator was selected by VAL MAE only.

Three fresh CNN fits used seeds11/29/47, batch512, standardized-TRAIN-target MSE,
AdamWlr.001/wd.001 and clipping5, with a30epoch/120second cap per seed. All three
completed30epochs; VAL selected epochs20/20/21. Neural fit time was about18.8seconds
summed across seeds on two CPU threads. GPU was unavailable. Timing excludes
source preparation and is not a cross-hardware training-speed claim.

## Test-label sealing and checks

The source stores targets in Parquet FLOAT pages. `parquet_sealed.py` reads plain
or dictionary V1/SNAPPY target pages as uint32 bit patterns without viewing the
whole column as floats. A fixed input partition is persisted first. The training
loader selects only TRAIN/VAL row symbols before interpreting them as float32;
it refuses a TEST role. This is a workflow guard, not cryptographic secrecy.

All models/control choice and predictions were persisted before the test rows
were converted to numeric targets. Only then was Arrow's original FLOAT decoder
used to independently verify the bit reader against the source. It matched.
Cached labels/predictions independently reproduced every metric and the bootstrap
interval. Development weights replayed exactly and native raw-region inference
matched saved single/ensemble predictions exactly on32VAL records.

Evidence under `artifacts/mrna_context_v1/`:

- `data/report.json`, `data/partition.json`: source/QC/roles and uint32 seal.
- `controls/report.json`, `seed11/`, `seed29/`, `seed47/`: all fixed fits.
- `development_verification/report.json`, `assessment_lock.json`.
- `test_predictions/report.json`, `assessment/report.json`.
- `assessment_verification/report.json`, `package/package_report.json`.

Do not tune against this now-consumed holdout. Future confirmation requires a
separately specified cohort/task, not a relabeling of this test.

## Native inference

The local inference-only directory is `artifacts/mrna_context_v1/package/bundle`:
277,469 bytes including all three tensor files, normalizer, card, notices and
manifest. Own weights are Apache-2.0 under policyv10; source data stay CC-BY-4.0.
This packet is not retroactively included in the older release candidate.

Install the current checkout, then:

```bash
minimol-mrna /path/to/bundle --input regions.json --out predictions.json
```

`regions.json` has exactly `context` and `records`. Context is:

```json
{"study":"Sugimoto2022","cell":"human_kidney_cancer","endpoint":"reported_isoform_MRL"}
```

Each record has `utr5`, `cds`, `utr3` strings in uppercaseACGT; empty UTRs are
allowed, CDS needs a complete annotated codon span. Infer region boundaries from
real annotations; do not locate the first ATG or truncate arbitrary raw transcripts.
The current validation bound is25,000nt per region, not a demonstrated accuracy
claim at that length. Default is fixed mean11/29/47; `--single` uses fixed11.
Outputs are source-reported MRL predictions, not calibrated clinical quantities,
generative sequence-design scores or validated half-life estimates.

Reproduction entry points:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research_mrna_context --help
PYTHONPATH=src .venv/bin/python -m minimol.research_mrna_verify --help
```

The scientific protocol pins numerical source code. Extend future recipes in a
new version; preserve these weights, splits and negative controls.

Installed wheel verification also passed outside the original checkout/data: raw-region
CLI predictions for fixed11 and fixed-three mean matched exactly (max error0.0),
using the previously clean CPU dependencies. No new dependency-resolution or cold
training-reproduction claim is implied. Receipt:
`artifacts/clean_runtime_v1/mrna_context_acceptance/report.json`.
