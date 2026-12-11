# External RNA measurements: acquired data and frozen-model admission audit

Subsequent implementation: [trained full-context20k pilot](Full_Context_RNA_v1.md). The input-admission conclusions for the old eGFPmodel remain unchanged; the plan/pending wording below records this earlier acquisition stage. A later [frozen Sugimoto → PERSIST transfer diagnostic](RNA_Context_Transfer_v1.md) is complete and negative; its target cohort is now consumed.

7 December 2026. Two additional measured RNA datasets are available locally with
pinned download URLs and recorded CC-BY-4.0 terms. They come from different original
studies, not a renaming of Sample2019. **Neither is admitted as confirmation of the
current 37k-parameter HEK293T/eGFP random-end 25/50-nt model.** No new quality score
or superiority claim was produced.

## Data you can use

**PERSIST-seq, Leppek et al. 2022:** 203 distributed mRNA constructs with ribosome-load
and in-cell half-life targets. Source: https://doi.org/10.1038/s41467-022-28776-w .
The mRNABench redistribution is pinned to HF revision
`144d6d835fc59a6953a9c8f31b1ffc16a47dd04d`.

- Source ID: `rna.persistseq2022`.
- File: `data/raw/rna_external_v1/mrl-hl-lbkwk.parquet`.
- Direct URL: https://huggingface.co/datasets/morrislab/mrl-hl-lbkwk/resolve/144d6d835fc59a6953a9c8f31b1ffc16a47dd04d/mrl-hl-lbkwk.parquet .
- Upstream LFS SHA256: `770254c1d84e9479aee1ef43780dd0cb4036358f855505d1822211d3d72e2982`.

**Sugimoto and Ratcliffe 2022:** 11,693 transcript records with isoform-resolved
ribosome-load measurements in kidney cancer. Source:
https://doi.org/10.1038/s41594-022-00819-2 . The redistribution is pinned to HF
revision `4d7404895e8ca1143d769e7f445972bf7ef4b51d`.

- Source ID: `rna.sugimoto2022`.
- File: `data/raw/rna_external_v1/mrl-sugimoto.parquet`.
- Direct URL: https://huggingface.co/datasets/morrislab/mrl-sugimoto/resolve/4d7404895e8ca1143d769e7f445972bf7ef4b51d/mrl-sugimoto.parquet .
- Upstream LFS SHA256: `20cbcdb5104bd950e84973a69f003e28a1bf67dc43f36687621d7263b533e1ec`.

Both files matched the repository's LFS object digests. Source terms and attribution
are already recorded in [the source notice](../LICENSES/RNA_External_2022_Source_Review_v1.md).
The raw objects contain targets; the audit does not decode those columns. No public
upload was made. These files are not retroactively included in the earlier six-CYP
release data archive.

```bash
minimol-data show rna.persistseq2022
minimol-data fetch rna.persistseq2022 --asset file1
minimol-data verify rna.persistseq2022
minimol-data show rna.sugimoto2022
minimol-data fetch rna.sugimoto2022 --asset file1
```

The current source catalog is v26 (56 entries), access index v2 (156 asset paths,
18 direct file URLs). Forty-two source records have actual data files at the
current development root. Fresh clones need to fetch their selected files.

## What the input-only audit found

The adapter explicitly projects sequence IDs, sequences and codon-start markers
from Parquet. It does not read target columns. The 5′UTR is the prefix preceding
the first annotated coding nucleotide, not the prefix preceding the first ATG
motif. No arbitrary last-50-nt crop or invented fixed leader is used.

PERSIST-seq has 203 input records with interpretable coding tracks. Of these,
122 have an annotated 50-nt 5′UTR, but all 122 share **one identical UTR**. A UTR-only
model cannot distinguish their varying coding/3′UTR context. Counting these as 122
independent UTR tests would inflate the evidence.

Sugimoto has 9,278 records passing the complete-coding-span extraction rule and
2,415 not admitted by that rule: 1,761 have no coding markers and 654 have a terminal
incomplete codon in the distributed representation. This is not a declaration that
the underlying biology is invalid. All raw records remain intact. There are 30
accepted rows with 25/50-nt UTRs, representing only **28 distinct UTR sequences**.
The accepted UTR lengths range from 0 to 6,792 nucleotides.

The target cells/reporters/whole-transcript context do not exactly match the frozen
synthetic HEK293T/eGFP assay. Source-prefix completeness also is not universally
established by these redistributed cards. No native contract is bypassed by
renaming the cell, changing sequence lengths, or ignoring CDS/3′UTR variation.

Prospective admission requires at least 200 compatible distinct input groups,
matching endpoint/context and a complete overlap firewall before prediction. This
minimum is a floor, not a guaranteed-power calculation. Neither source reaches this
stage. No model was called; no target metrics, calibration or fitting occurred.

During discovery, HF's public dataset pages displayed a few target examples.
That exposure is explicitly recorded. The datasets must not be described as strictly
blind. It was not used for a model fit, threshold choice or performance estimate.
Rehosted Sample2019 data, including UTR-Insight's stated GSE114002 training corpus,
were identified as existing lineage, not independent confirmation.

Protocol: `configs/research/rna_external_admission_v1.json`. It pins all six existing
compact/reference weights, their normalizers, sources, notices and audit code.
Input-only results: `artifacts/rna_independent_v1/input_audit/report.json` and the
derived `persist_inputs.parquet` / `sugimoto_inputs.parquet`. For the complete
development cache, rerun with a new output directory:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.rna_cohort configs/research/rna_external_admission_v1.json --out artifacts/rna-external-audit-replay
```

This command is a preflight audit, not an outcome evaluator. The pinned development
protocol references cached metadata and frozen reference weights in addition to
raw data; downloading just the two Parquet files does not reconstruct that entire
historical cache. Dataset retrieval itself works through the direct access index.

## Next experiment, distinct from confirmation of the existing model

The evidence supports a full-context RNA pilot rather than cropping transcripts
to fit the old architecture:

- Encode observed 5′UTR, coding sequence and 3′UTR separately; retain lengths/masks
  and explicit source context. Do not mix ribosome load and half-life as one label.
- Start with Sugimoto MRL as a new task. Split genes/isoforms and identical input
  families before reading targets, and assign publicly previewed genes to TRAIN.
- Compare fixed median, Ridge and ExtraTrees controls with one predeclared compact
  sequence architecture, three fixed seeds, and a bounded training budget.
- Select by validation only. Freeze all predictions before one heldout assessment;
  report the result even if the neural model loses.
- Use PERSIST-seq later as a separately declared transfer task with coding/UTR-aware
  grouping and context limitations. Do not call it a fresh blind 5′UTR benchmark.

Executable planning record: `configs/research/rna_full_context_pilot_v1.json`.
Training for this new backend is pending; this turn did not create a full-context
model or establish independent superiority of the existing model.
