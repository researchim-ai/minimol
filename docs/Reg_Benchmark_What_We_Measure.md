# What the Malinois comparison measures

Audit:20November2026. Results:
artifacts/benchmark_integrity_audit_v1/report.json and backend_parity.json.
No running trainer, frozen benchmark, checkpoint or evaluation protocol changed.

## Experimental dataset

Gosai et al., Nature2024, “Machine-guided design of cell-type-targeting
cis-regulatory elements”, DOI10.1038/s41586-024-08070-z. Experimental MPRA
sequence/activity measurements for K562, HepG2 and SK-N-SH, activity in log2FC.
The study's processed source is Supplementary TableS2. Our processed parquet
is the pinned imported dataset revision e7310a37e760ebf85564e8f1a94c8bd0ef25e018,
SHA2566a9c6850dc39dae25e6dcebc0f36cd526a8ad05dee75d4d744bb9bdf55e6c10c.
The earlier source-parity audit matched all668946 original-train sequence hashes
and1943790 observed assay cells against corrected author TableS2 to1e-6.
That direct raw-table audit covered train chromosomes, not held-out targets.

## Two different evaluations

Inner development: the original668946train objects are split into534372actual
train,67589development and66985calibration, by conservative locus components.
This drives our checkpoint/experiment selection. Published Malinois must not be
scored here as an unseen-data competitor: these chromosomes belong to its
historical training domain. Numbers such as GatedReg MAE0.39016 come from here.

Common comparison: original author-validation chromosomes19/21/X, only200bp
inserts, one object per conservative locus group. Sort by sequence hash, take
first512groups for probability calibration and next4096for evaluation. The
4096evaluation objects are2690fromchr19,705fromchr21 and701fromchrX.
Observed assays:4010K562,4066HepG2,3935SK-N-SH;3888have all three observed.
Missing/unreliable assay labels are masked individually (SE<=1).

Both models are scored on exactly these same observed objects/cells. No
calibration/evaluation sequence or locus-group overlap; no exact sequence hash
overlap with our original train pool. Existing earlier audit also checked RC
duplicates. Broad homology and parent-pretraining independence are unverified.

## Which Malinois and which numbers

The released checkpoint malinois_artifacts__20211113_021200__287348 is loaded
strictly into its pinned author architecture (4107183parameters). Inference
uses200bp upstream+200bp insert+200bp downstream and averages full-construct RC,
matching the author tutorials/load_malinois_model.ipynb. Output order is
K562,HepG2,SKNSH; targets are unnormalized log2FC.

Our comparison recomputes macroMAE0.36734734899 and calibrated object-macro
Brier0.07661530037 for Malinois. Completed random-init GatedReg gives
MAE0.41606946318 and Brier0.08529158983 on exactly the same benchmark.
These are OUR measured scores, not numbers transcribed from the article.
MAE is unaffected by probability calibration. Brier is an added secondary
decision metric over activity thresholds0.25,0.75,1.25,1.75log2FC; it requires
calibration and is not a paper leaderboard score.

The audit verified37frozen input hashes, DNA encodings/sequence hashes, masks and
labels against processed parquet (zero difference), and independently recomputed
both models' MAE/Brier from saved predictions. Fresh128object GPU Malinois
predictions exactly match archived predictions. CPU vs GPU default small
differences were isolated to cuDNN TF32: disabling it brings CPU/GPU predictions
within3.4e-6 on16objects. This is numerical inference validation, not a complete
reproduction of original paper metrics or training.

## Limits of the comparison

The author notebook explicitly labels19/21/X as validation used in hyperparameter
selection, and7/13 as final test. Our4096subset is not fresh independent test.
The notebook filters all three assay SEs<1 together; we use per-assay SE<=1 masks
and one object per locus, so its full-validation scores are not directly equal.
Historical exact training rows/budget and parent-pretraining exposure are not
fully reconstructed. Ouractual training uses534372objects. This compares two
ready models with different training recipes, not architecture in isolation.

The current evidence supports “Malinois is better on our frozen validation
subset.” It does not establish universal superiority, paper reproduction,
external SOTA, or grounds for alleging invalid published results. A release
claim needs a predeclared independent evaluation and seed stability. Previously
inspected chr7/13 must not be relabeled as a fresh untouched test.

Primary references:
https://www.nature.com/articles/s41586-024-08070-z
https://github.com/sjgosai/boda2
https://github.com/sjgosai/boda2/blob/d74deca7a754f98f5dfefc1fd3f4506fed764947/tutorials/load_malinois_model.ipynb
