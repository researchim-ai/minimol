# External GFP fluorescence assessment: sources and notices

Scope: processed measured nonclinical `GFP_AEQVI_Sarkisyan_2016` in official
ProteinGym HF revision1ea2aa10a328cc085b64328e790c54755fe32b10. Existing bounded
DMS-substitution shard snapshots from the previous pilot are reused; no new
clinical/source-code/teacher assets are acquired. Exact URLs/size/SHA:
configs/data/fluoro_transfer_v1.json and raw download receipts.

Official distribution declaration: MIT,
https://registry.opendata.aws/proteingym/ ; ProteinGym project license:
https://github.com/OATML-Markslab/ProteinGym/blob/main/LICENSE . This applies to
the named processed distribution, not a blanket relicensing of original papers,
figures, author code or every external database. Original reference:
Sarkisyan KS et al. Local fitness landscape of the green fluorescent protein.
Nature533,397–401(2016), https://doi.org/10.1038/nature17995 ;
https://pmc.ncbi.nlm.nih.gov/articles/PMC4968632/ . Original numerical deposition
is identified by that paper as https://doi.org/10.6084/m9.figshare.3102154 .
The original Nature article/figures are not relabeled CC-BY or MIT here; the
original figshare payload/license is not assumed verified by its mere DOI.
We use only the already pinned official processed ProteinGym numerical data for
local assessment and retain original/ProteinGym attribution. Raw data and labels
are not redistributed or publicly uploaded by this step.

The raw phenotype is mean_medianBrightness_per_aaseq, processed direction+1.
Higher DMS_score is better; no new normalization fitted on this cohort. Within-
assay ranking is evaluated, not raw-brightness calibration, clinical effects or
sequence-design efficacy. References and mutants must reconstruct exactly.
The processed table excludes WT relative to51715reported genotypes:51714mutants.

The model/control weights are fixed from the two-protein Somermeyer2022 pilot.
No external labels enter training/checkpoint selection. This is a different
publication, not an independent laboratory or family; authors/protein family
can overlap. The public dataset is not a private contamination-free benchmark.
Once assessed, the cohort is consumed and must not serve as a fresh tuning test.
