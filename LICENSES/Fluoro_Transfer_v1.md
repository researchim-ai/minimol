# Fluorescent-protein transfer pilot: source terms and attribution

Scope: three processed, measured nonclinical fluorescence assays:
D7PM05_CLYGR_Somermeyer_2022, Q6WV12_9MAXI_Somermeyer_2022 and
Q8WTC7_9CNID_Somermeyer_2022. Official ProteinGym HF revision
1ea2aa10a328cc085b64328e790c54755fe32b10, DMS_substitutions only.
Source URLs, hashes and local paths are recorded in the protocol/download receipts.
HF partition `train` is publisher storage, not our evaluation split.

ProteinGym project/distribution declares MIT:
https://github.com/OATML-Markslab/ProteinGym/blob/main/LICENSE and
https://registry.opendata.aws/proteingym/. HF card license metadata is not
substituted for these declarations. Original article: Gonzalez Somermeyer et al.,
Heterogeneity of the GFP fitness landscape and data-driven protein design,
eLife2022;11:e75842, https://doi.org/10.7554/eLife.75842 ;
https://pmc.ncbi.nlm.nih.gov/articles/PMC9119679/ . It declares Creative Commons
Attribution. Preserve authors, DOI, ProteinGym attribution, processing and
our split/normalization description.

The linked author data/code repository separately declares GPL-3.0:
https://github.com/aequorea238/Orthologous_GFP_Fitness_Peaks . No author source code,
models, cloning protocols or cell libraries are imported by this pilot. The article
states that physical cell libraries require request/MTA; no such materials are
requested or used. The article license does not silently relicense repository
code. The related ISTA thesis has separate CC-BY-NC-ND terms and is not our data
source. This pilot uses the official processed numerical ProteinGym distribution;
do not blanket-label all originating assets Apache-2.0 or MIT.

Raw or extracted assay data stay in ignored local data/. Source terms and
attribution accompany any later export; no public upload is performed here.
Own independently written model code and eligible own weights retain the project
Apache-2.0 choice; this does not change original-data or author-code terms.

Only empirical DMS_score is used, higher-is-better as recorded by ProteinGym.
No imputation, generated labels, clinical data or pretrained teacher weights.
Brightness units across assays are not assumed comparable. TRAIN-only empirical
CDF creates relative within-assay targets; output is not calibrated fluorescence.
Cold-protein labels do not enter fitting/checkpoint selection. Sources/roles and
one-seed budget are fixed before numerical-label assessment. Homologous proteins
from one study do not constitute an independent study or heldout family benchmark.
