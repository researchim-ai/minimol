# Davis narrow Bind/Precision pilot review — 3 December2026

Decision: LOCAL_USE only for an internal, cited research pilot on the three
public data files listed below. No blanket commercial/data/model redistribution
clearance. The author DeepDTA repository has no license file; do not copy/execute
its training code or redistribute its data in our Git repository. The public
benchmark distribution and its data README support the intended research use;
source-specific release rights remain unresolved. TDC's documentation says
"Not Specified" beside a CC-BY link: this ambiguity is not treated as CC-BY approval.

Original measurements: Davis MI et al.(2011), Comprehensive analysis of kinase
inhibitor selectivity, Nature Biotechnology29:1046–1051,doi:10.1038/nbt.1990.
Public author-hosted benchmark data:
https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623/data/davis
Data format/provenance: https://github.com/hkmztrk/DeepDTA/blob/master/data/README.md
and https://tdcommons.ai/multi_pred_tasks/dti/ .
Only ligands_iso.txt,proteins.txt and the numeric original Kd text matrix are
acquired: no pickle Y, pretrained weights, PDB archive or third-party model code.
Original row/column insertion order is preserved when matching matrix to IDs.

Data caveats:
- Kd10000nM is treated conservatively as a right-censored bound, giving pKd<=5,
  not as an exact observation. Source discussion:
  https://link.springer.com/article/10.1186/s13321-017-0209-z .
- Earlier TDC processing had conflicting/overwritten target IDs:
  https://github.com/mims-harvard/TDC/issues/98 . We do not acquire that processed table.
- Author sequence dictionaries copy WT sequences into mutation-labelled aliases.
  Bind excludes mutation/phosphorylation/complex-labelled records and ambiguous
  sequence aliases. Known coordinate-inconsistent genes are quarantined.
- Precision uses only simple single-substitution names in BRAF/EGFR/FLT3/KIT/
  LRRK2/MET with canonical WT exactly matching the reviewed UniProt sequence.
  Reconstructed mutants are explicitly derived canonical contexts, not independently
  sequenced assay constructs. Phosphorylation/deletion/multi-mutants and ambiguous
  residue numbering are excluded. Do not repair ABL1/RET/PIK3CA/FGFR3 by guessing offsets.
- The cap reverses inequality under pKd=9-log10(Kd_nM). Delta=mutant-minus-WT pKd:
  exact/exact gives exact delta; mutant-capped gives upper delta bound;
  WT-capped gives lower delta bound; both-capped gives unknown delta, never zero.

UniProt reference check: https://www.uniprot.org/help/license and the public
reviewed-human UniProt REST sequence service. Reference release2026_04,
04-November2026; exact returned bytes pinned. No personal/patient information.
UniProt source terms do not grant rights to the Davis measurements.

Claims are limited to our audited study/splits, not an official DeepDTA/TDC test,
protein-family independence, clinical resistance, therapeutic efficacy or external
SOTA. Dataset collection, learned quality and publication permission are separate.
