# GB1 source-specific candidate review — 4 December 2026

Scope: only processed `SPG1_STRSG_Wu_2016`, revision
`1ea2aa10a328cc085b64328e790c54755fe32b10`. This supplements the earlier
`ProteinGym_GB1_Review.md`; LOCAL_USE itself is not a license grant.

New official evidence is pinned in
`artifacts/gb1_release_v1/rights_evidence_network/report.json`:

- Publisher XML: https://cdn.elifesciences.org/articles/16965/elife-16965-v4.xml
  SHA256 `d5c51d2149f770f670c564cffa99b7076b45266856b42cac3368a41d7c90e753`.
  Its license points explicitly to CC BY4.0. Supplement1 is the profiled fitness
  data (DOI10.7554/eLife.16965.024); supplement2 is imputed missing fitness
  (DOI10.7554/eLife.16965.025), excluded from this project.
- Official distribution declaration: https://registry.opendata.aws/proteingym/
  SHA256 `6d6c682c8f912eece8ba74c4e736392697c01681efedbb5c6265268b3480f5df`.
  It names MIT for ProteinGym. This is a distribution declaration, not proof
  that every original assay or clinical shard has interchangeable conditions.
- Pinned HF API metadata: https://huggingface.co/api/datasets/OATML-Markslab/ProteinGym_v1/revision/1ea2aa10a328cc085b64328e790c54755fe32b10
  SHA256 `9767560d83adb41db32e48dc8b29a7a2bd3cbf1c9148c2271a7e8c0fb81fd777`.
  Revision and the selected shard exist. **The cardData has no license field**;
  do not invent an HF MIT declaration. The declarations above are separate.

The original measured nonclinical assay and official named distribution provide
the basis for this narrow local training/comparison and inference packaging.
The retained processed source is149360mutants,WT excluded;earlier source review
checked reference reconstruction and publisher row count. We have not matched
every processed score anew against the original supplement. Single substitutions
include earlier-study rescaling. No new assay/clinical shards or external model
weights were acquired, and imputed supplement2 is not a label source.

Retain attribution to Wu NC,Dai L,Olson CA,Lloyd-Smith JO,Sun R (2016),
https://doi.org/10.7554/eLife.16965 ; ProteinGym authors/distribution,
https://github.com/OATML-Markslab/ProteinGym and the exact HF revision.
Describe extraction,WT exclusion,sequence reconstruction,own blocked-context
split,TRAIN-only scaling,network/control recipes and consumed evaluation.
Do not imply author endorsement,official CV,heldout-protein generalization,
measured Kd,clinical efficacy or calibrated uncertainty.

Status: SOURCE_TERMS_REVIEWED_FOR_SCOPED_LOCAL_CANDIDATE. This is evidence-based
operational review,not legal warranty,not blanket catalog clearance or a chosen
license for our model weights. Public upload,repository licensing and final
distribution notices remain separate actions;none was performed automatically.
