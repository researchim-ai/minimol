# MixtureSolDB measured mixture task: source review

Publisher record: https://zenodo.org/records/18660057 ,versionv3.
Publisher metadata and page explicitly declare CC-BY-4.0:
https://creativecommons.org/licenses/by/4.0/ . Cite Malikov et al.,
Dataset of solubility values for organic compounds in binary mixtures of solvents
at various temperatures,Scientific Data13,727(2026),
https://doi.org/10.1038/s41597-026-07047-z ,and the exact Zenodo record/version.
No author endorsement is implied. Source declaration is separate from task quality.

Only main measured MixtureSolDB.csv acquired:41107737bytes,publisherMD5
597e31685fe36c78d568f3d37b6e1336 plus localSHA256 verified. No solvent-boiling
or abbreviation tables,no author code/weights. Original source schema has19
columns;the record's description lists20includingRecordID,which is absent in
this downloaded file. Our stable recordIDs derive from rawSHA256+source row,
not from an invented upstream ID or a target-dependent hash.

Our transforms:canonical whole molecules,explicitly declared mass fractions
converted to mole fractions using RDKit average molar masses,component sorting
with corresponding fraction swap,structure/temperature/composition QC,source
DOI normalization. No density guesses or target unit conversion. Dataset target
is log10reported solute mole fraction;g/100g and molar logS are not merged.
Separate binary task excludes pure endpoints. Log/fraction consistency QC
occurs after family-only role assignment. Excluded rows retained as audit records.

Unknown solid-phase/protocol information is not imputed. This is measured
mixture-solubility research,not a verified stable-equilibrium-phase benchmark
and not confirmation of the older single-solvent BigSol model. Overlap audit
used all BigSol raw compound families/publications,not just its training subset.
Builder QC reads targets of all mixture roles;model fitting/scoring uses
TRAIN/validation only,with holdout untouched by models. Publication overlap
across structure-family roles remains and is disclosed.

Local data/model development under the explicit publisher grant is reviewed;
no automatic raw/weight publication. CC-BY4 permits commercial use/redistribution
under its terms;LOCAL_USE/no-redistribution in the project registry is our local
workflow restriction,not an invented restriction in that license. Own tensor
license follows the owner's Apache-2.0 decision;source rights/attribution remain.
