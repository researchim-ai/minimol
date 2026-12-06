# BigSolDB2.2 source and task review

Pinned publisher record: https://zenodo.org/records/22648301 ,published2026-09-07,
DOI10.5281/zenodo.22648301. Its saved metadata explicitly declares CC BY4.0.
Cite Krasnov et al.,BigSolDB2.0, https://doi.org/10.1038/s41597-025-05559-8 ,
the actual2.2 record/version,license link https://creativecommons.org/licenses/by/4.0/
and our transformations. No author endorsement is implied.

Only three files acquired:main measured table125752rows,methods1842rows,
solid forms2295rows;total25271688bytes. Publisher size/MD5 matched for all
three;localSHA256 and exact URLs in `data/raw/bigsolv22_v1/report.json`.
Derived activity coefficients/gamma,densities,author code and weights were not
acquired. Gamma is not a new experimental measurement source.

Task target:log10 of **reported solute mole fraction**,with solvent and Kelvin
temperature retained. Recalculated mol/L in this source uses litres of pure
solvent,not litres of solution;it is not silently merged into AqSolDB logS.
The protocol class named `synthetic` describes an experimental measurement
method;it does not mean computer-generated labels. Our narrow task selects
equilibrium records instead,without calling other experimental methods fake.

Our changes:canonical whole molecules without salt stripping/neutralization,
validated many-to-one publication/form joins,temperature200..500K,both molecules
at most256atoms,positive mole fraction≤1 and reported-log consistency.
Require XRD or DSC before/after and no observed phase change. Missing/unchecked
phase is not evidence of stability. Empty form labels do not imply a unique form.
Full original protocol/purity/fusion metadata remains in the raw metadata tables;
the prepared prediction inputs retain selected context/provenance fields only.
Missing metadata is not imputed as an experimental fact.

Chemical family split groups nonempty scaffolds and otherwise full connectivity;
repeats/temperature curves stay together. This is not a publication-disjoint
benchmark. All exclusions and source row IDs are recorded;labels are not averaged.
Holdout outcomes were inspected by the builder for QC,not by model fitting/eval.

Status:reviewed for this local measured-context preparation and bounded baseline.
It does not clear unrelated sources or authorize automatically publishing raw data.
Own candidate weight default isApache-2.0;data attribution/license remain separate.
