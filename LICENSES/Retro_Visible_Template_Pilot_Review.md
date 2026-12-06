# Retro visible-template supervised pilot

Data:LiteFold/RetroEnv-Curated revision59e54ce336297dca637e0d69b6b71eddd1c6c820,
CC-BY-4.0,with underlying PaRoutesv2 Genheden/Bjerrum attribution.
See LICENSES/RetroEnv_Attribution.md and Retro_Corpus_Verifier_Review.md.
New acquisition is only library/templates-visible.json,3642156bytes,SHA256
3c64d9caa44bed8fe02575da65d7dbf35c2046954528969f29a7def40d6f6c81.
No all-template catalog,privatevalidation/test/heldout answers or new model weights.

Our generator uses the existing installed RDKit reaction engine on this SMARTS
dictionary. It does not import/run upstream FineEnvs code or RDChiral,and is not
claimed equivalent to that environment. Keep RDKit/dependency notices with any
future standalone distribution;the current runtime uses existing installed libraries.
Installed RDKit distribution metadata declares BSD-3-Clause.
Primary API reference:https://www.rdkit.org/docs/source/rdkit.Chem.rdChemReactions.html
Upstream environment semantics were reviewed previously as text,Apache-2.0.

Planner assets contain only the visible template counts and frozen stock.
There is no reaction/precedent retrieval API,so own-route,patent,scaffold and
near-neighbor precedent lookups are unavailable for every split. Templates are
aggregate generalized transforms,not retrieval of private task demonstrations.
Offline labels use only previously acquired original TRAIN witnesses. Their
internal role is separate from task.split,which remains train. Family grouping
uses patent,parent,reaction,nonstock molecule/non-generic scaffold and route-product
Morgan near-duplicates across the sampled cohort.

Labels are positive behavior-cloning demonstrations. Other generated choices
remain unknown chemical alternatives,not invalidity negatives. Template support
and stock closure are a computational benchmark,not wet-lab feasibility/yield.
Pilot excludes stereochemistry and nonstandard constrained variants;all150public
validation tasks remain in the search denominator,including unsupported tasks.
This is development,not official upstream score or original heldout evidence.
Combined artifacts remain LOCAL_USE in ignored caches,no publication approval.
