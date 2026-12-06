# Fixed research mixture: public-test benchmark before post drafting

The user now explicitly accepts retaining the mixture in addition to the
compact model. Compare fixed50/50 own ensemble plus published Malinois
(7,810,916params/5views) with published Malinois itself (4,107,183params/2views).
Mixture is Malinois-derived; no independent-from-scratch or equal-size claim.
Weights/alpha fixed before this benchmark; never tune on test. The completed
full-data student stage is a receipt/budget parent, not a teacher selection
rule; failed students must not be selected from their test results.

Reuse original public Gosai test chr7/13, exactly62,582common QC rows,
finite all3targets and finite SE<1. Verify historical sequence hashes/targets,
use existing locus groups, no exact sequence train/validation overlap. Public
test has already been used adaptively: not independent release evidence, not
exact reconstruction of historical unpublished preprocessing.

Fresh both models FP32, cuDNN and matmulTF32 off, batch128, GPU0. Validate
published prediction drift vs pinned cache meanabs<=0.001. Report all
regression endpoints/cell/stratum/choice metrics. Event sigma/temperature
fit once on full previous validation only; test probabilities frozen. Include
Brier/NLL/ECE and all per-event AUROC/AUPRC. Paired locusbootstrap2000 seed731
CI95 descriptive after prior adaptive work, no cherry-picked endpoints.

Stagecap180s charged to remaining original allocation, no reset. No training,
new data import or publication. Export predictions and receipt hashes. The
post may state observed advantages with model sizes and test caveat; no
universal/SOTA/wet-lab/clinical claim or promise of released licensed weights.

Conditional third arm fixed before any new student validation result: include
full-data student only if ALL predeclared validation gates pass. Otherwise do
not infer failed student on test. If included, report it alongside mixture
and Malinois; retain prior compact-anchor benchmark too, with no test-based
checkpoint or alpha selection. This is a predefined validation eligibility
rule, not a choice made from test metrics.
