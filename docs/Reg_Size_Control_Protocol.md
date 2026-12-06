# One full standalone 3.603M own encoder

User approves the proposed next experiment on 30 November 2026. Train one
ConstructRegV2 size variant `construct_4m`: exactly3,602,819parameters,
full600bp native reporter construct,2whole-construct RC views at inference.
The scientific control is completed `reg_context_control_v1`, fresh seed29
`construct_2m` with1,884,227parameters. Do not resume the old seed11 one-epoch
3.60M trial: its `full_training_completed=false` is not a quality conclusion.

Keep seed29, batch512, LR0.0006 with1epochwarmup/60epochcosine, AdamW/WD0.01,
clip1, BF16train/FP32validation128, TF32off, native masking and full construct
RC, rawL1 on measured targets, batch-time-adjusted EMA. Every627661unique
train rows once plus active rows once again =932106exposures/epoch.
No pretrained learned tensor import; only fixed reporter flank buffers decoded
from preserved ownStandard checkpoint. Different sizes imply different random
tensors: matched seed does not mean identical initialization across sizes.
Unit test proves deterministic larger initialization ignores source weights.

The size variant changes channel widths, block expansion and projection width
as already defined in `VARIANTS`; no new block family. Frozen old source is not
edited; versioned trainer differs only in fresh construction/export metadata.
Loss, data, optimizer and fit loop remain unchanged.

Stopping policy stays max60/min16/patience12, reset if either own standalone
MAE or the existing fixed0.5compact+0.5expert diagnostic improves. This companion
calculation is retained ONLY to keep the successful control stopping policy.
Its5,656,359parameters exceed the standalone target and it is NOT a proposed
product, compact model or route to claiming a single-network win. Only expert.pt
selected by standalone validation MAE is the primary product. pair_expert.pt
and companion outputs, if saved by the preserved loop, are diagnostic only.

Primary target is the frozen new ownpair, not the weaker oldStandard:
validationMAE0.37062646747830463/RMSE0.565278645522053.
Require>=0.25%MAE and>=0.5%RMSE improvement plus no cell/stratum MAE worsening
over0.5%. Report standalone comparison with1.884Mcontrol and all cell/stratum
metrics even if the larger model fails. Diagnostic pair gates retain their
oldStandard reference solely for matched stopping behavior; passing them cannot
promote the standalone model. No alpha/seed/architecture sweep or test access.

Profile ONLY batch512 and memorycap22GiB; require positive finite stemgradient.
Admission estimates all60epochs and fullvalidations with30%margin+120s.
Stagecap36000s(10h) is a ceiling from original remaining37685.766875585s,
not a new allocation or promised runtime. If full horizon cannot fit, record
NOT_ADMITTED and stop without silently shortening it or changing batch.
Exact replay checkpoints every100steps; preserve RNG/optimizer/loader/EMA and
cumulativebudget on explicit resume. Deadline termination means incomplete,
not successful full training. No GPU1 or concurrentGPU0 job.

On completion export native single-file3.602819Mmodel, strict runtime shape/
family/recipe/cleanliness/completion checks, mixedlength reloadparity. Unchanged
source ensembles remain fallback. No automatic test, distillation, follow-on
training, primaryalias replacement, publication or weights/data upload.
Artifacts LOCAL_USE and ignored. Budget parent is completed inference-check
`reg_context_pair_fast_v1`; charge its actual19.089606416s once, not its cap.
