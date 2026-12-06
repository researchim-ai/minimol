# Own window320 encoder after cost rejection of full600

The full600bp scratch expert was NOT_ADMITTED: required16704.09s with margin
versus10759.06s remaining. No full training began; only disposable step profiles
and a random-model validation timing were paid. Batch128->1024 increased
throughput only~14%, so larger batches alone do not solve the compute limit.

One new own architecture keeps all variable insert bases but reduces distant
constant reporter computation. Build the original600bp construct including
native length/mask, then crop central320bp (140:460) before convolution.
For insert lengths1..200 every insert lies within200:400, so no biological
insert is truncated. At200bp,60bp of actual assay flank remain each side.
Central cropping commutes with reverse-complement of the whole6channel
construct. Unit tests prove both properties for EVERYlength1..200. Same1,884,227
parameters, finer spatial bins and fewer processed constant positions; quality
improvement is a hypothesis, not equivalence to the600bp model.

Fresh random seed29, no learned weight import. Only nonlearned flank buffers
are decoded from the preserved own context checkpoint. Modelclass source is
our ConstructRegV2 plus explicit window definition; no published network or
teacher targets. Unit changes context learned weights and verifies identical
fresh parameters. Source model and earlier artifacts remain unchanged.

All other training/selection/ownership rules are from
Reg_Independent_Encoder_Protocol.md: trueL1,active duplication932106exposures
of627661uniquerows per epoch, EMA time constant adjusted for batch, LR6e-4
warmup/cosine,WD.01,clip1,BF16train/strictFP32eval,max60/min16/patience12.
Stop patience only when neither standalone nor fixed own-only pair improves.
Pair.5owncompact2.053540M+.5newexpert1.884227M=3.937767M,5views. Standalone
expert is scratch, entire pair retains compact's disclosed legacy transfer.
Pair gates unchanged relative to own3.70M source; no coefficient sweep or test.

Profile256/512/1024/1536, memorycap22GiB. Select the smallest batch within5%
of measured peak throughput to avoid excessive batch growth for tiny speed
gains. Admit full60cost using that chosen batch before fitting, no
horizon reduction. Cumulative3h cap INCLUDES completed full600profile cost;
new config cap is10800 minus that stage actualelapsed, original allocation
also deducts prior elapsed. Exact ReplayStream checkpoints every100steps,
original identity and cumulative budget retained on resume. No automatic
architecture sweep beyond this one window candidate, no publication.

This is an intentional architecture/AMP/batch/LR adaptation of a successful
recipe, NOT seed-only confirmation. Export metadata must include window_bp320;
weights alone cannot identify the input window. Runtime constructs the same
window class and validates model family/SHA/full completion. Native FP32
reload parity required; no model or full-quality claim before full completion.
