# Multi-depth implementation v1

Implements Reg_Multidepth_Next.md with current best frozen source, fullGosai
train627661/validation58811. Last-only576→192→3 vs three-depth1728→64→3,
zero-output residuals, same rawMAE/AdamW3e-4/wd.01/clip1/cosine/FP32/batch128,
TRAIN-onlyfeaturestatistics. Layerindices2/5/9 fixed; four relativeposition masked
MEANbins, no copied finalattentionpool on earlyfeatures. No encoder updates.

Sourceprediction remains original path; hooks return only small descriptors and
are removed even when forward raises. Cached andactualDNA predictions checked,
sourceparameter gradients prohibited. Featurecache onlyGPU RAM (about4.7GB),
peakallocation measured. Timing-onlyprofile fixes common<=16epochs BEFOREfits,
reserves optionalheadseed23 andonefixedseed11publictest. Globaljobcap800s,
inherits1447.9848416s fromsharpr_transfer_v1, newallocation0, GPU0only.

Same activity/cell/source guards as prior transfer (strong at least1%better,
weak/moderate<=0.5%regression, cell<=1%). Multi also>=0.5%better thanfinal control;
both need>=0.5%sourcegain anddescriptivegroupCIupper<0. Secondheadseed23 winner
confirmation shares SAMEsourceencoder; not two independentencoder trainings.
Checkpoint selected bylowest fullMAE first, thenactivityguards; no subgroupcherry-pick.
A usefulfinal-only result can advance without multi. Test was previouslyinspected,
not newreleaseproof. No furtherautomaticarchitecturesearch if NO_GO.

Immutable newsource/tests/protocol captured inStagePlan; no silent retries/resets.
Scale output unchanged withfullyfrozen source; no Brier/recalibration claims.
Modelonload class: MultiDepthReadout(kind), thenload_checkpoint candidate.pt.
Branchreport includes warmbatch128timing from5batches, descriptive not serviceSLA.
