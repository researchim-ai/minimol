# Target end-to-end fine-tune after SHARPR (24Nov2026)

Missing stage after reg_functional_transfer pilot: optimize the FULL mean path on
Gosai, rather than freezing encoder after source adaptation. This is still a short
warm-start fine-tune, not a claim of full training from scratch/multi-millionpretrain.

Fixed sources from priorpilot with matching16epochreadout-refit opportunities:
A none/candidate.pt: originalencoder, val0.4005653134 (step0remainedbest).
B sharpr/candidate.pt: encoder after4712SHARPRupdates+Gosaireadoutrefit,
val0.4001867102. Both1819506parameters. Immutablehashes recorded inconfig.
No newdata/architecture changes inthisstage. The original best source and SHARPR
checkpoints remain intact. Prior Gosai normalizedpretraining control alreadyexists,
but is not a third dynamic arm inthis budget: do not claim perfect isolation of all
pretraining mechanisms fromthese two starts.

FullPointReg removes gradientbarrier: allencoder, originalmeanhead andresidualhead
trainable (1798049params). Scalehead21457params frozen. Dropout stays OFF inprimary
forbotharms; GroupNorm has no runningstatistics. Eval flag is NOT a frozen graph.
Scale outputs can change asencoder changes; no Brier/calibration claims.

Same rawMAE, AdamWwd.01,encoderLR3e-6,bothmeanheadsLR3e-5,cosine,EMA.999,clip1,
FP32,batch128,samegroupedshuffle11. Full627661train,58811validation everyhalfepoch.
Profile selects a common ONE or TWO fulltargetepochs beforefits, reservingcomplete
second-order-seed confirmation andcomparison. Do not call a shortnegative rung
proof that longer/freshrepresentationtraining cannot work.

Baselinesource validation parity checkedforeacharm. Step0 eligible. Guard: >=0.5%
meanMAEgain vs originalbest, cells<=1%worse,weak/moderate<=0.5%worse,strong>=1%better.
SHARPR also>=0.5%better thanmatched A anddescriptive groupCIupper<0 forbothcomparisons.
IfA alone qualifies it mayadvance without data-transferclaim. Bothprimaryexposures
identical. Confirmation winner uses sameinitialarm withshuffle23 (not anewencoder
initialization); no A23 forSHARPRconfirmation. Require same source/activityguard,
and forSHARPR also margin vsfrozenA11. Only fixedseed11winnerthenknownpublictest;
no testseed23/no testbasedselection. Publictest already inspected,notfreshrelease.

Implementation checks wholeencoderstem reallychanges, gradientreachesbothheads,
scaleheadweightsunchanged, sourceforwardparity, immutablecheckpoint receipts,
exportactualDNAparity. Snapshotnot exactmid-epochresume; no retry/reset.

GPU0only, inheritedremaining1260.84944s, newallocation0. Wholejobhardcap1200s,
profileadmits a full pair+conditionalconfirmation+test BEFOREfits. Study:
artifacts/reg_endtoend_v1. Frozen sources/newfiles checked byStagePlan. IfNO_GO,
preservebesttestMAE0.3611443531; no automaticnewhours orarchitecturesearch.
