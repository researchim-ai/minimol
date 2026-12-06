# Paired learning-rate control for the own window encoder

Compare completed `reg_independent_window_v1` (maximum LR0.0006) with one
new scratch run `reg_window_lr_control_v1` (maximum LR0.0003). This isolates
learning rate relative to the recent window run, not relative to the older
600bp recipe. It cannot determine whether cropping, batch size or BF16 caused
the gap to that older recipe, or establish a general optimum from one seed.

Both arms: seed29, random initialization, WindowConstructReg320,1,884,227
parameters, batch512, full627661 measured train rows,932106 exposures/epoch,
rawL1, AdamW/WD0.01/clip1, same warmup/cosine shape, batch-adjusted EMA,
BF16 training/strictFP32 validation, same construct RC and native lengths.
The frozen existing trainer is reused without modification. Initial stem SHA
must match the control; scientific config differences beyond LR are rejected.

Same maximum60/minimum16/patience12 stopping policy and standalone/pair
selection. Different stopping epochs are possible and are part of the outcome;
compare shared-epoch trajectories as well as selected endpoints. Do not choose
an epoch on test. Primary ablation outcomes are standalone and fixed-pair
validation MAE relative to the corresponding control outcomes. Also report
RMSE and per-cell/stratum guards, without retrospective gate relaxation.

The fixed own-only pair is still0.5compact+0.5newexpert,3,937,767params/5views.
Deployment promotion still requires all original gates versus retained own
Standard, not merely beating the weaker control. No alpha search, new test
access, source replacement or automatic follow-on experiment. New expert is
clean scratch; pair retains compact's historical transfer. All artifacts LOCAL_USE.

Profile only batch512 to pin that factor; require memory<=22GiB and admit
full60 horizon with existing30%margin+120s. Reprofiling may change runtime,
not batch or horizon. Stage cap10800s from original remaining50508.339673652s;
no new allocation. Charge actual elapsed once. GPU0 only; refuse occupiedGPU0.
Exact replay checkpoints every100steps; old source/control files stay frozen.
Completion checks hashes and native reload parity. A NO_GO is a valid result,
not evidence that all own architectures fail. No guaranteed superiority.
