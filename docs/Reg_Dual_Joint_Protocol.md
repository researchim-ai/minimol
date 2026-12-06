# Final fallback: joint readouts with frozen convolution features

Two-affine and full expanded-tail dual-teacher runs failed validation gates.
The full-tail run trained552299 parameters yet MAE0.379708872/RMSE0.579619901
regressed from source0.377174765/0.576171171. Stop expanded-only variations.

One final discriminating change under user maximal-improvement authorization:
start again from EncoderMix20; same fixed50/50 own+Malinois targets,32k+2048
TRAIN rows,16passes,seed11,LR1e-4cosine,WD0,clip1,FP32TF32off,eval/dropoutoff.
Train same expanded suffix plus construct.project[1:] and construct.heads.
Freeze construct convolution prefix, encoder cached inputs and all BN stats.
No architecture/size growth, no target/loss/alpha/rank/LR sweep. After this,
no automatic continuation regardless result.

Add two construct-view projection inputs to the RAM-only feature cache during
the same original DNA pass. Recompute both construct projection/heads and
expanded nonlinear suffix on every step; fixed arithmetic0.5/0.5 remains.
Initial and post-fit/full-DNA checkpoint-reload parity max<1e-4, frozen state
byte checks, actual parameter cap2053591. Unit test covers real mixed DNA
lengths and parity after joint gradients, plus construct/readout freeze scope.

Profile256/512/1024 choose fastest under20GiB and admitted entire horizon,
cap600 existing allocation noreset. Epoch0/train-probe teacherMSE selection,
validation once after fit. Source-relative gate unchanged: MAE gain>=0.25%,
RMSE gain>=0.5%, allcell/weak/moderate/strongMAE regressions<=0.5%.
No test-label parsing/inference, no publication or promotion on failure.
Published-teacher lineage disclosed; no independent-trained-from-scratch claim.
Existing public validation is adaptive development; not independent evidence.
