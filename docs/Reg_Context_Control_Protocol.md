# Full context ablation after own branch error diagnosis

One queued experiment, no sweep. Wait for reg_window_lr_control_v1 to complete;
use its completed receipt/budget ancestry, but scientific control is the
original completed reg_independent_window_v1 (LR0.0006/window320). The result
does not depend on the LR run winning; it is a predeclared window-only contrast.

Change window320 to600 only. Keep seed29, batch512, LR0.0006, native construct
and RC, precision BF16train/FP32eval, all measured train labels, active exposure,
initialization, optimizer, EMA, validation, selection and stopping policy.
Frozen trainer reused; config guard rejects other scientific changes, initial
stem SHA must match. A software test proves window600 exactly equals original
ConstructRegV2 forward with shared weights. This does not reproduce the old
FP32/batch128/seed11 recipe; only isolates context in the recent recipe.

Validation diagnosis: cached own branch residual correlation0.81..0.84;
moderate activity MAE0.35738 versus published0.34745. Top1% of rows contribute
~21.89% of total squared error. Construct stronger on strong activity, expanded
stronger on weak activity. Whole-pair replacement by a third weak encoder
is not supported. Fullcontext experiment investigates whether truncating
constant reporter context impaired independent encoder learning. No guaranteed
improvement, and no inference that a diagnostic label-selected oracle is usable.

Max60/min16/patience12 unchanged. Primary comparison: standalone/pair MAE
relative original window320; compare shared epochs too. Promotion still requires
all original ownStandard MAE/RMSE/cell/stratum gates, no threshold relaxation.
Fixed0.5compact+0.5newexpert3.937767M, no coefficient search or new test access.
Expert scratch; compact branch legacytransfer remains disclosed. No publication.

Profile only512; admit full60 using30%margin+120s under18000s(5h) from existing
remaining allocation after charging LR stage actual elapsed once. No newallocation
or horizoncut. Queue polling15s, maximum wait12600s, no GPU use while waiting.
Parent failure/source change blocks the queue, no automatic retry. No concurrent
GPU0 work, no GPU1, no further experiment after this run. Queue is ordinary
authorized sequential training, not a recurring notification automation.

Old caches/weights/reports stay immutable. Branch diagnostics are CPU-only,
validation-only and deliberately do not fit a gate to validation labels.
Expanded cache lacks sequence hashes: align labels/locus groups and verify
composition consistency. Cached composition differs from nativeStandard by
mean0.00010060/max0.00142467 due historical execution differences; report it as
cached attribution, not exact native parity or a promoted model.
