# Execution-only cap correction, unchanged six-epoch recipe

The initial20min stage completed a valid profile and returned NOT_ADMITTED;
no MPRA refinement epoch ran. Actual spent13.182819856s is preserved/charged.
Zero-init source parity is exactly0.0. BF16profile:
512batch4550examples/s/6.72GB,1024batch4576examples/s/13.37GB; peakgradient norms
.07969/.03176 are nonzero. Selecting1024 is based on throughput/memory only.

Conservative projected6epoch requirement1168.693s exceeded available1158.536s
by10.158s. Do not silently reduce epochs, margin or declare this a model failure.
The user requested substantive improvement, not a strict20min ceiling; the20min
cap was agent-chosen. The agent stated the revised cap to the user: **22min total**
inside the existing original allocation. There is no new24h allocation.

New rootreg_construct_peak_pool_v2 has cap1320−13.182819856=1306.817180144s.
Originalallocation also subtracts13.182819856s; old plan/config/outputs remain
frozen. Same source/hash/data/loss/seed/LR/6epochs/model, checked field-by-field.
Old profile/admission is an explicit hashed input. No new profile sweep or
quality selection; original profile weights are not used for optimization.
Actual training starts fresh from the pinned source, selectedtruebatch1024.
Reuse admission on explicit resume; elapsed accounting remains cumulative.

Source initializer, trainer, tests and scientific guards remain those in
Reg_Peak_Pooling_Protocol.md. Negative/incomplete outcomes stay visible. This
is one candidate and an execution repair, not a second architecture experiment.
