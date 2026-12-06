# Measured-MAE control for the new compact two-path architecture

Neighbourhood distillation completed716.137830826s, valMAE0.38586180: tiny gain,
NO_GO continuation. Donor-prefix KD completed155.642911761s and achieved a larger
gain:2,039,033parameters, valMAE0.38436980 versus base0.38618071. All3cells improved,
but strong-stratumMAE0.76140569 regressed versus base0.75302644. Both results are
validation research results, no compact-model public test or release victory.

One predeclared inference gate (suppress correction if max base prediction>=2,
the existing strong-activity boundary) worsened aggregate validationMAE to
0.38494986 and still failed the strong guard. This cached-prediction CPU diagnostic
is discarded; no threshold grid, model or GPU training resulted from it.

Next diagnostic isolates supervision within the **new** architecture. Same base,
donor features, head initialization, seed11, 20head epochs, batch8192, AdamW3e-4,
cosine and parameter count. Replace KD+weakHuber with **measured MAE only** on all
627661clean train rows. Both backbones stay frozen. Teacher predictions are used
only for diagnostic teacher-fit, never for gradient; a test changes teacher
targets radically and verifies bitwise-identical learned parameters.

This differs from prior whole-backbone MAE/MSE fine-tuning: corrective features
now include task-trained motifs of the ensemble's other participant. The paired
comparison tests whether direct measured supervision avoids copying its errors
on strong signals. It is one fixed control, not a coefficient or architecture sweep.

Shared budget remains1200s: residual328.219257413s after716.137830826+155.642911761.
Original allocation also deducts both actual stages. Full real profile admission
required before features/training; no epoch-horizon shortening or fresh budget.
No test inputs/labels are read in this control. Partial run is not automatically
restarted. Candidate must improve both the base and KD-prefix MAE by>=.25% and
pass previous cell/stratum guards. Fixed-model test/independent confirmation is
a separate future step, not automatic.

Command `PYTHONPATH=src .venv/bin/python scripts/run_construct_prefix_supervised.py`;
root `artifacts/reg_construct_prefix_supervised_v1`. Implementation and test use
new versioned files; all completed frozen predecessors remain unchanged.
