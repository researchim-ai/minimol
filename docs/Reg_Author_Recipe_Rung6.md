# Smaller continuation after author-recipe eight-epoch NO_GO

23Nov2026. User requests continuation. Parent reg_recipe_reproduction_v1 completed
one full augmented epoch: validation RCmeanMAE0.52418138,trainprobeMAE0.44445354,
1733updates,1864212presentations, fit163.42294s. The gate projected7remaining
fit epochs1402.75s, above the declared1100s continuation cap; original NO_GO is valid
and remains preserved. This is a compute gate, not a training implementation failure.

New independent stage reg_recipe_reproduction_rung6_v1 reduces only the diagnostic
stop target to6epochs (five more). Projection5×163.42294×1.2+30=1010.54s, within
same1100s continuation cap and inherited remaining1466.8081s before overhead.
No original budget reset, schedule change, optimizer restart, architecture change,
new GPU or test access. The original declared64epoch horizon remains identical.
This is still a bounded reproduction diagnostic, not a finished64epoch model.

To preserve all original receipts/checkpoints, a verified byte-identical copy of
checkpoint_last AND checkpoint_best is made into a separate run directory. Complete
optimizer state (including warm-restart counter), full model/BN, RNG, shuffle
 generator and best-history state are restored from these files. The original
parent directory remains unchanged. New clone_receipt records source hashes and
next_epoch/update counts. Destination overwrite is refused. Unit test proves a
forked continuation is bit-exact to uninterrupted fitting and parent hashes stay
unchanged. No claim of exact historical private MPRA_ALL_v3 reconstruction.

The existing frozen training script is reused unmodified with --resume and
--stop-after-epochs6. Source hashes/data/loader/precision/optimizer-plan match the
checkpoint. CPU admission occurs before launching the new stage; actual execution
still has1100s fit and total inherited caps. A runtime overrun saves failure without
changing these gates. Final report matches cumulative presentations descriptively
against previous CommonContrast, including train-probe and full-validation curves.
Test is never opened. Best known independent model is not replaced by a worse rung.

Jobs: clone<=30s,continuation<=1100s,report<=30s. GPU0 only. Code
clone_reg_recipe_checkpoint.py,run_reg_author_rung6.py,report_reg_author_rung6.py.
For original recipe details see Reg_Author_Recipe_Reproduction.md. Do not modify
original failed admission or frozen training files, duplicate this new stage,
or silently continue to64epochs after this diagnostic boundary.
