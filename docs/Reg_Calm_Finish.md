# Evidence-driven cooldown after the cycle-end diagnostic

23Nov2026. User wants a better solution. The cycle-end test completed:
full validation0.44199392→0.41956763(5.074%improvement),trainprobe0.30551.
No test was opened: still2.535%worse than Expanded0.40919360. Source validation
reproduced EXACTLY before continuation. One selected endpoint/extra training,
not proof of a superior architecture or the sole cause of the historical gap.

This also shows epoch-only evaluation was missing a better checkpoint on the
original trajectory: step8192lies inside epoch5, whose final evaluated weights
were already after the restart and had validation0.49415. Exact replay state
is preserved up to the endpoint modulo nondeterministic GPU-kernel roundoff.

New fixed phase keeps the original4.107183Mauthor architecture, normalizedL1+5KL,
all627661train/58811validation, active duplication/two orientations1864212examples
per epoch,truebatch1076,FP32,clipping1 and original Adam moments/betas/weightdecay.
Only future LR schedule changes: one2epoch cosine from0.0003to near0, no recurring
restarts. Its initial peak is10.89×lower than original0.00326587restart; it is still
an explicit increase from the previous cycle's near-zero endpoint, not a claim of
perfect LR continuity. This is a declared recipe fork, not exact64epoch continuation.

Cycle checkpoint ended mid-epoch and is not generic-fit-resumable. New phase starts
a full deterministic exposure shuffle with seed23 and restores source dropout/RNG.
Adam moments and internal bias-correction steps are loaded, not reset. Tests verify
moments/counters and source hashes. No source file/checkpoint is overwritten.

Choose the best among source and the two full-validation epoch snapshots. Source
can stay best. Candidate requires>=0.5%improvement OVER Expanded0.40919360, not only
over source0.41957. Otherwise NO_GO/test unopened; best known project weights stay
unchanged. If promoted, exact public-test parity and frozen Malinois comparator,
Brier calibrated only on validation, descriptive locus bootstrap. One seed and
an inspected public test do not establish independent release superiority.

New stage artifacts/reg_calm_finish_v1,GPU0only. Inherit517.4060s before setup,
no reset. Measured profile projects2×163.42294×1.1+20=379.53s; admission requires
<=420s and reserve90s within remaining allowance. Hard job caps420s cooldown and
80s conditional comparison. All new sources frozen and ancestor receipts verified.
No extra architecture sweep, new data download or publication. Final outcome is
run/training_result.json and comparison.json; never claim victory before metrics.
