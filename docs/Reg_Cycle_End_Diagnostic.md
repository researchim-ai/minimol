# Проверка пропущенного конца цикла LR

23Nov2026. Reproduction six-epoch diagnostic finished: bestval0.44199392 at
step6932/epoch4, lastval0.45157852 at10398/epoch6. After restarts validation
rose to0.49055/0.49415; this suggests sensitivity to schedule phase, not proof
of a universal recipe defect. Current project best remains0.40919360validation.

With1733updates/epoch and T4096, validation only at epoch boundaries did not
sample the exact cycle minima4096/8192. New hypothesis: endpoint8192may improve
the validation-selected step6932before the next LR jump. One endpoint is fixed
in advance; no LR/rank/architecture sweep or test-based tuning.

Source is the COMPLETE best epoch4 checkpoint, with its optimizer/RNG/loader
state, not an invented restart from the final epoch6. Re-create next epoch shuffle
and dropout state, make1260additional original Adam updates, then stop at8192.
Last update uses phase4095, before the next step would restore maximal LR.
Same original full600RC exposure policy,truebatch1076,FP32,gradclip1,criterion,
optimizer/betas/weightdecay, no LR changes. Baseline full-validation metric must
reproduce saved best to2e-5 before proceeding. No original file is overwritten.

This stops INSIDE an epoch. Output checkpoint_cycle.pt explicitly marks
 epoch_complete:false and generic_fit_resume_supported:false. It is a warm-start
artifact; generic epoch-resume cannot reconstruct its partially consumed sampler.
Original epoch-complete6and4states remain available unchanged. No claim of a
completed64epoch training or exact private historical replication.

Measure full validation before/after and fixed1024trainprobe. Only>=0.5%improvement
over current Expanded0.40919360 (not merely over source0.44199) exports candidate
and allows comparison on the already-inspected public test. Otherwise NO_GO,
test stays unopened. If promoted, compare exactly same62582rows and verified
published Malinois outputs, record conditional nature and one-seed limitation.
This one measurement cannot establish a new architecture is superior.

Stage artifacts/reg_cycle_finish_v1, GPU0only. Inherit649.7515s before overhead,
no reset. Actual probe projection from measured author update speed plus1.3margin
and60s evaluation overhead must fit400s and remaining allowance with150s reserve.
Probe cap400s, conditional comparison120s. Parent sources/receipts remain frozen.
Tests check next-cycle arithmetic, no step beyond the first minimum and test
remaining unopened when validation does not surpass existing best.
