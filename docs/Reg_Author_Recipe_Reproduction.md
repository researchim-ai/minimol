# Проверка воспроизводимости author recipe

23Nov2026. Пользователь просит разобраться в серии неудачных запусков.
Это воспроизведение механики обучения, а не новая архитектурная гипотеза.
CommonContrast завершён32epochs: validation0.49020255, NO_GO/test unopened.
ExpandedReg остаётся лучшим: validation0.40919360, known-public test0.37061601;
Malinois known-public test0.34544031. Никакая победа не подтверждена.

## Проверенные факты

1. `artifacts/reg_method_audit_v1/cpu.json`: наш normalized L1+5KL совпадает с
   оригинальным criterion на32реальных train targets; loss difference0, gradient
   maxdiff1.4e-9. Нормализация raw targets в loss не перепутана. Cache hashes valid.
2. `train_qc_audit.json` в новой stage directory: исходных668946train, eligible627661;
   наш all-finite SE<1 совпал с author skipna maxSE<1 плюс finite targets:0расхождений.
   Train-only6SD trim затронул бы9строк. Historical global6SD/private row list
   неизвестны, этот train-only подсчёт не объявляется их реконструкцией.
3. Author source sorts by max activity and repeats active>=.5 rows; each gets both
   FULL600bp orientations. На нашем train304445active, total2*(627661+304445)=1864212
   предъявлений за epoch. Предыдущий fixed-loader видел627661заepoch,2.9701×меньше.
   Одинаковое число epochs не означало одинаковый объем обучения. Распределение
   активности тоже меняется, поэтому presentation-matched сравнение описательное.
4. Author config: AdamAMSGrad,lr.003265870088,betas(.8661063,.8792231),
   wd.0003438210,step-wiseCosineAnnealingWarmRestartsT0=4096,truebatch1076.
   CommonContrast: AdamW,backboneLR1e-4,headLR1e-3,cosine32,truebatch256,безduplication.
   Это подтверждённые различия, не установленная причина всего разрыва.
5. Earlier train-only BN recalibration compressed model did not improve validation.
   Compressed shared features differed from parent by51.34%postBN/ReLUrelativeRMSE;
   CommonContrast preserved them exactly but still lost. Одного объяснения пока нет.

## Новый bounded diagnostic

AuthorTransferReg4107183, original branched architecture; fresh task heads,
public Basset parent conv1..3/linear1 normalization/tensors. No published Malinois
MPRA-trained weights/predictions. Parent exact pretraining/private provenance unknown.
Full actual-length600bp construct preserved; no input-coreRC mislabeled as fullRC.

Own author-style exposure enumerator is independently implemented from the
published semantics. AGPL graph/datamodule files are read for audit only, not
imported/copied/executed. Existing author model implementation retains its prior
license handling. Checkpoints/data remain ignored LOCAL_USE.

Train all627661eligible public rows, active duplication304445, explicit twoRC
views:1864212per epoch, shuffled,truebatch1076,1733updates/epoch, finalbatch580.
AdamAMSGrad/betas/epsilon/weightdecay match saved graph args. Step-based restart
T4096 is implemented in optimizer step, persistent counter in optimizer groups.
It overrides the generic loop's nominal post-step cosine; history `lr` explicitly
reports the actual last effective author LR. Tests check driver override, restart
phase and exact resumed optimizer/model/BatchNorm/RNG/loader state.

FP32 training, gradient clip1,seed11; original exact precision/clipping/seed are
not known. Same corrected public train/validation cache. Global held-label-derived
6SD statistics are not introduced. No exact private MPRA_ALL_v3 replication claim.

Validation logs BOTH canonical author mixed loss and RCmean MAE, RC discrepancy,
plus fixed1024train-probe MAE each epoch. Best checkpoint chosen by RCmean MAE to
retain the project's quality objective; historical valid_loss selection differs.
This distinction is explicit rather than calling every detail bit-identical.

Declared64epoch resumable plan, but this stage deliberately stops after8epochs.
It is a bounded recipe diagnostic on ALL train rows, not full64epoch completion,
not a test benchmark or release model. Profile stops afterepoch1, admission
projects7remaining×profilefit×1.2+30s within1100s and inherited total, peak<20GiB.
Then exact resume toepoch8. No fresh warm-up or changed restart period.
If the full diagnostic does not fit, save profile/NO_GO; do not reset time budget.
No test file is opened at any stage, even if validation improves greatly.

A descriptive report matches previous CommonContrast progress by cumulative
presentations. That is not a controlled optimizer ablation because architecture
and sampling also changed. Loss/MAE curves and train/val gap determine the next
question; no claim all CNNs fail if an8epoch rung is still incomplete.

## Execution

artifacts/reg_recipe_reproduction_v1. Parent reg_common_contrast_v1 completed;
remaining inherited allowance1637.4806s before new queue overhead. GPU0 only,
no new budget. Jobs profile<=240s, admission30s, diagnostic<=1100s,report30s.
Outputs run/rung_1.json, run/rung_8.json, report.json; interrupted-style64epoch
checkpoint at boundary8 is intentionally resumable, not corrupt/incomplete
within an epoch. Existing runs frozen and unchanged. No candidate is deployed.

Code: reg_author_reproduction.py, train/admit/report/run_reg_author_reproduction.py.
Tests: exact orientation multiplicities and active boundary.5, author actualLR
and optimizer resume, complete model/RNG/batch resume, test exclusion and admission.
