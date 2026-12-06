# Два фиксированных улучшения сохранённого результата

Результат MAE0,381111869 /2 053 237params закреплён копией checkpoint, predictions,
отчёта, allocation и диагностик в `artifacts/reg_ensemble_lowrank_anchor_v1`.
Проверяемый manifest: `configs/models/reg_lowrank_research_anchor_v1.json`.
SHA256 checkpoint b17a08c8a410d20d576fbee6100188f5ecb50bc735d9105d68bbb6f78bded3eb.
Это frozen research reference, не public release и не изменение прежнего NO_GO
по legacy strong guard. Новые runs не пишут в исходные каталоги.

Гипотезы проверяются двумя заранее определёнными arms с тем же cap2 053 591:

1. **output_sensitive**: та же train-activation whitening/SVD калибровка2048,
   но каждый допустимый rank одного слоя оценивается по конечному output-MSE
   ансамбля на512TRAIN DNA. Все прочие слои на этот момент исходные dense.
   Затем deterministic greedy распределяет cap по этим ошибкам, удалив
   доминируемые intermediate ranks. Restore исходных модулей обязателен даже
   при исключении. Это приближение по isolated layers, не совместный оптимум.
   Repair те же8192TRAIN DNA ×16проходов, как в исходном опыте.
2. **diverse_repair**: исходные ranks и та же исходная SVD-инициализация,
   но repair32768TRAIN DNA ×4прохода. Включает прежние8192 и ещё24576,
   обходя неизменный2048train-probe; calibration/probe не входят в repair.
   Это matched число предъявлений131072 и1024updates, не большее compute
   за счёт дополнительных epochs. Данные/число проходов изменены вместе.

Оба начинают с raw factorization полного ансамбля, не с уже16раз обученного
anchor. Поэтому не приписывать эффект warm continuation. Seed11/FP32/128,
AdamW1e-4/WD0/cosine/clip1, fixed-teacher MSE и evalBN/dropout прежние.
Каждый checkpoint выбирается только по teacher-MSE на прежнем train-probe,
включая raw compressed init. Без экспериментальных labels в gradients,
Malinois supervision, validation rank sweep или test inputs/labels.

Выбранные два exports оцениваются на той же58811validation. Отчёт содержит
обе ветви, включая отрицательную, MAE/cell/strata/RMSE, output drift, locusCI
и hashes. Улучшение **исследовательского anchor**: MAE>=.25%better,
CI95(candidate−anchor)upper<0 и cell/strata/RMSE<=1.005anchor. Отдельно
прежний legacy compact guard и сравнение Malinois; критерии не смешивать.
Даже improved research arm не отменяет failed legacy gate автоматически.
Число arms и критерии фиксируются до запуска, новых arms по результату нет.
Многократно использованная validation и её descriptive CI не независимый test.

Один stage900sGPU0 в оставшемся исходном allowance59920,258659786s; новые часы=0.
Включает sensitivity, teacher predictions, оба repair, reload/full-validation.
Перед repair измеряется update time каждого disposable arm, admission всех
1024+1024updates с1.3margin+120sfinalizationreserve. При нехватке времени
NOT_ADMITTED, без укорачивания fixed горизонта. Частичные runs сохраняются,
не получают статус полного результата и не перезапускаются автоматически.
Архивы источников и новые данные не скачиваются, веса ignored/LOCAL_USE.
