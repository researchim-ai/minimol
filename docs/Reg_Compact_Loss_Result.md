# Результат: MSE и авторский L1+KL не улучшили компактную модель

Оба трёхэпоховых дообучения1,884,227-параметровой ConstructReg завершены.
Training/validation и стартовый checkpoint одинаковые; test не открывался.
Полный протокол: Reg_Compact_Loss_Comparison.md, техническое восстановление
отчёта: Reg_Compact_Loss_Recovery.md. Повторного MSE training не было.

Стартовая validation MAE0.3869087765. Лучшие **новые обученные эпохи**:

- measured-MSE:0.3897672100, epoch2; последняя epoch3:0.3903406771.
- normalized author L1+5KL:0.3873065223, epoch2; последняя epoch3:0.3875268810.

В обеих arms selection сохранил исходный checkpoint (`best_step=0`), поэтому
`fit.best.mae=0.3869087765` не является улучшением от нового обучения. RMSE0.58143743
в best-report также относится к retained parent, а не к последней MSE-сети.
Текущий лучший компактный weak-KD checkpoint остаётся0.3861807105 на validation.
Malinois на той же validation0.3818242143; новая победа не получена.

Обе arms NO_GO_PILOT; восстановленный stage COMPLETED_LOSS_COMPARISON.
Итог `artifacts/reg_construct_loss_pair_recovery_v1/report.json`, проверенная сводка
`verified_summary.json`. Проверены frozen inputs, command/output receipts и
все вложенные output hashes. GPU0 execution stages474.799393926+475.779804877
=950.579198803s из исходного cap1200s; исправление launcher отдельно не является
обучением и не включено в эти950.58s. CPU11testsPASS, RuffPASS.

Фактический Malinois checkpoint использует `(MAE+5*KL)/6`, mean-reduction по
batch и клеткам; это подтверждено pinned metadata и первичным criterion.
В проекте этот loss уже применялся в других архитектурах. Проверка не поддерживает
гипотезу, что короткий переход текущего ConstructReg на author loss автоматически
устранит отставание. Она также не доказывает бесполезность L1KL при обучении с нуля:
стартовые признаки и cosine horizon здесь зафиксированы для короткого refinement.

Продление этих двух arms, случайный подбор коэффициента или test-based selection
не запускаются. Следующий рецепт требует отдельной гипотезы о представлениях,
переносе pretraining или более полном обучении под целевой objective, с измерением
train/validation gap и предварительным compute admission. Победа ансамбля по
публичному test MAE остаётся отдельным результатом; она не переносится на student.
