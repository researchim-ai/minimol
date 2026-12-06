# Перераспределение dead weights в полезную rank capacity

Предварительный аудит source2 053 557params обнаружил21 457params scale-head,
которые mean-only forward вообще не вызывает. Убираем её (Identity) и добавляем
8направлений в projection56→64 за19 456params. Итог **2 051 556params**,
на2001меньше source; effective rank в момент старта остаётся56, capacity64.
Существующие projection factors/bias сохранены. Новые right directions берём
из остатка собственного dense teacher projection вне row span исходных factors,
new left columns строго0. Поэтому до обучения математическая функция та же,
с численной погрешностью matmul. Это не гарантия улучшения качества после fit.

Source — frozen437872df…db833fa /MAE0,378018638. Только после окончания
measured_refinement без нового quality/raw gain разрешена эта явно ограниченная
архитектурная проверка. Parent947,509057341s +preprofile11,975596507s сохранены/
списаны, original remaining58540,684957094s, новое allocation0. Предыдущий
measured fit действительно выполнил2эпохи/1255322presentations/2454updates;
его raw epoch0 идентичен source weights. No source replacement/hidden retry.

Все исходные используемые веса frozen. Только новые projection factors обучаются:
requires-grad tensors включают прежние columns, но gradient masks строго0 для
старых частей, AdamWweight_decay0. Реально обновляемых DOF19 456; все2051556
inference parameters учитываются. Весь encoder и assay heads фиксированы.
В отличие от нового внешнего corrective head, дополнительные DOF находятся внутри
уже обученной общей projection перед её прежними LayerNorm/GELU/heads.

Teacher — прежний собственный fixed50/50ensemble, не Malinois. Только train:
те же32768wide DNA и2048probe с исключением probe/calibration из repair.
Cache FP32 двух2048projection inputs и expanded mean остаётся только в GPU RAM,
без копирования экспериментальных labels. Loss MSE к fixed-teacher predictions,
16полных проходов по32768, batch1024, AdamW3e-4/WD0/cosine/clip1/seed11.
Это524288calibration presentations, не16эпох627661train, не новые измерения.
Best по teacher-MSE train-probe с включённым zero-output init, validation не
используется для factors/gradient/checkpoint selection. Затем один full-val58811
export. Runtime mean-only family новый, standalone, не требует teacher weights.

Один cap360sGPU0 на cache/teacher/profile/fit/export. После cache real cached-step
profile должен допустить все512updates с1.3margin+90sreserve. Wallcut incomplete,
нет автоматического resume/follow-on. Initial real-input parity max<1e-4/mean<1e-5,
cached/end-to-end parity проверяется; старые weights неизменны после fit.
Research gate:>=.25%MAE gain к source, negative paired locusCI и прежние.5%cell/
strata/RMSE nonregression guards. Legacy guard/Malinois сообщаются отдельно.
Raw init/failed candidate не называется новым quality winner. Дополнительная
capacity+repair — один recipe bundle, не доказательство единственной причины.
Known validation/CI не независимый test. Test/newdata/publication отсутствуют.
