# Зафиксированный результат и два завершённых улучшения

Прежняя модель **2 053 237 params / validation MAE0,381111869** сохранена
отдельно в `artifacts/reg_ensemble_lowrank_anchor_v1`: checkpoint, predictions,
report, allocation, verified summary и дополнительные метрики. Все SHA проверены
до и после экспериментов. Manifest:
`configs/models/reg_lowrank_research_anchor_v1.json`. Исходный checkpoint и
копия имеют прежний SHA b17a08c8…bded3eb. Это фиксация research reference,
без публикации весов или отмены прежнего failed legacy guard.

## Результат новых экспериментов

Один общий900s cap, фактически **420,089s /7,00min**, GPU0. Новых часов,
GPU1, внешних данных или test inputs/labels не использовалось. Две ветви и
критерии были определены до запуска; оба результата сохранены.

**Output-sensitive allocation:** **2 053 557 params**, validation MAE
**0,378018638**. Относительно frozen reference MAE лучше на **0,8116%**,
все три клетки, weak/moderate/strong MAE и RMSE улучшились. Research-anchor
gate пройден: >=.25%MAE, отрицательный paired locusCI и nonregression guards.
Размер в2,000034раза меньше Malinois4 107 183.

**Diverse repair при старых рангах:** те же2 053 237 params, MAE
**0,380970672**. Выигрыш к anchor всего0,037%; CI95 изменения
**[-0,00068971; +0,00042432]**, включает ноль. Статус NO_GO_RESEARCH.
Этот вариант не заменяет ни anchor, ни новый вариант.

Обе ветви имеют131072repair предъявления и1024updates; FP32/128, cosine,
AdamW1e-4/WD0, fixed-teacher MSE, evalBN/dropout. Первая использует8192train×16,
вторая32768train×4. Обе стартуют с raw SVD-factorization исходного ансамбля,
а не с уже обученного anchor. Train-probe2048 не включён в wide repair.
Это не1024updates/16epochs по всем627661train.

В первой ветви ranks выбирались по итоговому output-MSE на512train DNA:
проверено468options для32слоёв, остальные слои при каждом измерении исходные.
Выбор факторов по2048train activation covariance, repair и checkpoint selection
только по train. В частности, projection получилrank56 вместо24 при прежнем
общем cap; нельзя приписывать весь эффект только этому слою. Совместный output
оптимум greedy не гарантирует. Сравнение с anchor поддерживает пользу этого
allocation-рецепта; diversity при старых ranks такого эффекта не дала.

У первой ветви выбран repair epoch14: train-probe teacherMSE0,00656275 против
0,01345498 у frozen reference. Полная validation оценена после выбора checkpoint;
между двумя заданными ветвями итоговый research-кандидат выбран по validation.

## Сравнение с Malinois на тех же58811validation DNA

Средняя MAE: **новая0,37801864 / Malinois0,38182421**, преимущество **0,9967%**.
Paired locusCI95(candidate−Malinois): **[-0,00745319; -0,00046024]**.
Против anchor: **[-0,00412139; -0,00203991]**. Оба интервала ниже нуля,
но descriptive: не учитывают весь адаптивный поиск по этой validation,
не заменяют независимые seeds и внешний holdout. Test в этом этапе не оценивался.

MAE K562/HepG2/SK-N-SH:
**0,38502414 /0,34950456 /0,39952721** против Malinois
**0,38809335 /0,35304669 /0,40433260** — ниже во всех трёх клетках.
Weak0,24214793 и strong0,76592102 ниже Malinois0,25967283/0,77191514.
Moderate0,36234039 всё ещё хуже Malinois0,34744702.
RMSE **0,57830658** лучше anchor0,58259170, но хуже Malinois0,56956707.
Pearson0,90651536 и Spearman0,85192922 тоже ещё ниже Malinois
0,91051781/0,85379602. Универсального превосходства не заявляем.

Старый legacy guard относительно weak-KD1,884M остаётся failed: его strong
MAE0,75302644 лучше новой0,76592102. **IMPROVED_RESEARCH_CANDIDATE** означает
прохождение заранее заданного сравнения с frozen anchor, не пересмотр старого
promotion gate и не public release. Тот же legacy guard отражён отдельно
в обоих reports и новом manifest.

## Веса, проверки и продолжение

Новый manifest: `configs/models/reg_lowrank_research_v2.json`.
Checkpoint: `artifacts/reg_lowrank_improvements_v1/output_sensitive/candidate.pt`.
SHA256: `437872df6967f31157df8b48e9210ca1a4e76973630c207fa8fc7f9dfdb833fa`.
Самостоятельный inference: прежний `scripts/predict_reg_lowrank.py` с этим
checkpoint/SHA; первоначальные два teacher checkpoint не нужны. CLI smoke
на3DNA выполнен. CPU reload на32реальных validation inputs: GPU maxdelta
0,00036258/mean0,00006740 при допуске0,0005. Не bit-exact CPU/GPU claim.

Проверены stage receipts, frozen inputs, все вложенные output SHA и обе версии
anchor. **5 новых CPUtests PASS /Ruff PASS**: важность слоя на выходе, Pareto,
restore при исключении, исключение train-probe из wide repair, export/report.
Сводки: `artifacts/reg_lowrank_improvements_v1/{report,verified_summary}.json`;
CPU/runtime diagnostics в `artifacts/reg_lowrank_improvements_runtime_v1`.
Модели/массивы ignored/LOCAL_USE; в tracked source нет новых данных или весов.

Следующий приоритет — moderate/RMSE и strong относительно старого compact:
исследовать измеренное supervised уточнение при сохранении новой MAE.
Простое копирование исходного teacher не гарантирует это: даже полный ансамбль
имеет moderate0,35738794 хуже Malinois0,34744702 и strong0,76073629 хуже старого
compact0,75302644. Нельзя обещать устранить эти разрывы одним дальнейшим KD.
Перед новым fit зафиксировать loss/бюджет и guards к новой версии, затем
подтвердить выбранный рецепт независимыми seeds. Новый fit после этих двух
ветвей не запускался, ранги по validation не перебирались.
