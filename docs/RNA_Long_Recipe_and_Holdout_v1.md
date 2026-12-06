# RNA 40k: более полный training recipe и зафиксированная holdout-оценка

2 декабря 2026. Продолжение [трёхseed проверки CNN](RNA_Encoder_Stability_v1.md).
Цель — улучшить собственную небольшую модель и проверить, сохраняется ли выигрыш
за пределами validation, по которой выбирались checkpoints.

## Гипотеза и фиксированный эксперимент

В исходном рецепте у seed 11 и 29 лучшая MAE достигалась на последней, десятой
эпохе, train loss ещё снижался. Проверяем одну гипотезу: дольше обучать ту же
архитектуру и снижать learning rate после исходных десяти эпох.
Это **изменение training recipe и увеличение бюджета**, не новая архитектура.

Протокол: `configs/research/rna_long_recipe_protocol_v1.json`.
Fresh initialization, те же seeds 11/29/47, 40 065 параметров, исходные
196 526 train / 24 522 validation, те же target statistics, batch 256,
AdamW 0.001/weight decay 0.01, SmoothL1 beta 1 и gradient clip 1.
Первые 10 эпох точно повторяют исходные updates; затем 20 эпох с cosine decay
learning rate до 0.00005. Максимум 30 эпох / 150 секунд update/validation loop
на seed, CPU 2 threads. Выбор checkpoint по validation MAE, затем RMSE.
Неполная эпоха отбрасывается, незавершённый 30-epoch budget не проходит gate.

Заранее заданный development gate: средняя MAE ниже исходной CNN-серии хотя бы
на 2%, ни одного ухудшившегося matched seed. Никакого выбора удачного seed,
ансамблирования предсказаний или automatic sweep/retry.

Код: `src/minimol/research_rna_recipe.py`, отдельно от всех frozen runtimes.
Unit test проверяет точное совпадение исходного префикса, включая loss и validation.
На реальном train сравнение всех первых десяти эпох — обязательная проверка
до сохранения новой модели. Переписывание старых runs запрещено интерфейсом.

## Технические попытки

Первый запуск трёх fit параллельно замедлился из-за совместного использования CPU.
Все три достигли 150 секунд до завершения 30 эпох: 27 / 27 / 28 полных эпох.
Они сохранены в `artifacts/rna_long_recipe_v1/seed{11,29,47}_agent_run`, имеют
`INCOMPLETE_BUDGET`, не участвуют в итоговой confirmation и не попадают в test.
Их MAE около 0.3865–0.3869 — предварительные значения, не итог протокола.

Та же конфигурация и тот же numerical code повторены последовательно в
`serial_seed{11,29,47}_agent_run`. Причина — завершить исходный budget,
не отобрать лучший metric. `technical_attempt_audit.json` сохраняет ссылки,
хеши и число незавершённых эпох. Один общий последовательный orchestrator затем завершился сигналом 143 во время
seed29; сохранены request/logs, model/report не успели записаться, работающих
дочерних процессов после завершения не осталось. Seed29 повторён отдельной
командой в `recovery_seed29_agent_run`, seed47 — отдельной командой в
`serial_seed47_agent_run`. Numeric code, seed и 150-секундный лимит прежние.
Всего non-unit fit starts на этапе **семь**: три неполных walltime, один
прерванный инфраструктурой и три окончательных. Ресурсные ограничения и неудачные попытки не скрыты.

## Как устроен test

Заранее записан `configs/research/rna_final_evaluation_plan_v1.json`.
После development gate `freeze` фиксирует хеши всех трёх новых моделей,
всех трёх исходных CNN, трёх MLP и Ridge, план и исходный assembly manifest.
Только затем `evaluate` читает исходный pinned GEO payload и воспроизводит
старую normalization/split функцию, не создавая новый случайный split.

Train и validation должны точно совпасть с архивом по IDs, sequence и targets.
Проверяется отсутствие exact entity overlap test с train/validation. Собственный
sequence-hash holdout содержит 24 456 последовательностей; ранее он не оценивался
этой серией. **Source-wide QC исходно использовала outcomes**: это не полностью
секретный набор и не авторский test. Нет homology/near-neighbor гарантии,
независимой biological replicate или нового reporter/cell/chemistry.

Primary metric — среднее absolute error по трём seed, затем по test sequences.
Это сравнение серии одиночных моделей по 40 065 параметров, **не ансамбль**.
Показываются также MAE/RMSE/Spearman каждого seed и baseline.
Порог успеха: mean test MAE хотя бы на 2% ниже исходной CNN и верхняя граница
paired sequence-group bootstrap 95% ниже нуля для разности MAE.
Bootstrap: 1 000 draws, seed 11, условно на фиксированных моделях и exact sequence
группах; это не uncertainty по biological replicates или полному пространству seeds.
Сравнения с MLP/Ridge отдельные и не превращаются в SOTA.
Test не используется для выбора seed/checkpoint, калибровки или дообучения.
Повторная проверка сохранённых predictions — integrity/recomputation, не новый fit.

## Интерфейс среды

Typed operations: `rna.recipe.train/verify/summarize`,
`rna.evaluation.freeze/run/verify` и общий `model.predict`.
Пример train:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research run \
  configs/research/rna_long_recipe_seed11_v1.json \
  --out artifacts/my_long_rna_seed11
```

Сборка трёх моделей задаётся `configs/research/rna_long_recipe_collection_v1.json`.
Native CLI evaluation: `python -m minimol.research_rna_evaluation
summarize/freeze/evaluate/verify`. Новые output-каталоги должны быть пустыми;
протоколы и исходные artifact chains должны присутствовать локально.
Input inference сохраняет строгий context и directional 50nt ACGT spelling;
output — ribosomes_per_mRNA, prediction, не измерение.

Данные, predictions и веса остаются в ignored cache. Нет новых загрузок,
GPU, публикации или новых разрешений на внешние данные. Сохраняются LOCAL_USE
условия GEO/third-party rights; Apache-2.0 кода их не заменяет.

## Итог полного протокола

Все три финальных fit завершили 30 эпох. Validation MAE seed 11/29/47:
**0,385642 / 0,385463 / 0,386937**, средняя **0,386014**, sample std **0,000805**.
Это на **5,97%** ниже исходной CNN-серии (0,410509).
Лучшие epochs 30 / 29 / 28. Loop times 106,93 / 122,63 / 122,95 секунды;
это не полная стоимость этапа с техническими попытками. Для каждой исходной
неполной parallel attempt её полная история совпала с префиксом финального fit.

На зафиксированном holdout из **24 456** последовательностей mean seed MAE:
новый рецепт **0,386039**, исходный CNN **0,411501**, MLP **0,587428**,
Ridge **0,722158**. Снижение ошибки соответственно **6,19% / 34,28% / 46,54%**.
Test MAE новых одиночных моделей seed 11/29/47:
**0,386058 / 0,385400 / 0,386660**; каждый seed лучше соответствующего старого CNN.
Все три также лучше соответствующих MLP; RMSE и Spearman улучшились во всех
matched CNN парах. Primary gate пройден. Paired difference mean seed MAE
новый−исходный CNN **−0,025461**, descriptive bootstrap95
**[−0,027020; −0,023911]**, условно на фиксированных seeds и exact sequence groups.
Это проверенное улучшение нашего рецепта на собственном holdout,
не подтверждение SOTA или superiority над внешними RNA foundation models.

Канонические пути перечислены в `configs/research/rna_long_recipe_collection_v1.json`.
Artifacts: `artifacts/rna_long_recipe_v1`, включая summary, freeze lock,
evaluation report, сохранённые test predictions, `technical_attempt_audit.json`
и итоговый `status.json`. Scored test нельзя превращать в следующую validation.

У каждой новой модели есть model card. Registry **v11** сохраняет все старые
entry и добавляет `minimol-rna-seq-40k-long-v1` (seed11); **26 logical entries**
не означают 26 выпущенных нейросетей. Никакого выбора seed29 по меньшей test MAE.
Model cards отдельно показывают individual test и среднее серии, без ансамбля.
Runner **36 typed operations**. Native validation reload всех трёх моделей
проверен; общий agent inference на 32 rows совпал с saved predictions, max diff 0.
Saved holdout metrics и bootstrap пересчитаны и совпали. **138 tests PASS**,
Ruff PASS; один существующий Starlette/httpx deprecation warning.

Следующий этап для научного развития — новый reviewed контекст/replicate или
внешний benchmark с корректным author split и baseline reproduction.
Платформенная очередь — Reg adapter, research sessions и durable checkpoints
с optimizer/RNG/resume, чтобы инфраструктурное прерывание не теряло весь fit.
Frozen recipe/evaluation и старые runtimes не менять для дальнейших улучшений:
новая numerical версия должна иметь собственный модуль и отдельные артефакты.
