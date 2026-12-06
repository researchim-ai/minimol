# Ближайшая цель: сильный компактный Reg на реальных данных

**Обновление результата:** все9runs и independent follow-up завершены. Positional
прошёл official chromosome test: Brier0.08607769 vs Huber0.09030734 (gain4.68%),
CI95% paired delta[-0.004702,-0.003728], assay-choice +0.89п.п. Release NOT_READY,
LOCAL_USE. Источник: `artifacts/reg_independent_followup_v1/evaluation/result.json`.
Test уже открыт и больше не является новым независимым holdout для тюнинга.
Описание running ниже сохранено как история протокола.

Обновление: завершены6/9runs (seeds11/23), идёт seed47. Уже подготовлен отдельный
[research SDK/CLI и локальные bundles](Reg_Tiny_Inference.md); это не promotion
до завершения confirmation/test gates.

17 ноября 2026. После уточнения цели основной приоритет — регуляторный прогноз
по DNA и его независимая оценка. Synthetic Decision не является доказательством
биологической точности; новые LoRA runs сейчас не запускаются.

## Что хотим получить

Компактный encoder около0.6–0.7M параметров: DNA → активность и вероятности
превышения заданных порогов для K562/HepG2/SK-N-SH. Проверяем, выигрывает ли он у
сопоставимого Huber regression baseline. Следующий продуктовый сценарий — выбирать
кандидатов для эксперимента по прогнозам и неопределённости. Новая архитектура
или рост до1M/2M/5M требуют подтверждённой пользы; заранее superiority не заявляется.

Это первая вертикаль серии Reg/ADMET/CDS/Rank. На этом этапе нет основания
объявлять весь набор моделей обученным или сравнение с внешними SOTA выигранным.

## Что реально выполняется

Активный stage: `artifacts/reg_biological_confirmation_v3` на GPU0.
Свежие seeds11/23/47 × huber/distribution/positional,20epochs,patience5,
batch128,lr3e-4,AdamW,cosine,bf16. Length-grouped sampler сохраняет все534372
train objects, перемешивает группы батчей и поддерживает checkpoint resume.
Все методы используют одинаковый pipeline и budget; historical checkpoints не
подмешиваются в подтверждение.

Короткий controlled throughput profile на GPU0:4728→7362examples/s,1.557×.
Полный positional2epoch profile завершён за164.23s внутри trainer,167.50s job;
peak<20GiB, speed gate≤300s PASS. Старые570/612s profiles были на GPU1 в других
условиях: не приписывать всю разницу одной оптимизации или считать это чистым
межкарточным сравнением. Полный новый профиль удовлетворяет исходному admission.

Budget admission: прогноз3×3 серии с20%engineering margin16625.99s,
в остатке25992.38s на момент проверки — PASS. Это прогноз, не гарантия времени.
Первый настоящий20epoch job `seed11_huber` уже работает.

В orchestration была ошибка: bare `--stage` унаследовал старый array stage.
Она остановила budget step до начала длинного train. Исправлена новым immutable
recovery plan; profile/admission receipts импортированы и проверены без повторного
обучения, прежние попытки/время не удалены. v1/v2 journals — история, не активные jobs.

Исходный8h cap сохраняется. Все negative profiles, подготовка кэша и ожиданиеGPU
учтены:2629.70s до нового stage, его cap26170.30s включает профиль и recovery attempts.
Независимая оценка тоже допускается только при остатке этого же budget. Ранее
указанный historical6h allowance не отменён; новый платный compute не используется.

## Как выбирается кандидат

`report_reg_biological_confirmation.py` проверяет receipts всех9jobs и заново
вычисляет Brier по predictions. Требуются≥2%relative gain, adjusted paired
interval-group CI97.5%<0 для двух сравнений и отрицательная delta каждого seed.
Seed dispersion показывается отдельно, не подменяется количеством locus groups.

Дополнительный guardrail из исходного плана теперь реализован: средняя assay-choice
accuracy не должна падать больше1п.п. против Huber. Используются объекты со всеми
измеренными assays и уникальным лучшим measured assay; ties не получают произвольную
argmax-метку. MAE каждого assay показывается отдельно. Среди прошедших методов
выбирается минимальный mean development Brier, при равенстве — меньшая модель,
затем имя. Всё это фиксируется до test access. Release всегда NOT_READY.

## Независимая оценка подготовлена условным продолжением

`artifacts/reg_independent_followup_v1/status.json`: тихий локальный follower,
который ждёт завершения9jobs и PASS_FOR_INDEPENDENT_EVALUATION. Никаких сообщений
другим людям/публикаций он не отправляет.

При NO_GO, failed stage, source drift, истёкшем deadline или недостатке прежнего
budget он останавливается **без открытия test labels**. При PASS и остатке≥1800s:

1. `freeze_reg_evaluation.py` повторно проверяет confirmation из predictions и
   фиксирует selected recipe, все6checkpoints (3candidate/3Huber), thresholds,
   temperature/constant regression scale, data/code hashes и runtime versions.
   Ни labels, ни test parquet columns для этого не читаются; data SHA считается
   как integrity hash файла.
2. Перед label access `reg_holdout_data.py` читает только sequence/chromosome/locus
   metadata. Требует chromosome-disjointness и отсутствие exact/RC train overlap.
   Conservative interval components дополнительно объединяют exact/RC identities.
   Нужны≥30groups. Широкая homology-independence этим не утверждается.
3. `evaluate_reg_independent.py` один раз открывает official chromosome test;
   scaler/model/calibration остаются frozen. Один предвыбранный метод сравнивается
   с Huber, без подбора seed/threshold/temperature на test. Paired seed-average
   deltas и interval-group CI95%, per-assay MAE и assay-choice guard сохраняются.
4. При любом результате test нельзя использовать для дальнейшего тюнинга и затем
   объявлять его повторно независимым. Ошибка тоже оставляет one-shot access marker;
   автоматического повторного открытия того же protocol нет.

Follower имеет фиксированный deadline, work cap1800s и максимум300s ожиданияGPU
после freezing. Он не занимаетGPU до окончания своей training серии и не трогает
чужой проект наGPU1. CUDA inference float32/batch128 соответствует probability map;
CPU mode не подставляется молча. End-to-end protocol проверен на synthetic fixture,
но настоящий holdout пока **не открывался**.

Official chromosome test — независимость от текущей training/selection выборки,
а не доказательство переносимости на другое исследование или клинической пригодности.
Публичный релиз и юридическая проверка не автоматизированы: Malinois/derived weights
остаются LOCAL_USE, redistribution:no. Данные/веса остаются локальными.

## Дальше по исходу

- Если development NO_GO: разобрать per-assay/seed ошибки; не открывать test и не
  масштабировать все модели ради прохождения gate.
- Если test NO_GO: сохранить независимый отрицательный результат; последующие
  изменения требуют другого честного holdout для нового подтверждения.
- Если test PASS: подготовить воспроизводимый inference bundle/model card и
  следующий сравнимый эксперимент1M/2M или clean5M baseline. Не заявлять superiority
  ко всем моделям по одному компактному Huber comparator.
- ADMET подключать отдельным data/rights/split protocol после работающего Reg
  сценария. Decision curriculum остаётся подготовленным исследованием, не ядром
  доказательства биологической пользы.

Проверки:260tests passed,1slow deselected; Ruff/diff checks. Тесты покрывают assay
regression при хорошем Brier, leakage/RC и conservative grouping, freeze без test
reads, protocol tampering и follower budget/quality gates. Реальное обучение CUDA
идёт; независимая оценка ждёт допуска. Новых downloads/commits/push не было.
