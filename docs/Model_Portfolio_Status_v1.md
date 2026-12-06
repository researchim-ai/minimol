# Какие модели действительно есть

Проверено 3 декабря 2026. **Вся задуманная серия ещё не создана.**
Текущий каталог содержит 36 записей, включая references, baseline, обёртки,
ensemble, исторический acquisition pilot и четыре PLANNED-записи. Это не 36
готовых собственных продуктов. Число параметров ансамбля включает все компоненты.

## Обученные локальные модели

- **Reg / регуляторная ДНК:** собственные варианты примерно 2,05–3,94M.
- **RNA / трансляция 5UTR:** несколько поколений; новый single 62 753 параметра
  и фиксированный ансамбль трёх моделей 188 259. Есть exploratory MAE win над
  нашим matched reference; benchmark уже просматривался. Не все метрики лучше.
- **Mol / свойства:** растворимость и липофильность по 140 929 параметров;
  Ames 561 153; multitask pilot 296 580. Это конкретные endpoints, не универсальный
  ADMET predictor с подтверждённым качеством на всех задачах.
- **Tox / Tox21:** masked 12-head модель 297 612, трёхкомпонентный ensemble
  892 836 и calibration experiments уже существуют. Данные — training-архив
  с внутренним разбиением; official challenge test здесь не оценивался.

Это исследовательские веса, а не утверждение о публичном релизе или применимости
в клинике. Подробные протоколы и ограничения находятся в карточках каждого этапа.
Старые общие placeholders `minimol-rna` и `minimol-mol-small` не отменяют
наличие более поздних конкретных обученных моделей; их нельзя считать ещё двумя
законченными продуктами.

## Обучения вне текущего каталога

Исторический портфель шире последнего registry. Его нельзя потерять при аудите:

- **ADMET:** есть 22 сохранённых endpoint GNN-запуска примерно по 5,305M,
  наряду с baseline. Предыдущий аудит выявил проблемы identity/split и выбора
  primary metric. Нельзя объявлять их готовым leaderboard-сравнением. Перед
  новыми fit восстановить исходный pinned official test; конфликтующие train
  rows исключать отдельно, не менять состав test ради улучшения результата.
- **Edit:** существуют реальные neural pilots 904 544 / 909 792 параметра
  на эффектах регуляторных SNV, а не только SatMut baseline. Один seed и мало
  heldout parent families; нужны native replay и отдельная registry admission.
  Это не Precision drug-response prediction.
- **lentiMPRA:** существует context pilot 893 918 параметров. Другая постановка
  и источник, чем Gosai/Malinois; нужна отдельная карточка и replay.

Сохранённый result/metrics и совпавший hash подтверждают происхождение отчёта,
но сами по себе не подтверждают работоспособность весов сегодня.

## Незакрытые направления

- **Bind:** есть EGFR single-assay baseline, fusion-код и preset. Нет проверенного
  собственного multitarget binding candidate с соответствующей оценкой.
- **Precision:** архитектура и trainer не заменяют измеренные matched
  molecule/WT/mutant пары и эксперимент на них.
- **CDS:** сохранённый F1≈0,989 получен на synthetic smoke: восемь validation
  окон, `teacher_kind=synthetic_noisy_label`. Реальных genome/species holdout
  результатов это не устанавливает.
- **RetroRank:** 1 403 521 параметр, необученный прототип; public target audit
  выполнен, `training_ready=false`. Нужны verifier и train-only option labels.
- **Protein:** план/placeholder; полезная обученная protein модель не подтверждена.
- **Rank:** configuration/interface не являются проверенным multiobjective ranker.
- **Bio LLM:** SFT/export/backend plumbing есть; полезная обученная био-LLM
  с подтверждёнными endpoint/structured-output метриками не установлена.
- **Bio VLM:** ещё нужны reviewed paired image data и training backend.

Размеры 5M/15M/30M из исходного drug-discovery плана — исследовательские цели,
а не требование выпустить каждую размерность независимо от измеренной пользы.
Общий Core encoder также был опциональным экспериментом после отдельных задач.

## Что изменено и что дальше

Добавлены reviewed machine-readable карта
`configs/hub/model_coverage_v1.json` и offline-команда:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub model-coverage \
  --out artifacts/model_coverage_v1/report.json
```

Она проверяет SHA256 registry, всех непустых manifest, ссылок stability/transfer/
comparison и явно перечисленных исторических evidence; сообщает missing/mismatch,
понижает coverage при повреждении evidence и возвращает exit 2. При корректных
документах exit 0 означает исправность аудита, не научную победу или завершение
всех направлений. Данные/labels/веса команда не загружает, training не запускает.
Оценка уровня evidence — явная reviewed классификация, не автоматический вывод
о научной достоверности из названия файла. Карта не ищет все старые runs на диске.

Следующая очередь закреплена в `configs/research/bio_next_stage_v6.json`:

1. RNA: inference-only локальный пакет и новый reviewed heldout, без retuning
   уже оценённых test/human. Пакет не должен включать optimizer, labels и raw data.
2. Tox21: переиспользовать существующие panel/ensemble/calibration, не обучать
   заново дубликат из устаревшего пункта v5. Сначала проверить имеющиеся результаты.
3. Research sessions: persisted typed jobs, ресурсы, receipts и resume;
   без actor/REINFORCE и произвольных shell-команд.
4. Восстановить Edit/lentiMPRA и один ADMET endpoint; для новой модельной семьи
   подготовить измеренный multitarget Bind либо protein-fitness протокол.
   Источник, endpoint, групповой split и бюджет фиксировать до первого fit.

Публичная публикация данных/весов не выполнена и не автоматизирована этой командой.
Условия LOCAL_USE и source-specific review остаются прежними. Нового обучения
в этом этапе нет: исправлена фактическая карта готовности и очередь исполнения.
