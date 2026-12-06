# Tox21: баланс scaffold и качество решений

Этап выполнен 1 декабря 2026. Сохранены исходные сети и все предыдущие runs.
Новых обучений сетей, загрузок данных, GPU-запусков и публикаций не было.
Это продолжение анализа уже просмотренного development, а не независимый test.

## Что сделано

Протокол до запуска: `configs/hub/panel/group_calibration_v3.json`.
Реализация: `minimol.hub.panel_group_calibration`; операционные экспорты и replay:
`minimol.hub.panel_group_runtime`. Старые численные модули с SHA-pins сохранены.

Для каждого из фиксированных seed11/29/47 и равномерного ансамбля всех трёх
проверены identity, temperature и Platt. В каждой обучающей calibration-fold
вес измеренной молекулы обратно пропорционален числу измерений её scaffold
для данного head; веса нормализуются к среднему 1. Таким образом каждая группа
имеет равный суммарный вес. Пропущенные метки исключаются отдельно по head.

Выбор выполняется в трёх GroupKFold только calibration. Минимальный group-mean
OOF Brier может заменить identity, только если и molecule-mean, и group-mean
Brier улучшаются минимум на 1%, а верхние границы обоих описательных парных
group-bootstrap интервалов ниже нуля. Иначе сохраняется identity.
Температура ограничена [0.25,4], Platt C1/liblinear допускает только положительный
slope. Малое число меток/классов/групп означает отказ от калибровки.

Все четыре решения записаны в `selection.json` **до чтения validation**.
Сам выбор checkpoint старых сетей использовал validation. Протокол v3 также
разработан после просмотра предыдущих development-результатов: это не полностью
слепой эксперимент. Bootstrap после выбора кандидата остаётся эвристикой,
а не гарантией multiple-testing, OOD или корректной calibration.

## Результаты предсказаний

Macro Brier по 12 assay, исходный → новый:

- Seed11: **0.054535 → 0.053438**, снижение примерно **2.01%**.
- Seed29: **0.054348 → 0.054299**, снижение примерно **0.089%**.
- Seed47: **0.054964 → 0.054964**, все головы сохранили identity.
- Равномерный ансамбль: **0.053728 → 0.053572**, снижение примерно **0.290%**.

Средний Brier трёх отдельных seed: **0.054615 → 0.054234**. Ансамбль не является
четвёртым независимым seed. Macro AUROC не меняется: положительные монотонные
преобразования сохраняют порядок внутри каждого assay. Для ансамбля это
**0.830232**, AUPRC **0.489625**.

Macro scaffold-mean Brier ансамбля: **0.048346 → 0.048031**.
Это равное взвешивание scaffold внутри каждого assay, затем равное усреднение
12 assay; оно описывает другую целевую популяцию, чем molecule-mean Brier.

У старого LogReg Brier **0.053626**, поэтому новый ансамбль точечно немного
лучше по Brier и лучше по AUROC. Разница Brier мала, отдельное подтверждение
её статистической устойчивости здесь не выполнено. Превосходство над внешними
работами или на независимом test не установлено. Seed11 имеет меньший Brier,
но уступает ансамблю по ранжированию; победитель по одному числу не назначается.

Размеры с учётом fitted scalar parameters:

- Seed11 и seed29: **297617 = 297612 neural + 5 calibration** каждый.
- Seed47: **297612**, без калибровки.
- Ансамбль v3: **892837 = 3 × 297612 + 1 calibration**.
- Исходный raw-ансамбль: **892836**, три сети, без калибровки.

## Проверка выбора измерений

Выполнены **пять** replay: четыре экспорта v3 и ранее не проверенный raw-ансамбль.
Во всех сохранены прежние 28 пулов по 8 кандидатов, private outcomes, бюджет
12 из 24 возможных измерений, шесть стратегий, 20 повторов random и все точки
кривых 0–12 запросов. Изменились только предсказания. Проверены повторным
проигрыванием **все стратегии и все точки**, а не только финальный результат.

Для прежней стратегии `assay_uncertainty` на бюджете 12:

- Старый seed11 с безусловным Platt v1: accuracy **98.6607%**, profile Brier
  **0.013438**, логически подтверждено **24.1071%** профилей.
- Raw-ансамбль: accuracy **98.6607%**, profile Brier **0.013688**,
  подтверждено **31.6964%**.
- Ансамбль v3: accuracy **97.7679%**, profile Brier **0.021704**,
  подтверждено **29.4643%**.
- Seed11 v3: accuracy **97.3214%**; seed29 и seed47 v3: **97.7679%**.

Raw-ансамбль против v1: разница accuracy 0, описательный парный CI95
[-0.013393, +0.013393]; разница profile Brier +0.000249, CI95
[-0.011942, +0.012321]. Доля подтверждённых профилей выросла на **7.5893 п.п.**,
CI95 [+4.0179, +11.1607 п.п.]. Интервалы условны на фиксированных обученных
моделях и development-пулах, а не на всём процессе поиска и обучения.

Подтверждённый профиль — логический вывод из имеющихся измеренных binary
меток: найден active assay или проверены все три и все inactive. Это не
клиническая безопасность, не оценка доверительной вероятности и не лабораторный
результат. Пулы отобраны по наличию полного трёх-assay профиля.

**Улучшение marginal Brier не перенеслось на decision quality.** Калибровка
изменяет порядок запросов и heuristic OR-profile probability. Для профиля
используется произведение вероятностей inactive, предполагающее независимость
голов; её корректность отдельно не установлена. Наблюдаемый провал не доказывает,
что именно это предположение является причиной.

Ни новый calibrator, ни стратегия автоматически не назначаются основными.
Все четыре экспортированы по заранее фиксированному протоколу. Реестр остаётся
`model_series_v6.json` с 21 записью; диагностические экспорты не объявлены релизами.

## Как использовать

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python -m minimol.hub.panel_group_calibration run \
  data/processed/tox21_panel_v1 \
  --bases artifacts/tox21_panel_v1/model \
          artifacts/tox21_followup_v2/seed29 artifacts/tox21_followup_v2/seed47 \
  --out artifacts/NEW_GROUP_CALIBRATION_RUN

PYTHONPATH=src .venv/bin/python -m minimol.hub.panel_group_runtime export \
  artifacts/NEW_GROUP_CALIBRATION_RUN --name ensemble3 --out artifacts/NEW_GROUP_PREDICTOR

PYTHONPATH=src .venv/bin/python -m minimol.hub.panel predict \
  artifacts/tox21_group_calibration_v3/predictor_ensemble3 \
  --input /tmp/molecules.jsonl --out artifacts/NEW_PREDICTIONS.json

PYTHONPATH=src .venv/bin/python -m minimol.hub.panel_group_runtime benchmark \
  artifacts/tox21_group_calibration_v3/predictor_ensemble3 \
  --reference artifacts/tox21_panel_v1/benchmark --out artifacts/NEW_FIXED_POOL_REPLAY

PYTHONPATH=src .venv/bin/python -m minimol.hub.panel_group_runtime verify-benchmark \
  artifacts/tox21_group_calibration_v3/benchmark_ensemble3_raw
```

`minimol.hub predict` также поддерживает новый schema. Веса и исходные данные
не копируются в код: экспорты ссылаются на проверяемые diagnostic/base runs.
SHA-проверки защищают от случайных изменений; это не криптографическое
доказательство авторства. Для переносимости нужно сохранять всю цепочку runs.
Данные, веса и private outcomes остаются в ignored local cache, права источника
LOCAL_USE не расширялись. Документация и код не предоставляют права публикации.

## Следующий исполнимый этап

1. Зафиксировать целевую задачу: точность/ошибки профиля при стоимости измерений,
   а не считать marginal Brier единственным критерием. Сохранить одновременно
   profile Brier, false-active/inactive, coverage и кривые по бюджету.
2. Собрать candidate+assay train/calibration пулы с известными тремя метками,
   разделённые по scaffold; validation-пулы текущих replay не использовать
   для обучения actor или выбора его гиперпараметров.
3. До обучения зафиксировать один bounded CPU пилот acquisition-policy на
   frozen raw predictor, сравнить с прежними шестью стратегиями и константой.
   Проверить, добавляют ли истории измерений пользу; не объявлять superiority
   на основании synthetic labels или одного удобного бюджета.
4. Отдельно проверить joint/profile model на измеренных train-профилях против
   текущего independence heuristic. Никакой замены отсутствующих исходов
   предсказаниями учителя. Этот этап требует нового протокола и source version.
5. После заморозки модели и decision protocol — заранее определить независимую
   оценку и правила доступа к heldout. Не продолжать подбирать calibrator
   на уже многократно просмотренном development.

## Проверки и артефакты

Корень `artifacts/tox21_group_calibration_v3/`: seal, folds, validation predictions,
четыре predictors, пять benchmark, replay verification, CLI probes и status.
64 unit/regression tests прошли, Ruff прошёл; одно ранее известное предупреждение
Starlette/httpx. Тесты проверяют веса scaffold, инвариантность temperature к
дублированию группы, разделение folds, dual risk guard, missing/rare labels,
seal-before-validation, неизменность весов, reload parity, одинаковые private
outcomes и отказы при изменённых файлах. Официальный test не скачивался.
