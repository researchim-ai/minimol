# Первая frozen TEST-оценка42k-кандидата на новой когорте

Кандидат42,077parameters прошёл заранее определённый **наблюдаемый** критерий
на14references/8компонентах/22,281варианте. Он имеет меньшую MAE, но немного
меньшую корреляцию, чем Ridge. Статистическое превосходство над Ridge не
установлено. Эта14-reference когорта теперь **consumed**, как и отдельно
ранее использованный12-reference TEST.

## Протокол до чтения targets

`configs/research/megascale_holdout_v1.json` закрепил веса/код/источник,
метрики, четыре метода и QC до численных меток. Кандидат — существующий
`residual0.5`, ранее выбранный [TRAIN-CV](MegaScale_Train_CV_v1.md).
Новых fits, выбора seed, изменения strength, routing или калибровки не было.

Сначала проверены и сохранены все предсказания candidate/Ridge/ExtraTrees/
прежнего additive mean; `prediction_lock.json` связывает bytes прогнозов,
input cohort и protocol SHA. Только после проверки proof создан эксклюзивный
`assessment_started.json` и запрошен `ddG_ML` для14TEST WT_name.

Выбрана первая исходная строка каждого ключа(reference,mutation,variant),
как при подготовке. Не выбирается более удобный target из последующих копий.
Предварительно задан finite-only QC:>=99%finite,>=50finite variants/reference,
все14references/8компонент сохраняются. **Все22,281targets конечны**, ничего
не исключено. Повторный запуск assess отказывается до повторного target query;
даже прерванная попытка остаётся consumed. Numeric targets далее используются
только из cache для проверки, не запрашиваются повторно из raw Parquet.

Критерий прежний: component MAE ниже **обоих** Ridge и ExtraTrees, component
Spearman не ниже контроля с лучшей MAE минус0.01, reference MAE не выше его
ошибки×1.01. Это численный acceptance gate, **не** formal noninferiority test.

## Результаты

Component-macro MAE / Spearman:

- **42k candidate:0.646296 /0.616950**.
- Ridge602:0.653952 /0.622689.
- ExtraTrees64:0.726963 /0.553566.
- Предыдущее additive mean95,235parameters:0.680058 /0.588282.

Reference-macro MAE / Spearman:

- Candidate:0.666201 /0.629113.
- Ridge:0.671825 /0.630229.
- ExtraTrees:0.751955 /0.543060.
- Additive mean:0.713298 /0.566432.

MAE кандидата ниже Ridge примерно на **1.17%** по компонентам, выигрывает на
6/8компонентах и10/14references. Корреляция ниже Ridge на0.005739 по компонентам,
в пределах заданного допуска0.01. Не заявляется улучшение обоих показателей
против Ridge. Paired component-bootstrap интервал разности MAE
candidate−Ridge **[−0.020441,0.002436]** включает ноль.

Против ExtraTrees MAE ниже примерно на11.10%; интервал [-0.120715,−0.036542].
Против additive mean MAE ниже примерно на4.96%; интервал[-0.062569,−0.005364].
Оба обучены на том же fresh TRAIN с прежними hierarchical weights. Candidate
использует42,077parameters против95,235у additive mean — примерно в2.26раза
меньше. Это корректное сравнение с нашей прежней сетью **на этой когорте**,
не сравнение абсолютных MAE с прежним96kпакетом на другом12-reference TEST.

Bootstrap:20,000draws,seed20261209, равные компоненты с равными reference-весами
внутри. Интервалы описательные:8publisher/edit-screened компонентов не означают
8независимых лабораторий/доказанных семейств. Данные публичные, из того же
исследования Tsuboyama2023; независимая межлабораторная проверка не выполнена.
Source paths/CC-BY-4.0/атрибуция: `configs/data/megascale_expansion_v1.json`,
`LICENSES/MegaScale_Expansion_v1.md`. Ни общего SOTA, ни all-task superiority нет.

## Независимое воспроизведение

`scripts/check_megascale_holdout_v1.py` пересчитал4метода,14reference/8component
aggregation, QC, observed gate и bootstrap из cached targets, без raw-label reread.
Воспроизведены численные controls на всех22,281inputs и84распределённых native
записи кандидата/прежнего ансамбля. Максимальное расхождение4.77e-7.
Scientific manifest не включает live stdout/stderr: логи лежат снаружи `run`.

Артефакты: `artifacts/megascale_holdout_v1/run/{prediction_lock,assessment,manifest}.json`,
`artifacts/megascale_holdout_v1/{verification,execution_report}.json`.

## Локальный evaluated-пакет:42k и602 профили

`artifacts/megascale_evaluated_v1/package` и архив
`minimol-megascale-residual-42k-evaluated-v1.tar.gz`,186,209bytes.
Веса побайтово соответствуют pre-TEST модели, нового обучения при упаковке нет.
Внутренняя research-модель сохраняет creation-time статус; внешний evaluated API
добавляет завершённую quality receipt и `new_test_assessed:true` без изменения
прогнозов. Свободный выбор ещё не протестированных моделей по TEST не выполняется.

Два профиля уже входили в frozen TEST-протокол: default42k candidate и
самостоятельный602parameter Ridge. У первого меньше MAE, у второго немного
выше rank correlation и существенно меньше вычислений. Предоставление baseline
не меняет preselected candidate или критерий оценки.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.megascale_evaluated inspect

PYTHONPATH=src .venv/bin/python -m minimol.megascale_evaluated predict \
  --package artifacts/megascale_evaluated_v1/package \
  --input artifacts/megascale_evaluated_v1/example_input.json \
  --profile candidate --out /tmp/minimol-megascale-42k.json

PYTHONPATH=src .venv/bin/python -m minimol.megascale_evaluated predict \
  --package artifacts/megascale_evaluated_v1/package \
  --input artifacts/megascale_evaluated_v1/example_input.json \
  --profile ridge --out /tmp/minimol-megascale-ridge602.json
```

Контракт37–72canonicalAA,1–2несинонимичных замены; WT не обучался и отклоняется.
Raw upstream ddG regression score не является установленной экспериментальной
калибровкой, clinical рекомендацией или calibrated uncertainty. Ridge-profile
проверен в отдельном Python-процессе с запретом импорта Torch; он выполняет
только NumPy-вычисления, без загрузки нейросетей. Общая зависимость всего
репозитория от Torch этим не отменяется.

После распаковки архива оба профиля точно воспроизводят84распределённых
frozen TEST-прогноза, max_abs_error=0. Текущие зависимости переиспользованы;
installed-wheel/полностью чистая dependency installation для этого42kпакета
не проверены. Apache-2.0 для допустимых собственных весов, notices внутри.
Сырые данные/targets в архив не включены, нет public upload/default-series promotion.

## Дальше

Оба использованных TEST-набора теперь consumed. Не подбирать по ним новые
параметры, ансамбли или маршруты и не называть повторные оценки свежими.
Текущий результат можно представлять как компактную полезную regression-модель
с измеренным MAE/rank tradeoff и сильным линейным альтернативным профилем.
Следующий инженерный шаг — интеграция/проверка установки именно42kпакета;
следующий научный шаг — источник измерений с новыми контекстами и новым frozen
holdout, желательно другого исследования. Не обещать гарантированного выигрыша.
