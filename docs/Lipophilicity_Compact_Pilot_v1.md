# Lipophilicity: компактная residual-модель и воспроизводимый архивный test

4 декабря 2026 завершён второй endpoint после BBB на восстановленном ADMET
протоколе: три обучения, пять контролей, полный test, переносимые пакеты и
проверка native inference. Подтверждённого преимущества над Ridge/ExtraTrees нет.

## Данные и постановка

Использован закреплённый локальный архив TDC `lipophilicity_astrazeneca`:
2 701 TRAIN, 659 validation, 840 test. Источник описан на
[официальной странице TDC](https://tdcommons.ai/single_pred_tasks/adme/#lipophilicity-astrazeneca).
Дополнительные данные или внешние веса не загружались. Все test-строки и их
порядок сохранены. Точных identity/scaffold пересечений development с test нет;
near-duplicate и иной независимый assay-transfer не проверены.
В этом endpoint нет quarantine и неразбираемых test-структур.

Внутренний scaffold-group split собственный, seed11. Это не официальный TDC
multi-run training protocol, не новая независимая когорта и не leaderboard claim.
Архив публичный и мог использоваться в исторической работе проекта.
Старые веса, данные и оценки сохранены без изменений.

Предсказание относится к измеренному endpoint источника. Расчётный RDKit cLogP
используется как структурный baseline/признак и не считается новым измерением.
Модель учит residual к cLogP по настоящим исходным Y. Условия дополнительных
assays и клиническое действие не выводятся из этой задачи.

## Фиксированный рецепт

`configs/research/lipo_protocol_v1.json` закрепляет data-report и численный код
до первого fit. Morgan2048 radius2 с chirality + восемь RDKit descriptors:
MolWt, MolLogP, TPSA, HBD, HBA, rotatable bonds, ring count, FractionCSP3.
Только TRAIN задаёт нормализацию descriptors, residual mean/scale и fallback.

MLP 2056→32→16→1, SiLU/dropout0.1, **66 369 параметров**.
AdamW lr0.001/weight_decay0.01; batch256; L1 на стандартизованном residual,
что пропорционально MAE в исходной шкале. До160epochs, patience25 после30epochs,
не больше120секунд на fit. Чекпоинт по validation MAE, earliest tie.
Только GPU0, лимит8%памяти. Seed11/29/47 заранее зафиксированы, все fits завершены.
Фиксированное среднее трёх predictions: **199 107 параметров**.

Заранее заданные контроли:

- Ridge alpha10 на тех же стандартизованных признаках и residual target.
- ExtraTrees128, min_samples_leaf2, max_features0.5, seed11, те же признаки/target.
- Среднее Y пяти ближайших TRAIN-строк по Tanimoto, stable row tie order.
- Неподстроенный cLogP и медиана TRAIN.

Ridge/ExtraTrees используют squared-error fitting, нейросеть — L1; общий endpoint,
split, признаки и основная evaluation-метрика одинаковы. Это фиксированные
контроли без поиска по test, не исчерпывающий внешний benchmark.
Деревья экспортированы в численные массивы; pickle/joblib не используются.
Паритет их экспорта со sklearn проверен до test.

## Результат

Validation MAE single11/29/47:0.631145/0.628310/0.627855.
ExtraTrees0.607828;Ridge0.628147. Состав ансамбля после этого не менялся.
Single-пакет использует заранее выбранный seed11, а не лучший seed на test.

На всех840архивных test-строках:

- Fixed ensemble: **MAE0.594071**, RMSE0.792113, Spearman0.752871.
- Single11:MAE0.596222;single29:0.603081;single47:0.598046.
- Ridge: **MAE0.586879**, RMSE0.772596, Spearman0.747855.
- ExtraTrees: **MAE0.601433**, RMSE0.784702, Spearman0.730999.
- Tanimoto5:MAE0.806886;TRAIN median0.963357;cLogP1.269776.

Paired2000 bootstrap по480nonempty Murcko scaffold/acyclic canonical clusters.
Разница MAE ensemble-minus-Ridge:+0.007192,95%CI[−0.017127,+0.032363];
против ExtraTrees:−0.007362,CI[−0.053853,+0.038741]. Разницы с сильными
контролями неубедительны. Против Tanimoto5, медианы и cLogP интервалы ниже нуля.
Интервалы exploratory, без family-wise поправки. Сравнение не доказывает SOTA.

Все predictions и source-row IDs записаны до декодирования test Y.
Ни test-based selection, ни калибровка, ни смена состава ансамбля не выполнялись.
Отчёт: `artifacts/lipo_pilot_v1/assessment_agent_run/assessment/report.json`.
Предварительная фиксация: `artifacts/lipo_pilot_v1/predeclaration.json`.

## Пакеты и агент

В `artifacts/lipo_pilot_v1/bundle_{single,ensemble,ridge,extra_trees}_agent_run/bundle`
подготовлены четыре независимых от исходного dataset-кэша пакета:

- Single:269 623байта,66 369параметров.
- Ensemble:806 344байта,199 107параметров;три сети,не одна модель на66k.
- Ridge:10 311байт,2057коэффициентов;линейный контроль,не neural architecture.
- ExtraTrees:8 447 997байт с descriptor;размер деревьев не называется числом
  нейросетевых параметров. Размеры не включают runtime dependencies.

Пакеты содержат только веса/коэффициенты/деревья, нормализацию и descriptor.
TRAIN-молекулы, labels и reference memory Tanimoto в них не включены.
Требуется установленный Minimol с chem extra. Внутренние provenance-ссылки
сохраняются в metadata, но не открываются при serving.

```python
from minimol.lipo_inference import predict

result = predict("/absolute/path/to/copied/bundle", [{"smiles": "CCO"}])
```

Вход содержит только SMILES, выход — value/endpoint/valid_structure/fallback.
Invalid SMILES получает фиксированную медиану TRAIN и явный fallback.
Чужие поля, в том числе Y, отклоняются.

Все четыре пакета перенесены в temporary directory:659validation структур +
invalid-input воспроизведены точно с Python open-guard на исходные data/artifacts.
Guard — проверка зависимости serving, не security sandbox.
CPU/GPU0 max drift6.60e-7 при допуске1e-5. В оценщике native пакеты также
воспроизвели все840predictions точно до открытия Y.
Native/Hub/agent маршруты каждого пакета проверены.

Операции агента: `lipo.train`, `lipo.controls`, `lipo.bundle.export`,
`lipo.bundle.verify`, `lipo.assess` и общий `model.predict`.

## Права и очередь

LOCAL_USE наследуется из source-specific review в `LICENSES/data_registry.csv`.
Официальная TDC-страница не снимает неопределённость source-specific условий;
нового разрешения на распространение не заявляем. Все payloads остаются в
игнорируемом `artifacts/`; публичных загрузок, push/commit не выполнялось.

Завершены два endpoint на восстановленном каноническом протоколе — BBB и Lipo;
остальные20не закрыты этим этапом, даже если имеют исторические модели.
Следующие endpoint-specific рецепты фиксируются до обучения и оценки.
Solubility требует full-row invalid-SMILES fallback; PPBR и clearance-hepatocyte —
review repeated measurements. Для независимого улучшения уже оценённых BBB/Lipo
нужна новая заранее закреплённая когорта. Публикация выбранной серии остаётся
отдельным шагом после проверки прав и допустимых научных утверждений.
