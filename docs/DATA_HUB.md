# Minimol Data Hub

Обновление: [расширение v2](Hub_Expansion_v2_Result.md) добавляет metadata-only
поиск более крупного ChEMBL assay, AMES, профиль повторных измерений и сравнение
линейной модели с ExtraTrees. [RNA и нейросетевой пилот](Hub_RNA_Neural_v1.md)
добавляют GEO-коннектор, подготовку RNA/MRL и компактную AMES-сеть.
Текущий каталог по умолчанию `sources_v8.json` содержит 39 позиций;
`model_series_v15.json содержит 29 записей, включая плановые семейства;
для трёх regression candidates добавлена [проверка трёх seed](Regression_Stability_v1.md).
Добавлен [RNA sequence encoder 40k](RNA_Sequence_Encoder_v1.md);
[проверка трёх seed](RNA_Encoder_Stability_v1.md) дала среднюю MAE 0,4105 на development.
[Улучшенный RNA recipe и own holdout](RNA_Long_Recipe_and_Holdout_v1.md):
MAE 0,386039 против исходного CNN 0,411501 на 24 456 test rows; 40 065 params,
три seed, не внешний benchmark.
[RNA transfer](RNA_Replicate_Transfer_v3.md) добавляет reviewed replicate1 и
строгую evaluation-only подготовку: 840 unseen после exact/Hamming1 exclusion,
выигрыш на новой реплике не подтверждён. Generic training assembly для неё не готов.
[Rank benchmark](RNA_Author_Style_Benchmark_v1.md) добавляет fresh обучение обеих
архитектур на260k author-style train и общий20k test: tiny уступает reference,
но в11,85раза меньше. GPU0 opt-in и durable checkpoints; exact authorIDs не подтверждены.
Registryv13/28logicalentries включает отдельный reference,не28своихрелизов.
[Gated37k development](RNA_Gated_Development_v1.md) добавляет собственный37153param
кандидат:MAE.291837 vs same30epoch reference.338759 на новой validation20k внутриtrain.
Pipeline исключает113fitneighbors;239887train. Это selecteddevelopment,не finaltest.
49agent operations; registryv14/29logicalentries,sourcecatalogv7/38безновыхзагрузок.
[Gated37k: три seed](RNA_Gated_Confirmation_v1.md) — средняя MAE0,292989
против reference0,333434,выигрышвовсехпарах,default11сохранён. Runtime/статистика/
inference проверены. Runner53операции,registryv15/29logicalentries.
GSM3130443 добавлен **только metadata_only/REVIEW_REQUIRED**: target CSV/labels
не скачаны,annotation/payloadreview ещё требуется;это не ready dataset.
Последнее расширение — [собственные Mol/RNA регрессоры](Compact_Regression_Series_v1.md),
три local research candidates с карточками и общим inference.
[Molecular Studio](Studio_Molecular_Acquisition_v1.md) добавляет общую модель
на четыре endpoint и первый обученный acquisition-agent с контрольным benchmark.
v1/v2/v3/v4-файлы и recipes сохранены. Две новые записи Tox21/ToxCast — только
metadata/review, без загрузки данных и разрешения обучения.
[Карта доменов и измеренных панелей](Domain_Coverage_and_Next_Benchmark.md)
поясняет ограничения прежнего четырёхзадачного benchmark.
[Tox21 measured panel](Tox21_Measured_Panel_v1.md) добавляет отдельный reviewed
training-only источник,12-head predictor и candidate+assay replay. Общие
карточки Tox21/ToxCast остаются review-only; новый точный источник LOCAL_USE.

[Баланс scaffold и качество решений](Tox21_Group_Calibration_v3.md): калибровка
улучшила marginal Brier, но ухудшила decision accuracy. Добавлены четыре
проверяемых prediction-экспорта и пять replay; raw-ансамбль сохраняет 98.66%
accuracy и подтверждает 31.70% профилей. Автоматической замены модели нет.

[Обучаемый выбор измерений](Tox21_Acquisition_Actor_v1.md): отдельный actor
обучается на train-пулах, выбирается через calibration и действует по public
observation. Первый пилот воспроизводим, но лучший простой baseline не побеждён.

Minimol объединяет каталог данных, подготовку воспроизводимых сборок, обучение
собственных моделей и environments. Это первый работающий вертикальный срез,
а не полный каталог всех доступных в интернете данных.

## Что реализовано

- 32 записи в `configs/hub/sources_v1.json`: 22 локальных TDC endpoint,
  SatMut2019, один reviewed single-assay ChEMBL37 и восемь discovery-записей.
- Поиск по домену/названию, карточки источников и отдельные проверки URL.
- Ограниченный сетевой коннектор ChEMBL: один target/assay/endpoint, проверка
  релиза до и после загрузки, локальный snapshot, URL и SHA256.
- Snapshot существующего локального TDC/SatMut cache; это не свежая upstream
  загрузка. При отсутствии такого cache нужен соответствующий старый загрузчик.
- Lock и декларативный recipe с версиями, SHA256 и pin кода подготовки.
- Нормализованные Parquet-разделы, аудит exact/RC identity и групп, карантин
  конфликтующих train-строк. Evaluation-строки исходника не переписываются.
- CPU baseline, отчёты, сравнение с константой, сохранение модели и prediction.
- Экспорт измеренных train/validation пулов в существующий Minimol-Env.
- Каталог серии моделей: три сохранённых собственных Reg-модели, три CPU
  baseline и четыре явно планируемых семейства. Наличие плановой записи не
  означает готовых весов. Не все прошлые экспериментальные модели уже внесены.

Старые train CLI и исходный license registry не изменены. Новый интерфейс:
`PYTHONPATH=src .venv/bin/python -m minimol.hub` из корня репозитория.
После установки пакета доступен `minimol-hub`. RDKit нужен для химических
адаптеров; базовые зависимости — pandas/pyarrow/scikit-learn/scipy/pydantic.

## Каталог и доступность

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub list
PYTHONPATH=src .venv/bin/python -m minimol.hub list --query lipophilicity
PYTHONPATH=src .venv/bin/python -m minimol.hub list --domain molecule_target
PYTHONPATH=src .venv/bin/python -m minimol.hub show chembl.egfr_ic50
PYTHONPATH=src .venv/bin/python -m minimol.hub models
PYTHONPATH=src .venv/bin/python -m minimol.hub check chembl.egfr_ic50 \
  --out artifacts/hub_checks/chembl.json
```

`list` проверяет только наличие локального файла, не сетевую доступность.
`check` проверяет URL и записывает время; HEAD может быть запрещён сервером,
поэтому ошибка не доказывает отсутствие набора. Эта проверка не обновляет права,
версию источника или training-ready статус. REVIEW_REQUIRED/metadata_only
не проходит в lock/build. Никаких фоновых расписаний или автоматического
скачивания всех каталогов не создаётся.

## Сквозной путь: молекулярное свойство

При наличии существующего reviewed TDC cache:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub lock tdc.lipophilicity_astrazeneca \
  --out data/raw/my_hub/lipophilicity.lock.json
PYTHONPATH=src .venv/bin/python -m minimol.hub recipe \
  --lock data/raw/my_hub/lipophilicity.lock.json \
  --out configs/hub/recipes/my_lipophilicity.json
PYTHONPATH=src .venv/bin/python -m minimol.hub build \
  --recipe configs/hub/recipes/my_lipophilicity.json \
  --out data/processed/my_hub/lipophilicity
PYTHONPATH=src OMP_NUM_THREADS=2 .venv/bin/python -m minimol.hub baseline \
  data/processed/my_hub/lipophilicity --out artifacts/my_hub/lipophilicity
PYTHONPATH=src .venv/bin/python -m minimol.hub verify data/processed/my_hub/lipophilicity
```

Рецепты не содержат исходные таблицы. Они требуют наличия payload с точным SHA:
если upstream исправил запись или поменялась подготовка, нужна новая версия
recipe. Команды отказываются перезаписывать caches/runs. Готовые примеры:
`configs/hub/recipes/lipophilicity_v1.json`, `satmut_v1.json`,
`chembl_egfr_ic50_v1.json`. Их пути указывают на локальные reviewed payload;
клонирование Git само по себе эти данные не скачивает.

Можно явно сделать локальный snapshot вместо изменения старого cache:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub fetch tdc.lipophilicity_astrazeneca \
  --out data/raw/my_hub/lipophilicity_copy
```

Результат помечен `SNAPSHOT_FROM_EXISTING_CACHE`, не upstream refresh.

## Сквозной путь: один assay молекула–мишень

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub fetch chembl.egfr_ic50 \
  --out data/raw/my_hub/chembl37 --limit 1000
PYTHONPATH=src .venv/bin/python -m minimol.hub lock chembl.egfr_ic50 \
  --payload data/raw/my_hub/chembl37/snapshot.json \
  --out data/raw/my_hub/chembl37.lock.json
PYTHONPATH=src .venv/bin/python -m minimol.hub build \
  --lock data/raw/my_hub/chembl37.lock.json --out data/processed/my_hub/chembl37
PYTHONPATH=src OMP_NUM_THREADS=2 .venv/bin/python -m minimol.hub baseline \
  data/processed/my_hub/chembl37 --pactivity --out artifacts/my_hub/chembl37
```

Источник: EGFR CHEMBL203, assay CHEMBL679944, IC50 `=` в nM. API вернул50
исходных записей; после quality flags и структурных проверок осталось39.
Первый scaffold hash split дал34train/2validation/3test. Это технический пример
коннектора; две validation-молекулы не дают содержательного benchmark. При
обрезанном snapshot manifest явно сохраняет `source_truncated=true`.

`--pactivity` явно преобразует положительные nM в `9-log10(value)` и маркирует
выход pIC50. Raw IC50 сохраняется в Parquet. Ki/Kd/IC50, неравенства и assay
не объединяются в одну величину. Это ligand baseline для известной мишени,
не модель переноса на новые белки; `target_sequence=null` остаётся явным.
Ни последовательность белка, ни результаты экспериментов не выдумываются.

Термины источника: [официальная страница ChEMBL](https://www.ebi.ac.uk/chembl/),
[релизы](https://chembl.gitbook.io/chembl-interface-documentation/downloads),
локальный review `LICENSES/ChEMBL_Hub_Snapshot_Attribution.md`.

## Prediction и серия моделей

Для molecular baseline вход JSONL: `{"id":"x","smiles":"CCO"}`.
Для single-target baseline дополнительно `"target_id":"CHEMBL203"`.
Для SatMut — alternative `sequence`, `mutation_position` (0-based),
`mutation_ref`, `mutation_alt` и `assay_id`. Несогласованная замена отклоняется.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub predict \
  artifacts/my_hub/lipophilicity --input inputs.jsonl \
  --out artifacts/my_hub/predictions.json
```

Выход помечен как prediction, для binary — как uncalibrated probability.
Сохраняются endpoint, единицы и source ID. Model SHA и версия feature code
проверяются до загрузки локального baseline. Не загружайте чужие joblib-файлы
как доверенные модели. Параметров у текущих линейных baseline2060, это не новые
нейросети, обученные для релиза. Имеющиеся Reg checkpoints доступны через
свои сохранённые runtime/manifest; новые data-hub команды их не перепаковывают.

## Выходная сборка и обучение

`manifest.json` фиксирует источник, lock identity, split policy, file hashes,
code hashes, версии зависимостей, units и label kinds. `audit.json` показывает
отброшенные записи, train overlaps, конфликты и evaluation overlaps.
`train.parquet`/`validation.parquet` доступны напрямую pandas/PyArrow/PyTorch.
Общие колонки: record_id, entity_id, group_id, split, source_id/source_version,
assay_id, endpoint, units, relation, value, label_kind; входы — smiles или
sequence/reference_sequence/edit, плюс target_id при наличии.

Разделение химии: Murcko scaffold, а для ациклических структур — exact identity
fallback; это не гарантия отсутствия всех похожих молекул. Для SatMut — biological
family и exact/RC identity. Конфликтующие train измерения одного entity/assay
карантинятся без усреднения; разные assay остаются разными. Held-out строки
не перемещаются в train. Химическая нормализация сохраняет стереохимию и
отклоняет неподдержанные смеси/металлы/крупные структуры.

Исходный ingestion читает таблицы, включая исходные test outcomes для нормализации
и QC; это явно отражено в manifest. По умолчанию test не материализуется в новой
сборке, а baseline читает только train/validation. Прямой build из lock допускает
явный `--include-test`; pinned recipe запрещает тихо менять split flags.
Ingestion-доступ не объявляется sealed holdout. Мы не проводили новый test
benchmark и не использовали test для fit/selection в Data Hub.

Baseline: MorganR2_1024 либо hash-DNA3/4+edit, public assay features, Ridge или
LogisticRegression с фиксированными параметрами. Fit только train, нет HPO.
В отчёте — primary metric с явным именем, остальные метрики, константа,
описательный group-bootstrap и число групп. Флаги низкой мощности не скрываются.
SatMut baseline на текущих группах слабый: Spearman отрицательный; он не выдаётся
за достигнутую полезную модель эффекта мутаций. Это исходная линия сравнения.

## Связь с environments

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub env \
  data/processed/my_hub/lipophilicity --out data/processed/my_hub/mol_env \
  --direction maximize --pool-size 16 --queries 4 --tasks 16
```

Только train/validation, без смешения assay/units, у Bio-Edit общий reference.
Native измерения остаются private; public baseline — reference coefficient0
для Edit либо assay-matched train median для молекул. Нет скрытого pool oracle
в наблюдении или reward shaping. Maximization lipophilicity здесь лишь упражнение,
а не полезность лекарства. Target-range/многокритериальный molecular reward,
недоверенный agent sandbox и обучение LLM/RL остаются отдельными следующими
этапами. Существующий split firewall сохраняется при экспорте validation.

## Границы v1 и расширение

Нет полного интернет-crawler, всех новых источников, автоматического scheduled
refresh или общего обучения всех моделей. Catalog entries добавляются отдельно
от task-specific adapters. Для нового источника нужны карточка/версия/условия,
ограниченный загрузчик, измерительная семантика, identity/group split, тесты
и воспроизводимый recipe. Следующие кандидаты — более представительный ChEMBL
assay, BindingDB, RNA5UTR и ProteinGym; их review-required статус не снимается
из-за появления этого интерфейса.

Raw/processed datasets, predictions, env outcomes и веса остаются ignored.
Git содержит код, каталог, небольшие recipes и атрибуцию. Условия источников и
права на веса сохраняются отдельно от Apache-2.0 кода. Публикация не выполнялась.
