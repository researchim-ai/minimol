# Data Hub v2: более крупные данные и сравнение моделей

Текущий каталог `configs/hub/sources_v2.json` содержит33позиции; предыдущие
v1-каталог, recipes, данные и модели сохранены. Model-series2 содержит14записей:
3Reg,7CPU baseline и4планируемых семейства. Это не14нейросетевых релизов.

## Выбор источника без выбора по метрикам

`discover-chembl` просмотрел все18 381подходящие metadata-записи для EGFR в
ChEMBL37. Предикаты фиксированы: IC50/equality/nM/assay typeB. Ответ содержит
только activityID, assayID и validity/duplicate flags, без значений и SMILES.
Правило выбора: наибольший clean count>=300, confidence9, тот же target,
без explicit variant sequence. Выбран CHEMBL5736995:975измерений.
Протокол: `docs/Hub_Expansion_v2_Protocol.md`.

Snapshot полный. После QC/scaffold split и train-only карантина получилось
**693train/66validation**.9структур отклонены,85конфликтующих train-строк
карантинятся,9точных train-повторов удалены.113test-строк не материализованы
для development; ingestion видел исходные outcomes, sealed holdout не заявляется.

Validation содержит59молекул и29scaffold-групп.6entity/assay-групп имеют разные
измерения, это12строк. Evaluation не переписывается, разные значения не
объявляются автоматически ошибками эксперимента. Metadata допускают два
ATP/enzyme режима без построчной привязки. Ограничение сохранено в карточке.

Фиксированный baseline на pIC50:

- Ridge: MAE **0,45209**, RMSE0,60811, Spearman0,42246.
- ExtraTrees256: MAE **0,52828**, RMSE0,72135, Spearman0,39510.

Число validation-групп небольшое, описательный paired MAE interval включает0.
Это development, не подтверждение превосходства и не модель новых белков.
Recipe `configs/hub/recipes/egfr_5736995_v1.json`, сборка
`data/processed/minimol_hub_v2/egfr_5736995`; отчёты
`artifacts/hub_expansion_v2/egfr_comparison/` и `egfr_profile.json`.

## AMES: бинарная молекулярная задача

Подготовлен существующий reviewed TDC cache: **5 076train/726validation**,
2 169/218групп. В подготовленных development-разделах нет конфликтов повторных
измерений. Исходный test не заменяется и не используется для fit/selection.

- LogisticRegression: AUROC **0,78958**, AUPRC0,84171, Brier0,19557.
- ExtraTrees256: AUROC **0,71121**, AUPRC0,75416, Brier0,24590.

Данный лес хуже линейной модели; автоматического HPO или переобъявления метрик
не было. Это не official leaderboard, вероятности не объявляются
откалиброванными клиническими рисками.
Recipe `configs/hub/recipes/ames_v1.json`, сборка
`data/processed/minimol_hub_v2/ames`; отчёты
`artifacts/hub_expansion_v2/ames_comparison/` и `ames_profile.json`.

## Команды

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub discover-chembl \
  --target CHEMBL203 --minimum 300 --max-rows 20000 --out artifacts/new_discovery/egfr
PYTHONPATH=src .venv/bin/python -m minimol.hub profile \
  data/processed/minimol_hub_v2/ames --out artifacts/new_profile/ames.json
PYTHONPATH=src OMP_NUM_THREADS=2 .venv/bin/python -m minimol.hub compare \
  data/processed/minimol_hub_v2/ames --out artifacts/new_comparison/ames
PYTHONPATH=src .venv/bin/python -m minimol.hub models \
  --registry configs/hub/model_series_v1.json
```

`compare` фиксирует одинаковые validation IDs, два заранее заданных рецепта и
paired group-bootstrap по MAE/Brier. Внутренний compatibility-key
`candidate_minus_constant` внутри `trees_minus_linear` здесь обозначает
разницу trees−linear. Число узлов деревьев и serialized bytes не выдаются за
нейросетевые параметры. Существующий `predict` поддерживает обе CPU-модели,
проверяя SHA checkpoint и feature code.

`profile` показывает число независимых групп, повторов и конфликтующих
измерений, читая только подготовленные train/validation. На малых когортах
выставляются cautions. Он не заменяет source-specific scientific review.

33релевантных теста и Ruff пройдены. Ни публикации, ни новых GPU-запусков,
ни автоматического назначения нового победителя для inference не было.
Raw/processed data, предсказания и веса остаются ignored. ChEMBL LOCAL_USE
сохранён; вывод о правах на распространение весов не делался.
Receipt: `artifacts/hub_expansion_v2/status.json`.

Дальнейший приоритет — reviewed adapters для новых задач и многомишенная
сборка с последовательностями и protein-family split. Отдельный короткий
нейросетевой pilot можно строить на этих baseline, с собственным протоколом
и compute budget. Уже идущее Reg-обучение остаётся отдельной задачей.
