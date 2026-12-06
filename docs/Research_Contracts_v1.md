# Общие контракты данных, задач и собственных моделей

Первый исполнимый срез R1, 1 декабря2026. **Разработка собственной серии
ML-моделей — самостоятельная цель Minimol**, наряду со средой для исследований
внешним агентом. Одни и те же контракты используются для данных, обучения
наших моделей, проверки результатов и дальнейших training-data exporters.

Реализован `python -m minimol.research_specs inspect/preflight/run/verify/schemas`.
Внешнему агенту доступны также `data.contract` и `ml.neural` через общий runner.
Теперь там10операций. Actor/REINFORCE для этого не нужны.

## Контракты

- **DatasetSpec**: проверяемая assembly identity, источник и версия, payload
  SHA256, права, modality, поля входа/target, единицы, assay/target/context,
  split policy, train/validation hashes и размеры.
- **TaskSpec**: hash DatasetSpec, тип задачи, target transform, метрики и их
  направление. Binary использует AUROC/AUPRC/Brier, regression — MAE/RMSE/Spearman.
- **ExperimentSpec**: hash TaskSpec, backend, seed, CPU/threads, лимиты времени
  и эпох, при необходимости точный reference report SHA256.
- **ArtifactManifest**: связи всех трёх контрактов, относительные пути и hashes
  выходов, права и версия кода сборки контракта.

`bundle.json` объединяет dataset/task/experiment и собственную digest identity.
`artifact_manifest.json` связывает контракт или run с его файлами.
JSON Schema всех четырёх контрактов доступен через команду `schemas`.

## Поддержанные данные и проверки

Адаптеры v1 принимают существующие `minimol_assembly_v1`:

- molecule/molecule-target с SMILES и одним assay/endpoint/unit;
- reviewed RNA/MRL `geo_utr`, directional50nt в ACGT spelling, с сохранением
  chemistry, CDS, клетки и assay.

Проверяются hashes исходной сборки, права и готовность adapter, заполненность
входов/targets/контекста, finite targets, record identity, метка split в каждой
строке и отсутствие train/validation пересечений по exact input, entity и group.
Для binary нужны оба класса в обоих development-разделах. Mixed contexts,
неизвестные единицы, censored inequalities, teacher/synthetic labels и неподдержанные
modality отвергаются этим первым контрактом. Это ограничения v1, а не запрет
будущих research adapters. Повторные реальные измерения не усредняются автоматически.

Test/heldout Parquet не парсится. Старый assembly loader может проверять SHA
таких файлов, если они уже перечислены в manifest; это не чтение их labels
в training/evaluation workflow. Проверка supplied groups не устанавливает
дополнительную homology/near-neighbor независимость. Права LOCAL_USE не меняются.

## Обучение и результаты

Подключены три существующих backend:

- `molecular_baseline`: LogReg/Ridge на molecular features;
- `rna_ridge`: позиционные RNA features и Ridge;
- `molecular_mlp`: наша binary molecular MLP с обязательным сохранённым
  baseline reference на той же assembly.

Первый ExperimentSpec фиксирует seed11, CPU2threads, identity target transform.
По умолчанию wall60сек, для MLP train30сек/max10epochs. Wall budget ограничивает
дочерний процесс; это не жёсткий общий лимит CPU-seconds и не GPU scheduler.
Поддерживаются только реально подключённые backend; LLM/VLM сюда ещё не включены.

`preflight` заново проверяет данные и reference. `run` замораживает копию bundle
до запуска, вызывает общий runner и сохраняет process receipt отдельно от
`experiment_result.json`. Успешный процесс с незавершённым trainer **не считается
завершённым экспериментом**. Проверяются совпадение assembly и единиц результата.
`verify` проверяет контракт, связанные файлы и hashes saved model outputs.
SHA здесь обеспечивает целостность локальной цепочки, не удостоверяет авторство.

Выполнены три полных запуска на реальных имеющихся сборках:

- **AMES, наша MLP: 561153параметра**, 5076train/726validation,
  AUROC **0.851402**. Воспроизведено прежнее качество той же архитектуры/seed;
  новый прирост качества не заявляется. Сохранены новые обученные веса.
- RNA/MRL: 196526train/24522validation, Ridge521параметр,
  MAE **0.724677 ribosomes_per_mRNA**. Это компактный baseline, не новая нейросеть.
- EGFR/IC50: 693train/66validation, MAE **122.433796 nM**.
  В этом контракте исходная концентрация без pIC50 transform. Эту MAE нельзя
  сравнивать с прежней MAE около0.452 в pIC50: разные шкалы и задачи оценки.

Основные проверенные runs: `artifacts/research_contracts_v1_verified/`.
Проверены reload-предсказания всех трёх моделей на32validation-примерах.
Это development, не независимый test, не новые релизы и не превосходство
над внешними моделями. Серия моделей не раздувается повторными запусками
одной архитектуры: registry пока остаётся прежним.

## Команды

```bash
# Контракт и задача для собственной молекулярной модели.
PYTHONPATH=src .venv/bin/python -m minimol.research_specs inspect \
  data/processed/minimol_hub_v2/ames --backend molecular_mlp \
  --reference artifacts/hub_expansion_v2/ames_comparison/linear \
  --out artifacts/NEW_AMES_CONTRACT

PYTHONPATH=src .venv/bin/python -m minimol.research_specs preflight \
  artifacts/NEW_AMES_CONTRACT/bundle.json

PYTHONPATH=src .venv/bin/python -m minimol.research_specs run \
  artifacts/NEW_AMES_CONTRACT/bundle.json --out artifacts/NEW_AMES_EXPERIMENT

PYTHONPATH=src .venv/bin/python -m minimol.research_specs verify \
  artifacts/NEW_AMES_EXPERIMENT

# Тот же contract builder через typed tool request внешнего агента.
PYTHONPATH=src .venv/bin/python -m minimol.research run \
  configs/research/molecular_contract_v1.json --out artifacts/NEW_AGENT_RUN

# Машиночитаемые описания форматов без запуска обучения.
PYTHONPATH=src .venv/bin/python -m minimol.research_specs schemas
```

Примеры ссылаются на уже подготовленные локальные assembly/reference. Для чистого
checkout сначала нужны reviewed source acquisition/recipes; код не скачивает
их автоматически. Данные, веса, private outputs и runs остаются в ignored cache.
Старые numerics, frozen weights и recipes не переписывались.

## Что дальше

Следующий общий этап — R2: экспорт реальных molecule/RNA задач в training
форматы для LLM с сохранением context, units, provenance и раздельных split.
Без выдуманных объяснений и без смешения validation с train. VLM требует
отдельного reviewed image source, paired schema и оценки.

Параллельная линия собственных моделей: использовать эти же TaskSpec и
ExperimentSpec для сравнения компактных архитектур и transfer/pretraining
рецептов, сохраняя compute budget и matched data. Затем расширить backend
registry на regression neural/graph/sequence модели. Выбор новой архитектуры
должен исходить из конкретной задачи и данных, не из требования просто увеличить
число моделей. Новые эксперименты не должны снова блокировать развитие среды.

Проверки:88unit/regression tests прошли, Ruff прошёл; одно ранее известное
предупреждение Starlette/httpx. Проверены split/input leakage, контексты/единицы,
права, missing/nonbinary labels, RNA spelling, links/hashes, reference pinning,
целостность артефактов и отказ считать incomplete model завершённой.
