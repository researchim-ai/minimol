# Реальные задачи для обучения и общий scorer

Продолжение: [общий SFT backend R3](Research_SFT_Backend_v1.md) уже реализован.
Ниже — состояние и результаты этапа R2.

2 декабря2026 реализован первый срез R2: molecule/RNA задачи из проверенных
контрактов экспортируются в chat JSONL, а ответы LLM или ML-моделей оцениваются
общим числовым scorer. **LLM на этих данных ещё не обучалась.** Это подготовка
реальных данных и оценки, не подтверждение научного reasoning.

Код: `minimol.research_data`. Основной каталог локальных артефактов:
`artifacts/research_chat_v1/`. Старые numerical modules и веса не изменялись;
новых данных из сети, GPU-запусков или публикаций не было.

## Формат и разделение данных

Каждый экспорт содержит:

- `bundle.json` — исходные DatasetSpec/TaskSpec/ExperimentSpec;
- `train.jsonl` — system/user/assistant с реальной измеренной numeric target;
- `validation_prompts.jsonl` — только system/user, без assistant target;
- `validation_answers.jsonl` — отдельные host-side targets для оценщика;
- `manifest.json` — hashes, identity, источник, права, единицы, размеры и лимиты.

В prompt сохраняются SMILES или directional RNA sequence, endpoint, единицы,
assay/target и доступный measurement context. Для RNA сохраняются chemistry,
клетка, CDS context и spelling. Вход строится по allowlist; `value` исходного
target не попадает в пользовательский prompt. У каждого примера стабильные ID,
record/entity/group IDs и ссылка на source payload SHA256.

Assistant target — JSON `{"prediction": number}` из исходного измерения или
experimental fit. Для binary это 0 или1. Такая SFT-разметка сама по себе не
обеспечивает калибровку выдаваемых вероятностей. Выдуманных объяснений,
chain-of-thought, teacher labels и synthetic measurements нет.

Train/validation сохраняют split исходного контракта. Ограничение количества
строк выбирает первые ID после hash-сортировки, без просмотра значений targets;
manifest отмечает неполную выборку. Классы не досэмплируются по validation.
Validation class counts не включаются в публичную статистику manifest.
Текущий validation уже использовался в development; независимым test он не стал.

`training_rows(path)` предоставляет только train и отвергает evaluation split
до доступа к private targets. `verify` проверяет hashes и повторно собирает
примеры из источника, включая точное соответствие prompts/targets. Это проверка
целостности trusted local workflow, не adversarial sandbox: агент с доступом
к filesystem технически может открыть private-файл.

## Какие наборы уже подготовлены

- **AMES:** все5076train и726validation, binary assay task.
- **EGFR/IC50:** все693train и66validation, regression в исходных **nM**.
- **RNA/MRL pilot:**4096train и512validation из196526/24522 исходных строк,
  regression в **ribosomes_per_mRNA**. Это ограниченный технический пилот.

По умолчанию export сохраняет все train/validation строки. Для большого RNA
набор сделан с явными лимитами, без создания полной дублирующей chat-копии.
Данные и ответы остаются в ignored cache с исходными правами LOCAL_USE.
Изменение формата не даёт разрешения публиковать данные или веса.

## Общий scorer для наших моделей и LLM

Вход — JSONL с одной записью на каждый validation ID:

```json
{"id":"EXAMPLE_ID","prediction":0.72}
```

Или сохранённый текст ответа модели:

```json
{"id":"EXAMPLE_ID","response":"{\"prediction\":0.72}"}
```

Scorer сопоставляет по ID, не по порядку строк. Для binary принимает только
finite числа [0,1] и считает AUROC/AUPRC/Brier/accuracy. Для regression считает
MAE/RMSE/Spearman в исходных единицах. Boolean не считается числом, неоднозначные
JSON с повторными полями отвергаются, prose/NaN/лишние поля помечаются invalid.

Неизвестные/повторные ID вызывают ошибку. Missing/invalid ответы дают
`NOT_SCORABLE`, valid coverage и список проблем; метрики на удобном подмножестве
не выдаются. При отсутствии поддержки основной метрики, например одного класса
в ограниченном binary cohort, статус `INSUFFICIENT_METRIC_SUPPORT`. Constant
regression prediction получает Spearman=null, а не невалидный JSON NaN.

Оценены сохранённые предсказания трёх уже обученных моделей и train-only
constant controls. Нового обучения моделей на этом этапе не было:

- AMES MLP: **AUROC0.851402, Brier0.177110** на726строках; constant AUROC0.5,
  Brier0.245813. Воспроизведено прежнее качество, нового улучшения не заявляем.
- EGFR raw-nM Ridge: **MAE122.433796**, constant median **39.166667 nM**.
  Отрицательный результат сохранён. Это baseline, не готовая полезная EGFR-модель;
  MAE нельзя сравнивать с прежним pIC50 benchmark в другой шкале.
- RNA Ridge: **MAE0.679870**, constant **1.011403** на512pilot строках.
  Ridge обучалась на полном196526train; chat train содержит4096строк.
  Это проверка scorer, **не matched-data сравнение с LLM**, обученной на pilot.
  Метрика также не является улучшением прежней full-validation MAE0.724677:
  здесь другая evaluation cohort.

Для каждого результата сохранены hash предсказаний, export identity и единицы.
`existing_model_scoring.json` дополнительно указывает native model report hash
и разные train exposure sizes. Выбор новой архитектуры по этим integration
запускам не выполнялся. Registry моделей не расширялся техническими копиями.

## Использование агентом и человеком

Общий runner теперь имеет13операций, включая `data.export-chat`,
`data.verify-chat` и `model.score-task`.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research_data export \
  artifacts/research_contracts_v1_verified/ames_mlp/bundle.json \
  --out artifacts/NEW_AMES_CHAT

PYTHONPATH=src .venv/bin/python -m minimol.research_data export \
  artifacts/research_contracts_v1_verified/rna/bundle.json \
  --max-train 4096 --max-validation 512 --out artifacts/NEW_RNA_CHAT

PYTHONPATH=src .venv/bin/python -m minimol.research_data verify artifacts/NEW_AMES_CHAT

PYTHONPATH=src .venv/bin/python -m minimol.research_data score \
  artifacts/NEW_AMES_CHAT --predictions artifacts/MODEL_PREDICTIONS.jsonl \
  --out artifacts/NEW_SCORE.json

PYTHONPATH=src .venv/bin/python -m minimol.research run \
  configs/research/ames_chat_v1.json --out artifacts/NEW_AGENT_CHAT_RUN
```

Для чистого checkout сначала требуются reviewed acquisition/assembly и bundle.
Export не загружает source автоматически и не перезаписывает существующий run.
Native ML модели могут использовать исходный Parquet, LLM — chat adapter;
scorer и task identities связывают эти два пути оценки.

## Собственная серия моделей и ближайшая очередь

Цель серии — полезные модели для многих конкретных задач. Абсолютное первое
место по всем метрикам не является обязательным условием. Для каждого кандидата
нужно показать задачу и область применения, качество относительно понятного
контроля, размер/стоимость inference, пример использования и воспроизводимый
рецепт. Если качество хуже, заявляемая польза должна быть конкретной и измеренной.
Неудачный baseline сохраняется как исследовательский результат.

Следующий этап R3: общий SFT training adapter, принимающий эти train records,
с сохранением base-model/data provenance и отдельным numeric evaluation.
Исторический Decision LoRA trainer имеет другой task contract и пока не
подключён к этому формату автоматически. Прежде чем выбирать внешнюю base
model, потребуются проверка её условий и bounded compute protocol.

Параллельная линия собственных ML: расширить registry backend на neural
regression/sequence модели для Mol/RNA, затем подключить Reg к общим контрактам.
Развивать model cards и единый inference. Для VLM ещё нужен reviewed image
source и paired dataset adapter. Новые actor/REINFORCE работы не требуются.

Проверки: **99unit/regression tests прошли**, Ruff прошёл; одно ранее известное
предупреждение Starlette/httpx. Проверены separation, source replay, targets,
RNA context, лимиты, strict parsing, ID alignment, missing/invalid coverage,
числовые крайние случаи и сохранность прежних research/model интерфейсов.
