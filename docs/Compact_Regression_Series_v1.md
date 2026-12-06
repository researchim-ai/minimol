# Собственные Mol/RNA регрессоры

2 декабря2026 реализован новый backend и обучены **три собственные компактные
сети с нуля**, без transfer/external weights. Это реальные модели для отдельных
задач растворимости, липофильности и RNA/MRL. Они используют общие dataset/task
контракты и доступны через единый prediction-интерфейс.

## Что получилось

Один заранее фиксированный recipe/seed11 на каждую задачу, полные curated
train и validation. MAE нейросети против Ridge с **теми же признаками и строками**:

- **Solubility:**1.042452 против1.420535, снижение на **26.62%**.
  Сеть140929параметров,4435train/983validation.
- **Lipophilicity:**0.566034 против0.703743, снижение на **19.57%**.
  Сеть140929параметров,2940train/420validation.
- **RNA/MRL:**0.587792 против0.724677, снижение на **18.89%**.
  Сеть75393параметра,196526train/24522validation.

У molecular задач сохраняется исходная шкала `tdc_native`; у RNA —
`ribosomes_per_mRNA`. Нельзя переносить эти числа на другой endpoint или единицы.
Три сети суммарно имеют **357251параметр**; это три отдельные модели, не один
multi-task model. Ни ensemble, ни внешние teacher weights не использованы.

Все три результата лучше matched Ridge по MAE/RMSE/Spearman в этом запуске.
Это **development**, один seed; checkpoint выбраны по validation MAE, затем RMSE.
Официального/независимого test и сравнения с лучшими внешними работами нет.
Абсолютное лидерство не является условием полезности нашей серии.

Дополнительные метрики нейросетей:

- Solubility:RMSE1.406120,Spearman0.816735.
- Lipophilicity:RMSE0.739718,Spearman0.753348.
- RNA:RMSE0.819967,Spearman0.784106.

Median-train constant MAE:2.048068/0.973929/1.040772 соответственно.
Описательный парный group-bootstrap CI95 разницы neural-minus-Ridge MAE:
solubility[−0.437169,−0.316310],lipophilicity[−0.197457,−0.078528],
RNA[−0.143077,−0.130704]. Интервалы условны на уже выбранном checkpoint,
не учитывают его выбор или всю историю разработки; это не подтверждение на test.

## Рецепт и признаки

Протокол до запусков: `configs/research/regression_series_protocol_v1.json`.
Новый код `minimol.research_regression`; frozen `research_specs`, SFT и старые
numerical modules не редактировались. Используются их проверенные контракты.

Для molecule: Morgan radius2/1024 +8RDKit descriptors — MolWt, MolLogP, TPSA,
HBD/HBA, rotatable bonds, ring count, FractionCSP3. Дескрипторы вычислены из
структуры: это признаки, **не подмена экспериментальных targets**.
Ridge использует те же признаки. Mean/scale дескрипторов fit только на train.
Справка API: [RDKit descriptors](https://www.rdkit.org/docs/GettingStartedInPython.html#list-of-available-descriptors).

Для RNA:directional50nt positional one-hot +3mer/4mer,520fixedfeatures из
существующего RNA adapter. Не применяются reverse complement или химическое
смешение. Это feature MLP, а не новая transformer/CNN sequence архитектура.

Сеть:input→128→64→1, LayerNorm/SiLU/dropout0.1. Targets нормализуются по train
mean/std, loss SmoothL1 beta1. AdamW lr0.001/weight_decay0.01,batch256,clip1.
CPU2threads; max60epochs/45сек для molecule,10epochs/45сек для RNA.
Patience8 после10полных эпох. Частичная эпоха по walltime отбрасывается,
сохраняется checkpoint последней выбранной полной эпохи, а не partial weights.

Фактически:solubility10epochs/best2,lipophilicity13/best5,RNA10/best10.
Измеренный цикл обучения вместе с validation:около0.28/0.24/8.63сек соответственно.
Подготовка features, Ridge controls, загрузка библиотек и упаковка сюда не входят;
это не общий walltime всех команд. GPU и новые source downloads не использованы.

## Данные и scope

Два molecular набора собраны из существующих reviewed local TDC snapshots,
с отдельными source locks, hashes, QC и task-wise scaffold/exact quarantine.
Внешний источник заново не скачивался. Ранняя ingestion исходных snapshots
инспектирует source outcomes, включая source test для аудита; сами neural
trainers читают только train/validation Parquet, test не материализуется/оценивается.
Нельзя называть эти источники никогда не просмотренным sealed benchmark.

Модели обучены независимо. Межзадачная глобальная независимость не заявляется;
для будущего shared multi-task/pretraining нужен отдельный firewall/protocol.
Показатели нельзя сравнивать напрямую с прежними Studio models, обученными
на другом глобально отфильтрованном train.

RNA остаётся Sample2019/GSM3130436,unmodified-U,eGFP,HEK293,replicate2,
random50nt upstream region. Перенос на эндогенные транскрипты, другие клетки,
reporters,chemistry или другие RNA properties не подтверждён.
Exact sequence group split не является homology/near-neighbor гарантией.

## Общий интерфейс и карточки

`Experiment` нового backend — версионируемый training contract со ссылкой на
hash-проверенный существующий dataset/task bundle. Старый `bundle.experiment`
остаётся baseline recipe; новые NN параметры находятся в `experiment.json`.
Это позволяет расширить backend без изменения frozen R1/SFT runtime.

В каждом run:weights,normalization,matched Ridge,validation predictions,
history,report,bundle/experiment и `model_card.json`. Карточки включают
source/context,task,units,число параметров,метрики,controls и limitations.
Status — **LOCAL_RESEARCH_CANDIDATE**, не public release.

Default registry `model_series_v7.json` сохраняет старые21позицию и добавляет
три новые модели:всего24записи, включая исторические/planned. Это не24релиза.
Новые IDs:

- `minimol-mol-solubility-141k-v1`
- `minimol-mol-lipophilicity-141k-v1`
- `minimol-rna-mrl-75k-v1`

Полная native reload проверка прошла по всем validation predictions.
Дополнительно проверены public prediction records с изменённым batch size.
Inference требует явного правильного assay/context, сохраняет единицы и
возвращает `model_prediction_not_measurement`. Исходные данные для inference
не нужны, но сохраняются зависимости кода, нормализация и model report.

Общий agent runner теперь22операции: добавлены regression experiment/preflight/
train/verify и `model.list`; `model.predict` автоматически распознаёт новые сети.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research_regression experiment \
  artifacts/research_regression_v1/solubility_contract/bundle.json \
  --epochs 60 --seconds 45 --out artifacts/NEW_REGRESSION_EXPERIMENT.json

PYTHONPATH=src .venv/bin/python -m minimol.research_regression preflight \
  artifacts/NEW_REGRESSION_EXPERIMENT.json

PYTHONPATH=src .venv/bin/python -m minimol.research_regression train \
  artifacts/NEW_REGRESSION_EXPERIMENT.json --out artifacts/NEW_REGRESSION_RUN

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.hub predict artifacts/NEW_REGRESSION_RUN \
  --input artifacts/INPUTS.jsonl --out artifacts/NEW_PREDICTIONS.json

PYTHONPATH=src .venv/bin/python -m minimol.hub models
```

Примеры готовых корректных context records сохранены в
`artifacts/research_regression_v1/*_input.jsonl`. После подготовки локальных
datasets/contracts можно также использовать typed requests в
`configs/research/mol_solubility_regression_v1.json` и `rna_neural_regression_v1.json`.
Старые каталоги и runs сохраняются; права LOCAL_USE и отсутствие разрешения
публикации данных/весов не менялись. Registry содержит ссылки/hashes, не weights.

## Следующая работа

Проверить устойчивость этих кандидатов по заранее заданным seeds и независимой
оценке перед заявлениями о релизном качестве. Не делать бесконечный sweep.
Параллельно расширять полезную линейку:RNA sequence encoder, дополнительные
reviewed molecular endpoints и Reg adapter под общие task/inference contracts.
Поддержка protein/reaction/VLM требует своих данных/adapters и не считается
готовой из-за появления этих трёх моделей.

Артефакты: `artifacts/research_regression_v1/`. Runtime пинит новый
`research_regression.py` и его numerical dependencies; version перед изменением.
**109unit/regression tests прошли**, Ruff прошёл; одно ранее известное
предупреждение Starlette/httpx. Проверены train-only normalization, context/type
guards, полное сохранение/reload, cards/hashes и старые research/SFT интерфейсы.
