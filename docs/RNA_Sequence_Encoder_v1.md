# Собственный RNA sequence encoder40k

2 декабря2026 реализован, обучен с нуля и подключён к общему inference новый
компактный RNA encoder. Его **40065параметров**, против75393 у нашей feature MLP.
Это обучаемые локальные sequence filters с positional readout, без pretrained
weights, teacher/distillation или ансамбля.

## Результат на тех же полных данных

На196526train/24522validation из прежней RNA/MRL assembly:

- **Sequence encoder:**MAE **0.405164**,RMSE **0.563917**,Spearman **0.871156**.
- Наша feature MLP seed11:MAE0.587792,RMSE0.819967,Spearman0.784106.
- Matched Ridge:MAE0.724677,RMSE0.971264,Spearman0.693837.
- Train-median constant:MAE1.040772.

MAE ниже MLP на **31.07%**, ниже Ridge на **44.09%**. Параметров меньше MLP
на **46.86%**. Источники, строки, target normalization и единицы совпадают;
controls взяты из проверенного reference run с проверкой record IDs/targets.

Это один seed11 и уже просмотренный development. Checkpoint выбирался по
validation MAE, затем RMSE; лучший оказался на10эпохе. Никакого independent
test, сравнения с опубликованными best models или доказанной OOD/биологической
универсальности нет. MLP/Ridge и их multi-seed evidence сохранены; новый encoder
добавлен отдельным кандидатом, прежние model IDs и weights не заменялись.

## Архитектура и обучение

Протокол до обучения: `configs/research/rna_encoder_protocol_v1.json`.
Новый код `minimol.research_rna_encoder`; frozen numerical/SFT modules сохранены.
Изначальная ручная оценка40165параметров исправлена до фактического запуска
по автоматическому подсчёту; архитектура при этом не менялась.

Вход — ровно50nt directional RNA в явном ACGT spelling,onehot4×50.
Whitespace,нижний регистр,N,U,неверная длина отвергаются; последовательность
не обрезается,не дополняется,не переводится в reverse complement.
Внутреннее zero-padding Conv1d поддерживает длину hidden states и не меняет
контракт длины входной последовательности.

Сеть:

- Stem Conv1d4→24,kernel7,padding3;GroupNorm4,SiLU.
- Residual block:depthwise Conv24,kernel5,dilation2,padding4;pointwise24→24,
  GroupNorm4,SiLU;residual scale0.5.
- Position-preserving flatten24×50→32,LayerNorm,SiLU,dropout0.1,scalar head.

Справка API: [Conv1d](https://docs.pytorch.org/docs/2.7/generated/torch.nn.Conv1d.html)
и [GroupNorm](https://docs.pytorch.org/docs/2.7/generated/torch.nn.GroupNorm.html).
И прежняя MLP использовала позиционные признаки; отличие новой модели —
обучаемые shared convolutional filters,а не появление порядка впервые.
Фильтры не выдаются за экспериментально подтверждённые биологические мотивы.

Seed11,AdamW lr0.001/weight_decay0.01,batch256,clip1,SmoothL1 beta1 на train-only
standardized targets. Те же внешние настройки,что у reference MLP:до10эпох и
45сек training budget,CPU2threads. Архитектуры имеют разные FLOPs; это не равная
вычислительная работа. Неполная эпоха по timer отбрасывается.

Выполнены все10полных эпох примерно за **32.75сек** training/validation цикла.
Reference MLP выполнила10эпох примерно за8.63сек. Подготовка данных,imports,
загрузка/упаковка и comparisons не входят в эти числа. GPU не использовалась.
Был один scientific fit,без sweep/автоматического повторного обучения.

Веса не инициализировались из MLP. Reference служит для закрепления данных,
нормализации и сравнения; gradients используют только реальные train targets.
Validation targets используются только для checkpoint/метрик,не normalization.
Test Parquet не парсится и не оценивается. Первоначальная source ingestion
инспектировала source outcomes для QC; это не никогда не просмотренный source.

## Практическая стоимость

Прямой forward на CPU для batch256 в коротком диагностическом замере:
примерно0.64мс CNN против0.18мс MLP. С подготовкой признаков,после завершения
других scientific jobs/tests:примерно0.85мс против0.93мс. Это30повторов/5warmup,
CPU2threads на одном хосте; model loading,context checks,I/O не включены.
Замеры не гарантируют deployment latency. Меньшее число параметров само
по себе не означает меньший forward cost. Основной измеренный результат
этого запуска — качество и меньший размер weights.

## Scope и использование

Источник остаётся Sample2019/GSM3130436,unmodified-U,eGFP,HEK293,replicate2,
random50nt upstream region. Единицы — **ribosomes_per_mRNA**. Это MRL regression,
не RNA folding,структурная модель или проверка эндогенных транскриптов.
Перенос на другие клетки,chemistry,reporter,length и задачи не установлен.
Выход — unbounded numeric model prediction,не измерение/интервал/вероятность.

Есть native experiment/preflight/train/verify и общий `model.predict`.
Для inference нужны sequence и правильные assay_id,chemistry,cell,cds_context.
Пример корректных public records сохранён в `artifacts/rna_sequence_encoder_v1/input.jsonl`.
Для обычного inference исходная таблица/MLP weights не нужны; для полного
source/reference аудита сохраняется связанная цепочка данных и reference run.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research_rna_encoder experiment \
  artifacts/research_regression_v1/rna_run/model \
  --epochs 10 --seconds 45 --out artifacts/NEW_RNA_ENCODER_EXPERIMENT.json

PYTHONPATH=src .venv/bin/python -m minimol.research_rna_encoder preflight \
  artifacts/NEW_RNA_ENCODER_EXPERIMENT.json

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python -m minimol.research_rna_encoder train \
  artifacts/NEW_RNA_ENCODER_EXPERIMENT.json --out artifacts/NEW_RNA_ENCODER

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.hub predict artifacts/NEW_RNA_ENCODER \
  --input artifacts/rna_sequence_encoder_v1/input.jsonl --out artifacts/NEW_RNA_PREDICTIONS.json

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.research_rna_encoder verify artifacts/NEW_RNA_ENCODER
```

Агенту доступны `rna.encoder.experiment/preflight/train/verify`;общий runner
теперь28операций. Все четыре операции и generic inference проверены реально.
Каталог `model_series_v9.json` содержит25logical entries,включая прежние/planned;
новый `minimol-rna-seq-40k-v1` имеет статус **LOCAL_RESEARCH_CANDIDATE**.
Это не25готовых релизов. Evidence трёх seed для MLP не переносится на новый CNN.

Источники/права LOCAL_USE не изменены,данные и weights остаются в ignored cache.
Публичной публикации не было. Старые modules и checkpoint не переписывались.

## Проверки и следующая очередь

Canonical artifacts:`artifacts/rna_sequence_encoder_v1/`. Полный native reload
прошёл по24522validation predictions;batch-size-change probe на32строках
дал maximum absolute difference0.0. Сохранены report,model card,weights,
normalization,history,paired comparisons и bounded CPU timing diagnostics.

**118unit/regression tests прошли**,Ruff прошёл;одно ранее известное
предупреждение Starlette/httpx. Проверены encoding/order,точное число параметров,
batch-independent inference,context/reference guards,train/val-only чтение,
изменение весов,reference preservation и native reload.

Следующие независимые задачи:bounded multi-seed подтверждение нового CNN,
Reg adapter для общих контрактов и отдельный independent-evaluation/release
protocol. Параллельно расширять reviewed endpoints. Продолжать бесконечный
поиск на этой validation не требуется;SOTA во всех задачах не является целью.
Runtime пинит новый `research_rna_encoder.py` и frozen numerical dependencies;
перед изменением нужна новая версия,сохраняющая загрузку этих weights.
