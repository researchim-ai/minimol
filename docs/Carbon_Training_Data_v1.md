# Обучающие данные Carbon-A и Carbon-X

Это полезные исходные корпуса для двух разных направлений нашей лаборатории.
Публичные пути проверены запросами к источникам; ограниченный TRAIN-пилот уже
загружен, проверен и преобразован. Новое обучение пока не запускалось.

## Что доступно

**Carbon-A:** [training bucket](https://huggingface.co/buckets/HuggingFaceBio/Carbon-A-training-data).
Актуальная карточка описывает Parquet-окна ДНК длиной98 304 основания с двумя
CDS-треками. В снимке каталога получено450 грибных train-файлов. Это основной
источник для начального supervised-обучения нашей эукариотической CDS-головы.

**Carbon-X:** [FineDNA](https://huggingface.co/datasets/HuggingFaceBio/FineDNA).
Доступны конфигурации для mid-training, SFT и RL; для нашего текущего пилота
выбран SFT `sequence_analysis`. ДНК-части mid-training подходят для отдельного
предобучения представлений, а SFT — для адаптации языковой модели. Они не заменяют
геномную разметку CDS. RL/actor в рабочую очередь не добавляются.

Поисковые снимки старых страниц показывали также HDF5-упаковку. Проверенный
нынешний README и скачанный файл — **Parquet**. Адаптер привязан к фактической
схеме и проверяет её, поэтому старое описание формата не используется молча.

## Что уже лежит локально

- `data/raw/carbon_training_pilot_v1/carbon_a_fungi.parquet`: **3 176 обучающих окон**,
  138 529 139 байт. Исходный путь:
  `train/fungi/seq_fungi_part34_sub4.parquet`.
- `data/raw/carbon_training_pilot_v1/finedna_sequence_analysis.parquet`:
  **7 561 обучающий диалог**, 35 922 821 байт. Ревизия FineDNA:
  `e918c3649ffc614684d10e46e1eb5ba41170e7f9`.

Это ограниченный пилот, не полная копия корпусов. Локальные данные, метаданные
источников и производные NPZ/JSONL остаются в игнорируемых каталогах.
Лицензии уже записаны: [источники и условия](../LICENSES/Carbon_Training_Data_v1.md).
Обе опубликованные карточки объявляют Apache-2.0; FineDNA отдельно сохраняет
условия сторонних источников mid-training. Это не меняет старые notices для
отдельно скачанных референсных FASTA/GFF.

## Проверить и использовать

Новый самостоятельный индекс совместим с существующим CLI. Основной индекс
`access_v3` и старые immutable sessions не переписаны:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.data_access \
  --manifest configs/data/carbon_training_sources_v1.json list --available

PYTHONPATH=src .venv/bin/python -m minimol.data_access \
  --manifest configs/data/carbon_training_sources_v1.json verify carbon_a.fungi_train

PYTHONPATH=src .venv/bin/python -m minimol.data_access \
  --manifest configs/data/carbon_training_sources_v1.json verify carbon_x.finedna_sequence_analysis
```

`show` выдаёт точный путь и условия; `fetch SOURCE --asset file1` использует
зафиксированные URL/SHA256 и не скачивает повторно корректный локальный файл.

Для подготовки ограниченной порции в новом каталоге:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.carbon_training_data \
  --receipt data/raw/carbon_training_pilot_v1/download.json \
  --kind carbon_a --max-rows 32 --out artifacts/my-carbon-a-train

PYTHONPATH=src .venv/bin/python -m minimol.carbon_training_data \
  --receipt data/raw/carbon_training_pilot_v1/download.json \
  --kind finedna --max-rows 128 --out artifacts/my-finedna-sft
```

Реально выполненные экспорты — `artifacts/carbon_training_data_v1/carbon_a`
и `artifacts/carbon_training_data_v1/finedna`.
Первый содержит32 полных окна, raw и binary метки, координаты и таксономию.
Второй —128 полных диалогов с371 репликой ассистента; исходные
`chat_template_kwargs`, включая настройки DNA-токенизации, сохранены.
Это проверка подготовки TRAIN-данных, не результат SFT или биологической оценки.

## Существенные ограничения формата

В CDS-метках встречаются `-1`, `0`, `1`: код `-1` не считается loss-ignore и
не отбрасывается правилом `label>0`. Экспорт сохраняет signed raw-треки и создаёт
`label!=0` для бинарной задачи; соответствие проверяется по независимому полю
источника `gene_ratio`. Порядок треков остаётся plus/minus, без разворота.

Файл содержит contig `record_id`, исходные координаты и столбец `taxaonomy`
(такое написание у издателя). Но здесь нет assembly ID и путей транскриптов с
фазами. Объединённые CDS-маски по изоформам **не дают** готовых7 состояний гена.
Поэтому план разделён на бинарный CDS warmup и получение исходных RefSeq/GFF
для фаз, сплайсинга и структурного декодера.

Окна уже аугментированы и могут перекрываться. Адаптер не создаёт случайный
TRAIN/VAL split. Нужны привязка contig→assembly, проверка последовательностей и
разделение по выбранным геномным группам. Авторские eval-наборы и уже просмотренные
дрожжевые примеры остаются вне обучения и настройки моделей. Наличие тех же
опубликованных train-окон ещё не означает одинаковые полные условия обучения.

Обновлённый порядок работ:
`configs/data/carbon_training_plan_v1.json` и
`configs/research/minimol_gene_program_v2.json`. Новая Gene-модель и её структурный
тренер ещё не реализованы; эти экспорты не регистрируются как обученные модели.
