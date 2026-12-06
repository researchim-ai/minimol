# RNA: проверка переноса на другую экспериментальную реплику

2 декабря 2026. Канонический результат: `artifacts/rna_transfer_v3/status.json`.
Продолжение [RNA 40k и own holdout](RNA_Long_Recipe_and_Holdout_v1.md).

Проверка реализована полностью: reviewed источник, pinned download, freeze
существующих моделей, независимая от model predictions фильтрация пересечений,
zero-shot inference, paired metrics, повторный пересчёт и native reload.
Новых моделей не обучали, калибровку не подбирали. **Улучшение на этой проверке
не подтвердилось.** Старый выигрыш на own holdout не отменён, но перенос им
не доказывался.

## Данные и права

Источник: [GSM3130435](https://ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3130435),
eGFP/unmodified-U replicate1 той же [серии GSE114002](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114002).
Это другая экспериментальная реплика общей библиотеки, не независимая работа
или лаборатория. CSV 63 726 742 bytes, SHA256
`23bbd468ff6c6905f11e7dfdd7509601730e0f99c8ad2a78f37f3dfe99c31719`.
Одна загрузка; CSV/Parquet/predictions остаются ignored. Review и ограничения:
[атрибуция](../LICENSES/Sample2019_Replicate1_Attribution.md),
[GEO disclaimer](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html).
LOCAL_USE, без разрешения публикации данных/весов; авторский код/веса не использованы.
CLI catalog v6 содержит 38 источников; исторический core default v5 сохранён.
Новый источник доступен для transfer evaluation, не для общего training assembly.

Метаданные GEO обеих реплик указывают **HEK293T**. В frozen v1 source contracts
сохранилась более грубая строка HEK293. Новая запись/target data используют
HEK293T, точное source-specific соответствие явно записано в плане; это не
разрешение считать HEK293 и HEK293T вообще взаимозаменяемыми. Старые hash-pinned
артефакты не переписаны. Будущий training contract требует новой версии.

## Различия схем и технические попытки

У replicate2 `utr` содержит 50nt UTR + 9nt CDS, а `total` использовался как
read count. У replicate1 `utr` содержит ровно 50nt UTR, **CDS в таблице нет**;
read depth хранится в **total_reads**, а total — нормированная масса, не число
reads. Механический перенос прежнего reader дважды корректно остановился на
нуле QC-строк до model scoring. Ошибка была в предположении об одинаковой схеме,
не в качестве всех исходных данных. Проведён schema audit по длинам/колонкам.

Обе неуспешные попытки, планы и точные source/test snapshots сохранены в
`artifacts/rna_transfer_v1` и `artifacts/rna_transfer_v2`. Эти версии не являются
каноническими benchmark results. В Git оставлен один исправленный reader:
`src/minimol/research_rna_transfer.py`, schema **v3**. Коррекция схемы не была
выбрана по model metrics; scoring выполнен только после корректной подготовки.

v3 не дописывает CDS, не обрезает/pad-ит строки, не делает reverse complement
и не усредняет реплики/chemistries. Требования: точные 50nt ACGT, finite MRL
в исходно заданном training-support диапазоне [0,11], total_reads >=100.
Этот диапазон ограничивает охват target distribution; вне диапазона данные
не оценивались. CDS/eGFP reporter identity опирается на GEO metadata, а не
притворяется проверенным суффиксом target CSV.

## Защита от пересечений

Веса всех трёх новых CNN, старых CNN, MLP и Ridge взяты из прежнего frozen lock.
Нет выбора seed/модели по новой реплике. Исходная реплика2 используется для
исключения **всех** raw sequence identities, включая строки, не прошедшие QC,
а не только использованного train. Target дубликаты с конфликтующими labels
карантинируются; одинаковые identities не считаются разными наблюдениями.

Из 326 033 target rows QC прошло **308 345**. Из них:

- **307 449** — точные совпадения с исходной raw-библиотекой, исключены;
- **56** — Hamming distance 1 от неё, исключены;
- **840** — оставлены для zero-shot evaluation, расстояние не меньше 2.

Две независимые точные половины по 25nt гарантируют обнаружение всех Hamming<=1
совпадений; индекс проверен brute-force тестом. Это не произвольный homology,
indel или sequence-family split. Оставшиеся 840 — редкая выбранная подгруппа,
а не репрезентативный случайный test всей библиотеки. Большое число строк
replicate1 само по себе не даёт большого независимого benchmark.

## Результат

Средняя MAE отдельных seed11/29/47, не ансамбль:
новый CNN **1,831232**, старый CNN **1,828383**, MLP **1,866259**, Ridge **1,840796**.
Новый CNN против старого: **+0,002849**, descriptive paired bootstrap95
**[−0,006990; +0,012907]**. Заранее заданный критерий >=2% gain и CIupper<0
**не пройден**. Интервалы сравнений с MLP/Ridge тоже пересекают ноль.
Средняя RMSE нового CNN 2,198911 против старого 2,191477; Spearman новых
seed **0,1426 / 0,1282 / 0,1417**. У всех кандидатов слабый перенос на этой подгруппе.
Нельзя объявлять здесь победу над baseline или внешними моделями.

Дополнительная post-hoc проверка самих измерений на **244 821** общих QC identities:
Spearman между репликами **0,90118**, measurement MAE **0,84761**, средний
signed shift replicate1−replicate2 **+0,78729**. Это измерительный diagnostic,
не model benchmark на независимых данных и не fitted correction.
У selected 840 mean target MRL 4,819 против 6,475 у всей target QC-библиотеки.
Есть и replicate shift, и отличие выбранной подгруппы; diagnostic не доказывает,
что одним bias correction можно исправить низкую корреляцию. Ничего не калибровали.
Скрипт/результат: `audit_measurements.py` / `measurement_concordance.json` в artifacts.

## Воспроизведение и интеграция

План: `configs/research/rna_transfer_plan_v3.json`.
Native CLI: `python -m minimol.research_rna_transfer fetch/freeze/prepare/evaluate/verify`.
Для fetch используется raw cache, для остальных outputs — новый artifacts path.
Agent runner получил `rna.transfer.freeze/prepare/evaluate/verify` — **40 операций**.
Типовые request JSON и receipts находятся в canonical artifacts.

Для скачивания pinned источника через Hub:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub fetch \
  geo.sample2019_egfp_unmod_rep1 --out data/raw/my_rep1_copy
```

Существующий cache не перезаписывается; новая копия для обычного повторного
scoring не нужна. Generic build/training для этого evaluation-only источника
не реализован; использовать dedicated prepare.

Все 4 agent stages и numerical recomputation прошли. Native reload на 32 rows
всех 10 моделей/controls совпал с saved predictions, max difference **0**.
**146 tests PASS**, Ruff PASS; один существующий Starlette/httpx warning.
Registry v12 сохраняет 26 logical entries/прежние веса и добавляет отрицательный
transfer evidence к кандидату; наличие registry entry не означает quality approval.
Evidence hash и numerical report отдельно проверяются; catalog listing само
по себе не является научной проверкой. Frozen numerical/SFT modules прежних
успешных моделей не редактировались.

## Что делать следующим

1. Зафиксировать отдельный **author-split benchmark** для GSM3130435: проверить
   опубликованные правила selection/read rank, labels/units, exact train/test IDs,
   отдельную validation внутри train и права выбранного внешнего baseline.
   Текущие веса сюда не подавать как clean official-test result: их replicate2
   train пересекается с библиотекой. Нужен **fresh fit** по author train без
   warm-start/distillation от текущих весов и без target-test tuning.
2. Рассмотреть **designed/human library GSM3130443** как действительно иной
   sequence distribution. Сначала source/rights/schema/annotation audit:
   human/variant/engineered cohorts нельзя угадывать по sequence. Полностью
   исключить пересечения и их родственные семейства с будущим train; закрепить
   baseline/normalization до scoring. Это кандидат на следующий источник,
   не уже реализованный adapter.
3. Для multi-replicate обучения — отдельные assay IDs и train-only normalization,
   shared sequence groups между репликами, отдельные train/validation/evaluation
   cohorts. Не превращать уже оценённые 840 или прежний own holdout в новый
   tuning target. Новые claims требуют новой незатронутой оценки.
4. Продолжить независимые платформенные задачи: Reg adapter, research sessions,
   durable optimizer/RNG checkpoints. Новые бесконечные sweeps этой CNN не нужны.
