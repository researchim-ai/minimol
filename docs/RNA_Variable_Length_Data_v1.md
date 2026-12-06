# RNA25–100: подготовлена новая задача для компактной модели

2 декабря2026. Завершены review, загрузка, проверка формата, overlap audit,
воспроизводимый group split и native verification **GSM4084997**. Это подготовка
данных, не обученная variable-length модель и не новая победа по метрикам.

## Что получено

Raw **106 530rows** с последовательностями25–100nt:
random87 000,human16 739,controls1 017,with_uaugs900,no_uaugs874.
Cohort берётся из явного поля `set`, не определяется по мотивам.

После фиксированного QC≥100reads и консервативного firewall:

- Random TRAIN: **45 027**, validation: **5 558**, test: **5 586**.
- Human transfer inputs: **3 431**, отдельные labels.
- Controls, не попавшие в source exclusion:1 497, только quarantine.

Суммарно61 099retainedrows, из них56 171random. Все данные/артефакты ignored.
`test_labels.parquet` и `human_transfer_labels.parquet` отделены от inputs;
проверяющий verifier их не парсит. Во время QC доступны raw experimental labels,
поэтому это не изолированный blind label server. Предсказаний/обучения ещё нет.

Особенно полезный результат аудита: **11 604human** и все1 017controls имеют
CDS-проксимальную suffix-family, соседнюю с ранее наблюдавшимися входами.
Их нельзя считать свежей независимой проверкой. Всего исключено12 621rawrows;
ещё38 418не прошлиread/finite QC (эти числа могут пересекаться).

## Источник, единицы и ограничения

[Primary GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4084997),
[CSV](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4084nnn/GSM4084997/suppl/GSM4084997_varying_length_25to100.csv.gz).
Compressed15 437 518bytes,SHA256
`067dafb970278953cad66c5e5caa0cd97e235cef04f5aff36b2d32bfffa1e36c`.
Raw sequence ACGT и actual length проверены против `len`, все строки25–100nt.
**Read depth — `total_reads`**, равен сумме raw fractions0..12. `total` здесь
normalizedmass, в отличие от предыдущей designed50nt таблицы. `rl` — processed
experimental MRL в ribosomes_per_mRNA. Finite labels без range clipping.

SOFT samplemetadata содержит cutadapt59, но это не описание реального формата
этой таблицы. Мы используем фактические последовательности и declaredlen, а
не слепо повторяем59nt parser. HEK293T/eGFP подтверждены samplemetadata.
UnmodifiedU выведено из [методов работы](https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/),
не из отдельного chemistry tag. Та же работа/лаборатория, не independent-lab test.

Таблица **не содержит gene/transcript ID**. Нельзя объявить split gene-heldout
или перенести ENSG из другой таблицы по похожему sequence и считать authentic.
GPL author notebook только просмотрен как JSON/source text для понимания
формата; его код/веса не импортировались и не выполнялись. Мы не перенесли
его target-fitted scaler, top-read selection или опубликованные test IDs.
[Review/права](../LICENSES/Sample2019_Variable_Length_Review.md): LOCAL_USE,
без redistribution/commercial/model-release approval.

## Firewall и новый контракт

Union всех ранее виденных435/436/443UTR и443mother: **449 541unique50nt inputs**,
390 771uniqueCDS-proximal25nt anchors. Из source читаются только sequencecolumns,
не labels. У436сначала проверяется59nt формат/9ntCDS suffix, затем UTR50.

Для всех106 530targetrows до QC строятся **connected components suffix25**,
рёбра — exact/Hamming≤1 в последнем25nt CDS-aligned участке. 100 824uniqueanchors,
100 658components. При близости любого участника к prior anchor исключается
весь component;8068components заблокированы. Это включает транзитивные связи,
разные длины и low-read rows, не используемые затем для fit.

Механизм консервативен: даже отличающиеся distal части длинной UTR не спасают
совпавший proximalanchor. Но это **не** internal-substring/indel/global-homology
firewall и **не** gene grouping. Остаточное родство human sequences не исключено.
Random component, затронувший любой nonrandomrawrow, quarantined из fit/test.
В этом payload таких дополнительных retainedrandomrows0. Random groups
распределены80/10/10по hashseed11, без label/read ranking. Human не участвует
в train, normalization или calibration.

Sequence хранится целиком. Новый encoder возвращает right-aligned4×100float32
и явную1×100validmask; пустые позиции — zeros в тензоре, не придуманные N/ACGT.
Никакой обрезки до50nt или reverse complement. Будущая модель должна учитывать
mask при convolution blocks, normalization и pooling. Старый Gated37k50nt и
все его weights/numericalruntime неизменны.

TRAIN покрывает все76длин, но longtail очень разрежен:85–100nt имеет только
**963train/110validation/117test** и49humanrows. Validation не имеет97/98nt,
test —98nt,human —97/100nt. Поэтому будущие отчёты обязаны показывать counts
и undefinedcorrelations какnull, а не утверждать равномерное качество25–100.
Если нужны low-read augmentation/другой QC для train, это отдельная taskversion
**до** modeloutputs; текущие heldout/human inputs и benchmark не менять молча.

## Реализация и проверки

Новый frozen numerical/data runtime `src/minimol/research_rna_variable.py`:
`fetch`, `prepare`, `verify`. Fetch bounded поsize/time/SHA, не перезаписывает runs;
prepare фиксирует source/annotation/metadata hashes и grouping/split contract.
Verify проверяет artifacts/identity, пересечения групп, deterministic split,
полноту encode/mask на реальных данных, не открывая heldout target tables.
Schemasv1; протокол `configs/research/rna_variable_protocol_v1.json`.

Canonical cache `artifacts/rna_variable_v1/prepare_agent_run/data/`, request/receipts,
`verify_agent_run/`, source_review, `coverage_summary.json` и `status.json`.
New agent tools `rna.variable.prepare/verify`, всего58typedoperations; CPU-only.
Native fetch доступен в отдельномCLI с output строго под ignoreddata/raw.
Generic Hub training/fetch остаётся blocked для sourceadaptermetadata_only.
CatalogCLI **v10/40**, modelregistry **v16/29logicalentries** не изменён.
Новых weights/model cards нет; предыдущий Gated37k transfer evidence сохранён.

Профильный suite **163tests PASS**, включая11новых: encoder full-length/mask,
readunits/len/cohort guards, suffixH1 vsbruteforce, transitive grouping,
sourcefilter, low-read human quarantine, split label-invariance, fetchlimits,
source-column-only reads, запрет scope changes, native verification без target
parsing, tamper detection и CPU-onlyagentparameters. Ruff PASS.

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
.venv/bin/python -m minimol.research_rna_variable verify \
  artifacts/rna_variable_v1/prepare_agent_run/data
```

## Следующий исполнимый этап

`configs/research/bio_next_stage_v2.json` фиксирует queued work:

1. Реализовать mask-aware Gated CNN:width32,k7stem,двеk5branchesd2/4,
   per-positionLayerNorm, maskedmean/max + proximal16features +length readout.
   Предварительная оценка≈30kparams; реальное число проверить instantiation.
2. Независимый maskedOptimus-style100nt reference, предварительно714 681params.
   Это новая extension для собственного контракта, не original published weights.
3. Проверить CPU loss/reload/optimizer+RNG resume, mask/padding invariance;
   измерить throughput512/1024 на GPU0, выбрать matchedbatch до fit. GPU1 не нужен.
4. Зафиксировать code/data hashes и общий recipe:TRAIN-only scaler,MSE,Adam,
   lr.001,30epochs,3flat+cosinefloor.00005, seeds11/29/47, checkpointbyvalidationMAE.
   Выполнять boundedchunks≤120s с durable checkpoints, не оставлять longopaque job.
5. Только после завершения/заморозки моделей — test/random и secondaryhuman
   scoring с per-length/range coverage; никаких test-fitted calibration или
   выбора удачного seed. Выигрыш заранее не гарантирован.

Далее сохранены очереди compact Tox21 maskedpanel и research-session jobstates/
receipts/resume. Actor/RL не требуются. Новая задача расширяет серию моделей;
она не отменяет завершённые50nt результаты и не служит обходом их test limits.
