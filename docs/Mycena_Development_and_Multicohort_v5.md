# Mycena development и отбор по двум родам

8 декабря 2026. Сначала выполнена оценка замороженных checkpoint на новом роде,
затем один заранее ограниченный fit на прежнем TRAIN с новым development criterion.
Carbon-A пока значительно точнее; независимого test или полного gene finder нет.

## Новая development-выборка

Mycena была назначена development-кандидатом ещё в metadata-only v4. Из 3932
входных строк выбраны 32 окна: SHA256 входных метаданных, round-robin по 17
консервативным accession prefixes и центральные 16-кб scoring cores без перекрытий.
Отбор записан до декодирования label columns; исходные checkpoints, код, порог
0,5, маски N/краевых 256 оснований и режимы inference закреплены до оценки.

Файл publisher TRAIN Carbon-A: `seq_fungi_part8_sub15.parquet`, 180 297 866 байт,
SHA256 `15b62ca1bc61b9b7de92c6d343df5fbe0b775dd3fec8981c4518273016d7bd58`.
Для наших моделей род отсутствует в TRAIN. Для Carbon-A источник входит в
авторский TRAIN: это не matched-pretraining comparison или unseen test Carbon-A.
Не найдено точного вхождения ни одного scoring core внутри любого из 3584
TRAIN-окон — проверены обе ориентации и все возможные смещения.
Гомология не проверена; новые данные после этой оценки являются development.
Зарезервированный Pseudomassariella не скачивался и не открывался.

## Замороженное сравнение до нового fit

На Mycena базовый control получил native16kb F1 **0,285637**, native32kb
**0,290798**. Recurrent checkpoint: native16kb **0,281525**, native32kb
**0,299597**; RC averaging при 32 кб **0,287526**, Brier **0,143100**.
Carbon-A с нативным контекстом 98 304 основания: **F1 0,981103**,
Brier **0,002762**. Всего 507 904 известных scoring bases на strand; порог общий.
Неизвестных 6-меров Carbon-A нет. Фиксированный TRAIN-prior Brier **0,107649**.

Следовательно, прежние хорошие числа Coccidioides не подтверждали перенос на
другие роды. RC averaging помогало Coccidioides, но снизило Mycena F1 относительно
native32kb. Бинарные вероятности наших моделей на Mycena также хуже простого
TRAIN-prior по Brier. Это ограничение качества, не основание объявлять ложные
срабатывания новыми истинными генами без независимых данных.

Сравнение заняло 59,63 с на GPU1. Прогнозы каждого режима и prefix-level counts
сохранены до сводного вывода, метрики независимо перепроверены sklearn.

## Проверка оригинальных последовательностей и меток

NCBI E-summary/elink, assembly report и FASTA/GFF связали все 17 prefixes с одной
сборкой: **Mycena indigotica, GCF_014461135.1 / ASM1446113v1**, strain171206Taipei,
submitter Academia Sinica. Поэтому 17 prefixes не равны 17 независимым геномам.
Референсные файлы сверены с publisher MD5 и локальными SHA256.

Все **32 полных окна** совпали с FASTA по зафиксированным zero-based координатам:
**0 несовпавших оснований**. Union CDS по обеим strands из оригинального GFF
совпала с packed binary targets: **0 несовпавших strand-bases** из 6 291 456.
Это подтверждает согласованность формата и координат именно этой выборки, а не
экспериментальную истинность всех референсных gene models или всей базы Carbon-A.

Дополнительно экспортированы **локальные CDS-фазы**, 4 класса: nonCDS и три
позиции кодона вдоль translation strand; 255 — ignore. Проверяются chain phase
continuity, обе strands, clipping и конфликты изоформ. Это отдельные development
targets; существующая binary модель их не обучала. Intronic/intergenic states
объединены, полноценные 7-state paths и decoder пока не реализованы.

В аннотации 13 735 CDS transcript chains; 13 718 mRNA отмечены partial. Первый
строгий экспорт исключал такие mRNA и оставил только 17 цепочек. Отдельный v2
экспорт сохраняет явно заданные, согласованные **локальные** фазы partial chains
и отдельную partial mask; все 13 735 цепочек согласованы по фазе. Это не объявляет
partial transcript полным геном. В выбранных окнах экспортировано 513 212
coding-phase positions и 5 778 244 nonCDS strand-positions.

Семантика: [GFF3 specification](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md),
[NCBI GFF3](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/file-formats/annotation-files/about-ncbi-gff3/).
Актуальные phase targets: `artifacts/mycena_development_v1/reference_audit_v2/`;
строгий первый экспорт сохранён отдельно.

## Один fit с новым правилом выбора

TRAIN прежний: 3584 окна, девять родов. Mycena и Coccidioides используются только
для validation, их labels не участвуют в loss. Начальные веса — recurrent v3,
3 855 006 параметров. Архитектура не менялась. Seed53, fresh AdamW LR0,0001,
240 updates максимум и 240 секунд; оба ограничения закреплены до fit.

GPU заняли другие процессы, осталось около 4 ГБ. Две TRAIN-only backward-пробы
подтвердили microbatch4×16kb и2×32kb. Gradient accumulation6 даёт эффективный
batch24/12. Loss — среднее по microbatch BCE+0,25Dice; это отличается от одного
глобального Dice при большом физическом batch. Поэтому опыт не является точным
повторением v4 или изолированной оценкой одного изменения данных.

Основной критерий теперь **среднее native16kb macro-F1 двух родов**, tie — меньшее
среднее Brier. Исходная модель допускается как fallback. Старый v4 выбирал только
по Coccidioides и не сохранял последние веса; теперь всегда сохраняются best и last.
Это веса для повторной оценки, не полный optimizer-resume snapshot.

Все **240 updates / 1440 microsteps** завершены за **106,25 с**, peak allocated
**1 348 143 104 байта**. Best выбран на update120:

- Среднее F1 двух родов: **0,495666 → 0,526567**.
- Coccidioides native16kb: **0,709806 → 0,710028**.
- Mycena native16kb: **0,281525 → 0,343106**.
- Mycena native Brier: **0,149101 → 0,154759**, то есть ухудшился.

Вторичный режим best checkpoint, 32kb + RC averaging: Coccidioides F1
**0,735046**, Mycena **0,351729**. Он не выбирает веса. Last weights сохранены
отдельно: их Mycena Brier лучше, но средний F1 ниже выбранного best; критерий
после просмотра не заменяли. Проверка повторной CUDA-инференции best точная.

Улучшен заранее выбранный F1, но универсального улучшения всех свойств нет.
Carbon-A существенно впереди на обоих родах. Публичный релиз и изменение
реестра моделей не выполнялись; предыдущие веса/пакеты сохранены.

## Пути и команды

Источники/условия/точные пути: `configs/data/mycena_development_v1.json`,
`LICENSES/Mycena_Development_v1.md`. Новая research recipe:
`configs/research/gene_multicohort_v5.json`.

```bash
minimol-data --manifest configs/data/mycena_development_v1.json list --available
PYTHONPATH=src .venv/bin/python scripts/prepare_mycena_development_v1.py freeze
PYTHONPATH=src .venv/bin/python scripts/prepare_mycena_development_v1.py acquire
PYTHONPATH=src .venv/bin/python scripts/prepare_mycena_development_v1.py prepare
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/benchmark_mycena_development_v1.py
PYTHONPATH=src .venv/bin/python scripts/audit_mycena_reference_v2.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src .venv/bin/python scripts/train_gene_multicohort_v5.py --config configs/research/gene_multicohort_v5.json --out artifacts/gene_multicohort_v5
```

Каталоги намеренно не перезаписываются. Для нового опыта нужны новая версия
рецепта и новый output root; frozen Mycena protocol нельзя подменять после оценки.
NCBI reference downloads и API receipts находятся отдельно в
`data/raw/mycena_provenance_v1/`. Inference-only own bundle:
`artifacts/gene_multicohort_v5/bundle/`, Apache-2.0 weights.

## Следующее обоснованное действие

Восстановить assembly/GFF provenance для **TRAIN**, как уже сделано для Mycena.
Добавить разнообразные Basidiomycota TRAIN-группы с сохранением обоих development
родов; не использовать Mycena как TRAIN. До следующего fit задать критерий,
учитывающий F1 и Brier, чтобы не скрывать ухудшение вероятностей ростом F1.
Далее обучать phase-aware heads на TRAIN annotations с отдельными partial masks,
готовить intron/boundary paths и собственный decoder. Pseudomassariella assessment
открывается после фиксации pipeline, а не для выбора очередной архитектуры.
