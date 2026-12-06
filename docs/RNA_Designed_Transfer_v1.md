# Gated37k: zero-shot перенос на human/design RNA-библиотеку

Выполнено 2 декабря2026. **19 643 human UTR /12 420 ENSG-групп** после QC
и исключения соседей ранее использованных последовательностей. Средняя MAE
трёх отдельных Gated37k **1,03018027**, local Optimus-style **1,07356102**:
ошибка ниже на **4,04%**, параметров **37 153 против474 681** (12,78× меньше).
Каждая из трёх matched seed-пар лучше по MAE, RMSE и Spearman. Это не ансамбль.
Сравнение с нашей независимой реализацией reference, не с исходными весами
Optimus, Malinois, LLM или всеми опубликованными моделями.

## Что именно проверено

Новая библиотека [GSM3130443](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3130443)
из той же работы Sample2019. Иной состав последовательностей, но та же
лаборатория/исследование. Human insert — 50nt перед CDS, не полный человеческий
транскрипт. HEK293T/eGFP; 25nt фиксированный leader и CDS остаются контекстом,
не добавляются к входу. Unmodified U для этого sample выведено из методов
работы, а не подтверждено отдельным chemistry tag. Ограничение сохранено.

[Методы статьи](https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/) и авторский
notebook проверены только для понимания контекста/аннотаций. Опубликованный
human результат использовал модель, дополнительно обученную на части designed
библиотеки. У наших шести моделей такого дообучения нет. Их сравнение по
опубликованной цифре Pearson r² не было бы matched benchmark. Наш протокол
также не повторяет top25k pool и scaler, fitted на target labels в notebook.

Модели seed11/29/47 в обеих семьях и hashes зафиксированы **до загрузки** CSV.
Обученные веса и default11 не менялись. После аудита структуры, до первого
scoring, зафиксированы QC/primary/отдельные cohorts. На target не было ни
fit, ни calibration, ни выбора seed. Raw labels читались при структурном QC;
это не заявление об изолированном blind label server.

CSV:100 017rows,17 332 142bytes,SHA256
`b72ac298cb0f4d21f911d330c0def06f8d94f15d9f8cc22f3a50ae87a7ef7ee5`.
Все inserts50nt. `total` проверено равен сумме raw counts fractions0..13;
`r_total` не read depth. `rl` — processed experimental MRL.

Primary: `library=human_utrs`, `designed=True`, корректные ENSG/ENST.
QC:≥100rawreads,finiteMRL,без target range clipping, crop/pad/RC или fitted
нормализации. SNV normal/variant и каждая engineered sublibrary отдельно.
Неаннотированные synthesis errors и control origins не смешиваются с primary.

Источник firewalls: **354 377 уникальных** raw UTR из обеих ранее виденных
реплик, включая их heldout inputs. Читается только `utr`, не source labels.
У replicate2 явно проверяется59nt формат и CDS suffix ATGGGCGAA перед выделением
UTR50. Исключаются exact/Hamming1 совпадения target или annotated mother, затем
вся затронутая target ENSG/reference-family. Всего во всём raw файле4 931exact
и3 606Hamming1 targethits. Это не indel/homology proof и не доказательство
source gene-heldout split: random sources не содержат универсальных gene labels.

SNV `mother` — референс, даже у intentional variants `designed=True`.
Point variants дополнительно проверены на ровно одну замену относительно mother;
del/indel не называются SNV. SNV families сгруппированы по mother, не `_v1/_v2`
суффиксам. Gene/bootstrap grouping human берётся из ENSG. Для engineered
эволюционных траекторий независимость строк/родословных не заявляется.

## Результат и практический предел

Human MAE по seed11/29/47:

- Gated37k: **1,02175639 /1,04589823 /1,02288618**, mean1,03018027,std0,01362387.
- Optimus-style: **1,10030283 /1,07785315 /1,04252708**, mean1,07356102,std0,02912604.

Средняя разность MAE **−0,04338076**, descriptive95%gene-cluster bootstrap CI
**[−0,04654064;−0,04036254]**,1000draws,12 420groups. Усреднялись ошибки
трёх single models; предсказания не смешивались. Интервал conditional на этих
шести моделях, без поправки на прошлый architecture search.

Абсолютный перенос пока ограничен: signed prediction−target у Gated37k
**+1,0036 /+1,0309 /+1,0031 MRL**. Pearson r² около0,768–0,772 и Spearman
0,860–0,863, но коэффициент детерминации только0,182–0,213. Они измеряют
разные свойства; нельзя выдавать correlation r² за абсолютную точность.
Причина смещения ещё не установлена: возможны measurement/context differences
и ошибки переноса. Коррекция по просмотренным target labels не применялась.
TRAIN-mean constant MAE1,23281 — модель полезнее этого простого ориентира,
но абсолютная ошибка около1MRL остаётся существенной.

Secondary diagnostics, средняя MAE Gated/reference:

- SNV reference:856rows, **1,00925 /1,04278**.
- SNV point variants:2044rows/848referencefamilies, **0,98104 /1,00931**.
- Engineered: выигрыш в6из7подбиблиотек; `step_worst_to_best_allow_uatg`
  **1,06147 /1,03590**, кандидат хуже на2,47%. Все отрицательные результаты сохранены.

Это MRL отдельных SNV последовательностей, **не** paired variant-effect benchmark
и не клиническая оценка pathogenicity. Суммарно scored **35 255rows/10cohorts**.
Не объединяем их в одну удобную «общую победу».

## Исполнение, проверка и история исправления

Новый versioned runtime `src/minimol/research_rna_designed.py`, финальные schemas
**v2**, протокол `configs/research/rna_designed_protocol_v2.json`. Замороженные
старые RNA training/inference модули не изменялись. Новая numerical implementation
теперь также frozen по source SHA; будущие изменения делать новой версией.

При review первого технического результата обнаружено, что SNV grouping
реализовано по variant ID вместо заранее заявленного mother. Это исправлено,
добавлен специальный regression test,28SNVvariants+11references дополнительно
исключены family firewall. Первые receipts сохранены как **SUPERSEDED**, не
подменены. Primary inputs и labels **побитно те же**; при пересчёте max human
prediction difference1,87e−7 (<1e−5) из-за изменившихся позиций в inference batches.
Первичный вывод не изменился. Исправленный проход **не называется вторым blind
тестом**. Исходник первой реализации сохранён в ignored `source_review/initial_adapter.py`.

Canonical cache `artifacts/rna_designed_v1/`:

- `prepare_corrected_agent_run/data/` — locked inputs,labels,audit.
- `evaluate_corrected_agent_run/evaluation/` — все шесть prediction columns и metrics.
- `verify_corrected_agent_run/` — native CPU replay всех35 255rows, aggregate/bootstrap recheck.
- `prescoring_freeze*.json`, `initial_evaluation_superseded.json`,
  `primary_correction_parity.json` — история фиксации/исправления.
- `transfer_card.json`, `status.json` — evidence и итог.

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
.venv/bin/python -m minimol.research_rna_designed verify \
  artifacts/rna_designed_v1/evaluate_corrected_agent_run/evaluation
```

Профильный regression suite: **152tests PASS**, включая10новых проверок;
Ruff PASS. Проверены schema/read units, family firewall, SNV mother grouping,
запрет target fitting, порядок prediction-before-labels, tamper detection,
CPU-only agent operation и проверка SHA transfer evidence.

Agent tools: `rna.designed.prepare/evaluate/verify`, всего56typedoperations.
Все новые операции CPU-only. Ни новых тренировок, ни GPU0/GPU1 в этом этапе.
КаталогCLI **v9/39**: existing source переведён в LOCAL_USE explicit evaluation;
`metadata_only` сохранён и generic training/fetch guard по-прежнему отклоняет его.
Registry **v16/29logicalentries** добавляет hash transfer evidence к существующей
карточке, не меняет веса/manifest/defaultseed. CLI проверяет transfer-card SHA.
Данные, notebooks, checkpoints и веса остаются ignored и не попали в git index.
[Права/атрибуция](../LICENSES/Sample2019_Designed_Evaluation_Review.md): local research,
без model/data release approval; авторский GPL notebook не исполнялся/не импортирован.

## Следующие задачи

1. Зафиксировать этот benchmark как уже просмотренный. Не подгонять на нём
   bias, архитектуру или выбор seed. Для adaptation понадобится новая версия
   задачи с отдельным fit/calibration и свежими heldout gene/reference families;
   заранее выбрать бюджет, MAE/RMSE/корреляцию и критерий GO/NO-GO.
2. Разобрать variable-length RNA источник GSM4084997 как отдельную задачу:
   права, bytes/SHA, chemistry/CDS, длины25–100 и readfield, authentic human/random
   annotations. Сначала family overlap к УЖЕ наблюдавшимся источникам, затем
   контракт длины. Текущую50nt модель не превращать в variable-length обрезкой.
   До review/freeze scoring и обучение запрещены этим новым task contract.
3. Расширить собственную molecular серию на уже reviewed Tox21 panel:
   missing assay labels остаются unknown, identity/family split по молекулам,
   compact masked multi-head model vs matched per-assay controls, фиксированные
   seeds и per-assay ROC-AUC/PR-AUC. Не выбирать только удобные assays и не
   привлекать official final/test автоматически. Начать с data preflight.
4. Продолжить research-session слой: сохраняемый список входов, code/data/model
   identities, planned/running/succeeded/failed, budgets, resume из receipt и
   вызовы существующих typed tools. Самостоятельный agent model/actor/RL не нужен.

Машинная очередь следующего этапа: `configs/research/bio_next_stage_v1.json`.
