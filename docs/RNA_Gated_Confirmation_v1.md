# Gated37k: подтверждение на seed 11, 29 и 47

2 декабря 2026. Выигрыш относительно нашего Optimus-style reference сохранился
во всех трёх парных запусках на той же development validation. Средняя MAE
**0,292989 против 0,333434** — ниже на **12,13%** при **37 153 против 474 681**
параметров (в12,78раза меньше). Это устойчивость к seed на выбранном development,
**не независимая test-проверка и не сравнение с оригинальными published weights**.

## Зафиксированная проверка

Продолжение [Gated37k development](RNA_Gated_Development_v1.md).
`configs/research/rna_confirmation_protocol_v1.json` фиксирует seeds11/29/47,
два исходных report SHA, четыре новых fresh trajectories, переиспользование
seed11, запрет sweep/test access/publication. Hash плана/кода/base reports
записан в `artifacts/rna_confirmation_v1/protocol_lock.json` до новых fit.

Прежние два seed11 не обучались заново. Добавлены только seed29/47 каждой
архитектуры. Архитектуры, data IDs, normalization, loss, optimizer, batch128,
30эпох и cosine schedule не менялись. Те же **239 887 train /20 000 validation**,
113 fit neighbors исключены ранее. Новая проверка не открывает old test labels,
не выбирает лучший seed и не ансамблирует predictions. Default остаётся11.
Все шесть моделей используют одинаковый train-only scaler и один набор IDs.

Код: `src/minimol/research_rna_confirmation.py`. Используются frozen network,
encoding, schedule и metrics; loop — отдельная versioned копия нашего прежнего
кода. CPU unit test доказал полное совпадение seed11 history/best epoch/weights
с frozen development trainer. Seed29 checkpoint resume7+23 также точно совпал
с uninterrupted30. Прежние numerical/SFT modules и старые weights не менялись.
Base weights читаются только для проверки контракта, не для инициализации:
каждая новая trajectory начинается с seed-specific fresh Xavier weights.

## Результаты всех seed

Seed11: Gated MAE **0,291837**, reference **0,338759**.
Seed29: **0,291393** против **0,319947**.
Seed47: **0,295736** против **0,341596**.

Mean/sample std MAE: Gated **0,292989 /0,002390**, reference
**0,333434 /0,011766**. Это sample variation трёх seed, не interval новых данных.
Mean RMSE **0,429562 vs0,482164**; mean Spearman **0,943083 vs0,936704**.
Gated лучше MAE/RMSE/Spearman **во всех трёх matched парах**. Mean Pearson r²
**0,936997 vs0,922383**; coefficient of determination отдельно
**0,936845 vs0,920360**.

Разность средних single-model absolute errors по sequence:
**−0,040445**, descriptive paired bootstrap95 **[−0,043117; −0,037739]**,
1000draws/seed11/20000sequence groups. Сначала берётся ошибка каждого seed,
затем среднее ошибок — это **не score усреднённых predictions и не ensemble**.
Bootstrap условен на моделях/sequence groups; он не учитывает всю неопределённость
выбора архитектуры/checkpoints или независимых biological replicates.
Development использовался ранее для selection. Нельзя объявлять здесь SOTA,
independent external confirmation или универсальность по клеткам/химии/репортёрам.

## Исполнение и проверки

Четыре новых trajectory выполнены последовательно на GPU0, allocator cap8%,
TF32off,2CPUthreads,100секунд/chunk. Оба Gated завершили30эпох за один chunk.
Оба reference дошли до23эпох и продолжены из current Adam/shuffle/CPU+CUDA RNG
до30 в новых runs. Best reference checkpoints оказались на11/7эпохах, но полный
30-epoch budget всё равно завершён. Это **4 fresh fits /6train processes**,
не6независимых trials, без restart/удаления неудобных результатов.
Точные partial-batch counts и времена сохранены в run reports.

Native full20k validation reload проверен для **всех6моделей**; сохранённые
metrics, seed aggregates, identities и paired bootstrap пересчитаны.
Дополнительный inference32rows всех4новых вариантов совпал в tolerance1e−5;
максимальная CPU/GPU разница около1,22e−6. Общий agent model.predict проверен
на новом saved schema. **166tests PASS**, Ruff PASS; один прежний
Starlette/httpx deprecation warning. CUDA bit-exact resume не заявляется.

Agent runner получил `rna.confirm.train/verify/summarize/verify-summary`:
теперь **53typed operations**. Explicit device=`cuda:0` разрешён только
rank/dev/confirmation trainers; остальные и defaults CPU. GPU1 не использовалась.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research_rna_confirmation verify-summary \
  artifacts/rna_confirmation_v1/summarize_agent_run/summary
```

Состав матрицы — `configs/research/rna_confirmation_collection_v1.json`.
В canonical artifacts хранятся request/receipts, runs/checkpoints, summary,
series card и `status.json`. В registry **v15** остаются29logicalentries:
к старому Gated37k seed11 добавлен hash stability evidence. Старый manifest и
default weights сохранены; lower-MAE seed29 не был тайно выбран как default.
Новые варианты имеют отдельные локальные карточки и доступны по run paths.
Ни data, ни weights, ни checkpoints не добавляются в Git; публикации нет,
сохраняются LOCAL_USE и исходные ограничения GEO/submitter rights.

## Подготовлена следующая проверка

Просмотрены только primary metadata [GSM3130443/GSE114002](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114002)
и Git tree inventory pinned author commit. Target CSV, annotations table и
новые target labels **не скачаны/не оценены**. Источник добавлен в CLI catalog
**v8/39** как metadata_only/**REVIEW_REQUIRED**, не как ready dataset.
При попытке общего training/fetch guard его блокирует. Metadata SHA —
не checksum ещё не полученного CSV.

[Review](../LICENSES/Sample2019_Designed_Metadata_Review.md) и
`configs/research/rna_designed_evaluation_plan_v1.json` фиксируют необходимые
дальнейшие действия. Библиотека смешивает human, SNV и engineered cohorts;
их нельзя угадывать по sequence. Нужны raw schema/read-depth/label audit,
правдивая annotation mapping, права, checksum и gene/reference-family grouping,
затем freeze всех6моделей перед scoring. Chemistry/CDS ещё не подтверждены.
Это другая distribution в той же работе, не новая независимая лаборатория.

Следующий этап — выполнить этот review/pinning/cohort-adapter и лишь затем
zero-shot оценку без target fit/calibration. Сравнение на уже просмотренных840
или rank20k не станет новой независимой проверкой. Параллельная очередь среды:
Reg adapter и research sessions. Новых архитектурных sweeps пока не требуется.
