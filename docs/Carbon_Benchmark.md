# Локальный benchmark Carbon: development pilot

Запрос: сравнить Minimol с локальными Carbon-A-1.2B и Carbon-X.
Protocol и immutable execution plan: `artifacts/carbon_benchmark_v1`.
Внешние models остаются в `/home/user/workspace/models`, в repo не копируются.

Актуальные выполнения: Carbon-A завершён в `artifacts/carbon_benchmark_v2`,
Carbon-X запущен в `artifacts/carbon_benchmark_v3`. Вv1 обнаружено отсутствие
use_cache в custom Generanno forward; вv2 X interpreter не имел pydantic.
Versioned runner v3 убирает ненужную зависимость atomic writer от training
coordinator. Ни окружения, ни frozen historical files не изменены. Выборка во
всех версиях byte-identical; затраты предыдущих попыток вычтены из2h cap.

Первый результат Carbon-A: Brier0.220952vsMinimol0.094428 на128objects;
частотный train-only baseline0.177358 (`v2/train_prior.json`). Таким образом,
frozen features+ridge в данном режиме не превзошли даже простой prior. Это
не оценка качества родной CDS head и не полноценный fine-tuning Carbon-A.

Оба прогона завершены. Проверенная сводка: `artifacts/carbon_benchmark_v3/summary.json`.
Carbon-X raw Brier0.270113; calibrated0.189169 (temperature16.44465),
paired Carbon-X−Minimol delta0.094740, descriptive95%CI[0.070921,0.120470].
Carbon-X elapsed167.62s включая35.90sload; peak PyTorch allocations10.60GB.
Carbon-A elapsed8.97s, peak2.34GB; Carbon-A и X исполнялись последовательно наGPU1.
Это разные workloads, поэтому времена нельзя напрямую трактовать как speedup.

Дополнительные post-hoc descriptive comparators на той же128object selection:
1M seed11 Brier0.093877,2M seed11 Brier0.097725. На полном development2M был лучше,
на этой малой подвыборке хуже699k: выборка недостаточна для выбора размера модели.
Predeclared primary comparator остаётся699k. Общий вывод ограничен выбранными
режимами применения Carbon на MPRA, не их собственными CDS/variant benchmarks.

Следующий содержательный comparison — matched2048train для всех learned heads,
затем несколько train sizes/seeds, fixed prompts для Carbon-X и заранее
зафиксированный LoRA track. Сравнение против fine-tuned Carbon пока не проводилось.
Full suite288tests passed,1slow deselected; frozen inputs проверены без drift.

## Что сравнивается

Carbon-A-1.2B предназначен для CDS annotation, а не MPRA regression. В этом pilot
его замороженный BF16 SDPA backbone извлекает mean-pooled DNA-token features.
Стандартизация fit только на train; ridge alpha10 (intercept без penalty) обучает
три log2FC outputs на2048inner-train objects. Residual scale fit на calibration.
Это transfer baseline, не zero-shot CDS head и не полный fine-tuning Carbon-A.

Carbon-X — chat DNA model. На каждую последовательность задаётся12вопросов:
3клеточные линии ×4порога log2FC. Thinking disabled. Для однозначных однотокенных
Yes/No измеряется softmax двух next-token logits; это вероятность условно на
выборе между Yes и No, а не свободная генерация и не авторский benchmark score.
Все признаки/вопросы строятся без target labels. Runtime Transformers5, NF4
double quantization/BF16 compute, SDPA. Quantized result нельзя называть BF16 score.

Minimol comparator — заранее фиксированный positional699k seed11 с исходной
калибровкой. Повторное обучение для этих128objects не выполняется. Исторические
development predictions сопоставляются по sequence_hash и проверенным labels/mask.
Minimol обучен на большем inner train: это practical pilot, не data/compute-matched
соревнование архитектур. Carbon pretrained data overlap с нашим корпусом неизвестен.

## Данные и метрики

Фиксированные размеры:2048train/64calibration/128development. Выбор до Carbon
inference: lexicographic sequence hash, первый eligible object на locus group;
выбранные group sets между splits не пересекаются. Полный array cache проверяется
по hashes. Official test не открывается. Development уже использовался в проекте:
независимый external quality claim из этого pilot не следует.

Пороги0.25/0.75/1.25/1.75log2FC, assays из frozen cache manifest. Основная метрика —
object-macro Brier с маской наблюдений. Обоим Carbon fit один temperature на
64calibration objects фиксированной121point grid; raw и calibrated Brier сохраняются.
MAE доступна у Carbon-A regression head; Carbon-X Yes/No score MAE не имеет.
Сравнение paired на тех же128development objects, descriptive group bootstrap2000.
Малый pilot предназначен для проверки пригодности и оценки вычислительной цены.

Каждый result содержит load/total time, GPU peak allocated memory, runtime version,
model inventory hashes, calibration temperature, paired delta и CI. Это память
PyTorch allocations и walltime данного режима, не полноценный throughput benchmark.

## Запуск и ограничения

НаGPU1 последовательно Carbon-A и Carbon-X; GPU0 продолжает Minimol seeds.
Offline mode, существующие interpreters4.57/5.22.1, без установки/обновления пакетов.
Carbon-X использует уже установленный bitsandbytes из другого site-packages,
добавленного после imports Transformers5; окружения на диске не меняются.
Полные weight/config/custom-code hashes фиксируются до inference.

Cap каждого job3600s, всей серии7200s. Это отдельный requested external benchmark
pilot; R1 training budget не сбрасывается. Проверять journal, не запускать дубликаты:

```bash
PYTHONPATH=src .venv/bin/python scripts/inspect_training.py \
  --stage artifacts/carbon_benchmark_v3 --gpu
```

Результаты: `carbon_a/result.json`, `carbon_x/result.json`; predictions и выбранные
arrays только в ignored artifacts. Статус релиза NOT_READY/LOCAL_USE сохранён.
Cards Carbon объявляют Apache2.0; мы не публикуем чужие weights/code или данные.
Источник Carbon-X: https://huggingface.co/HuggingFaceBio/Carbon-X .

После pilot: проверить sanity/raw-vs-calibrated scores и стоимость; затем расширить
выборку и заранее зафиксировать data-matched learned-head/LoRA tracks. Для CDS
потребуется отдельный CDS benchmark с ground truth, не MPRA labels.
