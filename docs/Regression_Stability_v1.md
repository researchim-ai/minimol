# Проверка собственной серии на трёх seed

2 декабря2026 выполнена фиксированная серия для solubility,lipophilicity и RNA/MRL.
Исходные модели seed11 сохранены и остаются default. Обучены ещё seed29/47
по **тому же рецепту**, без выбора лучшего seed, ensemble или изменения данных.

## Результаты

MAE отдельных seed11/29/47 и mean ± sample standard deviation:

- **Solubility:**1.042452 /1.007642 /1.004632;
  **1.018242 ±0.021020**, Ridge1.420535.
- **Lipophilicity:**0.566034 /0.562718 /0.574237;
  **0.567663 ±0.005930**, Ridge0.703743.
- **RNA/MRL:**0.587792 /0.587842 /0.597188;
  **0.590941 ±0.005410**, Ridge0.724677.

Во всех9индивидуальных model/task runs MAE ниже matched Ridge. Размеры моделей
не менялись:140929/140929/75393параметра. Default модели в каталоге по-прежнему
seed11, а не самые удачные по validation.

Это подтверждает наблюдаемый выигрыш относительно данного контроля при трёх
инициализациях **на одном development split**. Standard deviation описывает
разброс этих трёх обучений, не независимые выборки и не CI будущих измерений.
Checkpoint каждого run выбирался по той же validation. Independent test,
OOD, внешние best models и population-wide robustness не проверялись.

## Как выполнено

Протокол до запусков: `configs/research/regression_stability_protocol_v1.json`.
Новый код `minimol.research_series` использует frozen features/network/metrics
из `research_regression.py`; предыдущие runtime и веса не редактировались.

Новый update loop отдельно проверен на seed11: на контролируемой задаче
он воспроизводит исходные предсказания frozen v1. В реальной серии seed11
не переобучался. Для seed29/47 меняются только initialization и shuffle RNG;
архитектура, normalization, SmoothL1/AdamW,batch,budgets и selection те же.

Нормализация заново сверяется с train-only статистиками исходной модели.
Ridge/constant controls и порядок validation records совпадают с исходными.
Полные train:4435/2940/196526; validation:983/420/24522. Никаких row subsets,
новых источников, GPU или test-оценок на этом этапе нет.

Для molecule сохранены max60epochs/45сек, для RNA max10epochs/45сек,
CPU2threads. Две новые RNA fits заняли примерно9.28и8.48сек именно update/val
цикла; preprocessing, загрузка, checks и упаковка сюда не входят.
Все6успешных новых fit сохранены, статистика включает исходные3модели.

Одна техническая попытка остановилась после двух solubility fits на сериализации
numpy-счётчика в сводке. Ошибка исправлена, failed run/weights/source snapshot
сохранены отдельно. В успешной серии повторные solubility weights и predictions
побитно совпали с той попыткой; recipe и научные настройки не менялись.
Итого8новых non-unit fits фактически выполнены, из них6в итоговой матрице;
ничего не отбрасывалось из-за плохих метрик. Аудит — `technical_attempt_audit.json`.

## Проверки и инструменты агента

Добавлены `ml.series.run` и `ml.series.verify`, всего24typed операции.
Verifier проверяет hashes всех outputs, исходные модели, native reload всех
новых seed, validation predictions и пересчёт aggregate metrics. Несуществующие
метрики не усредняются по удобному подмножеству:mean/std остаются null с
указанием defined_seeds.

Новые seed weights доступны через общий `model.predict`, включая прежние
context guards. Их runtime ссылается на original model report/normalization;
для использования нужно сохранять всю цепочку artifacts. Эти варианты не
объявлены отдельно упакованными публичными релизами.

Каталог `model_series_v8.json` сохраняет24те же logical entries. Для трёх
regression candidates добавлены ссылки/hashes `stability`, без смены weights,
status или model ID. `hub models` показывает `local_stability_verified`:
это проверка наличия/hash evidence, не замена полной native verification.
Seed copies не увеличивают число семейств или независимых моделей в registry.

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python -m minimol.research run \
  configs/research/regression_stability_v1.json --out artifacts/NEW_STABILITY_RUN

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.research_series verify artifacts/NEW_STABILITY_RUN/series

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.hub predict \
  artifacts/NEW_STABILITY_RUN/series/lipophilicity/seed29 \
  --input artifacts/research_regression_v1/lipophilicity_input.jsonl \
  --out artifacts/NEW_SEED_PREDICTIONS.json

PYTHONPATH=src .venv/bin/python -m minimol.hub models
```

Команды предполагают подготовленные local datasets/models из предыдущего этапа.
Общий runner ограничивает walltime процесса300сек; отдельные fit сохраняют
исходный soft timer. Нет автоматического retry/HPO или загрузок из сети.
Source LOCAL_USE/ограничения model release не изменялись, публикации не было.

## Артефакты и дальнейшая очередь

Canonical root:`artifacts/regression_stability_v1_verified/`.
В `series/` находятся6новых моделей, per-task series cards, protocol и report.
Agent verify полностью проверил9моделей, включая исходные3. Проверен общий
inference для seed29. Исходная техническая ошибка сохранена в
`artifacts/regression_stability_v1/`, она не является итоговой серией.

114unit/regression tests прошли, Ruff прошёл; одно ранее известное предупреждение
Starlette/httpx. Проверены exact seed11 recipe, immutable defaults, all-seed reload,
undefined metrics, отказ от test access и обнаружение изменённого evidence.
Runtime пинит `research_series.py` и frozen regression runtime; version before edits.

Следующая реализация — **отдельный компактный RNA sequence encoder** с matched
data/compute protocol и прежними MLP/Ridge controls, затем Reg adapter для общей
среды. Независимую оценку и release packaging следует определить отдельным
протоколом. Повторять поиск seed до удобного результата не требуется.
