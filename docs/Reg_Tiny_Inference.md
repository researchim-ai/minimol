# Локальный inference компактных Reg-моделей

Доступен Python SDK и CLI: DNA → прогноз log2FC и вероятности превышения порога
для K562/HepG2/SK-N-SH. Можно ранжировать кандидатов по вероятности нужной активности.
Это исследовательские пакеты завершённых development runs; независимое качество
ещё подтверждается, release остаётся NOT_READY.

## Готовые локальные пакеты

В `artifacts/reg_tiny_bundles_v1/`: `seed11_huber` (616450параметров),
`seed11_distribution` (633475), `seed11_positional` (699139).
Каждый содержит `model.safetensors`, `manifest.json`, `MODEL_CARD.md`.
Данные и checkpoint с optimizer/RNG для использования пакета не нужны.
Safetensors-загрузка не десериализует Python checkpoint objects.

Exporter принимает только completed producer receipt из stage и проверяет
checkpoint/report/cache identities, исходный model code, порядок assays,
сохранённую calibration и фактическое число параметров. Неполный run или
изменённые данные отвергаются. Старые пакеты не перезаписываются.

Пакеты остаются LOCAL_USE, как Malinois-derived weights; публичной публикации
и разрешения на redistribution этим экспортом не создаётся. Код и локальные
данные/веса — разные объекты лицензирования.

Дополнительная лёгкая зависимость — safetensors:

```bash
python -m pip install -e '.[reg-runtime]'
```

В текущем окружении зависимость уже доступна; новых скачиваний для этой реализации
не выполнялось. Загрузчик проверяет SHA weights и совместимость model/sequence code.

## Python

```python
from minimol.reg_tiny_runtime import TinyRegPredictor

model = TinyRegPredictor.load(
    'artifacts/reg_tiny_bundles_v1/seed11_positional', device='cpu'
)
candidates = [
    {'id': 'synthetic_1', 'sequence': 'ACGT' * 50},
    {'id': 'synthetic_2', 'sequence': 'TGCA' * 50},
]  # Искусственные последовательности только для smoke-примера.
result = model.predict(candidates, thresholds=[0.25, 0.75, 1.25, 1.75])
print(result['predictions'])

ranking = model.rank(candidates, assay='K562', threshold=0.75, top_k=2)
print(ranking['ranking'])
```

`rank` сортирует по P(activity>threshold), затем location и ID для устойчивых ties.
Это использование прогноза, не доказательство улучшенного experimental hit rate.
Для проверки пользы выбора кандидатов нужен отдельный экспериментальный benchmark.

## CLI

Вход JSON содержит `candidates` с уникальными `id` и DNA `sequence`, а также
необязательный список `thresholds_log2fc`. Проверенный synthetic smoke-файл уже
лежит в `artifacts/reg_tiny_bundles_v1/synthetic_request.json`.

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 .venv/bin/python scripts/predict_reg_tiny.py \
  --bundle artifacts/reg_tiny_bundles_v1/seed11_positional \
  --input artifacts/reg_tiny_bundles_v1/synthetic_request.json \
  --out artifacts/my_new_predictions.json --device cpu
```

Для CUDA укажите `--device cuda:0` с выбранной через CUDA_VISIBLE_DEVICES свободной
картой. Активные training jobs не дублировать и чужие GPU jobs не трогать.
Выходной файл создаётся один раз, вне immutable bundle; вход и weights не меняются.

## Значение выходов и область применения

- `location_log2fc` — прогноз в исходных единицах log2FC.
- `effective_logistic_scale_log2fc` — положительный параметр масштаба после
  temperature; это не стандартное отклонение нормального распределения.
- `probability_above` соответствует списку `thresholds_log2fc`:
  P(y>t)=sigmoid((location−t)/effective_scale). По возрастанию t вероятность
  монотонно не возрастает по конструкции.
- Calibrator не обучается на входных candidates. Huber использует сохранённый
  per-assay residual scale; distribution/positional — предсказанный scale.
- Normalization принимает ACGTN, приводит регистр и U→T. Последовательности
  не обрезаются. По умолчанию длина должна быть в наблюдавшемся train range97..200.
  Для явного exploratory inference вне range есть `allow_out_of_domain=True` /
  `--allow-out-of-domain`, с флагом в каждом ответе; hard limit4096bases сохраняется.
- Threshold за пределами calibration range помечается отдельно. Неизвестные assays,
  duplicate IDs, нечисловые/бесконечные thresholds и неправильный DNA отклоняются.

## Что проверено численно

Positional,128development sequences:

- Bundle CUDA против сохранённого CUDA inference: max location error0,
  max probability error1.19e-7, PASS при заранее заданном atol1e-4.
- Bundle CPU против исходного checkpoint, вычисленного на CPU: max errors0,
  PASS для всех трёх рецептов на128development sequences каждого.
- CPU против сохранённых GPU predictions: строгий parity gate **не прошёл**;
  max location difference0.001546, max probability difference0.000451.
  Этот отрицательный report сохранён, tolerance задним числом не увеличивался.

Поэтому API явно возвращает `calibration_device_type_matches`.
Frozen calibration была получена в GPU pipeline; CPU numerical transport proof
не объявляется повторной полноценной calibration validation на CPU.
Все текущие пакеты сохраняют `research_development_only` и NOT_READY независимо
от успешности serialization/parity. Official test эти проверки не открывали.

Скрипт `validate_reg_tiny_bundle.py` различает saved_development reference и
checkpoint_cpu reference. Смешивать результаты этих двух режимов нельзя.

## Экспорт следующего завершённого run

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 .venv/bin/python scripts/export_reg_tiny.py \
  --stage artifacts/reg_biological_confirmation_v3 \
  --run artifacts/reg_biological_confirmation_v3/runs/seed11/positional \
  --cache data/processed/malinois_array_v1 \
  --out artifacts/my_new_research_bundle
```

Экспорт не выбирает лучшую модель и не снимает research/LOCAL_USE ограничения.
Серия3×3 и независимая оценка продолжаются по [основному протоколу](Reg_Real_Data_Priority.md).

Проверки реализации:266tests полного suite прошли,1slow deselected; после
небольшого ужесточения явного OOD opt-in прошли focused SDK tests. CLI smoke на
двух artificial200bp sequences прошёл; это проверка работы, не biological result.
