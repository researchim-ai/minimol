# Reg: пакетное кодирование и общий кэш

Продолжение: [профиль не прошёл; length-grouped гипотеза](Execution_2026_11_17_Next.md).
Статус ниже относится к запуску array profile; он уже завершился без admission.

17 ноября 2026. Это новый input pipeline для прежней тройки рецептов,
а не новая архитектура или доказательство улучшения biological quality.

## Причина изменения

`reg_confirmation_v1` завершил профиль positional2epochs,8350updates:
570.20s внутри trainer,814.56s весь job. Peak allocated736550912bytes.
Admission требовал≤300s, поэтому девять длинных запусков **не начались**.
Brier0.10977 относится к двум эпохам и не сравнивается с20epoch baseline.

Новый путь убирает две повторяющиеся операции:

- `load_screen_rows` выполняется один раз; verified mmap arrays используются
  всеми recipes/seeds. Исходная загрузка всё так же читает только официальный
  train и разделяет его по прежним interval assignments.
- DNA нормализуется и кодируется один раз в uint8. Collator строит one-hot сразу
  для batch, сохраняет исходный порядок, masks, padding channel и значения labels.
  Для batch без padding решение принимается на CPU; передача `None` вместо полной
  маски убирает GPU→CPU synchronization на каждой masked normalization.

`reg_array_data.py` хранит y в float64 для неизменного train-only scaler; raw
optimization targets переходят в float32 так же, как у исходного RegDataset.
Unknown N и padding имеют один канал4, но padding отдельно исключён pad_mask.
Variable-length batch продолжает использовать полную маску; этот путь сохранён.

## Воспроизводимость

Кэш: `data/processed/malinois_array_v1/manifest.json`, версияreg_array_cache_v1.
Каждая partition имеет codes/lengths/y/mask/sequence_hash/group_id/locus_group `.npy`.
Manifest содержит raw data/split/code hashes, hashes всех arrays, assays и LOCAL_USE.
`allow_pickle=False`; mmap открываются read-only. Hash coverage обязательна.
Кэш подготовлен за273.28s stage wall time:534372train/67589development/66985calibration.

Тренер: `src/minimol/training/reg_array_train.py`; CLI `scripts/train_reg_array.py`.
Архитектуры, seeds11/23/47, epochs20,patience5,batch128,lr3e-4,cosine,AdamW,
bf16, losses, train/report thresholds и calibration-only fitting сохранены.
Prediction batch128 фиксирован независимо от training batch, как в старом коде:
изменение batch shape может слегка менять округление convolution.

Веса и история на маленьком CPU fixture bit-exact совпали со старым trainer для
huber/distribution/positional; итоговый Brier тоже совпал. Проверено1epoch+resume
против непрерывных2epochs. Отдельно проверены outputs и gradients с полной маской
против `None` для всех трёх recipes. GPU bit-exact equivalence не утверждается.
Старые legacy checkpoints с неполным provenance в новую серию не включаются.

## Запуск и gates

Frozen prospective protocol:
`artifacts/reg_array_confirmation_v1/prospective_protocol.json`.
Execution journal: `artifacts/reg_array_confirmation_v1/execution/status.json`.
Stage сначала выполняет новый positional2epoch профиль. Старый admission
≤300s/<20GiB не ослаблен. Затем отдельный budget admission оценивает девять20epoch
runs по фактическому fit/startup/evaluation времени largest recipe с20%запасом.
Если прогноз не укладывается в оставшийся budget, серия не стартует.

Первоначальный8h cap не увеличен:818.53s старого stage +273.28s кэш +
27708.19s максимального нового stage =28800s. Исторический6h allowance сохраняется
отдельно; это консервативный учёт wall time, не metered GPU billing.

При PASS обеих engineering gates запускаются девять fresh runs и затем старый
`report_reg_confirmation.py`: paired interval-group bootstrap, три seeds,
две comparisons с поправкой, никакого test selection. Phase timings в каждом
`metrics.json` отделяют fit/predict/calibration. `phase.json` показывает текущую фазу.
Если профиль/бюджет не прошли, нужен разбор timings; не менять порог задним числом.

Пример отдельного запуска (новый out; не дублировать активный stage):

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/train_reg_array.py \
  --cache data/processed/malinois_array_v1 \
  --data data/processed/malinois/data.parquet \
  --split data/processed/malinois_inner_v2 \
  --out artifacts/example_new_reg_run --recipe positional --seed 11 \
  --epochs 20 --patience 5
```

Все arrays, weights и predictions локальны и игнорируются git. LOCAL_USE и вопросы
независимой оценки/прав на выпуск сохраняются. Benchmark не открывал official test.

Проверки после изменения:232tests passed,1slow deselected; Ruff/diff checks.
