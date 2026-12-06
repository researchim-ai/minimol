# Следующий эксперимент: ёмкость positional Reg

2026-11-18. Реализованы отдельные model/engine/CLI; GPU stage запущен.
Текущие controls и исходные evidence inputs не изменяются.

Controls завершены: positional vs matched Huber gain3.995%, adjusted97.5%CI
delta[-0.004126,-0.003061]; vs positional_huber gain3.814%, CI
[-0.003887,-0.002963]. Все3seed deltas отрицательны. Это development diagnostic.

Frozen plan: `artifacts/reg_scaling_v1/execution_plan.json`; journal:
`artifacts/reg_scaling_v1/execution/status.json`. Два profiles с gate≤600s/peak<20GiB,
admission, два seed11 full runs и автоматический `screen.json`. Каждый full job
ограничен7200s, весь этап21600s. Admission прогнозирует оба runs с20%запасом и180s
для отчёта. Общий R1 reservation24h; последующие seeds должны учитывать потраченное
в этом этапе время, а не получать новый6h лимит.

Измеренные размеры при трёх assays:

- positional_700k:699139parameters — воспроизведение текущей архитектуры.
- positional_1m:1088963parameters,160channels.
- positional_2m:1978131parameters,216channels.

Все варианты используют6blocks,4position bins,location/scale heads и тот же
Huber+event Brier objective. Меняется только ширина. Метрика выбора checkpoint —
uncalibrated development object-macro Brier; temperature fit — calibration only.
Нормализация, thresholds, grouped sampler, AdamW/lr3e-4/cosine/bf16 сохранены.
Новый engine versioned; старые завершённые эксперименты не переписываются.

## Порядок выполнения

Автоматическое продолжение реализовано в `scripts/follow_reg_scaling.py` и запущено
для `artifacts/reg_scaling_followup_v1`. Оно ждёт завершения текущего screen,
проверяет receipts, выбирает размер с максимальным development gain среди
`promising_for_more_seeds` (≥1%gain и верхняя paired CI<0), затем проверяет бюджет.
Seeds23/47 fresh; seed11 остаётся selection data. Прогноз:2×фактическое seed11
время×1.2+180s. Cap нового stage равен21600минус фактический elapsed parent;
никакого нового6h allowance. При NO_GO новые обучения не запускаются. Отчёт
сохраняет per-seed/per-assay metrics и описательный group bootstrap CI,
не выдаёт development-selected результат за независимое подтверждение.

Промежуточно1M seed11 завершён: Brier0.085306vs699k0.086690 (gain1.596%).
Это до завершения2M и итогового парного screen, не итог выбора размера.

1. Дождаться `reg_capacity_controls_v1/diagnostic.json`. Сохранить отрицательные
   результаты; оценить вклад readout/objective по полным трём seeds.
2. До новых GPU jobs записать новый frozen execution plan и оставшийся бюджет.
   Консервативно зарезервировано18из24GPUh R1; новые jobs должны помещаться
   в оставшиеся6h, включая profiles и запас. Бюджет не сбрасывать.
3. Выполнить2epoch profiles1M/2M. Использовать реальные fit/predict/calibration
   времена и peak memory; admission:peak<20GiB, прогноз всей серии с20%запасом
   помещается в остаток. При провале admission длинные jobs не запускать.
4. Первый screen — seed11,20epochs/patience5 на обоих размерах. Сравнить с
   исходным699k на точно тех же development objects; проверить Brier, per-assay
   MAE, время и память. Не считать один seed подтверждением superiority.
5. Продолжать seeds23/47 только для перспективного размера и при оставшемся
   бюджете. Если бюджета не хватает — сохранить partial screen и оценку затрат.
   Никаких автоматических увеличений лимита.

Пример команды profile (запускать только внутри нового bounded plan):

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
  scripts/train_reg_scaling.py --cache data/processed/malinois_array_v1 \
  --data data/processed/malinois/data.parquet \
  --split data/processed/malinois_inner_v2 \
  --out artifacts/reg_scaling_v1/profiles/positional_1m \
  --recipe positional_1m --seed 11 --epochs 2 --patience 0 --resume
```

Старый official test уже открыт и исключён из настройки/повторного независимого
подтверждения. Этот этап — development screen. Новые внешние claims требуют
нового holdout/study с проверенными правами. Clean5M comparator остаётся отдельным
следующим сравнением; скрипт scaling его не реализует.

Тесты проверяют точное совпадение699k weights/outputs с исходным TinyScreen,
padding invariance и bit-exact CPU resume1M с сохранением истории/весов.
