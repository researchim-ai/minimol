# Reg: зафиксированный результат, CPU и диагностические контроли

Продолжение после завершения3×3 и official chromosome test. Новые действия
не переоткрывают старый test для обучения/подбора модели.

## Immutable research package

`artifacts/reg_positional_research_v1` содержит три заранее заданных positional
seed11/23/47, safetensors weights, frozen calibration, MODEL_CARD, recorded protocol,
summary result, leakage audit, development confirmation и минимальный inference
runtime. Default — первый seed11 из исходного protocol, а не лучший test seed.

Результат4.68%relative Brier improvement относится к **среднему paired score трёх
seeds**. Это не score одного default model и не ансамбль. Полный result сохраняет
per-seed/per-assay подробности, включая небольшие отдельные MAE регрессии.
Область доказательства — один компактный Huber comparator и один study chromosome
holdout. Package не заявляет superiority к clean5M/external models.

В package отсутствуют raw DNA/labels, dataset cache, test prediction arrays,
optimizer/RNG checkpoints. Копируются только выбранные safetensors и текстовая
evidence/provenance. Code license отделена от LOCAL_USE ограничений весов.
Release остаётся NOT_READY; публикация не выполнялась.

Из корня repo:

```bash
.venv/bin/python artifacts/reg_positional_research_v1/verify.py
```

Внутри package есть `predict.py`, `requirements.txt`, `runtime_versions.json`.
После установки runtime dependencies inference работает из другого каталога
без training repo и данных:

```bash
python /path/to/reg_positional_research_v1/predict.py \
  --input /path/to/request.json --out /path/to/new_predictions.json
```

Формат input описан в [SDK/CLI](Reg_Tiny_Inference.md). Выход нужно писать вне
immutable package. `verify.py` проверяет полный file inventory, hashes и соответствие
models/calibration исходному selected protocol. Любой новый/потерянный/изменённый
файл отвергается; скрипты отключают запись pycache внутри пакета.

Фактический portable smoke прошёл в `/tmp` с пустым PYTHONPATH на synthetic200bp
входе; повторный verify сохранил PASS. Это проверка работы, не новый bio benchmark.

## Отдельная CPU calibration derivative

`artifacts/reg_cpu_deployment_v1/seed11_cpu`: те же default-seed weights, но
calibration map получена в CPU float32/batch128/2threads режиме. Temperature
фиксированным120-step fitter рассчитана на66985inner calibration objects;
67589development objects используются только для отчётной проверки, без выбора
температуры по dev. Старый test и его prediction arrays не читаются.

CPU temperature1.26000595 (исходная GPU1.26001060). CPU development Brier до и
после refit0.08669024. Совпадение до/после само по себе не доказывает generalization;
это проверка deployment mode. SHA weights идентичен родительскому bundle.

```python
from minimol.reg_tiny_runtime import TinyRegPredictor

model = TinyRegPredictor.load('artifacts/reg_cpu_deployment_v1/seed11_cpu')
result = model.predict([{'id': 'synthetic_smoke', 'sequence': 'ACGT' * 50}])
assert result['calibration_device_type_matches'] is True
```

Этот CPU derivative остаётся research_development_only/NOT_READY. CUDA family
holdout result не переносится на него как новая независимая CPU оценка. Ранее
обнаруженный строгий CPU-vs-GPU numerical parity failure сохранён; refit не делает
межустройственные predictions bit-exact. CPU source code и600s-bounded execution
plan фиксируются в `reg_cpu_deployment_v1`.

## Новые controls: проверяем причину выигрыша

История восстановления 2026-11-18: четыре полных запуска seeds11/23 завершены. Seed47
huber_matched прервался после четвёртой эпохи; после перезагрузки хоста обучение
возобновлено с checkpoint_last. Сохранены receipts завершённых jobs и накопленные
лимиты времени; бюджет не увеличен. Теперь все6runs и diagnostic report завершены.
Positional gain по development:3.995%vs matched Huber и3.814%vs positional_huber;
оба adjusted97.5%CI отрицательны, все3seed deltas отрицательны. Дальнейший
development scaling этап описан в [Reg_Scaling_Next.md](Reg_Scaling_Next.md).

`artifacts/reg_capacity_controls_v1` — development-only диагностическая серия,
записанная после получения holdout результата. Никакого повторного независимого
claim на старом test. Сравнение использует только inner train/dev/cal и старые
positional development predictions как reference.

Два новых control recipe:

- `huber_matched`:695234parameters, global encoder с136channels. У positional
  699139parameters; различие ёмкости около0.56%.
- `positional_huber`:682114parameters, тот же positional encoder с128channels,
  но regression Huber objective и calibration residual scale. Это отделяет вклад
  readout от learned scale/event objective.

Оба метода: fresh seeds11/23/47,20epochs,patience5,batch128,lr3e-4,AdamW,cosine,
bf16 и тот же length-grouped sampler. Source версии reference и controls отличаются;
новый engine unit-tested на bit-exact CPU weights/history старых3recipes. Ни
исторический code identity, ни GPU bit-exact continuation этим не выдумываются.

Сначала независимые2epoch profiles **обоих** controls. Каждый должен завершиться
за≤300s с peak<20GiB. Admission прогнозирует3runs каждого recipe по его собственному
fit/startup/eval времени с20%запасом. Только после PASS запускаются6длинных jobs.
Всё ограничено4GPUh; conservative R1 accounting6h historical allowance +8h first
series reservation +4h new controls =18h из исходного24h cap. Cloud не используется.

Report пересчитывает scores из development npz, требует те же objects/groups/y/mask,
все seeds и source consistency внутри controls. Две paired group comparisons
имеют adjusted97.5%CI. Сохранён статус «post-holdout development diagnostic»;
результат не переводит release в READY. Новый независимый claim потребует нового
holdout/внешнего корпуса с проверенными правами.

Замороженные исходники завершённого эксперимента не изменялись. Для controls
создан versioned `reg_control_engine.py`, чтобы старые receipts оставались проверяемыми.
Калибровка CPU — отдельный deployment job, а не новый GPU train модели.

Проверки после реализации:279tests passed,1slow deselected; Ruff/diff checks.
Тесты покрывают portable inference вне repo, transport hashes/лишние файлы,
семейный scope evidence, calibration-only fitting и неизменные weights,
CPU equivalence старой recipe math, resume новых controls и paired statistics.
