# Текущее выполнение: Decision и компактный Reg

Продолжение и актуальные статусы: [17 ноября — восстановление из checkpoint](Execution_2026_11_17.md).
Описанный ниже исходный Decision stage прерван; Reg впоследствии возобновлён.

16 ноября 2026. Запуски ниже — исследования, а не релиз и не обещание superiority.

## Decision: новая цепочка уже работает

`artifacts/decision_compositions_train_v1`: fresh Qwen3-0.6B + LoRA rank16,
seed11,33792synthetic train questions/3072states, одна эпоха/2112updates,
context640. Начальных LOCAL_USE adapters нет. Epoch/checkpoint selection —
completion loss, не choice-Brier hook старого runner. Test не открывается.

40-step profile завершён:134.7s train/eval, peak2344182272bytes, best eval_loss0.6023.
Это engineering admission, не качество полного кандидата. Main train cap2GPUh;
8-job chain cap3h: train, dev/cal predictions, temperature, compound-policy metrics,
diagnostics, robustness отдельно по masks7/8, реальный saved-weight SDK/API smoke.

Sources/config/data/experiment/baselines pinned. Quiet observer:
`artifacts/decision_compositions_train_v1/quality/latest.json`.
Он проверяет command/output receipts, фактические adapter/calibration identities,
пересчитывает метрики из predictions, требует2%primary Brier gain к сильнейшему
non-rule baseline с CI95%<0. Дополнительно: task/semantic balanced accuracy,
отсутствие регрессий отдельных none/tie/missing/etc cases, отсутствие primary
регрессии по каждому mask, compound violations≤1%, invariance/monotonicity≥99%.
Robustness проверяется по individual checks на128groups каждого mask, а не
по произвольному агрегату. Любой известный провал — NO_GO.

PASS_FOR_CONFIRMATION допускает следующий сопоставимый multi-seed protocol,
но release всегда NOT_READY. Human review/independent evaluation не выдумываются.
Observer source drift или изменение frozen inputs останавливает quality pass.
Deadline observer привязан к исходному stage; повторный запуск его не продлевает.

Compute ledger: `artifacts/execution/decision_compute_ledger_v2.json`.
С учётом консервативных old/interrupted allowances и новых reservations —
11.033GPUh из12GPUh screen budget. Это учёт job wall time/reservations,
а не hardware billing. Не обнулять прерванные попытки ради нового бюджета.

## Завершённые отрицательные результаты сохранены

Recovery-stage3 завершён с NO_GO. Measured ordinal восстановлен до100%, но
toxicity violation3.52%, primary Brier gain не подтверждён, threshold monotonicity
65.63%/75.78% по synthetic/evidence. Веса не являются универсальным decision engine.

На том же balanced exploratory challenge repair имеет37.5%choice accuracy
против35.94%parent; paired Brier delta−0.00267, CI95%[-0.04717,+0.04272].
Compound violations49.22%. `artifacts/decision_repair_transfer_v1` завершён,
эти результаты не участвуют в checkpoint selection активного нового train.

## Reg: воспроизводимое подтверждение подготовлено, профиль ждёт RAM

У исторических seed23/47 distribution есть epoch8 checkpoints с optimizer/RNG,
но отсутствуют data/source hashes. CLI раньше не передавал resume. Их нельзя
молча объявлять exact continuation с текущим кодом. Старые runs не изменены;
в новом подтверждении они не используются как доказательство сопоставимых seeds.

Добавлено:

- `train_tiny_screen.py`: data/split/code/library-version provenance, checkpoint
  hash, проверка completed-results reuse, epoch-boundary resume; interrupted fit
  не создаёт final metrics. Single-recipe screen не требует наличия huber.
- CLI `train tiny-screen --resume`; отдельный `scripts/train_reg_tiny.py` для
  одного метода и stage-journal. Provenance drift/legacy metadata отклоняются.
- CPU proof: непрерывные2epochs и1epoch+resume дают bit-exact final tensors и
  одинаковую историю. CUDA/DDP bit-exact из этого не заявляется.
- `reg_confirmation.py`: recomputed object Brier, одинаковые held-out thresholds,
  одинаковые sequence/interval IDs, data/code hashes и budget, все3seeds.
  Paired interval-group bootstrap2000replicates;97.5%CI для каждой из двух
  сравнений (Bonferroni), отдельно seed dispersion. Independent test не открыт.

План `artifacts/reg_confirmation_v1/execution_plan.json`: GPU1, сначала2epochs
самого крупного positional recipe. Admission требует≤300s и<20GiB peak,
перед9fresh jobs: seeds11/23/47 × huber/distribution/positional,20epochs,
patience5. После них автоматический `confirmation.json`. Compute cap8h;
исторический неполный учёт остаётся allowance, не утверждением фактических GPUh.
Новые Reg checkpoints/predictions остаются LOCAL_USE и не добавляются в git.

Первая попытка profile завершилась **до загрузки данных/обучения**: host имел
менее1GiB доступной RAM при полном swap. Guard требует8GiB, чужие процессы
не завершались, cache не очищался. Не обходить guard ради старта второго train.

Подготовлен `resource_plan.json`: ждать завершения Decision workflow и10GiB
доступной RAM, максимум3h, затем единожды `--resume` того же Reg plan. Deadline
фиксирован, plan/source SHA проверяются, изменение journal предотвращает duplicate
launch; бюджеты и checkpoints сохраняются. **Наблюдатель пока не запущен:**
automatic permission approval review дважды не завершился до deadline при его
запуске. Это timeout, а не заключение о небезопасности команды. Конкретный blocker:
`artifacts/reg_confirmation_v1/resource_launch_blocker.json`.

Подготовленная команда после подтверждения запуска:

```bash
.venv/bin/python scripts/wait_reg_resources.py \
  --config artifacts/reg_confirmation_v1/resource_plan.json
```

При истёкшем resource deadline не продлевать его молча: создать новый явно
обозначенный resource plan после проверки текущего состояния/доступной памяти.

Проверки:211tests полного suite +2resource-wait tests passed,1slow deselected;
Ruff/diff checks прошли. Ни данные, ни веса не коммитились и не публиковались.
