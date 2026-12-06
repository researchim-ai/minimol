# Выполнение плана Minimol — 16 ноября 2026

Начата реализация `AGENT_EXECUTION_PLAN.md`. Этот отчёт описывает реально
проверенную первую итерацию; весь долгосрочный план ещё не завершён.

## Реализовано и проверено

- Разделены public inference request и labelled records. SDK `DecisionModel`
  принимает state + несколько типизированных вопросов без answer/split.
- `POST /v1/decision`, локальная страница `/decision`, CLI `serve --decision-run`.
  SDK/API parity проверена на реально обученных LoRA-весах с calibration.
- Runner: LoRA/QLoRA/rSLora, корректный CLI override YAML, явный warm-start,
  отдельный exact-resume путь, coherent DDP directory guards, source snapshots,
  immutable model/tokenizer/scoring identity, GPU-time stop и atomic status.
- Checkpoint selection по constrained-choice multiclass Brier на заранее
  ограниченном development subset, без повторного fit temperature каждой эпохи.
- Полный набор: **120 passed, 1 slow deselected**. Ruff и whitespace checks прошли.
  Отдельно прошли real pretrained profile, обновлённый DDP smoke и warm-start smoke.
  Bit-exact HF/DDP resume и risk guarantees пока не подтверждены.

## Данные и benchmark

`artifacts/decision_benchmark_v1/manifest.json`: 48000 synthetic вопросов,
16000 состояний: train30000, development6000, calibration6000, test6000 вопросов.
Train/dev/cal и test labels разнесены по разным файлам. В train runner test labels
не загружаются. Добавлены cases missing/conflicting evidence, ties, none eligible,
units conversion, irrelevant text и injection. Prefix-template families разнесены;
это ещё не проверка переноса на полностью новые композиции правил/семантические задачи.

`artifacts/decision_evidence_v1/manifest.json`: 6768 вопросов по реальным известным
MPRA summaries, 2256 independent selected components; train6000/dev384/cal384.
Группы взяты из interval/RC-aware inner_v2; coordinate-centering assumption
унаследована из manifest. Права LOCAL_USE. Это reasoning по уже наблюдённым
значениям, а не предсказание неизвестной активности из DNA. Template holdout
и external validation этого трека пока отсутствуют.

Точные rule solvers дают100% на формальных задачах — это ceiling, а не соперник,
которого LM обязана обойти. Evaluator считает task-separated accuracy, multiclass
Brier, log loss, ordinal error, constraint violations, abstention, risk/coverage,
ECE и paired group-bootstrap CI (2000 replicates). Reg binary-event Brier с этими
multiclass Brier напрямую не сравнивать.

## Два завершённых pretrained пилота

Base: Qwen3-0.6B, pinned revision
`c1899de289a04d12100db370d81485cdf75e47ca`. Только локальные веса; без Hub push.
Оба пилота: seed11, 256 train states / 768 вопросов, development32 states и
calibration32 states по96 вопросов, 3epochs/144 updates, global batch16.
LoRA rank16 all-linear: 10092544 trainable params; вместе с base606142464 параметра
в неквантованном варианте. Packed NF4 numel не выдаётся за исходный размер base.

LoRA завершился примерно за482s, peak allocated2.292GB. QLoRA —578s,
peak allocated2.219GB. Это измерения данного короткого run, не универсальные
оценки VRAM и скорости; dataset preparation/model load не входят во всё training time.

На одних development states после независимой temperature calibration:

- Base BF16: choice accuracy18.75%, threshold43.75%, ordinal34.375%.
- LoRA: choice28.125%, threshold96.875%, ordinal96.875%.
- Base NF4: choice15.625%, threshold43.75%, ordinal34.375%.
- QLoRA: choice21.875%, threshold56.25%, ordinal53.125%.

Для primary constrained choice:
LoRA Brier0.824256 против собственного base0.846631;
delta−0.022375, 95% group CI[−0.101442,+0.041327].
QLoRA Brier0.838616 против NF4 base0.885230;
delta−0.046615, CI[−0.101457,+0.013908].
Оба CI включают0: superiority на сложном выборе **не подтверждена**.
Результаты одного seed и32 development групп exploratory; gate выпуска не пройден.
На простых задачах этого пилота LoRA существенно лучше QLoRA, при почти одинаковом
измеренном peak footprint, поэтому следующий recipe использует обычный LoRA.

Перенос LoRA, обученного только synthetic, на128 real measured-evidence dev groups:
threshold accuracy100% (base52.34%), ordinal83.59% (base39.06%), но assay-choice
31.25% против base36.72%. Улучшение простых задач не устранило слабое сравнение.
Это accuracy без temperature transfer из synthetic; новых биологических свойств
такой эксперимент не предсказывает.

Consistency audit на8 development groups /24 вопросах: reverse-options75%,
rotate-codes79.17%, irrelevant-note100%, injected-note100%. Это маленькая проверка
согласованности относительно исходного ответа, а не доказательство правильности
или общей устойчивости к prompt injection.

Артефакты: `artifacts/decision_experiments_v1/*calibrated_metrics.json`,
`qwen06_lora_consistency.json`, `real_sdk_api_smoke.json`; transfer —
`artifacts/decision_evidence_v1/qwen06_*development_metrics.json`.

## Запущен следующий ограниченный этап

`artifacts/decision_stage2_v1/execution_plan.json` фиксирует11 автоматических jobs:
обучение, predictions/calibration/evaluation исходного адаптера и кандидата,
paired comparison, consistency и реальный SDK/API smoke.

- 14000 train examples из6000 уникальных train states: больше constrained choice,
  реальные measured-assay comparisons и retention простых задач.
- 6000 дополнительных choice examples — train-only option/code perturbations
  внутри прежних groups; не выдавать их за независимые измерения.
- Development1152 и calibration1152 вопросов, по384 состояния; closed test не открыт.
- Явный warm-start от LoRA-пилота, LR5e-5, rank16, global batch16, context512,
  до2epochs, максимум2.5 GPU-hours для training. Это новый эксперимент, не exact resume.
- Preflight всего набора: max453 tokens, truncation отсутствует.
- После train оценка запускается автоматически; она сравнивает с исходным LoRA,
  заново калибруя оба на одной calibration выборке нового этапа.

Проверка живого состояния:

```bash
cat artifacts/decision_stage2_v1/execution/status.json
cat artifacts/decision_stage2_v1/qwen06_choice_lora_seed11/status.json
```

`execution/status.json` относится к whole workflow, model/status.json — к train.
Окончательный результат этапа появится в `candidate_metrics.json`, `consistency.json`,
`sdk_api_smoke.json`. Статус completed workflow не равен GO качества или релиза.
При budget stop проверять фактически пройденные epochs и stop flag.

## Что остаётся обязательным

Три seeds, более сильный few-shot baseline и проверка code bias, истинный unseen
semantic/template benchmark, unknown-outcome/raw-sequence track, external holdout,
полная статистика отказов и калибровки. Незавершённые старые Reg seed23/47 не
объявляются завершёнными по одному status.json: процесс R1 при inventory не найден.
CDS/ADMET/Rank и публикация не объявляются выполненными этой итерацией.
Пока нет подтверждённого превосходства на сложных решениях и разрешённого релизного
набора, модель остаётся исследовательским прототипом.
