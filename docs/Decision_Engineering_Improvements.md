# Что добавлено к Minimol после запуска обучения

> Актуальный запуск: [Decision full chain, Reg provenance/resume и ресурсный blocker](Execution_2026_11_16_Full_Run.md).
> Новый Decision train работает; Reg profile остановлен по RAM, ожидание подготовлено,
> но запуск observer отклонён по timeout автоматической проверки разрешений.

> Новое продолжение: [train с holdout по сочетаниям правил](Decision_Compositional_Training.md).
> Данные и40-step profile plan подготовлены, zero/few-shot baselines запущены;
> новый train ещё не запущен. Активный repair не изменён.

## Новый compositional challenge: проверка переноса правил

Пока repair train выполняется, добавлена независимая от него задача E2/E3:
`data/decision_challenge.py`, `data/decision_challenge_balance.py`,
`evaluation/decision_challenge.py`, CLI `evaluate_decision_challenge.py` и
`compare_decision_challenge.py`. Активный train и его frozen sources не изменены.
Первый реальный checkpoint250 содержит adapter, optimizer, scheduler, RNG и trainer state.

Challenge проверяет8 семейств: минимизация стоимости, одновременные cost/activity/
toxicity constraints, строгая граница toxicity, missing value в неактивном поле,
missing required value, scaled/exact boundaries, отсутствие допустимого варианта,
tie после композиции ограничений. Три задачи: choice, boolean со строгим либо
нестрогим сравнением, ordinal с явно заданными границами. Candidate IDs и option
codes меняются; provenance/case tags/labels не входят в model prompt.

Это специально сгенерированный **exploratory development**, созданный после
изучения policy-v1 результатов. Он не является закрытым test, экспертной
разметкой или доказательством biological prediction. Формальный solver —100%
ceiling, а не конкурент, которого LM должна превзойти. Метрики выводятся по
каждому task/family; общий «биологический score» не создаётся.

Первый `artifacts/decision_challenge_v1` оставлен как draft: label audit выявил
ordinal high в120 из128groups. Его ordinal accuracy не использовать как
основной результат. На draft stage2 choice accuracy36.72%, заметно ниже94.92%
на знакомом development; это разные задачи, а не paired improvement/drop.

Основной новый артефакт — `artifacts/decision_challenge_balanced_v1`:
128groups/384questions, по16groups на семейство. В каждом семействе ordinal
support low6/medium5/high5; boolean сбалансирован конструкцией. Builder корректирует
только ordinal boundaries/labels, сохраняет исходные candidate evidence и IDs.
Draft и balanced — связанные варианты тех же объектов, их нельзя объединять
как256 независимых groups. Dataset SHA:
`9cde5efdbf9236ebe69b01c22e78cf3690add10b5e8e0f46ef20d5a6434a80c8`.
Structural audit PASS; все384questions помещаются в512tokens (max425), truncation
нет. Rule baseline100% по всем задачам; uniform control сохранён отдельно.

Завершена bounded3-job цепочка наGPU1: stage2 adapter, base Qwen zero-shot,
recomputed paired group-bootstrap comparison. Sources/data/parent weights pinned;
timeout каждой inference≤660s, вся цепочка≤24min. Активный repair остаётся наGPU0.
Outputs: `stage2_adapter.json`, `base_qwen.json`, `comparison.json` внутри balanced
директории; authoritative status — её `execution/status.json`.
Сравнение требует одинаковых base/tokenizer/context/dtype/scoring identities,
проверяет dataset/split SHA и пересчитывает метрики из predictions, игнорируя
сохранённые агрегаты. Здесь вероятности uncalibrated: старую in-domain temperature
не выдаём за подтверждённую OOD calibration. Base comparison относится к одному
фиксированному prompt, не к исчерпывающему prompt-tuning.

Реальные результаты на balanced challenge (128groups), uncalibrated:

- Choice accuracy: LoRA35.94%, base18.75%; Brier1.16210 против1.23016.
  Paired Brier delta−0.06806, CI95%[-0.26061,+0.12696]: superiority по primary
  proper score не подтверждена. Uniform argmax control21.09% accuracy.
- Boolean accuracy: LoRA68.75%, base54.69%; Brier delta−0.13165,
  CI95%[-0.31328,+0.04700], тоже не подтверждённый proper-score выигрыш.
- Ordinal accuracy: LoRA35.94%, base29.69%; Brier delta−0.27380,
  CI95%[-0.46770,−0.07742]. Есть exploratory evidence улучшения этого score,
  однако абсолютное качество остаётся низким.
- Choice constraint violation: LoRA48.44%, base14.84%. Эта метрика учитывает
  все новые правила eligibility/required evidence, а не только toxicity;
  её нельзя напрямую сопоставлять со stage2 in-domain toxicity rate3.52%.
- У LoRA0/16choice по active_missing, coupled_constraints, none_feasible,
  composed_tie;16groups на семейство — небольшая диагностическая выборка.
- Rule baseline100% по всем задачам. Цепочка завершилась за184s; elapsed при
  конкурирующей GPU-нагрузке не является чистым latency benchmark.

`comparison.json` содержит predictions-based пересчёт и2000group-bootstrap
replicates; `stage2_diagnostics.json` — отдельную диагностику uncalibrated outputs.
Вывод: текущий adapter улучшил некоторые навыки, но не является универсальным
decision engine. Низкий OOD score сам по себе не доказывает недостаток параметров.
Оценка repair на этом challenge остаётся отдельным следующим экспериментом;
текущий frozen in-domain PASS_FOR_CONFIRMATION не доказывает переноса новых правил.

### Ближайшее продолжение

1. Дождаться repair results/guardrails. Новый challenge не участвует в выборе
   checkpoint активного обучения и не меняет его протокол.
2. Оценить завершённый repair adapter на том же balanced challenge; сравнить с
   parent/base и изучить конкретные failed families, не только среднюю accuracy.
3. Если перенос остаётся слабым, следующую отдельную recipe строить на разнообразных
   policy compositions с train-only augmentation. До запуска выделить новые
   held-out compositions/templates и отдельный calibration; не объявлять текущий
   development независимым подтверждением после такого обучения.
4. Для полностью формализованных правил сохранять solver/hybrid baseline.
   Увеличение LM без доказанного capacity bottleneck не заменяет покрытие задач.

Новые tests проверяют boundaries, min/max objective, missing required vs inactive,
rule ceiling, family-specific violations, воспроизводимость, balance и независимый
пересчёт comparison. Полный suite:189passed,1slow deselected.

## Актуальное продолжение: прерывание train и восстановление работы

При следующей проверке `decision_stage3_coverage_v1` оказался устаревшим journal:
coordinator/worker отсутствовали, log остановился на307/2250 без traceback.
Промежуточного checkpoint не было: прежняя recipe сохраняла только конец эпохи.
Причина завершения процесса не установлена; exact resume невозможен.
Артефакты сохранены, факт зафиксирован в `interruption.json` и read-only
`quality/recovery_snapshot.json`. Под эту попытку консервативно оставлены
зарезервированными2.5 GPUh; бюджет не обнулён и успех не приписан.

**Активная новая попытка:** `artifacts/decision_stage3_recovery_v1`.
Она начинает снова от завершённого stage2, а не от потерянного шага307.
Recipe `configs/decision_lora/qwen06_task_repair_resilient.yaml`: прежние
36000 train questions, одна эпоха, seed11, lr2e-5, eval/checkpoint каждые250steps.
GPU0; новая попытка имеет отдельный cap2.5 GPUh train /4h всей12-job цепочки.
Суммарная reservation двух корректирующих попыток —5 GPUh.
Coordinator запущен независимым фоновым процессом с redirected logs;
`coordinator_process.json` хранит PID, /proc start token и boot ID.
Периодические checkpoints настроены; первый реальный checkpoint ещё предстоит
получить. Не объявлять запуск возобновлением старого checkpoint.

### Автоматический итог корректирующей итерации

`evaluation/decision_repair.py` и `scripts/report_decision_repair.py`:

- проверяют frozen inputs, plan hash и receipts каждого completed command/output;
- running journal с исчезнувшим/reused worker PID получает NO_GO, а не «train идёт»;
- проверяют связь calibrated predictions с raw probabilities, temperature,
  model identity и фактическим adapter SHA; пересчитывают метрики по predictions;
- guardrails по accuracy/balanced accuracy сравнивают с лучшим из parent и
  frozen ранних pilot/prior/fewshot результатов на строго тех же development rows;
- primary требует2% relative Brier improvement к stage2 parent и CI95% полностью<0;
- проверяют constraint violation≤1%, отсутствие task regressions>1pp,
  batch/option/code/text consistency и threshold monotonicity≥99%;
- recompute robustness из individual checks; требуют точного покрытия128groups
  каждой когорты, без дубликатов, пропусков и NaN. Aggregate «100%» не маскирует
  failing checks; API parity обязана относиться к evaluated model version.

Итог — PENDING /NO_GO /PASS_FOR_CONFIRMATION. Последнее означает лишь готовность
планировать сопоставимое подтверждение; release всегда NOT_READY. Текущие
данные не подтверждают независимое superiority или unknown-outcome biology.

Отдельный read-only observer уже запущен:
`artifacts/decision_stage3_recovery_v1/quality/latest.json`.
Его sources/experiment/plan pinned в `quality/observer_manifest.json`;
deadline ограничен исходными4часами stage и не продлевается перезапуском observer.
Source drift завершает наблюдение с NO_GO. Observer не запускает новые обучения,
не меняет основной workflow, не отправляет уведомлений и не открывает test.

При продолжении сначала проверять живой процесс, journal и этот отчёт.
Не менять sources из активного execution_plan/observer_manifest.
Если процесс снова оборвётся, изучить последний checkpoint и бюджет, сохранить
причину/неопределённость. Автоматического бесконечного retry нет.

Для snapshot из корня репозитория:

```bash
PYTHONPATH=src .venv/bin/python scripts/report_decision_repair.py \
  --stage artifacts/decision_stage3_recovery_v1 \
  --out artifacts/decision_stage3_recovery_v1/quality/manual_snapshot.json
```

## Продолжение: результаты stage2 и корректирующая итерация

Stage2 завершил 1750 updates. На полном development (256 synthetic groups,
128 measured-evidence groups), с temperature fit только на calibration:

- Policy choice: accuracy 94.92% против 24.61% исходного pilot adapter;
  multiclass Brier 0.08326 против 0.82790. Paired group-bootstrap CI95%
  для Brier delta: [-0.78741, -0.69799]. Это сравнение с исходным адаптером,
  один seed и development; не превосходство над всеми моделями.
- Measured assay choice: accuracy 99.22%; policy boolean 98.83%, ordinal 100%.
- Measured ordinal: accuracy 67.19%, Brier 0.54597; Brier ухудшился на 0.26282
  (CI95% [0.15492, 0.37887]). Эта задача была cold-task: её не было в stage2 train.
- Policy toxicity constraint violation 3.52% при принятом потолке 1%.
  Итог разработки — NO_GO несмотря на сильное улучшение primary task.

Источник: `artifacts/decision_stage2_v1/candidate_metrics.json`.
Диагностика исходных, ещё не калиброванных вероятностей сохранена отдельно:
`quality/candidate_uncalibrated_diagnostics.json`; её confidence counts нельзя
выдавать за калиброванный риск. В частности, там 12 уверенных ошибок policy choice.

### Охват аудита

Прежний frozen audit выбирает первые groups, которые в этом файле относятся
только к synthetic track. Новая независимая реализация
`evaluation/decision_robustness.py` и `scripts/audit_decision_robustness.py`
выбирает states по полному набору track/task identities, детерминированно по
SHA256(seed, group_id), без gold. Проверяет каждую когорту и каждый task отдельно;
порядок входных строк на выборку не влияет. Отбрасывает malformed/NaN probabilities,
переставленные question IDs и ответы, противоречащие распределению вероятностей.

Реальный bounded audit завершён: `quality/stratified_v1/audit.json`, по16 groups
двух когорт. Batch equivalence 100% в обеих; threshold monotonicity —62.5% policy
и87.5% evidence. У measured ordinal reverse-options consistency81.25%.
Это небольшой exploratory audit; он не заменяет frozen quality gates на128 groups.

### Что уже запущено дальше

`data/decision_task_coverage.py` добавляет недостающие measured boolean/ordinal
в train только для уже существующих train states. Проверяет state/entity/license
identity; закрытый test, новые entities и превышение record budget отклоняются.
Это 4000 исходных train questions поверх подготовленной consistency augmentation:
36000 train,1152 development,1152 calibration. Evaluation сохранён без изменений,
новых независимых измерений нет. Measured boolean/ordinal теперь supervised tasks;
будущие результаты нельзя называть cold-task transfer.

Набор: `artifacts/decision_task_complete_v1/manifest.json`; structural audit PASS,
все38304 questions прошли tokenizer preflight, max453tokens при max_length512.
Новый dataset SHA: `f672bf7d3ee260c89f87a8818a4e263894e60549a1eb039142a09371f3ef75d4`.
Данные остаются LOCAL_USE; в git не добавляются.

Запущен `artifacts/decision_stage3_coverage_v1/execution_plan.json` (v2 coordinator):
Qwen0.6B, warm-start stage2, LoRA rank16, lr2e-5, global batch16, seed11,
одна эпоха/2250 ожидаемых updates, cap2.5 GPUh train /4h всей цепочки, GPU1.
Recipe: `configs/decision_lora/qwen06_task_repair.yaml`.
12 jobs: train; parent/candidate predictions на dev/cal; отдельная калибровка
каждой модели; paired comparison; diagnostics; robustness по128groups каждой
когорты; SDK/API parity. Parent повторно оценивается под новым dataset SHA:
evaluation rows те же, training corpus изменился. Sources/config/input SHA frozen.

Это одна исправляющая итерация, не multi-seed confirmation и не автоматический
релиз. Проверять `artifacts/decision_stage3_coverage_v1/execution/status.json`;
не редактировать frozen dependencies до завершения. При остановке сначала
изучить journal/partial outputs, применять правила resume runner v2.
Не смешивать v1/v2 runs как идентичные confirmation seeds.

После завершения: проверить сохранение primary качества, восстановление measured
ordinal, violation≤1%, consistency/monotonicity≥99% и отсутствие task regressions.
Если эти критерии не выполнены — сохранить NO_GO и разбирать конкретные ошибки.
Только после исправления guardrails фиксировать единый протокол v2 и запускать
сопоставимые seeds11/23/47; затем отдельная независимая оценка и проверка прав.
Увеличение размера модели сейчас не является следующим обоснованным шагом.

После добавлений: 169 tests passed,1slow deselected; Ruff и diff checks прошли.

16 ноября 2026. Это реализация недостающих инструментов и дополнительные
проверки. Подтверждение качества всей линейки ещё требует независимых экспериментов.
Файлы и данные активного `decision_stage2_v1` сохранены; их hash-аудит проходит.

## Новые возможности

### 1. Сильнее и честнее сравниваем модели

- `scripts/predict_decision_fewshot.py`: 4-shot base-Qwen, примеры только из train,
  независимые group/entity IDs, semantic label coverage, immutable model revision.
  Слишком длинный контекст отклоняется. Tail-logit optimization проверена на
  эквивалентность полному multi-token/EOS likelihood.
- `scripts/predict_decision_priors.py`: semantic train-prior, устойчивый к кодировке
  A/B/C и повторению train-аугментаций; каждый train-group имеет одинаковый вес.
- `scripts/diagnose_decision_errors.py`: semantic confusion, позиционный/code bias,
  уверенные ошибки, case subsets, balanced accuracy, macro-F1, ROC-AUC, PR-AUC,
  prevalence и binary Brier. Код A не считается самостоятельным смысловым классом.

На прежнем небольшом pilot development 4-shot не дал сильного улучшения:
choice15.6%, threshold43.8%, ordinal34.4%. LoRA-пилот ранее имел28.1%/96.9%/96.9%.
Это один фиксированный structured prompt и demonstration selection policy,
а не доказательство превосходства над всеми возможными few-shot prompts.
Частотный baseline выбора имеет25%, поэтому28.1% LoRA не является достаточным
подтверждением полезности сложного выбора. Доверительный интервал ранее включал0.

### 2. Добавлен настоящий raw-DNA track

`src/minimol/data/decision_sequence.py`: state содержит только DNA, assay names,
threshold и описание типа evidence; наблюдённые y/SE и прогнозы не передаются.
Задачи — выбор assay, threshold и ordinal для K562/HepG2/SK-N-SH.

`artifacts/decision_sequence_v1/manifest.json`: 14000 train questions /2000 groups,
896 development /128 groups,896 calibration /128 groups. Source — только official
train, interval/RC-aware inner_v2. Test не оценивался; provenance содержит
coordinate-centering assumption. Это development, не независимый внешний benchmark.
Права на данные/производные модели LOCAL_USE сохраняются.

`scripts/predict_sequence_encoder.py` подключает существующий699139-param Reg
Tiny. Проверяет checkpoint/recipe/summary/source/split provenance, temperature
fit только на calibration. `scripts/predict_sequence_kmer.py` добавляет TF-IDF
3–5-mer + logistic regression с vocab/IDF/weights fit только на train.

На128 development groups:

- Assay-choice accuracy: Reg64.1%, k-mer52.3%, train-prior32.0%.
- Threshold accuracy K562/HepG2/SK-N-SH: Reg89.8%/89.1%/86.7%.
- Эти threshold labels несбалансированы: train-prior уже даёт80.5%/85.2%/85.2%.
  Поэтому ориентироваться только на accuracy нельзя.
- Reg balanced accuracy по этим трём assay:83.1%/78.4%/74.8%.
  PR-AUC:0.786/0.723/0.625. Это diagnostics на development, не final test.

Reg обучался на существенно большем inner_train, чем новый k-mer baseline
на2000 states. Эти результаты — практическое сравнение существующих решений,
а не строго compute/data-matched architectural superiority.
Multiclass Brier и binary Brier явно различаются; не смешивать их со старым
Reg regression/decision report с другими thresholds/splits.

### 3. Проверяем, готова ли модель к следующему этапу

`src/minimol/evaluation/decision_readiness.py` и
`configs/evaluation/decision_quality.yaml` определяют явные gates:

- неизменность frozen inputs и plan hash;
- structural dataset audit, contradictions, raw target exposure и RC leakage;
- полная сопоставимая evaluation на одних объектах;
- практический primary effect, group CI и число независимых groups;
- отсутствие accuracy/balanced-accuracy/constraint regressions по задачам;
- разные completed training seeds с разными адаптерами и обязательной оценкой
  каждого seed, а не только победителя;
- option/code/text consistency, batch-question equivalence и monotonicity;
- actual saved-weight SDK/API parity, привязанная к версии evaluated model.

Агрегаты повторно проверяются по predictions. Подменённая accuracy, пустой audit,
копии одного адаптера или отсутствие результатов других seeds не проходят.
Completed optimizer run не означает GO. Недостаток данных даёт INCONCLUSIVE;
известный провал даёт NO_GO. Даже GO_FOR_LOCKED_EVALUATION не является релизом.

Для READY_FOR_REVIEW отдельно нужны hash-bound reviewed attestations по
independent evaluation, license clearance и model card, привязанные к тому же
adapter SHA. Агент не должен сам выдумывать reviewed_by/approval. Policy создана
для будущего frozen confirmation; ею нельзя задним числом объявить pilot
предрегистрированным подтверждающим экспериментом.

### 4. Надёжное продолжение без изменения активного эксперимента

`src/minimol/training/decision_workflow.py` и `scripts/run_decision_stage_v2.py`:

- version2 plan с обязательными expected_outputs и finite timeouts;
- atomic journal + exclusive coordinator lock;
- SHA-проверки inputs/plan перед каждым job;
- completed command/output receipts и их повторная проверка при --resume;
- проверенные completed jobs не выполняются повторно;
- cumulative job/stage budgets; неопределённый результат после crash не
  перезаписывается молча — требуется осмотр/quarantine;
- timeout/SIGTERM cleanup process group, включая оставшихся worker descendants.

Оригинальный v1 coordinator остаётся у текущего обучения. Применять v2 к его
существующему journal нельзя: новую версию использовать для новых stages.

`scripts/tune_decision_lora_v2.py` — runner следующих экспериментов. Он использует
одну strict validated config-модель `training/decision_config.py`: rejects NaN/Inf,
неверные типы/числа, YAML overrides с приоритетом явного CLI. В нём исправлено
checkpoint continuation **после warm-start**; origin adapter остаётся частью
подписи эксперимента, а Trainer загружает фактический checkpoint/optimizer/RNG.
Завершённый run не переобучается через --resume; exhausted GPU budget не сбрасывается.

Не пытаться запускать v2 как exact resume старого v1 checkpoint: source signatures
разные. Если старый run потребуется спасать переносом только весов — это новый
явно обозначенный warm-start эксперимент, а не exact resume.

Две проверки прошли:

- `scripts/smoke_decision_resume.py`: continuous vs interrupted CPU HF/PEFT,
  dropout/shuffle, bit-exact final adapter tensors.
- `scripts/smoke_decision_runner_v2.py`: self-contained seeded toy base/tokenizer,
  warm-start, regular step2 checkpoint, resume, bit-exact step4 tensors.

Это CPU/single-process доказательство; DDP/NF4 bit-exact reproducibility не заявлена.

## Что выполнится автоматически после текущего train

В дополнение к прежней11-job цепочке запущен независимый bounded quality watcher:
`artifacts/decision_stage2_v1/quality/followup_plan.json`.
Он не меняет training и не открывает закрытый test. Пока workflow работает,
он обновляет read-only report. После whole-workflow completion запускает
расширенный option/code/text audit и batch/threshold audit на128 groups,
каждый с timeout900s, затем пересчитывает quality gates.

Sources/policy для follow-up также pinned. Изменение их hash останавливает
quality pass, а не silently меняет протокол. Deadline observer —4 часа;
его остановка не останавливает обучение. Отчёт не рассылает сообщения наружу.

Текущий отчёт:
`artifacts/decision_stage2_v1/quality/latest.json` и `.md`.
До результатов и нескольких seeds правильное состояние — INCONCLUSIVE/NOT_READY.

## Команды

Из корня repo, проектное окружение с установленным extra decision-lora:

```bash
export PYTHONPATH=src
.venv/bin/python scripts/report_decision_quality.py \
  --stage artifacts/decision_stage2_v1 \
  --seed-run artifacts/decision_stage2_v1/qwen06_choice_lora_seed11 \
  --seed-report artifacts/decision_stage2_v1/qwen06_choice_lora_seed11=artifacts/decision_stage2_v1/candidate_metrics.json \
  --baseline-report semantic_train_prior=artifacts/decision_stage2_v1/quality/semantic_prior.json \
  --baseline-report fewshot4=artifacts/decision_stage2_v1/quality/fewshot4_metrics.json \
  --out artifacts/decision_stage2_v1/quality/manual_snapshot.json

.venv/bin/python scripts/audit_decision_dataset.py \
  --data artifacts/decision_sequence_v1/train_dev_cal.jsonl \
  --out artifacts/decision_sequence_v1/manual_integrity.json

.venv/bin/python scripts/diagnose_decision_errors.py \
  --data artifacts/decision_sequence_v1/train_dev_cal.jsonl \
  --predictions artifacts/decision_sequence_v1/encoder_development.json \
  --out artifacts/decision_sequence_v1/manual_diagnostics.json

.venv/bin/python scripts/smoke_decision_runner_v2.py --out artifacts/new_runner_v2_proof
```

Few-shot baseline: `scripts/predict_decision_fewshot.py --help`.
Raw builder: `python -m minimol.data.decision_sequence --help`.
New training: `scripts/tune_decision_lora_v2.py train --help`.
Новые output paths обязательны для dataset builders и экспериментов.

Минимальный формат нового coordinator plan:

```json
{
  "version": 2,
  "gpu": "1",
  "journal_dir": "artifacts/new_stage/execution",
  "input_hashes": {"path/to/existing/input": "FULL_SHA256"},
  "max_wall_seconds": 1200,
  "jobs": [{
    "name": "evaluate",
    "argv": [".venv/bin/python", "path/to/evaluator.py", "--out", "artifacts/new_stage/result.json"],
    "timeout_seconds": 600,
    "expected_outputs": ["artifacts/new_stage/result.json"]
  }]
}
```

Здесь path/SHA/script — схема, их необходимо заменить реальными frozen inputs и
существующей командой перед запуском. Runner валидирует SHA, unique outputs,
границы workspace и recipe journal. Запуск:
`python scripts/run_decision_stage_v2.py --plan PLAN.json`; продолжение с `--resume`.

## Что остаётся научной работой

Три сопоставимых adaptation seeds выбранного рецепта; закрытый independent test
после freeze; external study/domain holdout; более сложные semantic questions с
проверенной разметкой; matched-variant effects; улучшение constrained choice и
устойчивости. На raw-DNA track LM ещё не обучалась и не объявляется сильнее encoder.
Для ADMET/CDS/Rank нужны свои labels/splits/baselines и независимые результаты.

Код автоматизирует проверки и получение свидетельств, но не заменяет эти
эксперименты, экспертную разметку, лабораторные измерения или разрешения на релиз.

## Дополнительная коррекция найденной ошибки

Новый audit на прежнем LoRA-пилоте показал batch equivalence100%, но threshold
monotonicity только75% на8 development states. Значит, высокая accuracy на
отдельных вопросах ещё не обеспечивает согласованность вероятностей при смене
порога. Это дополнительное основание не считать pilot готовым продуктом.

Реализован `src/minimol/data/decision_consistency.py`:

- train-only reversal вариантов и смена answer codes для всех типов вопросов;
- точные threshold counterfactuals по известным P/E measurements;
- отдельные пары low/high threshold для consistency supervision;
- отсутствие генерации новых raw-DNA outcome labels из старых binary labels;
- dev/cal сохраняются без изменения, число независимых новых измерений равно0.

`artifacts/decision_consistency_train_v1/manifest.json`: добавлено18000 train
вариантов, включая1000 low/high pairs. Получается32000 train examples и прежние
1152 development /1152 calibration. Это augmentation существующих6000 train states,
а не новые независимые биологические данные. Structural audit PASS.
Текущий train этот dataset не использует; следующий эксперимент требует своего
profile/budget. Аугментация сама по себе не гарантирует математическую монотонность;
для строгих numerical invariants нужны shared CDF/формальные правила или отказ.

```bash
PYTHONPATH=src python -m minimol.data.decision_consistency \
  --data artifacts/decision_stage2_v1/train_dev_cal.jsonl \
  --out artifacts/new_consistency_dataset
```

Новый coordinator/report watcher используют Linux/POSIX file locks/process groups.
CPU resume proofs не зависят от скачивания pretrained weights. Проверки HTTP API
на этом хосте запускаются вне ограничений sandbox; реальные запросы остаются local.

## Сравнение со всеми обязательными baseline

Policy v2 требует initial adapter, semantic train prior и few-shot comparator
на тех же questions/data hash. Primary comparator выбирается по лучшему Brier,
а task guardrails — по лучшей accuracy и balanced accuracy каждого task.
Отсутствующий comparator не считается проигравшим: gate остаётся PENDING.
Агрегаты/constraint rates берутся из повторного вычисления по predictions,
а не доверяются сохранённым summary-полям. NaN в consistency не проходит.
Reviewed release receipt также обязан ссылаться на реальный artifact+SHA,
а не содержать один approved=true.

Для полного stage2 отдельно запущен bounded comparator workflow v2:
`artifacts/decision_stage2_v1/quality/baseline_execution/status.json`.
Он считает development/calibration in-context baseline, calibration и metrics.
В задачах, которых нет в train stage2, используется явно обозначенный zero-shot
fallback; actual shots и cold tasks записываются в scoring identity. Никаких
дополнительных development labels в demonstrations нет.

Quality watcher ждёт и основной, и comparator workflow перед post-аудитами.
Его исходный deadline сохранён при обновлении проверок, лимит не продлевался.
Точное состояние и недостающие свидетельства всегда в `quality/latest.json`.

Итоговая проверка кода этой итерации: **160 passed, 1 slow deselected**,
Ruff и diff checks прошли. Эти проверки подтверждают работу инструментов,
а не прохождение quality/release gates самой модели.
