# Обучение переносу сочетаний правил

16 ноября 2026. Данные и инструменты подготовлены, обученной новой модели пока нет.
Текущее `decision_stage3_recovery_v1` выполняется по своему неизменному протоколу.
Данная работа не меняет его training data, checkpoint selection или quality gates.

## Зачем отдельный эксперимент

В прежнем exploratory challenge stage2 получил35.94% choice accuracy, против18.75%
у base Qwen, но CI95% Brier delta включает0. Constraint violations48.44%.
Нужны разнообразные правила и проверка их комбинаций; недостаток параметров
пока не доказан. Предыдущий challenge не превращается в train для исправления
конкретных просмотренных примеров.

## Что реализовано

`data/decision_compositions.py` генерирует новые synthetic states и три задачи:
compositional_choice, compositional_boolean, compositional_ordinal.
Есть min-cost/max-activity, cost/minimum-activity/toxicity constraints, строгая
и нестрогая toxicity boundary, required/inactive missing values, none/tie/conflict,
unit scales и untrusted notes. Arbitrary candidate IDs и answer codes меняются.
Case labels, rule-mask metadata, partition и gold не входят в LM prompt.

Четыре flags кодируются mask0–15: minimize_cost, use_cost_limit,
use_minimum_activity, strict_toxicity. Полные conjunctions разделены:

- Train:0,1,2,3,4,5,6,9,10,13,14,15.
- Development/calibration:7,8; объекты этих двух split различны.
- Закрытая проверка:11,12, отсутствуют в train/development/calibration.

В train есть оба значения каждого flag и все попарные комбинации flags — это
проверяется тестами. Holdout заключается в новых полных conjunctions, а не только
в новом вводном предложении. Calibration покрывает development conjunctions;
её качество на новых test conjunctions заранее не гарантируется.

На каждое train-state приходится11questions:3original,6option/code variants,
2threshold counterfactuals. Это аугментации тех же наблюдений, не независимые
измерения. Threshold pairs имеют формально известные метки при обоих comparator.
Dev/cal/test аугментаций не содержат.

Реальный артефакт: `artifacts/decision_compositions_v1`:

- Train:3072states,33792questions.
- Development:256states,768questions; calibration — столько же.
- Sealed test:256states,768questions, отдельный файл. Генератор записывает его
  stream hash, но validator/preflight/baselines не парсят этот файл.
- Public dataset SHA: `5998492d44a9dda3bb612358f71649c539cc62e8d7d61eea29085e6d8dff49a3`.

Generator исключает одинаковые underlying evidence между разными группами во
всех split. Ключ не зависит от имён, порядка candidates и единиц activity.
Public audit дополнительно проверяет train/dev/cal: entity identity, реальные
flags из state, полное покрытие, метки, variants и base group consistency.
Нормализованных evidence overlaps с прежним balanced challenge —0.
Closed test при этом не открывается. Это synthetic/formal audit, не проверка
биологической корректности, homology или экспертной разметки.

`scripts/evaluate_decision_compositions.py` считает per-task/per-case metrics и
compound constraints, включая cost/minimum activity/required evidence, а не
только toxicity. Проверяет data/split/calibration identity, отклоняет повреждённые
probabilities до rescaling и поддерживает paired group bootstrap. Test split
через этот exploratory evaluator запрещён.

## Проверки и baselines

Полный suite:198tests passed,1slow deselected; Ruff и diff checks проходят.
Integrity PASS, public file35328questions. Tokenizer preflight выявил max521tokens:
512слишком мало, поэтому следующая recipe использует640без truncation.
640 — верхняя граница; collator не дополняет каждый пример до640.

Rule control даёт100% по всем задачам и0compound violations. Uniform и train-only
group-balanced semantic prior сохранены отдельно. У prior choice accuracy25.78%,
boolean45.70%, ordinal33.59%; temperature fit только на calibration.

НаGPU1 запущена8-job цепочка zero-shot Qwen и4-shot Qwen с независимой calibration
каждого подхода. При4-shot demonstrations берутся только из train, с независимыми
group/entity IDs, фиксированной seed/hash selection и semantic label diversity.
Это один фиксированный prompt, а не исчерпывающий поиск few-shot prompts.
Plan: `artifacts/decision_compositions_v1/baselines/execution_plan.json`;
journal: `baselines/execution/status.json`. Вся цепочка ограничена45min.
Эти inference jobs не запускают второе обучение и не меняют активный repair.

## Следующий запуск

`configs/decision_lora/qwen06_compositions.yaml`: fresh Qwen3-0.6B snapshot,
LoRA rank16, lr1e-4, global batch16, одна эпоха, checkpoints/eval каждые250steps,
context640, seed11. Warm-start adapter отсутствует: этот synthetic policy branch
не использует веса, дообученные на LOCAL_USE Malinois. Сама эта настройка не
является проверкой прав для публичного выпуска; релиз по-прежнему не разрешён.
Специализированные Reg/ADMET и measured-evidence branches сохраняются отдельно.

**Вначале profile, не полный train.** Подготовлен, но не запущен:
`artifacts/decision_compositions_profile_v1/execution_plan.json`.
40updates, eval/save каждые20, cap0.1GPUh train /600s workflow, GPU0.
Запускать только после окончания текущего repair workflow и проверки живых PID:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_decision_stage_v2.py \
  --plan artifacts/decision_compositions_profile_v1/execution_plan.json
```

Runner v2 включает choice-Brier hook только для task name `constrained_choice`.
Новые `compositional_*` используют completion-loss selection. Это явно выбранный
fallback, а не заявление о Brier-based selection. Первичный quality score всё
равно считать отдельно по полным development predictions.

После успешного profile проверить throughput/VRAM и общий compute ledger.
Затем создать новый immutable full-stage plan: предложен cap2.5GPUh train,
2112updates за эпоху, отдельные dev/cal predictions, temperature, comparisons
со всеми baselines и audits по каждой held-out conjunction. Нельзя запускать
полный train просто по наличию YAML: profile и baseline registry ещё должны
завершиться. Нельзя смешивать их exploratory результаты с multi-seed confirmation.

До следующего train зафиксировать критерии: practical primary Brier gain и paired
CI к сильнейшему non-rule baseline, отсутствие task regressions, compound
violation≤1%, invariance/monotonicity≥99% по каждой conjunction. При провале
сохранять NO_GO. После прохода — сопоставимые seeds и отдельный frozen test protocol;
не оценивать sealed test для выбора recipe/checkpoint.

Биологическое качество и полезность прогнозирования DNA/SMILES оцениваются в
других tracks. Успех в этом synthetic branch не заменяет такие эксперименты.
