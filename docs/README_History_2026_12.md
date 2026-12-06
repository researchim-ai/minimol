# Historical README — archived 6 December 2026

This document preserves the previous project overview and experiment updates.
Statuses, commands and queues below may be superseded. Use the [current README](../README.md)
and [release evidence](Release_Candidate_Evidence_v1.md) for the current state.

# Minimol

[Local release evidence](../docs/Release_Candidate_Evidence_v1.md): six new CYP endpoints
(18 fresh models), [full comparisons](../docs/CYP_Canonical_Models_v1.md), and a
[real clean CPU install and reproduction guide](../docs/Clean_CPU_Installation_v1.md).
CYP results are mixed, not a superiority claim. Current queue v35; registry v44.

[Unified research kit v2](../docs/Research_Kit_v2.md): **9 profiles for 4 tasks**
(Solv, BBB, GB1 and RNA), one CLI/API, a 12.2 MB local archive, exact installed
prediction parity with original checkout/data access blocked. RNA single/ensemble
profiles share FP32 or accepted FP16-storage payloads. These are configurations,
not nine new trained models or new quality wins. [Next execution plan](../docs/Release_Series_Execution_Plan_v8.md).

[RNA storage and next-cell source review](../docs/RNA_Storage_and_Cell_Transfer_v1.md):
optional FP16 weight storage cuts tensor files from 461 KB to 241 KB, with all
validation precision checks passing. CPU computation remains FP32; original
weights and test results are preserved. Q8/mixed formats failed tail checks.
HepG2/T-cell source review is recorded but acquisition is incomplete due to
network timeouts. Queue: `configs/research/bio_next_stage_v33.json`.

[Fresh RNA Castillo37k models](../docs/RNA_Castillo_Fresh_Models_v1.md): new CC-BY-only
training, 37,153 parameters per model / 111,459 per fixed ensemble, 12.78x smaller
than our reference. Reserved N50 test MAE **0.51799 vs 0.53356** (2.92% lower;
paired CI below zero); N25 is a tie. Compact90/reference30epochs, both VAL-selected;
not an original-author-weight or independent-lab benchmark. Native single/ensemble,
installed CLI and Apache-2.0 new own tensors are ready locally. Queue:
`configs/research/bio_next_stage_v32.json`. No public upload.

[First release execution plan](../docs/Release_Series_Execution_Plan_v7.md): [Solv](../docs/Solv_Compact_Candidates_v1.md) and the [19k GB1 rank recipe](../docs/GB1_Rank_Recipe_v1.md) have scoped archived-cohort gains; BBB remains gain-unconfirmed. [Installed inference and local research kit](../docs/Installed_Runtime_and_Research_Kit_v1.md) now include a verified wheel, five configurations and **Apache-2.0 own weights** ([scope](../WEIGHTS_NOTICE.md)). The [BigSolDB measured-context adapter](../docs/BigSol_Context_Workflow_v1.md) preserves solvent/temperature/phase/source; its first Ridge control is worse than median. No public upload or independent-study/SOTA claim is implied.

TDC rights update: [endpoint-specific license review and guarded training](../docs/TDC_Rights_and_Licensed_Development_v1.md). LOCAL_USE is not a license grant; seven explicit dataset declarations, fifteen require clarification. No blanket model-release clearance.

Latest Spearman ADMET work: [Microsome ranking models, full archive test and portable score contract](../docs/Microsome_Spearman_Pilot_v1.md). Ensemble Spearman0.5243 vs Ridge0.5068; CIs cross zero, no confirmed superiority.

Latest continuous ADMET work: [Solubility, full-row fallback and generic MAE training/inference](../docs/Solubility_Continuous_Pilot_v1.md). Ensemble MAE1.0784 vs ExtraTrees0.8966; no overall neural win.

Latest compact regression: [Lipo residual models, full archive test and four portable inference packages](../docs/Lipophilicity_Compact_Pilot_v1.md). Ensemble MAE0.5941; no confirmed improvement over Ridge/ExtraTrees.

Latest trained BBB pilot: [three compact fits, full archived test and portable inference](../docs/BBB_Compact_Pilot_v1.md). Neural AUROC0.8202 vs logistic0.8673; no neural quality win.

Latest ADMET protocol work: [22 archived test sets restored; development audit and remaining release work](../docs/ADMET_Canonical_Recovery_v1.md).

[Обучены новые Protein и CDS модели](../docs/Protein_and_CDS_Models_v1.md):
три GB1 fitness сети по19 073 параметра и три реальные CDS сети по39 298,
с фиксированными ансамблями, отложенной оценкой и общим inference API.
CDS transfer на втором виде: ensemble F1 0,9441/MCC 0,8999; GB1 ensemble
MAE 0,0663 против0,1129 у нашего pairwise control. Это узкие исследовательские
задачи, не universal protein/gene finder/SOTA. Очередь: `bio_next_stage_v8.json`.

[Автономные RNA-пакеты, восстановленные Edit/lentiMPRA и research sessions](../docs/Research_Completion_v1.md):
single/ensemble работают вне репозитория; три старых модели восстановлены и
прошли полный prediction replay. Сессии поддерживают зависимости, бюджет,
async start, inspect/resume/cancel; две реальные цепочки проверены.
Текущие registry/coverage — v20/v2; оставшаяся очередь —
`configs/research/bio_next_stage_v7.json`. Все семейства ещё не завершены.

[Какие модели действительно готовы](../docs/Model_Portfolio_Status_v1.md):
собственные Reg, RNA/MRL, Mol и Tox21 уже обучены локально; вся серия ещё
не завершена. Есть проверяемая карта 15 направлений и команда `hub model-coverage`.
Исторические ADMET/Edit/lentiMPRA учитываются отдельно; очередь —
`configs/research/bio_next_stage_v6.json`.

[Структура проекта и проверка перед GitHub](../docs/Repository_Layout.md). Команда `make git-hygiene` проверяет индекс и файлы-кандидаты.

Репозиторий данных, воспроизводимых рецептов, собственных компактных моделей и
сред обучения для молекул и биологии. Главный новый интерфейс —
[Minimol Data Hub](../docs/DATA_HUB.md): каталог источников → фиксированная версия
→ нормализация и аудит → train/validation → baseline и prediction → environment.

[RNA63k: выигрыш по MAE у matched reference](../docs/RNA_Pretrained_Win_v1.md):
на ранее просмотренном randomtest средняяMAE трёхsinglemodels **0,31634vs0,32734**
(**3,36%ниже**,62 753vs714 681params,в11,39раза меньше);humanMAEнижена3,90%.
Наш188kensemble **0,30050vs0,30982** у2,144Mreferenceensemble. Это fixed-benchmark
reassessment,неfreshblind/SOTA;randomtestSpearmanвыиграннебыл.208тестов,weights/nativeinference
иallnegativecontrols сохранены. У обеихfamilies одинаковыеsourcepretraining иtargetrecipe.

[RNA31k: улучшен позиционный readout](../docs/RNA_Readout_Development_v1.md):
31 681параметр,средняяvalidationMAE **0,41659 вместо0,48802** у30kконтроля
(**14,64%ниже**,все3seed).Reference0,39646всё ещё лучше накачестве;наша меньше
в22,56раза. Это controlleddevelopment,безновогоtest/humanscoring;192теста пройдены.

[RNA25–100: обучены и проверены две архитектуры](../docs/RNA_Masked_Models_v1.md):
шестьfreshfits по30epochs,seed11/29/47,batch1024,GPU0. Compact30 081params против
maskedreference714 681;randomtestMAE **0,50240 против0,39985**,human **0,38538 против0,34672**.
Размер меньше в23,76раза,качество хуже — критерий победы не выполнен. Веса,negative
results,nativeinference и per-lengthbenchmark сохранены;186профильныхтестов пройдены.

[Подготовлена RNA25–100 задача](../docs/RNA_Variable_Length_Data_v1.md):
45 027train/5 558validation/5 586test random RNA и3 431human transfer inputs.
Есть pinned data adapter, suffix-family firewall, full-length encoder с mask и
agent tools. Long85–100nt tail разрежен; gene IDs отсутствуют. Это готовые данные
для следующей компактной модели, обучение ещё не выполнено.163теста пройдены.

[Zero-shot перенос Gated37k на human UTR](../docs/RNA_Designed_Transfer_v1.md):
19 643 новых human sequences/12 420gene groups; средняя MAE трёх seed
**1,03018 против1,07356** у нашего Optimus-style reference: **4,04% ниже**
при12,78×меньше параметров. Без target fit/calibration; обе модели завышают
абсолютный MRL примерно на1. Same-study transfer,не published-model/SOTA claim.
Есть adapter, native replay и agent tools;152профильных теста пройдены.

[Gated37k: подтверждение трёх seed](../docs/RNA_Gated_Confirmation_v1.md):
37 153 параметра, средняя validation MAE **0,29299 против 0,33343** у нашего
Optimus-style reference. Ошибка ниже на12,13%, параметров в12,78раза меньше;
выигрыш сохранился на seed11/29/47. Та же development с checkpoint selection,
не независимый test/SOTA. Default11 и веса сохранены.
[Архитектура](../docs/RNA_Gated_Development_v1.md).

Цель платформы — исследования внешним агентом: данные, обычный ML, LLM/VLM,
новые модели и эксперименты. Actor/REINFORCE не требуются.
[Основной план](../docs/Research_Environment_Plan.md) описывает текущие возможности
и очередь. Общая точка входа агента: `python -m minimol.research tools/plan/run`;
LLM имеет общий local-LoRA backend и отдельные исторические scripts;
VLM backend ещё не реализован.

[Общие контракты и собственные модели](../docs/Research_Contracts_v1.md):
DatasetSpec → TaskSpec → ExperimentSpec → saved model/artifacts.
`python -m minimol.research_specs inspect/preflight/run/verify` уже работает
для molecular baselines, RNA и нашей компактной binary MLP.

[Данные для обучения и общий scorer](../docs/Research_Training_Data_v1.md):
реальные molecule/RNA задачи экспортируются в chat JSONL с отдельными validation
ответами. `python -m minimol.research_data export/verify/score` оценивает ML и
LLM по одному task contract. Общий local-LoRA trainer подключён следующим этапом R3.

[Общий SFT backend](../docs/Research_SFT_Backend_v1.md): local-base lock,
completion-only LoRA, native reload и отдельные generation/scoring.
CPU smoke проверен; биологическая LLM и корректный numeric output ещё не получены.

[Три собственных regression-модели](../docs/Compact_Regression_Series_v1.md):
растворимость и липофильность по141тыс.параметров,RNA/MRL75тыс.
На development MAE ниже matched Ridge на26.6%/19.6%/18.9% соответственно.
Есть weights,model cards и общий inference; это local research candidates,не public releases.

[Проверка трёх seed](../docs/Regression_Stability_v1.md): выигрыш относительно matched
Ridge сохранился на seed11/29/47для каждой задачи. Defaults не менялись;
каталогv8показывает evidence hashes. Это повторение на development,не независимый test.

[Собственный RNA sequence encoder](../docs/RNA_Sequence_Encoder_v1.md):40065параметров,
MAE0.4052 против0.5878 у feature MLP на той же validation;на46.9%меньше параметров.
Есть full training/reload/inference и model card; local research candidate.

[Устойчивость RNA CNN на трёх seed](../docs/RNA_Encoder_Stability_v1.md):
MAE 0,4052 / 0,4084 / 0,4179, средняя 0,4105. Все три лучше matched MLP/Ridge.
Каталог v10 содержит evidence hashes; это development, независимый test ещё не проведён.

[RNA 40k: улучшенный рецепт и holdout](../docs/RNA_Long_Recipe_and_Holdout_v1.md):
средняя test MAE 0,3860 против 0,4115 у исходного CNN (−6,19%) на 24 456
отложенных последовательностях. 40 065 параметров, три seed, frozen weights
перед test; наш hash split, не внешний SOTA benchmark. Каталог v11.

[Перенос RNA на другую реплику](../docs/RNA_Replicate_Transfer_v3.md): после исключения
пересечений осталось 840 последовательностей. Новый рецепт не подтвердил выигрыш:
MAE 1,8312 против 1,8284 старого CNN. Реализованы source/QC/neighbor firewall,
frozen scoring и аудит измерительного сдвига; CLI catalog v6, registry v12.

[Fresh RNA rank benchmark](../docs/RNA_Author_Style_Benchmark_v1.md):
полный train260k / test20k, один seed, три одинаковые эпохи. Наша40k MAE0,47464,
независимый Optimus-style475k reference0,40833: меньшая модель пока уступает.
Есть GPU0 training, durable optimizer/RNG resume и45agent operations.
Rank split детерминированный author-style, exactauthorIDs не подтверждены.

```bash
PYTHONPATH=src python -m minimol.hub list --domain molecule
PYTHONPATH=src python -m minimol.hub show chembl.egfr_ic50
PYTHONPATH=src python -m minimol.hub models
```

После установки пакета доступна также команда `minimol-hub`. В текущем каталоге
39 позиций, включая22TDCendpoint; наличие записи не означает проверенную
доступность, права или готовность к обучению. Три реальных сквозных примера:
lipophilicity, SatMut и один EGFR/IC50 assay ChEMBL37. Последний — небольшой
технический пример; качество на двух validation-молекулах не подтверждается.
Данные и веса находятся в ignored-кэше, в Git — код, manifests и рецепты.
Apache-2.0 относится к коду; у внешних данных и весов сохраняются свои условия.

[Расширение Data Hub v2](../docs/Hub_Expansion_v2_Result.md) добавляет более крупный
EGFR/IC50 assay, AMES и фиксированное сравнение CPU-моделей. Команды `profile`
и `compare` показывают качество данных и моделей без обращения к test.

[RNA и компактная AMES-сеть](../docs/Hub_RNA_Neural_v1.md): реальный GEO-коннектор,
196526 RNA train-записей, воспроизводимый MRL-baseline и молекулярная сеть
на561153параметра. AMES validation AUROC0.8514 против0.7896 у LogReg;
это development-пилот одного seed, не результат на независимом test.

[Molecular Studio и обученный агент](../docs/Studio_Molecular_Acquisition_v1.md):
общая модель на296580параметров для четырёх endpoint, отдельные контрольные
сети и policy выбора четырёх измерений из16. Есть обучение, prediction и
воспроизводимый benchmark. Policy прошла600эпизодов, но пока не обгоняет greedy.
Интерфейс: `python -m minimol.hub.studio --help` (`minimol-studio` после установки).

[Карта доменов и следующий benchmark](../docs/Domain_Coverage_and_Next_Benchmark.md):
сопоставление с prior art и аудит реально измеренных панелей.
Новые записи Tox21/ToxCast требуют review; полный четырёхцелевой replay
на текущих данных не проходит проверку наличия ground truth.

[Tox21: измеренная панель и выбор assay](../docs/Tox21_Measured_Panel_v1.md):
проверенный original training-архив, свежая12-head модель297612параметров,
отдельная калибровка и benchmark выбора молекула+assay по реальным измерениям.
Модуль `python -m minimol.hub.panel`; результаты development, не official test.

[Tox21: calibration и decision quality](../docs/Tox21_Group_Calibration_v3.md):
добавлены scaffold-balanced calibrators, prediction и пять фиксированных replay.
Marginal Brier улучшился, decision accuracy — нет; исходные модели сохранены.

[Обучаемый выбор assay](../docs/Tox21_Acquisition_Actor_v1.md): actor449параметров,
600эпизодов на measured train-пулах, отдельный calibration-выбор checkpoint,
команды `panel_acquisition train/act/verify`. Пока уступает uncertainty baseline.

[Tox21: три seed и калибровка](../docs/Tox21_Calibration_Seeds_v2.md):
фиксированный raw-ансамбль3×297612параметров, AUROC0.8302;
выбор calibrator по scaffold-CV только calibration. Raw пока лучше по Brier,
calibration-концентрация одной scaffold-группы зафиксирована в отчёте.

Собственные Reg-модели и их проверенное сравнение:
[OwnPair3.938M](../docs/Reg_OwnPair_3_938M_Result.md).
[Minimol-Env](../docs/Minimol_Env.md) принимает подготовленные данные через
`python -m minimol.hub env`; обучение LLM/RL остаётся отдельным этапом.
Ниже сохранены прежние специализированные интерфейсы и история Reg-ветки;
их старые числа не заменяют актуальные версионированные отчёты.

Регуляторная ветка использует два экспериментальных источника: Gosai/Malinois и
lentiMPRA Agarwal2025. [Полный публичный train/validation/test Gosai](../docs/Reg_Full_Author_Split.md)
и [подготовка lentiMPRA, компактная модель с контекстами и генератор кандидатов](../docs/LentiMPRA_Expansion.md).
Новые последовательности помечаются как неизмеренные; предсказание модели не
выдаётся за экспериментальную активность. [Следующие источники и задачи](../configs/data/regulatory_sources.json).

> Ближайшая цель и актуальное выполнение: [компактный Reg на реальных данных и независимая оценка](../docs/Reg_Real_Data_Priority.md).

> Уже доступен локальный research inference: [Tiny Reg Python SDK и CLI](../docs/Reg_Tiny_Inference.md).

> Зафиксированный результат, автономный пакет и следующие controls: [Reg evidence/CPU](../docs/Reg_Evidence_and_Controls.md).

> Дополнения реализации: [baseline, raw-DNA benchmark, quality gates и runner v2](../docs/Decision_Engineering_Improvements.md).

> Выполнение начато: [результаты и текущий запуск от 16 ноября 2026](../docs/Execution_2026_11_16.md).

> Исполняемый план следующего этапа для агента: [AGENT_EXECUTION_PLAN](../docs/AGENT_EXECUTION_PLAN.md).

Очень маленькие исследовательские модели для регуляторной ДНК, кодирующих участков и молекулярных свойств.

Research use only. Not for clinical use, dosing, diagnosis, or regulatory drug-development decisions.

Только для исследований. Не для клинического применения.

Число параметров в названии — бюджет. В отчёт попадает `sum(p.numel())`. Дистилляция включается только если на отложенной выборке она лучше supervised-baseline. Синтетические таблицы в этом репозитории **не** являются измерениями MPRA, RefSeq, TDC или BindingDB.

## Установка

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev,chem,serve,export,boost]"
```

Нужны Python 3.10+, PyTorch, RDKit. Версии фиксируются после смоук-теста окружения, а не заранее. `make env-check` пишет `artifacts/reports/system.json` и `artifacts/env.json`.

## Смоук

```bash
make audit-licenses
make data-reg-sample
make check-splits
make teacher-a-smoke
make train-reg-ridge
make train-reg-smoke
make test
```

`make test` гоняет `pytest -q -m "not slow"`. Полные пресеты 5M/10M/30M проверяются тестом бюджетов; обучение 30M на синтетике запускается отдельными целями `make train-reg-30m` и `make train-cds-5m`, когда есть данные и GPU.

Полезные команды:

```bash
minimol data reg-audit --data data/processed/reg_sample/data.parquet
minimol train reg --config configs/reg_5m.yaml --data data/processed/reg_sample/data.parquet --out artifacts/reg_5m
minimol train cds --config configs/cds_5m.yaml --data data/processed/cds_sample/data.parquet --out artifacts/cds_5m
minimol train admet --config configs/models/gine_5m.yaml --data data/processed/admet_sample/data.parquet --out artifacts/admet_5m
minimol train bind --config configs/smoke/bind.yaml --data data/processed/bind_sample/data.parquet --out artifacts/bind_smoke
minimol train precision --config configs/smoke/precision.yaml --data data/processed/precision_sample/data.parquet --out artifacts/precision_smoke
minimol eval controls --data data/processed/reg_sample/data.parquet --out artifacts/reg_controls
minimol eval ood --data data/processed/admet_sample/data.parquet --out artifacts/admet_ood
minimol eval motif --data data/processed/reg_sample/data.parquet --out artifacts/motif_baseline --motif TATAAA --motif CCAAT --motif GGGCGG
minimol generation tasks --out artifacts/tasks.jsonl --limit 20
minimol serve
```

Сервис: `GET /health`, `POST /v1/regulatory/predict`, `POST /v1/cds/annotate`, `POST /v1/predict`, `POST /v1/rank`. Без чекпоинта регуляторная и CDS-ручки отказываются отвечать числом. Точные свойства RDKit (logP, TPSA, QED, масса) считаются напрямую и помечаются как oracle, а не как обученная модель.

## Что уже в коде

- Семейства Reg 1M/5M/10M/30M и CDS 5M/10M/30M: свёртки, U-Net, локальное внимание.
- GINE 5M/15M/30M, направленный MPNN-baseline, ranker, fusion для bind/precision в бюджете до 100M.
- Проверка утечек: точные дубли, reverse complement, Jaccard 6-меров ≥ 0.80, группы, scaffold, InChIKey.
- Потери Huber, Bernoulli KD с необязательным множителем T², граничный член, RC-согласованность цепей.
- Реестр лицензий. Внешние корпуса в статусе `REVIEW_REQUIRED` и не скачиваются.
- Carbon-A / Carbon-X: выравнивание 6-меров и softmax опций. Веса не грузятся без просмотренного `trust_remote_code`.
- ONNX для свёрточных моделей последовательности и FastAPI.

## Чего код намеренно не делает

Не объявляет клиническую пригодность. Не подменяет экспериментальную метку ответом учителя. Не считает сжатие 1.2B до 10M успехом без независимого теста. Не выпускает коммерческую модель командой `release-check`: юридическая и научная проверка остаются `pending`.

## Regulatory decision pilot

Реализован локальный конвейер типизированных вопросов к ДНК: `noul`
(вероятность превышения порога log2FC), `score` (распределение по интервалам),
выбор из двух кандидатов и выбор assay. Один вызов encoder обслуживает несколько
вопросов. Это исследовательский прототип с фиксированной схемой вопросов.

```bash
make decide-prepare                  # нужны локальные Malinois и parent checkpoint
make decide-train DECIDE_SEED=11      # новый каталог; повторить для 23 и 47
make decide-summary
make decide-serve                    # http://127.0.0.1:8097/reg-decide
```

Существующие результаты не перезаписываются: для нового эксперимента задайте
`DECIDE_RUN=artifacts/new_run`. Продолжение нового checkpoint с полным состоянием:
`python -m minimol.cli decide train --config configs/decision/reg_pilot.yaml --cache artifacts/reg_decide_features_v1 --out artifacts/new_run --resume artifacts/new_run/checkpoint_last.pt`.
Старые checkpoint без полного состояния требуют отдельного warm-start эксперимента.

```python
from minimol.decide import RegDecider

model = RegDecider.load("artifacts/reg_decide_seed11")
result = model.predict({
    "candidates": [{"id": "candidate", "sequence": sequence}],
    "questions": [{"id": "q", "kind": "noul", "candidate_id": "candidate",
                   "assay": "K562", "threshold": 0.75}],
})
```

`sequence` — ваша локальная ДНК. POST `/v1/regulatory/decide` принимает ту же
структуру. По умолчанию используется `calibrated_regression`: три head-seed дали
смешанный результат. Экспериментальная голова включается явно через
`RegDecider.load(..., backend="trained")` или `serve --decide-backend trained`.
Порог abstention — пользовательская политика, не гарантия верхней границы риска.
Данные, признаки, предсказания и веса сохраняются в игнорируемых локальных каталогах;
ограничение Malinois `LOCAL_USE` сохраняется. Детали и результаты:
[Decision Model Next Stage](../docs/Decision_Model_Next_Stage.md).

## Jev-подобная LoRA-ветка

Специализированные модели остаются; отдельно добавлен `Minimol-Decision`:
LoRA/QLoRA/rSLora для небольшой causal LM, типизированные допустимые ответы,
group-safe benchmark contract, calibration и оценка. Первый demo benchmark
синтетический и проверяет правила решений, а не биологическую точность.

```bash
PYTHONPATH=src python scripts/tune_decision_lora.py --help
```

[Рецепты, запуск на 1–2 GPU и план настоящего benchmark](../docs/Decision_LoRA_and_Benchmark.md).

Локальная страница с уже обученным LoRA-пилотом (из корня repo, при наличии
локальных артефактов):

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src .venv/bin/python -m minimol.cli serve \
  --decision-run artifacts/decision_experiments_v1/qwen06_lora_pilot_seed11 \
  --decision-device cuda:0 \
  --decision-calibration artifacts/decision_experiments_v1/qwen06_lora_temperature.json \
  --host 127.0.0.1 --port 8097
```

Страница `/decision`, endpoint `POST /v1/decision`. Эта calibration относится
к BF16 GPU inference; для CPU/другого scoring режима требуется соответствующая
проверка и отдельная calibration. Текущие запуски и проверка живых процессов:
[восстановление Decision и подтверждение Reg](../docs/Execution_2026_11_17.md).
Новый Reg input pipeline с проверяемым mmap-кэшем, прежними recipes и ограниченным
подтверждением: [пакетное кодирование Reg](../docs/Reg_Array_Training.md).

### Measured edit-effect pilot

[Protocol and commands](../docs/Reg_Measured_Edit_Model.md): pinned Kircher2019 saturation
mutagenesis, full genomic contexts and element-disjoint evaluation;909792-parameter
direct edit map versus matched904544-parameter paired model, fixed-budget candidate
selection and retrospective measurement replay. Implementation and CPU preflight
complete; training is sequenced after the existing lentiMPRA run with inherited
compute only. Weights/data remain LOCAL_USE; superiority is not yet established.

The completed full-public Gosai comparison uses62582common test rows:
Minimol915375params MAE0.37415 versus Malinois4107183params MAE0.34544.
Minimol is smaller; Malinois remains better on this quality comparison.

Продолжение серии: [Bind и Precision на Davis](../docs/Bind_and_Precision_Davis_v1.md) — шесть новых компактных моделей, замороженная оценка и сохранённый отрицательный результат Bind. Текущая очередь: `configs/research/bio_next_stage_v9.json`.


Продолжение: [AssayRank и реальный LoRA-пилот](../docs/AssayRank_and_LoRA_Pilot_v1.md).
Rank обучен на измеренных Tox21;Ames-LoRA имеет положительный development-результат
в binary-likelihood режиме,но свободнаяJSONгенерация пока не работает надёжно.
Актуальнаяочередь: `configs/research/bio_next_stage_v10.json`.


Следующий этап: [Cell image/text модели и Retro verifier](../docs/Cell_VLM_and_Retro_Verifier_v1.md).
Обучены три компактные image/text модели и три CNN-контроля на BloodMNIST;
для Retro реализована ограниченная проверка полных маршрутов, без обученного поиска.
Текущая очередь: `configs/research/bio_next_stage_v11.json`.


[Обученный RetroRank и поиск полных маршрутов](../docs/RetroRank_Trained_Pilot_v1.md):
собственные1.4Mмодели,фиксированный ансамбль и одинаковый бюджет поиска.
Seed11замкнул36/150publicvalidation задач против35/150stock-эвристики;
подтверждённого превосходства пока нет. Актуальная очередь:
`configs/research/bio_next_stage_v12.json`.
