# Minimol Research Environment — основной план

Уточнение цели пользователем, 1 декабря 2026. Этот документ определяет текущие
приоритеты вместо исторического Decision/Reg-плана и очереди Tox21 acquisition.

Последний workflow-срез, 11 декабря: [локальный агентский прогон](Agent_Local_Clean_Run_v1.md).
Program `configs/research/minimol_own_series_v18.json`.14/14заданий в чистой
CPU-среде, включая фактический train/reproduce. Неизолированный текущий агент,
не внешнее независимое сравнение. Следующее: supervised external run с реальными
mount-ограничениями и готовность релизных семейств. Биологические метрики прежние.

Последний установочный срез, 9 декабря: [чистая и офлайн-установка](Own_Clean_Installation_v1.md).
Program `configs/research/minimol_own_series_v17.json`. Исправлен конфликт
PyArrow26/NumPy1; 35зависимостей изолированы, второй чистый venv установлен по
SHA-lock без сети, все25профилей прошли. Далее независимый агентский benchmark
и финальная готовность семейств. Нижние clean-install-pending статусы исторические.

Последняя интеграция, 9 декабря: [единая установка собственных моделей](Own_Release_Acceptance_v1.md).
Program `configs/research/minimol_own_series_v16.json`. Все 25 профилей прошли
установку/replay в отдельном venv с существующими зависимостями. Далее чистые
зависимости/resolved lock и независимый агентский прогон. Научные метрики не
менялись; оба stability TEST использованы. Нижние очереди — исторические срезы.

Актуальный срез, 9 декабря: [MegaScale42k TEST](MegaScale_Holdout_v1.md)
и [установленный runtime](MegaScale_Installed_Runtime_v1.md). Program:
`configs/research/minimol_own_series_v15.json`. На 14 references/8 компонентах
MAE 0.6463 против Ridge 0.6540, Spearman немного ниже; интервал разности MAE
включает ноль. Оба stability TEST использованы. Общий CLI и installed-wheel
replay 22 281 входов прошли; чистые зависимости и независимый агентский прогон
остаются впереди. Исторические срезы и очереди ниже не заменяют эту очередь.

Последняя внешняя оценка: [Fluoro85k/Sarkisyan2016](Fluoro_External_Assessment_v1.md).
Неизменённая модель дала Spearman0.404537 против ET0.563294 на51,713вариантах
другой работы. Один exact prior-cold duplicate исключён до numeric labels.
Перенос не подтверждён; источник теперь consumed, новый test-HPO не разрешён.
Current model program: configs/research/minimol_own_series_v5.json.

Новый научный срез: [Fluoro85k](Fluoro_Transfer_Pilot_v1.md) —85,377parameter
собственная GFP rank model, обученная на двух белках с третьим целиком для
проверки переноса. InternalVAL выигрыш есть, cold superiority над ExtraTrees
нет; это отдельный research prototype, не новый подтверждённый default expert.
Текущая очередь моделей: configs/research/minimol_own_series_v4.json.

Последнее уточнение: [собственная серия вне Carbon-A CDS](Own_Model_Series_v1.md)
теперь определяет очередь моделей. Первыми идут уже обученные RNA translation,
RNA stability и molecular CYP; затем другие свойства молекул, protein fitness
и regulatory activity. Carbon-A остаётся необязательным инструментом лаборатории.
Историческая очередь улучшения CDS не запускается автоматически.

Текущий срез, 8 декабря: [Lab Alpha](Lab_Alpha_v1.md).304операции; единый starter
трёх studies поверх существующих сессий.13реальных jobs прошли, обучение молекул
и RNA воспроизведено; Carbon-A оценена на исходном yeast FASTA/GFF окне.
Продолжение не повторяет успешные fits. Проверка переноса molecule checkout
прошла с существующими dependencies. Чистая установка всех assets и независимый
агентский прогон остаются открытыми задачами. Исторический срез ниже сохранён.

Текущий срез, 7 декабря: [RNA agent workflows](Agent_RNA_Workflows_v1.md).
295 типизированных операций; структурированные пути/условия данных, проверка SHA256,
схемы входов и native inference новых MRL/stability моделей, подготовка и обучение
по сохранённым протоколам. Две реальные программные сессии выполнили 23 шага;
повторный запуск не дублирует завершённое. Отдельное обучение воспроизвело seed11
точно. Это техническая проверка маршрутов, не независимый внешний агент/пользователь
и не новый биологический выигрыш. Исторические численности операций ниже сохранены.

## Что мы строим

Minimol — репозиторий и среда для исследований молекул и биологии, с которой
может работать внешний исследовательский агент. Агент получает инструменты
для поиска и проверки данных, подготовки наборов, написания исследовательского
кода, обучения и адаптации моделей, оценки гипотез и сохранения результатов.

Внешний агент — пользователь инструментов среды. Его не требуется обучать
через actor или REINFORCE. Существующие acquisition-пилоты сохранены как
отдельные исследования и **не являются очередью дальнейшей реализации**.
Собственные компактные ML-модели остаются одним из результатов платформы,
а не единственным назначением проекта.

Пользователь дополнительно подтвердил: **собственная серия ML-моделей —
обязательная линия развития**, а не только демонстрация среды. Её обучение,
сравнение и сохранение должны использовать общие data/task/experiment contracts.

Целевые направления: обычный ML, sequence/graph модели, LLM и VLM, анализ
данных, воспроизведение работ и новые эксперименты. Возможность расширения
под произвольное исследование не означает, что все домены/тренеры уже готовы.

## Что доступно сейчас

- Data Hub: CLI каталог 39 источников, reviewed adapters, fetch/lock/recipes,
  нормализация, provenance, split audit, отдельные условия использования.
  Некоторые записи — только metadata, доступность не гарантируется записью.
- ML: molecular baselines, компактные нейросети, RNA/MRL, regulatory модели,
  prediction и локальные benchmark. Каждый trainer имеет свой текущий формат.
- LLM: отдельные исторические Decision LoRA/QLoRA scripts и оценки. Они пока
  не являются универсальным LLM training workflow для любых bio-данных.
- Общий molecule/RNA LoRA backend теперь доступен отдельно:
  [SFT Backend v1](Research_SFT_Backend_v1.md), с local-base lock, preflight,
  train/reload/generation/scoring. Проверен технический CPU smoke, полезная
  LLM-модель этим запуском ещё не получена. QLoRA/VLM/DDP сюда не подключены.
- VLM: общий image/text dataset contract, reviewed image-source connectors,
  trainer и multimodal evaluation **не реализованы**.
- Новый общий runner: `python -m minimol.research tools/plan/run`.
  Машиночитаемые операции data.list/show/verify/profile, ml.baseline/compare,
  rna.baseline, model.predict, data.contract, ml.neural, data.export-chat,
  data.verify-chat, model.score-task. Тринадцать операций вызывают существующие
  CLI, contract builder и training-data adapters; с `llm.preflight/train/verify/generate`
  и regression experiment/preflight/train/verify +model.list текущий runner
  содержит 53 операции, включая fixed-seed RNA confirmation и explicit GPU0 opt-in.
  Адаптеры имеют ограничения схем, которые сообщает вызываемый CLI.

Runner проверяет параметры и пути, фиксирует запрос и argv, ограничивает время
процесса и сохраняет stdout/stderr/status. По умолчанию CPU2threads, GPU скрыты.
Произвольный shell через этот интерфейс не запускается. Агент может писать
новый исследовательский код своими обычными development-инструментами;
runner не подменяет такую возможность и не является security sandbox.
Успешный exit code означает выполнение операции, а не научный успех модели.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research tools
PYTHONPATH=src .venv/bin/python -m minimol.research plan \
  configs/research/catalog_molecules_v1.json --out artifacts/NEW_RESEARCH_RUN
PYTHONPATH=src .venv/bin/python -m minimol.research run \
  configs/research/catalog_molecules_v1.json --out artifacts/NEW_RESEARCH_RUN
```

`plan` не создаёт run и ничего не обучает. `run` не перезаписывает существующий
каталог. Данные и веса остаются в ignored cache. У источников сохраняются свои
права; запуск инструмента не предоставляет права на публикацию.
После установки пакета точка входа — `minimol-research`.

Проверка первого среза: выполнены реальные catalog/profile/baseline операции
на имеющейся EGFR/IC50 сборке; результаты в `artifacts/research_environment_v1/`.
`plan` проверен без создания каталога выполнения. 72 unit/regression tests
прошли, Ruff прошёл; одно ранее известное предупреждение Starlette/httpx.
Это проверка инструментария, не новый результат качества ML-модели.

## Очередь реализации

### R0. Единая точка входа и честные capability states

Сделано: основной план, typed tool requests, tool discovery, plan/run,
bounded CPU исполнение и receipts. Старые acquisition-пилоты выведены из
обязательной очереди. Нельзя называть runner полноценным исследовательским
агентом, универсальным workflow engine или готовой VLM-платформой.

### R1. Общие контракты данных и исследований

Первый срез реализован: [Research Contracts v1](Research_Contracts_v1.md).
Есть DatasetSpec/TaskSpec/ExperimentSpec/ArtifactManifest, molecule/RNA adapters,
preflight/run/verify и три реально проверенных ML backend, включая нашу MLP.
Остальные перечисленные ниже modality и универсальные adapters ещё впереди.

Добавить версионируемые DatasetSpec, TaskSpec, ExperimentSpec и ArtifactManifest.
Сначала адаптировать работающие molecule-property и RNA задачи, сохранив их
контекст, единицы и исходные split. Затем sequence, molecule-target, reaction,
protein, image/text и paired multimodal schemas. Поля: источники и права,
payload hashes, entity/group identity, inputs/targets, missing labels, modality,
split policy, transformations, data/code dependencies и compute budget.

Acceptance: один и тот же task spec доступен train/eval/export adapters;
валидация ловит несовместимую modality, отсутствие меток/контекста, пересечения
split и неопределённые права. Никакой загрузки всех данных заранее.

### R2. Данные для LLM и VLM

Molecule/RNA text/chat срез реализован: [Training Data v1](Research_Training_Data_v1.md).
Есть реальные train records, отдельные validation prompts/private targets,
source replay и strict numeric scorer для ML/LLM. Runner теперь13операций.
Общий SFT trainer подключён следующим этапом R3; VLM data/backend ещё не готовы.

Экспортировать реальные reviewed train-примеры в task-specific text/chat формат,
validation хранить отдельно. Сохранять измеренные targets и provenance; не
придумывать объяснения/chain-of-thought и не называть label-to-text экспорт
готовностью к научному reasoning. Оценивать ответы соответствующими метриками.

Для VLM сначала выбрать конкретную задачу и источник с изображениями и
проверяемыми правами. Связать image IDs с entities/assays, определить image
preprocessing и group split. Пары изображение/текст из случайных веб-страниц
не становятся training data без проверки. Тест: реальные paired examples,
image hashes, воспроизводимая подготовка и отсутствие entity leakage.

### R3. Расширяемые training/evaluation backends

[RNA63k matched-pretrained MAE win](RNA_Pretrained_Win_v1.md) выполнен:
18newtrajectories:9continuations30→90+3maskedGNcold+6matchedsourcepretrainedFT90.
Negativecontrolsretained:fixed.485372/projected.409662/GN.419981vsreference.396462dev.
Winningrecipe:ownsource50ntpretraining239887TRAINbothfamilies,full100headextension,
45,027targetTRAIN/Adam.0001/90epochs/batch1024.63kvs714k,dev.316441vs.324951.
PriorviewedrandomtestmeanMAE.316335vs.327337(3.36%lower),human.291955vs.303799(3.90%lower),
all3seedpairsbetterMAE,conditionalCIupper<0.63k11.39xfewerparams. Fixed3memberown188259
ensembletest.300502vsreference2144043ensemble.309819(3.01%lower),human.278479vs.287614.
RandomtestSpearmanownensemble.913974<reference.915478:notallmetricswin. New assessment
lockbeforetargetparse,no selectionafter;benchmarkalreadyviewed,NOTfreshblind/SOTA/independentlab.
208tests/Ruff/hygienePASS,native18models+2ensembles+9017rowreplay+76lengthsupplement.
Catalogv13/40,registryv19/36,canonicalartifacts/rna_pretrained_v1/status.json;LOCAL_USE,noupload.
Current queue configs/research/bio_next_stage_v8.json; latest model implementation:
[Protein_and_CDS_Models_v1.md](Protein_and_CDS_Models_v1.md). Six new own GPU0 fits:
three19073parameter GB1 models andthree39298parameter real-reference CDS models,
fixedensembles andlockedassessment. GB1 oneprotein/blockedcontexts,not family/officialCV;
CDS sampledsecond-species reference-annotation transfer,not fullgene finder/Carbon-A benchmark.
GB1 ensembleMAE.066285vspairwise.112924;CDS ensembleF1.944096/MCC.899910vs7mer.472573/.183583.
Catalogv15/43,registryv22/47logicalentries,coveragev4. New model families are narrow
research pilots;remaining Bind/Precision/RetroRank/Rank/bioLLM/VLM andbroadertransfer remain explicit.
Earlier platform implementation:
[Research_Completion_v1.md](Research_Completion_v1.md). RNA single/ensemble portable
inference packages, three recovered Edit/lentiMPRA models, native Tox21 reuse and
typed research sessions are complete. Two real session workflows and no-duplicate
resume passed. Registryv20 has39 logical entries,not39releasedownmodels;coveragev2
keeps remaining families explicit. Historical model recovery replays4302/4302/13107
saved predictions in original GPU0 numeric mode;no new assessment labels/quality metrics.
Next: fresh reviewed RNA heldout, ADMET original-test/metric repair, measured new-family
source/split protocols and bounded own fits. ProteinGym currently metadata review only.
Historicalstagesbelowarenotcurrentqueue.

[Controlled31kreadout](RNA_Readout_Development_v1.md) выполнен:
NewFROZENresearch_rna_readout.py,sharedcore/RNG/initialfunctionточносовпадаютс30k;
trainable16x100projection+1600params,total31681.3freshGPU0fits11/29/47×30epochs,batch1024,
6oldcontrols/referencesreused. MeanvalidationMAE.41659446vscontrol.48802180(14.64%lower);
all3pairs lowerMAE/RMSE,higherSpearman,all4ranges lowerMAE. Reference.39646173;ourMAE5.08%higher,
our22.56xfewerparams.ConditionaldevCI[-.07964242,-.06294043],notindependenttest/SOTA.
Test/humanlabelsNOTparsedthisstage;priorbenchmarkalreadyviewed,do nottransferscores tonewweights.
Native3models*5558validation+summary/bootstrapPASS,maxGPUCPU3.37e-6;192tests/Ruff/hygienePASS.
Agent67ops,catalogv12/40,registryv18/32. Canonicalartifacts/rna_readout_v1/status.json.
Next configs/research/bio_next_stage_v4.json:onepredeclaredconvergencecontinuation30→90lr.00005
forfixed/projected/referenceall3seeds,newversionedbackend+parentoptimizer/RNGpreserved;
validationonly,NOautomaticepoch/LRsweeps;freshreviewedcohortforconfirmation. Tox21/sessionsretained.
Historicalstagesbelowarenotcurrentqueue.

[MaskedRNA25–100 models](RNA_Masked_Models_v1.md) завершены,qualityNO-GOдляcompact.
NewFROZENresearch_rna_masked.py иresearch_rna_masked_eval.py;старыеnumericsнеправились.
6freshfits11/29/47,30epochs,MSE/Adam,syntheticthroughputвыбрал1024наGPU0;totaltrainprocess≈180s.
Compact30081/reference714681,randomtestMAE.50240089/.39985444(25.65%worse),
human.38537530/.34671523(11.15%worse);all3pairs иall4ranges worse.23.76xfewerparams,
неqualitywin. Native6modelCPUreplay+all9017benchmarkrows+statsverified,maxGPUCPU2.81e-6;
186testsPASS,hygienePASS.63tools,catalogv11/40,registryv17/31logicalentries.
Canonicalartifacts/rna_masked_v1/status.json;default11kept,noensemble/teacher/testfit.
Next configs/research/bio_next_stage_v3.json:controlleddevelopment100to16positionprojection
(+1600params),identicalinitialfunction/core/head,nostatisticalcausalclaimaboutcurrentgap;
oldtest/humanalreadyviewed,confirmatoryclaimsneedfreshheldout. Tox21panel/researchsessionsretained.
Below arehistoricalstages,notcurrentqueue/readiness.

[Variable-lengthRNA25–100 data contract](RNA_Variable_Length_Data_v1.md) выполнен:
GSM4084997,pinned106530rawrows,actual25–100nt,total_reads rawcounts,totalnormalized.
All449541prior435/436/443inputs/mothersseqonly;CDSsuffix25exact/H1componentsbeforeQC.
12621sourcefamilyrowsremoved(11604human+1017controls),QC100reads+finiteMRL.
Random45027train/5558val/5586test;3431humantransfer;163testsPASS,58tools,catalogv10/40.
Modelregistryv16/29unchanged;no newtraining/modelqualityclaim. Encoder4x100+validmask,
no crop;gene/transcriptIDabsent,notgeneheldout.85–100nttail963/110/117train/val/test,
val97/98andtest98missing;coveragecountsmandatory. Runtimefrozenresearch_rna_variable.py,
protocolconfigs/research/rna_variable_protocol_v1.json;canonicalartifacts/rna_variable_v1/status.json.
Next configs/research/bio_next_stage_v2.json:maskedGated~30k+maskedreference100nt,
CPU loss/reload/resume/masktests,boundedGPU0throughputpreflight,freezefixedrecipe,
then matchedtrainingwithouttest/humancalibration. Tox21panel/researchsessionsretained.
Below arehistoricalstages,notcurrentqueue/readiness.

[Zero-shot human/design RNA](RNA_Designed_Transfer_v1.md) выполнен:
19 643human/12 420ENSG,6frozenmodels,meanMAE1.030180vs1.073561 (4.04%lower),
37153vs474681params. All3pairsbetterMAE/RMSE/Spearman;no targetfit/calibration.
35 255rows/10separatecohorts;1of7engineeredcohortworse preserved. Absolute bias≈+1MRL;
не SOTA/independentlab/originalOptimus claim. InitialSNVgroupingbug исправлен к
predeclared mother rule,oldreceiptsmarkedSUPERSEDED;primaryrowsunchanged.
Runtime research_rna_designed.py frozen,schemasv2;canonical protocol
configs/research/rna_designed_protocol_v2.json,receiptartifacts/rna_designed_v1/status.json.
152testsPASS;56tools,catalogv9/39,registryv16/29. Generic designed training blocked,
sourceLOCAL_USEforexplicitreviewedevalonly;defaultweights unchanged.
Next configs/research/bio_next_stage_v1.json:variable-lengthRNA source review/contract,
compact Tox21 paneldata preflight,then research-session jobs/receipt resume.
Do not fitcorrection onalreadyviewedhumanbenchmark;new adaptation requiresfresh
family-heldoutprotocol. Historical metadata-only anddevelopment stages below.

[Gated37k: подтверждение трёх seed](RNA_Gated_Confirmation_v1.md) выполнено.
Seed11reused,4newfreshfits29/47,30epochs/тотже239887train+20kdev;6modelsverified.
MeanMAE gated.292989/reference.333434 (12.13%lower),37153/474681params.
Все3matchedpairsbetterMAE/RMSE/Spearman;default11kept,noensemble/seedpromotion.
Не независимая data confirmation:этаdevelopmentранееиспользованадляselection.
166testsPASS,registryv15/29,sourcecatalogv8/39,53agenttools. Новоеmetadata-only
GSM3130443 требуетpayload/schema/cohort/licensereview;targetlabelsнечитались.


[Собственный Gated37k](RNA_Gated_Development_v1.md) обучен в фиксированной матрице:
новая validation20k внутриparenttrain;239887fitпосле113Hamming1exclusions;oldtest
labels/scores не парсились.37 153params MAE.291837 vs old40klong.322135 иlocal
Optimus-style30epoch.338759 (13.85%lowerMAE,12.78xfewerparams). Всеlongruns30epochs,
bestcheckpointchosenbyvalidation;referencecontinued23→30fromAdam/RNGcheckpoint.
Одинseed,descriptivepostselectioncomparison,NOTindependenttest/SOTA/originalweights.
160testsPASS,49tools,registryv14/29entries,sourcecatalogv7/38unchanged.
Nextscientific:predeclaredseeds29/47,externalcohortreview/freeze;do notretunescoredtests.


[Fresh author-style RNA benchmark](RNA_Author_Style_Benchmark_v1.md) выполнен:
260k full train/20k test,seed11,3epochs,train-only scaler,fresh GPU0 fits.
Tiny40065params MAE.474641 vs independently reimplemented Optimus-style474681params
.408327;quality win не получен,11.85xparameter reduction. ExactauthorIDs unresolved:
boundary ties and missing processedPKL,не объявлять official test. Test helper's
label-fitted scaler не переносился. Registryv13/28,catalogv7/38,45tools,153testsPASS.
Общий rank backend сохраняет model/Adam/shuffle/CPU+CUDA RNG после complete epoch;
CPU resumed1+2 точно равен uninterrupted3. CUDA bit-exact resume не доказан.
Current20k уже scored;новый longrecipe/architecture search требует validation внутри
260ktrain и отдельной untouchedfinalcohort. Generic async scheduler ещё не готов.


[RNA replicate transfer](RNA_Replicate_Transfer_v3.md) выполнен без fit/calibration:
из 308 345 QC rows replicate1 только 840 прошли exclusion всех source raw
exact/Hamming1 neighbors. MAE new 1,831232 vs old CNN 1,828383, CI delta
пересекает ноль; transfer gain не подтверждён. Есть measurement shift на общих
identities, выбранная подгруппа отличается от всей библиотеки. Не переносить
own-holdout superiority на другие assays без новой проверки. Правильный reader
учитывает 50nt UTR-only и total_reads; GEO cell HEK293T исправлен в новых metadata,
старые frozen contracts сохранены. CLI catalog v6/38, registry v12/26,
40 typed operations, 146 tests PASS.


[RNA 40k: длинный рецепт и locked holdout](RNA_Long_Recipe_and_Holdout_v1.md)
завершён: та же архитектура, 30 вместо 10 эпох, mean test MAE 0,386039 vs
исходный CNN 0,411501 (−6,19%) на собственном hash holdout 24 456 rows.
Три seed, все matched пары улучшились, weights frozen before scoring.
Не внешний benchmark/SOTA; source-wide outcome QC уже была при ingestion.
Registry v11, 26 logical entries, runner 36 operations, 138 tests PASS.
Этот test уже использован для финального отчёта, дальнейшая настройка по нему
запрещена протоколом; новые гипотезы требуют отдельного evaluation design.


[RNA CNN: три seed](RNA_Encoder_Stability_v1.md) подтверждены на полном том же
train/development: MAE 0,405164 / 0,408433 / 0,417931; средняя 0,410509,
sample std 0,006632. Все три лучше фиксированных MLP/Ridge, 40 065 параметров.
Два новых fit без HPO; default seed11 сохранён. Registry v10, 25 logical entries,
30 agent operations. Это повторение development, не independent test.


RNA sequence encoder реализован: [RNA Encoder v1](RNA_Sequence_Encoder_v1.md).
Fresh40065params,MAE.405164 на том же полном development противMLP.587792 и
Ridge.724677;один seed,не independent test. Есть full reload/inference/card,
registryv9с25logical entries и28agent operations. Старые кандидаты сохранены.

Own regression срез реализован: [Compact Regression Series v1](Compact_Regression_Series_v1.md).
Три fresh модели:solubility/lipophilicity140929params каждая и RNA75393,
matched Ridge controls,model cards,default registry v7 и общий inference.
Все три лучше Ridge на этом development,один seed; independent test не выполнен.
Runner22операции; это расширение не меняет frozen SFT modules.

Проверка seed11/29/47 также выполнена:
[Regression Stability v1](Regression_Stability_v1.md). Все9point runs ниже matched
Ridge по MAE;same development,не независимый test. Defaults11сохранены,
registryv8те же24entry с evidence hashes,runner24операции.

Первый общий SFT срез реализован: [SFT Backend v1](Research_SFT_Backend_v1.md).
Train-source replay, completion masks и base/adapter native reload проверены;
два smoke updates Qwen дали0/8валидных numeric outputs, без научных метрик.
Следующая подочередь — own Mol/RNA neural regression/sequence и Reg adapters,
с сохранением SFT интерфейса для будущего отдельного содержательного пилота.

Общий interface: validate/preflight → train/adapt → predict → evaluate → export.
Подключить существующие ML/compact/RNA trainers, затем отдельный LLM LoRA
backend на подходящей задаче, затем VLM backend после R2. Каждый backend
объявляет поддержанные modality, требуемые зависимости, типы labels, метрики,
ресурсы и параметры. Длинные обучения запускаются с заранее заданным бюджетом.
GPU и внешние модели не используются автоматически новым CPU runner.

Acceptance: небольшой реальный end-to-end пример на backend, сохранение весов,
reload parity, независимая evaluation route и отчёт о затраченных ресурсах.
Не нужен actor или обучение самого исследовательского агента.

### R4. Исследовательские сессии внешнего агента

Единый проект исследования: вопрос/гипотеза, выбранные источники, planned
experiments, tools, наблюдения, результаты, сравнения и воспроизводимый отчёт.
Добавить async jobs, inspect/resume/cancel, resource accounting и machine-readable
errors; сохранять отдельный run на попытку. Tool protocol должен быть доступен
разным агентам, без зависимости от одного LLM-провайдера или RL-библиотеки.
Подключение MCP/HTTP — отдельный transport над теми же контрактами, не ещё
одна несовместимая реализация научной логики.

Acceptance: агент проходит один реальный путь data→ML→evaluation→report через
те же инструменты, которыми может пользоваться человек. Результаты проверяет
оценщик, агент не объявляет себе научную победу по exit code.

### R5. Research tasks и собственная серия моделей

Собирать воспроизводимые задачи по нескольким доменам, включая подготовку
данных, воспроизведение эксперимента, ML, LLM adaptation и multimodal анализ.
Разделять качество инструментария, качество модели и качество агента.
Определять отдельные heldout протоколы и matched baselines для каждой задачи.
Развивать собственные модели там, где есть измеренная польза: качество,
компактность, перенос, стоимость или новая полезная функция.

Не требуется сначала победить Malinois или улучшить Tox21 actor, чтобы
развивать остальные направления среды. Старые исследования доступны для
воспроизведения, но больше не блокируют платформенную очередь.

## Ближайшая конкретная работа

Следующий этап — **Reg adapter** под общие контракты, agent research sessions,
расширение endpoint-линейки и внешний evaluation/release protocol.
RNA own-holdout и replicate transfer protocols уже реализованы; next для RNA —
payload/schema/cohort-adapter review designed/human library GSM3130443,
(gated/reference seed29/47 confirmation уже выполнено),
(development validation и первая фиксированная матрица уже реализованы),
при отдельном audit exactauthorIDs (author-style baseline уже выполнен),
не продолжение подбора по оценённому test. Для jobs нужны durable optimizer/RNG checkpoints.
RNA sequence encoder и его проверка на трёх seed уже реализованы.
Проверка initializations новых regression candidates уже выполнена.
Общие Mol/RNA feature-MLP regression backend,inference/model cards уже работают.
Общий SFT adapter уже реализован; научный SFT-пилот планируется отдельно.
Цель серии — полезность по многим задачам,
абсолютное превосходство по всем метрикам не обязательно.
VLM требует
собственного источника и paired schema; отмечать его готовым заранее нельзя.
Новые actor/REINFORCE/OOF acquisition эксперименты не запускать как продолжение
платформенной задачи без отдельного запроса пользователя.


## Продолжение Bind / Precision, 3 декабря 2026

[Измеренный Davis-пилот](Bind_and_Precision_Davis_v1.md) реализован и обучен:
Bind480769параметров и Precision269728параметров,по3seed11/29/47.
Есть bounded/censored labels,source/coordinate audit,двойное cold-разбиение Bind,
scaffold-cold Precision,фиксированные ансамбли,контроли и native inference.
Precision ensembleMAE0.50335vszero0.62875;противmutation-meanCIпересекает0.
BindensembleMAE1.02429хужеconstant0.93092:отрицательный результат сохранён.
Это два обученных исследовательских пилота,не два готовых сильных релиза.
Новые agent operations davis.prepare/controls/train/verify/ensemble/verify-ensemble/assess.
111typed operations;каталогv16/44,registryv23/55логическихentries,coveragev5/15domains.
Данные и весаLOCAL_USE;testужеоценён,дальнейшийподборна нём запрещён.
Актуальнаяочередь configs/research/bio_next_stage_v9.json.


## AssayRank и LoRA,следующий этап3декабря2026

[Полный отчёт](AssayRank_and_LoRA_Pilot_v1.md). AssayRank144129params ×3,
fixedmean432387;измеренныеSR-ARE/SR-MMP/SR-p53,40querytypes,scaffold-disjoint.
Testregretens0.220109,prior0.236413,linear0.197464;не объявлятьneuralwin.
Linear3075params упакованотдельно какконтроль;3inferenceсхемы+abstentionготовы.
РеальныйQwen0.5BLoRA160steps/192uniqueTRAINиз256,540672adapterparams,
494573440totalincludingbase. Native reload0. Свободнаягенерация0/128validдажес
nativeassistant-turnstop;этоNO_GOдляgenerativemodelquality.
Вторичныйfixedbinaryresponse-likelihood:AUROC.639929vsbase.451999,
Brier.236431vsprior.244629,только128development,неindependenttest.
ExplicitGPU0 llm.pilot.* adapter,включаяclassify;124typedoperations.
Sourcesv16/44unchanged,registryv24/61logicalentries,coveragev6/15domains.
Этоне61готоваясобственнаяreleasedmodel. Очередьbio_next_stage_v10.json.
НужныRetroRankverifiedroutes,VLMbackend,более широкиеRank/LLMметрики,новыеtransfer
cohorts,originalADMETtestaudit,Edit/lenticonfirmation;непомечатьвесьпроектcomplete.


## Cell image/text и Retro verifier, 3 декабря 2026

[Отчёт](Cell_VLM_and_Retro_Verifier_v1.md). BloodMNIST: 99409 параметров на
image/text модель, три seed11/29/47, фиксированный ансамбль298227. CNN-контроль:
81896/245688. После pixel-дедупликации TRAIN11943/VAL1711, officialTEST3421
не изменён. Нет donor/slide IDs и подтверждения независимости по людям.
Test accuracy94.2122% против93.6276% у CNN; основной NLL0.194945 против0.194383,
оба CI пересекают0. Не объявлять победу над CNN/внешними VLM. Канонический отчёт
artifacts/cell_vlm_v1/assessment_v2/report.json: исправлено только NLL-сравнение
с согласованным clipping, старый отчёт сохранён. Native64records/replayPASS.
Это closed-vocabulary multimodal retrieval/classification, не generative/open-VQA VLM.

Retro: приобретены pinned corpus/stock и только privateTRAIN witnesses.
Собственный achiral exact-corpus verifier проверил32/32 поддерживаемых TRAIN
маршрута,8stereocases пропущены. Это acceptance, не heldout/search solve rate.
Agent terminal толькоTRAIN,один verdict на target/source;search/training_ready=false
до visible-template adapter,own-task hiding и supervised label protocol.
Чужой код не исполнялся; private evaluation routes не скачивались.

Новые Source.domain=image_text и kind=multiclass только расширяют metadata-схему;
metadata_only по-прежнему блокирует generic point-target assembly.
Catalogv17/46,registryv25/69logicalentries,coveragev7/15domains,134typedagenttools.
Не69готовыхсобственныхрелизов. Актуальная очередь configs/research/bio_next_stage_v11.json.


## Обученный RetroRank и bounded search, 3 декабря 2026

[Отчёт](RetroRank_Trained_Pilot_v1.md). Теперь есть реальные веса:
RetroRank1403521params ×3seed11/29/47 иfixedmean4210563rawlogits;
linear2065params ×3. ТолькоoriginalTRAINдемонстрации,внутренниеfamilyroles
647/124/109states. Семейства объединены поparent/patent/reaction/nonstock
molecule/non-generic scaffold/Morgan>=.90. Генератор видит толькоvisibletemplates
иstock,не имеетretrieval API кcorpus/private routes/ownpatent neighbors.
4843achiral patterns,count>=5;этоRDKitsubset,неRDChiralupstreamparity.

Поиск:all150publicvalidation,128templatecalls/target,32nodes,beam8.
Seed11:36closed,seed29/47:34,ensemble35,stock35,frequency34,linear11:35.
29unsupportedcases остаютсяв denominator. Нет confirmedstock/controlwin.
InternalholdoutdemoNLLensemble2.294986<freq2.684566,но>linear11:2.096719;
не считатьimitationaccuracy полнойхимическойвалидностью.
Privateevaluationanswers/officialheldoutне открывались,originalpublicvalidation
теперьscoreddevelopment. Неиспользоватьего длятюнинга/независимыхповторныхclaims.
Servingдоказанбезprivate/corpus/trainingdata:109casesmaxerror0,choiceflips0;
CPU/GPUvalidation<=1e-5. Native/Hubranking иretro.solve дляpublictask готовы.
Catalogv18/47,registryv26/76logicalentries,coveragev8/15domains,143typedtools.
Не76готовыхсамостоятельныхрелизов. Следующая очередьbio_next_stage_v12.json.
