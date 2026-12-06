# Собственные RNA25–100 модели: обучение и первое сравнение

3 декабря2026. Реализованы полный masked trainer/inference/evaluator и выполнены
**6freshfits:двеархитектуры×seed11/29/47×30epochs**. Результат по качеству
**NO-GO для маленькой архитектуры**: она меньше в23,76раза, но уступает нашему
maskedOptimus-style reference на randomtest иhumantransfer во всех3парах.
Все веса, отрицательные результаты и ограничения сохранены; default11 не менялся.

## Что реализовано

`research_rna_masked.py` — новый frozen numericalruntime, не правка прежних50nt
моделей или dataadapter. Вход: полная directionalACGT25–100nt, выравнивание
относительноCDS в4×100tensor и contiguousvalidmask. Значения вне mask подавляются
до convolution и после blocks; можно менять их даже наNaN без изменения output.
Нормализация compactмодели делается по channels внутри одной position, не по
длине вместе с padding. Пустая/некорректная mask отклоняется.

- **MaskedGated30 081params**:width32,k7stem,двеgatedk5branchesd2/4,
  per-positionLayerNorm/SiLU;maskedmean/max,proximal16positions иlength;
  dense32/LayerNorm/SiLU/dropout.1/head1.
- **MaskedOptimus714 681params**:3maskedReLUconv,k8,width120,asymmetricSAMEpad,
  channels-last100positionflatten,dense40/ReLU/dropout.2/head1.
  Независимая новая maskedextension, не авторские веса/GPLnotebook или exactpaperrecipe.

Durable atomic checkpoints содержат current/best weights,Adam,shuffle generator,
CPU/CUDARNG,history. При interruption неполная эпоха отбрасывается и resume
берётся из последней полной. CPU7+23epochs воспроизводит30побитно. Bestcheckpoint
выбирается validationMAE,затемRMSE;targetscaler fitted только TRAIN.

Есть native reload, matched-assay prediction и общий agent `model.predict`.
В predict требуется assayID
`GSM4084997|HEK293T|eGFP|chemistry_inferred_unmodified_U`.
Старый50nt predictor не маскируется fakeassayID и не обрезает новые sequences.

## Фиксированный эксперимент и скорость

[Data contract](RNA_Variable_Length_Data_v1.md):45 027randomtrain/5 558validation/
5 586test и3 431humantransfer. SourceSHA,sequence-familyfirewall и splits прежние.
Чужие labels из435/436/443 не читались;human не использовался для fit/calibration.
Это собственный grouped split, не officialauthorbenchmark и не gene-heldout.

До scientifictraining измерены **только synthetic inputs**,batch512/1024 наGPU0.
1024быстрее обеим:150,6k→157,5kexamples/s compact;30,7k→33,4k reference. Это timing
7steps/5measured medians, не end-to-end сервисная latency или переносимый hardwareclaim.
Batch1024зафиксирован общим до fit. GPU1 не использовалась; TF32выключен;
allocator ограничен8%GPU0memory. Syntheticpeak≈215MB/400MB для1024без полногоdataset.

Всеfits: freshXavier,Adam.001 betas.9/.999 eps1e-8,MSE TRAIN-standardizedMRL,
30epochs,3flat затемcosinefloor.00005. 44updates/epoch,1320updates/run.
Рецепт, sixjobs и runtimeSHA заранее записаны в
`configs/research/rna_masked_protocol_v1.json`; коллекция в
`configs/research/rna_masked_collection_v1.json`. После первой validation
матрица/архитектура не менялась. Seed11default, не lowest-MAEseed47.

Каждый trainprocess имел100sloop/120sagent budget, durable progress. Все30epochs
успели без реальногоresume:compactruns12,1–12,8s,reference45,8–48,2s wall с overhead.
Всего шесть trainprocesses≈180s, внутриtrainloops≈162,5s. Сравнение не потребовало
многочасовой фоновой тренировки. Timing зависит от этой3090Ti/окружения.

## Результат: уменьшение размера с потерей качества

Primaryrandomtest5586rows/5586suffixgroups,meanMAE±samplestd:

- Compact: **0,50240089±0,00921592**.
- Reference: **0,39985444±0,00674111**.
- Compactхуже на**25,65%**,pairedmean-seed-error delta**+0,10254645**,
  descriptive95%clusterCI **[+0,09290143;+0,11298102]**.

MAEseed11/29/47:compact0,51176030/0,50210689/0,49333549;
reference0,39748861/0,40745956/0,39461515. Заранее заданныйGO(≥2%gain иCIupper<0)
не выполнен. Это среднее ошибок отдельных моделей, не predictionensemble.

Secondaryhumantransfer3431rows/2757derivedsuffixgroups:
compact **0,38537530±0,00885617**,reference **0,34671523±0,00939208**;
ошибка выше на**11,15%**. Delta+0,03866007,CI[+0,02921192;+0,04862304].
В обеих cohorts compact хуже и во всех4lengthranges. Для85–100nt:
random117rows,MAE0,77933vs0,60801;human49rows,0,61306vs0,53099.

Counts,MAE,RMSE,Spearman,Pearsonr² и determinationR² сохранены по каждому seed,
76длинам и4ranges. Для отсутствующей длины rows0 и metricsnull; дляsingletons
correlationsnull. Validation97/98,test98,human97/100отсутствуют. Longtail разрежен,
общая MAE преимущественно характеризует короткие sequences. Bootstrapусловен
на этих6models, не учитывает будущий architecturesearch; suffixgroups не гены.

Это не сравнение с Malinois/большимиLLM/исходнымOptimus и не независимая лаборатория.
Нельзя сравнить этуMAE напрямую с прошлой human50ntMAE1,03:разные datasets/cohorts/
readQC/модели и протоколы. Unmodifiedchemistry выведена изmethods,не sampletag.
Контекст — syntheticreporterMRL,не целый эндогенныйтранскрипт/клиническая pathogenicity.

## Проверки и артефакты

Все6models до test/humanlabel parsing проверены/заморожены. Предсказания обеих
cohorts для всех6 построены **до** открытия heldouttargettables. Затем выполнен
полный CPUreplay9017rows×6models и пересчёт aggregates/bootstrap/GOcriterion.
Отдельно6nativevalidationchecks5558rows/model:GPU→CPUmaxerror≤2,81e−6 приtol1e−5.
Общийagentmodel.predict на32TRAINinputs прошёл.186профильныхtestsPASS,RuffPASS;
в том числе shape/mask/invalidgrad,loss,resume,scaler,scope,GPU0opt-in/GPU1reject,
prediction-before-targets,emptylengthmetrics и tamper/aggregatechecks.

Canonical cache `artifacts/rna_masked_v1/`:
`throughput/`, `training_freeze.json`, six`*_agent_run/model/`,
`freeze_agent_run/lock/`, `evaluate_agent_run/evaluation/`,
`verify_evaluation_agent_run/`, `six_native_checks.json`, `series_card.json`, `status.json`.

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
.venv/bin/python -m minimol.research_rna_masked_eval verify \
  artifacts/rna_masked_v1/evaluate_agent_run/evaluation
```

Agent63typedoperations:новые`rna.masked.train/verify/freeze/evaluate/verify-evaluation`.
GPU0opt-in разрешён толькоtrain; остальные новые/defaultоперации CPU.
CLIcatalogv11/40 сохраняетgenerictrainingguard;dedicatedmaskedbackend работает.
Registryv17/31logicalentries добавляет compacttradeoff и reference seed11, weights
и modelcards на диске; seed29/47не новыеdefaultentries. Исторический37k50nt и его
подтверждённыйtransferresult не заменяются новой проигравшеймоделью.
[Source training review](../LICENSES/Sample2019_Variable_Training_Review.md):LOCAL_USE,
без model/datarelease approval. Новыеweights/data/runs остаются ignored;
`make git-hygiene` PASS. Commit/push и перезапись истории не выполнялись.

## Что проверять дальше

Причина gap пока **не установлена**. Compactмодель видит все100positions через
maskedmean/max, но точная позиция distalfeatures теряется в этих aggregations;
явный positionalreadout охватывает16proximalpositions. Это правдоподобный
bottleneck, но одновременно различаютсяwidth32/120,norm,capacity и рецепт может
иметь разную сходимость. Нельзя объявитьreadoutединственной причиной по этомуопыту.

Следующий контроль в `configs/research/bio_next_stage_v3.json`: заменить hard16
selection на trainable100→16positionprojection, остальнойcompactcore/head/recipe
сохранить. Это+1600params(предварительно31 681total), а не архитектурныйsweep.
Инициализация должна точно воспроизводить исходный16selector; проверить равную
initialfunction и distalprojectiongradients. Сначала фиксированнаяdevelopment
проверка. Уже оценённые test/human нельзя называть свежимblindподтверждением
после итераций; для confirmatoryclaim понадобится новый reviewedheldoutcohort.

Параллельная очередь проекта сохраняется:компактнаяTox21maskedpanelмодель и
research-sessionreceipt/jobstates/resume. Не обещать улучшения заранее и не
возвращаться к actor/RL вместо исследовательской среды.
