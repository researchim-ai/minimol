# RNA31k: контролируемое улучшение позиционного readout

3 декабря2026. **31 681параметр**, средняя validationMAE **0,41659446** вместо
**0,48802180** у исходного30kконтроля: ошибка ниже на **14,64%**. Улучшение
сохранилось наseed11/29/47 иво всех4lengthranges. Добавлено1 600params(+5,32%).

Наш714 681paramreference всё ещё лучше:validationMAE **0,39646173**. Новый
кандидат уступает ему на **5,08%**, будучи в **22,56раза меньше**. Это
**development improvement,не победа на независимомtest/SOTA**. Веса/summary
сохранены отдельно; исходныйdefault31kseed11, безвыбора лучшегоseed29.

## Что изменилось и что осталось тем же

Бывший readout использовал maskedmean/max, явно выбранные последние16positions
иlength. Теперь вместо фиксированного выбора стоит общая для32channels обучаемая
матрица **16×100**. Она переводит полное100positionfeaturemap в те же16features
наchannel; размер head не меняется. Остальныеstem,branches,gates,norm,head,
маскирование,подготовкаданных,TRAINtargetscaler иrecipe прежние.

Матрица инициализируется как выбор positions84..99. Её создание не потребляет
RNG. Для всех3seed доказаны в тестах: одинаковые общиеweights и RNGstate,
точное совпадение initialoutputs наCPU;GPU0syntheticparity также ровно0.
Padding/NaN вне mask не влияют наpredictions. Distalcolumns получают ненулевой
initialgradient; послеtraining их L1≈52,19/53,46/48,99. Это наличие обучаемого
пути и изменения weights, **не** causalimportance нуклеотидов/генов.

Такой контроль поддерживает полезность parameterizedreadout в этом recipe.
Он одновременно разрешает distalaccess и меняет proximalmixing, поэтому опыт
не отделяет эти механизмы и не доказывает единственную причину старогоgap.

Новыйfrozenruntime `src/minimol/research_rna_readout.py` использует прежние
numerics/helpers и собственную versionedcopy update-loop. Старыеmasked/data/
eval/50ntмодули не правились. CPUконтрольfixed16 воспроизводит frozenmasked
history/bestweights побитно. Новыйprojected16 CPUresume7+23==30побитно.
Будущие изменения numerics делать новойверсией, иначе SHA-пины перестанут сходиться.

## Данные и фиксированный эксперимент

Те же **45 027TRAIN /5 558validation**, variableRNA25–100,GSM4084997. Parentdata
SHA иsource/QC/groupfirewall не менялись. Старые3compactcontrols и3references
перепроверены и переиспользованы;3projectedfits — freshXavier, не дообучение
старых checkpointweights. Same-seed pairing относится к исходной функции.

Протокол: `configs/research/rna_readout_protocol_v1.json`;sealed experiments
`rna_readout_11/29/47_v1.json`, batch1024,Adam.001,MSE TRAIN-standardizedMRL,
30epochs,3flat+cosinefloor.00005. ValidationMAE/RMSE — checkpointselection.
GPU0opt-in,TF32off,8%allocator,GPU1 не использовалась. Всеfits завершены,
wall12,13/12,03/11,78s,суммарно≈36s. Bestepochs30/30/28.

**Test/humanlabels в этом этапе не парсились и не оценивались.** Input hashes,
shape/mask иsplitvalidity могут проверяться shareddata verifier. Rawtest/human
были оценены в предыдущей работе — это знание никуда не исчезает. Новыйрезультат
не считается blindconfirmation; нельзя переносить старые testMAE на новыеweights.
Уже выбраннаяvalidation используется повторно; bootstrapописательныйpostselection.

## Результаты всех seed

ValidationMAE дляseed11/29/47:

- Fixed16control:0,49591115 /0,49137292 /0,47678132,mean **0,48802180**,
  samplestd0,00999550.
- Projected16:0,42283828 /0,41287941 /0,41406569,mean **0,41659446**,
  samplestd0,00543974.
- Reference:0,39352121 /0,40635846 /0,38950553,mean **0,39646173**.

Во всех3matchedpairs также нижеRMSE и вышеSpearman. Mean-single-model-error
delta **−0,07142734**, conditional95%CI **[−0,07964242;−0,06294043]**,
1000draws/5558derivedsuffixgroups. Усреднялись ошибки трёх моделей, не prediction
ensemble. Developmentcriterion≥2%gain иCIupper<0 выполнен; это не testcriterion.

Поrange meanMAE(control→projection;reference):

- 25–44nt,2231rows:0,37653→0,32515;reference0,29633.
- 45–64nt,2046rows:0,50526→0,43480;reference0,41808.
- 65–84nt,1171rows:0,64286→0,54074;reference0,53093.
- 85–100nt,110rows:0,78026→0,61117;reference0,59372.

Longtail разрежен;validation97/98nt отсутствуют. Groups — CDS-proximal suffix25
components,не ENSG/ENST. Same-studyHEK293T/eGFP;unmodifiedU inferredmethods,
не explicit sampletag. Нельзя объявить gene-heldout/independentlab/clinicalutility.

## Реализация и проверки

Новые agenttools `rna.readout.train/verify/summarize/verify-summary`, всего67.
Толькоtrain допускает explicitGPU0, остальные/defaultCPU. Shared`model.predict`
понимаетnew schema и matchedvariableassayID, полныеsequences25–100 сохраняются.
192профильныхtestsPASS(6новых),RuffPASS. Провереныpairedinitialization/RNG,
controlreproduction,resume,mask/distalgradient,protocol/scoperejection,CPU/GPU0
runner/GPU1reject,summary/tamper и отсутствиеheldouttargetparsing.

NativeCPUreplay всех3новыхvalidationmodels ипересчётsummary/bootstrapPASS:
GPU→CPUmaxpredictiondifference **3,37e−6** приtol1e−5. Agentinference32TRAINinputs
проверен отдельно. Коллекция включает9models(3fresh+6reused),не9новыхfits.
Canonicalcache `artifacts/rna_readout_v1/`:
`initial_gpu_parity.json`, `training_freeze.json`,3`projected16_*_agent_run/model/`,
`summarize_agent_run/summary/`, `verify_summary_agent_run/`, `status.json`.

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
.venv/bin/python -m minimol.research_rna_readout verify-summary \
  artifacts/rna_readout_v1/summarize_agent_run/summary
```

Registryv18/32logicalentries добавляет31kcandidate seed11, не заменяя старые
30k/50nt или reference weights/cards. Catalogv12/40добавляет dedicatedbackend
notes, genericvariabletraining остаётся blocked. LOCAL_USE и sourceconditions
из [trainingreview](../LICENSES/Sample2019_Variable_Training_Review.md) сохранены;
новых datasets/чужихweights/code не получали. Data/weights/runs ignored,
`make git-hygiene` PASS;commit/push/historyrewrite не выполнялись.

## Следующий этап

`configs/research/bio_next_stage_v4.json` фиксирует одну проверку convergence:
у2из3projectedfits лучшийcheckpoint на30,у третьего на28. Это совместимо с
незавершённой оптимизацией, но не гарантирует дальнейшегоgain. Предложена
одна заранее заданная continuation30→90 приlr.00005 для **всех трёхfamilies**
и всех3seed,с сохранениемparentbest. Нужен новыйversionedbackend, pinned parent
checkpoint/model/Adam/RNG/spec и CPUresumechecks; не менять завершённыеspecs.
Толькоdevelopmentselection, boundedGPU0chunks≤120s, без LR/epoch sweep.
Еслиfixedcontinuation не помогает — сохранитьnegativeoutcome и остановитьветку.

Для подтверждения превосходства потребуется новый reviewedheldoutcohort;
повторная оценка уже просмотренногоtest не даст freshblindclaim. Текущаяработа
сократила devgap сreference, но не доказала superiority. Очереди компактнойTox21
panel иresearch-sessionjobstates/receipts/resume сохранены;actor/RL не требуются.
