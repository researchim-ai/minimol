# RNA63k: выигрыш по MAE у matched reference

3 декабря2026. Получен выигрыш в нашей variable-length RNA/MRL задаче:
**62 753params против714 681**, средняя MAE трёх отдельных моделей на randomtest
**0,31633539 против0,32733698** — ниже на **3,36%**, параметров **в11,39раза меньше**.
На humantransfer **0,29195455 против0,30379895**, ниже на **3,90%**. Все3matched
seedpairs лучше поMAE в обеихcohorts; conditionalinterval разности ошибок ниже0.

Это сравнение с нашей независимо реализованной reference, а не с исходными
весами Optimus/Malinois/большихLLM или всеми работами. Benchmark уже просматривался
на предыдущих моделях. Результат — **exploratory fixed-benchmark reassessment**,
не новоеblindconfirmation/SOTA/independentlab. После этой оценки не проводился
подбор модели/весов поtest. Нужна будущая проверка на новомreviewedheldout.

## Рецепт, который сработал

1. Наши ранее обученные50nt модели: Gated37k и Optimus-style474k,seed11/29/47.
   У обеихfamilies **239 887sourceTRAIN**,те же20kvalidation,30epochs иdatareportSHA
   `040d3d3c1e2bd3db525b17029dafaff3641dd8964d2e204223283bc3a42af60f`.
   Это собственныеweights, не скачанная внешняяteacher и не distillationlabels.
2. Расширение до25–100nt без обрезки: явнаяvalidmask,правоеCDSalignment,
   maskedGroupNorm4 поvalidpositions у Gated; positionaldensehead100nt.
   Sourceheadweights помещаются в последние50positions,новыеdistalcolumns=0.
   Source50nt **standardized function** сохраняется сfloat tolerance;
   source original-unit predictions не сохраняются после смены targetTRAINscaler.
3. Fine-tune обеихfamilies на тех же **45 027targetTRAIN**. Нормализация labels
   толькоtargetTRAIN,неvalidation/test/human. Adam.0001,90epochs,batch1024,
   bestcheckpoint поvalidationMAE/RMSE,всеlayers trainable.
   Общаяtargetvalidation5558,randomtest5586,human3431.
4. Матched714k reference получает **то жеsourcepretraining/data,тот жеsource seed,
   то жерасширениеhead100nt и тот жеfine-tuningrecipe**. Сравнение не подменено
   reference без дополнительногоdata. LR/epochs не выбирались sweep.

Наш Gated63k:stem32k7,двеgated32k5branchesd2/4,maskedglobalGroupNorm4/SiLU,
flatten32×100,dense16/LayerNorm/SiLU/dropout.1/head1. Reference:3conv120k8/ReLU,
maskedSAME,channels-lastflatten100,dense40/dropout.2/head1. Семантика5′UTR
строгоdirectionalACGT25–100,неRC. Исходные50nt runtime/weights не правились.
MaskedGroupNorm проверен на эквивалентность unpaddedPyTorchGroupNorm;
padding/NaN внеmask не влияет наoutput иимеет нулевойinputgradient.

SourceGSM3130435 иtargetGSM4084997 — same-studyHEK293T/eGFP; дляtargetunmodifiedU
inferredmethods,не explicit sampletag. Currentdatafirewall исключает prior435/436/443
input/mother suffix-neighborfamilies. Human ни вfit,ни вscaler/calibration не входил.
Нет sourcegeneIDs в variabletable; derivedsuffixgroups — не genes/transcripts,
не доказательство globalhomology/indelfirewall или biologicalgene-heldout.

## Негативные проверки сохранены

Первой выполнена заранее предложенная90epochcontinuation дляfixed16/projected16/
reference,3seedкаждой. Сохранены currentweights,Adam,RNG иparentbest,не только
выбранныйbestparent. lr.00005 после30,90epochs,batch1024. ControlCPUresume и
ручнойодиночный шаг изparentcurrent/Adam/RNG совпадают точно.

Эта ветка **не победила**: meanvalidationMAE fixed16 **0,48537188**,projected16
**0,40966242**,reference **0,39646173**. Вторая predeclaredablation меняла только
positionLN наmaskedglobalGN при31 681params итомже90epochrecipe: **0,41998143**,
также хужеreference. Все12траекторий иsummary доступны в
`artifacts/rna_convergence_v1/` и `artifacts/rna_grouped_v1/`.

Следовательно, результат не доказательство «GN сам всё исправил». Рабочий
transferrecipe одновременно использует предыдущиеlearnedfeatures,полный100nthead
иадаптацию; причинный вклад каждого отдельно не установлен.

Transferпротокол `configs/research/rna_pretrained_protocol_v1.json` sealedдоfits:
сначалаseed11pair;только при меньшейcandidatevalidationMAE — заранее записанные29/47.
ScreenMAE0,31688vs0,31896,CI пересекал0:это был толькоgate,не победа. Послеgate
все3pairs выполнены. Selectionусловен наэтомgate;это ещё одна причина не выдавать
validationCI за unbiasedconfirmation. Максимум6transferfits,небесконечныйпоиск.
Всего в этом этапе18траекторий(9continuations+3GN+6transfer), boundedGPU0процессы
сdurable checkpoints; уreferenceпотребовались дополнительныеchunks. GPU1 не использовалась.
Некоторые независимыеnegativecontroljobs делилиGPU0 сразными8%allocator/checkpointroots.

## Одиночные модели: development и повторная оценка benchmark

ValidationmeanMAE: **0,31644106vs0,32495087**,gain2,62%; delta−0,00850980,
descriptive95%CI **[−0,01316757;−0,00389604]**,5558suffixgroups/1000draws.

После окончания/фиксации всехweights создан новый assessmentlock. В отдельной
оценке **все6memberpredictions иобаfixedensembles дляобеихcohorts вычислены до
открытия targettables**. Это первыйscore новыхweights,но не первое использование
самогоtestнаборa. Prediction/seed/ensemble не выбирались поего результатам.
Development-тренеры по-прежнему не читалиtest/humanlabels;assessmentstage явно читает.

RandomtestMAEseed11/29/47:

- Наши63k: **0,31505151 /0,31662594 /0,31732873**.
- Matched714k: **0,32661013 /0,32466503 /0,33073578**.

Mean-delta **−0,01100159**,conditional95%CI
**[−0,01550368;−0,00651871]**,5586groups.
Humanmean-delta **−0,01184441**,CI **[−0,01718709;−0,00666203]**,2757groups.
Все3seedpairs имеютменьшуюMAE в обеихcohorts. Это среднее ошибок отдельных
singlemodels,не scoreусреднённыхpredictions. Defaultseed11 остаётсяfixed.

## Собственный ансамбль

Дополнительно зафиксирован secondaryensembleplan доfitseed29/47:
`configs/research/rna_transfer_ensemble_plan_v1.json`. Без learnedmixture или
подборакоэффициентов — ровноmean трёхseeds11/29/47. **188 259params total**,
включаявсе3members;referenceensemble **2 144 043params**. Ensembletraining использует
3траектории,поэтому сравнение содиночнымreference не объявляется same-training-budget.

Randomtest:

- Наш188kensemble: **MAE0,30050202**.
- Reference3memberensemble: **0,30981865** — нашаMAEниже на**3,01%**,
  delta−0,00931663,CI **[−0,01427108;−0,00426736]**,в11,39раза меньшеparams.
- Fixedreference11 single: **0,32661013** — ниже на**7,99%**,
  delta−0,02610811,CI[−0,03157536;−0,02039563],в3,80раза меньшеparams.

Humantransfer: **0,27847940vs0,28761367** у3memberreference,ниже на**3,18%**;
CI delta[−0,01480654;−0,00360118]. Противfixedreference11single0,29906604 — ниже6,88%.

**Не все метрики выиграны:** randomtestSpearman нашегоensemble0,91397405,
referenceensemble0,91547757. При этом MAE,RMSE иPearson/determinationR² улучшены.
Нельзя заменитьэто формулировкой «победили во всём».

Все76lengthcounts/metrics вынесены в `length_supplement/report.json` из уже
замороженныхpredictions,без новыхforward/selection. Отсутствующие lengths —rows0,
metricsnull; singletoncorrelationsnull. 85–100nt остаютсяслабымипоcoverage:
117randomtest и49humanrows. Нельзя обещатьравномернуюточность навсейдлине.

## Готовые модели и проверка

Canonical `artifacts/rna_pretrained_v1/`:

- `runs.json` — финальные6memberpaths,включаяresumedreferencejobs.
- `summary_agent_run/summary/` —3seeddevelopmentcomparison.
- `build_gated63k_ensemble_agent_run/ensemble/` — нашfixed188kensemble.
- `build_reference_ensemble_agent_run/ensemble/` — matchedensemblecontrol.
- `freeze_assessment_agent_run/lock/`, `assessment_agent_run/evaluation/` —locked
  reassessment9017rows; `verify_assessment_agent_run/` —полныйnativeCPUreplay.
- `length_supplement/`, `benchmark_card.json`, `status.json` —coverage,evidence,итог.

Одиночныйdefault63k: `gated63k_11_agent_run/model/`; общий`model.predict`
работает дляsingle иensemble. Fixedensembleinference загружаетполныеresultstates,
не требует50ntinitializationweights. Это провереноотдельнымтестом. Runtime пока
проверяетtrainingrunfiles; дляreleaseнужен inference-onlybundle,не загрузка всей
папки сoptimizer/checkpoints/validationlabels. **Не публиковать run-directory.**

Проверены12negativecontrolmodels,6transfermodels,2ensembles,32inputagentinference
дляsingle/ensemble,пересчётstatistics/bootstrap иполныйCPUreplaybenchmark. Source
mapping50nt,maskcorrectness,TRAIN-onlyscaler,90epochresume,currentAdam/RNG,parentbest,
source-independentensembleserving иprediction-before-targets покрытытестами.
**208профильныхtestsPASS**,Ruff и `make git-hygiene` PASS. Старыеruntime/weights не менялись.

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
.venv/bin/python -m minimol.research_rna_transfer_evaluation verify \
  artifacts/rna_pretrained_v1/assessment_agent_run/evaluation
```

Catalogv13/40sources,registryv19/36logicalentries:новыеdefault63k,188kensemble и
matchedpretrainedcontrols. Старыеcards/defaults сохранены. Agent84typedoperations:расширеныtools
continuation/grouped/pretrained/ensemble/assessment/perlength. Runtimeчисел теперь
также frozen поSHA; будущиеизменения делатьновымиверсиями. Data/weights/artifacts
остаютсяignored;ничего неcommit/push/публиковалось,история не переписывалась.

## Граница результата и следующие шаги

Условияsource/data — прежниеLOCAL_USE;никакогоновогоexternalpayload или чужих
weights не получали. [Transfer review](../LICENSES/Sample2019_Pretrained_RNA_Review.md).
Права на publicdata/modelrelease не установлены этимрезультатом. Contextограничен
synthetic5′UTRMRL reporterassay,не genericdrugdiscovery/эндогенныйтранскрипт/клиника.

Фиксируемwinningweights иотрицательныеветки;неподгоняемужеоценённыйtest. Следующая
очередь `configs/research/bio_next_stage_v5.json`:inference-onlylocalbundle сparity,
новыйreviewedindependentheldoutcohort,source/weightrelease review передpublicupload.
Длясериивдругихобластях сохраненыcompactTox21maskedpanel иresearch-sessionjobstates/
receipts/resume. Actor/RL не нужен. Выигрыш поMAE в этомbenchmark достигнут;
подтверждениевновыхусловиях ещё предстоит.
