# Следующее решение: доступность признаков, затем полное обучение (24Nov2026)

Статус: исполняемый протокол следующего опыта; новое обучение в этом разборе
НЕ запускалось. Лучший test0.3611443531/1819506params сохранён. Для равенства
сMalinois0.3454403068 требуется ещё4.35%снижения ошибки; достижимость не доказана.

## Что реально исключено, а что нет

Дополнительные головы на144features, activitygate, короткоеtailunfreeze не дали
практического выигрыша. Финальные576attentionbins также не обошли144summaryhead.
Это НЕ проверка информации в ранних/среднихслоях, не проверка всехархитектур.

SHARPR pilot: после4712шагов external-task обучения encoder замораживался,
затем обучалась только Gosai residualhead. Результат0.4001867vs0.4005653validation,
+0.0945%, нижеgate. Полного target end-to-endfine-tuning послеauxpretraining не было;
предобучения новогоencoder снуля/на большом multi-sourcecorpus тоже не было.

CPU diagnostic `artifacts/reg_next_strategy_v3/transfer_diagnostic.json`:
relative encoderweightL2 change SHARPR0.3995%, Gosai-control0.2778%.
Это описание величины изменениявесов, НЕ мера биологической информации и не
доказательство, что достаточно повыситьLR/epochs. Trainloss на разных minibatches
нельзя использовать как независимую validationcurve или надёжный convergence test.

## Конкретный следующий опыт: frozen multi-depth readout

Гипотеза: средние слои содержат полезные motifs/combinations, которые недоступны
после последних преобразований/attention pooling. Новаяголова читает эти признаки;
не нужно сначала переучивать весьencoder, чтобы проверить наличие такой информации.

Фиксированныйsource — лучший summaryreadoutcheckpoint, не маленькийSHARPRvalidation
candidate. Source полностью frozen/eval, исходныеmean/scale predictions сохраняются
через residualbranch с нулевой последнейкартой. Никаких новыхtrainlabels/teacher.

Features: outputs encoder.blocks indices2,5,9 (early/middle/last для текущих10blocks).
В каждой глубине четыре equal-relative-position bins, maskedMEAN по валидным
позициям в каждомbin,144channels. Получается576featuresна глубину.
Не использовать trainedlast-layerattentionpool для ранних слоёв без проверки
совместимости. Source normalization/layers не меняются.

A — контроль pooling: толькоfinal maskedmeanbins576→192→3,111363новыхparams,
общийразмер1930869. Это не предыдущий576attention probe; отличиеpooling общее сB.
B — кандидат: early+middle+last maskedmeanbins1728→64→3,110851новыхparams,
общийразмер1930357. Почти одинаковый headbudget, Bдаже немного меньшеA.
Существующийsourceпредсказатель остаётся основнымпутём; output=source_mu+newhead.

Так разделяется польза mid-layer информации и просто новойголовы/meanpooling.
Не называть это доказанным informationbottleneck до результата. ЕслиA выигрывает,
это результат pooling/refinement, не доказательство необходимости multi-depth.

Protocol: полные627661train/58811validation, normalizedfeatures mean/std TRAINonly,
AdamW3e-4/wd.01/cosine/batch128/clip1,FP32,16epochs,seed11,noEMA.
Одинаковый порядок trainingIDs иvalidation cadence; allDNA, безactiveoversampling.
Выбирать минимумfullmeanvalidationMAE, включаяsource/step0; затем qualityguards.

B продвигается только если>=0.5%лучшеsource И A, ни однаклетка>1%хужеsource,
weak/moderate MAE не>0.5%хужеsource, strongMAE минимум1%лучшеsource,
descriptive locus-bootstrap deltaCIupper<0. A может квалифицироваться отдельно
поsource/activityguards; не форсироватьB. Срезы поtruey только для оценки,
не для inference routing. Успех — не просто уменьшениеtrainloss.

ТолькоприPASS второйheadseed23 (sourceencoderтотже), затемfixedseed11winner
наknown-publictest; не тестировать обаseed ивыбирать поtest. Reusedvalidation
иpublictest не становятся новым независимымholdout; releaseNOT_READY.

Implementation checks: declaredlayerindices иshapes, valid masks/fullpaddinginvariance,
zero-residual exactinitialfunction withinFP32tolerance, sourceweightsunchanged,
newheads-only gradients, train-onlyfeaturestats, cachedfeatures vsactualDNA export.
Capture hooks удалять послеforward; не хранить trainactivations вPythonstate.
Trainfeaturecache толькоGPU RAM, общий1728featurebank≈4.7GB сtrain+valFP32,
не сохранять на диск. Расчёт памяти не заменяет измерение фактическогопика.

Compute: inheritedactualremaining1447.98484s fromsharpr_transfer_v1, новыеhours0.
Предложенныйwholejobcap800s (profile+extract+pair+conditionalconfirmation+comparison).
Сначалаprofile, затемфиксировать одинаковыйhorizon<=16epochs по стоимости,
а не по качеству. Во время этогоразбораbudget ещёне расходуется новымStagePlan.

## Решение после probe, а не бесконечный списокархитектур

Если B помогает: интегрировать compact multi-depth/cell-specificreadout, сохранить
<2Mdeploy; проверитьtargetfine-tuning с этойструктурой отдельно отновыхданных.
Архитектура должна выигрывать наодинаковыхGosaidata, прежде чем приписывать ей
успех expandedcorpus. Early/middle/late routing можно учить только после наличия
пользы отсамих features, а не добавлять сразунесколько новыхмеханизмов.

Если A/B не помогают: прекратить дополнительныеголовы на этомfrozenencoder.
Следующий большой опыт — обучение новых representations: отдельныеsourceheads,
functionalpretrainingSHARPR+lentiMPRA/(послеимпортаSuRE/Sahu), затемtargetGosai
end-to-endtraining encoder+readout изаключительный readoutrefit.

Сравнение большихрецептов: один и тот жеinitialencoder/targetschedule, безauxданных
vs сfunctionalpretrain; учитыватьadditionalupdates/walltime, затемноваяархитектура
vs тажеархитектура наодинаковомcorpus. Новыеданные иархитектуру не менятьодновременно
безконтроля. Цель не гонятьещёдвеэпохи наготовоймодели иназватьэто полнымpretraining.

Нельзя обещатьпоместить fullmulti-sourcepretraining воставшиеся24GPUминуты:
нужен measuredthroughput иновыйзаранееограниченныйbudget, безсбросастарогоledger.
Вариант3–4M допустим как отдельный size/qualitypoint при разрешённомсравнении
с4.107MMalinois, но ростширины не является гарантиейgeneralization.
Дистилляция остаётся вспомогательнымтретьимпутём, не обязательнымусловием.

## Почему гипотеза не произвольна

[Hypercolumns, Hariharan et al.](https://arxiv.org/abs/1411.5752) объединяют
признаки разныхглубин длядеталей иобщегоконтекста вcomputer vision. Перенос
принципа наDNA — наша гипотеза, ихCVрезультаты не прогнозGosaiMAE.

[Datta et al.2026](https://arxiv.org/abs/2608.05329), genomic-modelrepresentation
preprint, показывает task-dependentдоступность сигналов иограниченияfinalpooled
embeddings. Это мотивацияlayerwiseprobe, не доказательство длянашегоCNN.
