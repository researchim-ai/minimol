# Собственный ансамбль → одна1.88Mмодель

27Nov2026. Пользовательпроситбыстро продолжитьборьбусMalinois. Frozenархитектурный
contextpilotзавершилсяNO_GO, повторногосвипагейтовнет. Новаягипотезаоснованана
измереннойкомплементарностиужеобученныхразныхencoderсемейств.

## Чтообнаружено

Фиксированное50/50среднееConstructRegRC1 884 227 иExpandedResidual1 819 506,
безподборавесов, validationMAE **0.3748628436**, Malinois **0.3818242143**.
Cells:0.38117011/0.34685413/0.39656430 — лучшево всехтрёхчемMalinois.
Weak0.24116394, moderate0.35738417, strong0.76074702. ModerateВСЁЕЩЁхуже
Malinois0.34744702, поэтомупрежнийfullqualitygateНЕпройден. CIcandidate−Malinois
поlocusbootstrap[-0.01033521,-0.00375441], exploratorydevelopment после многих
ранееадаптивныхэкспериментов; это НЕindependenttest ипокаНЕпобедакомпактноймодели.

Ансамбль **3 703 733 параметра**, тоестьНЕвдвое меньшеMalinois и3forwardviews
(Construct2RC+Expandednative). Нельзяпредставлятьэтосжатоймодельюилинеизменной
стоимостьюинференса. Новыхданных/обучениядляэтойдиагностикинепотребовалось.
Порядокy иlocus_groupсовпадаетполностью; уoldpredictionнетsequence_hash, поэтому
доdistillation обеvalidationpredictionматрицыобязательнопересчитываютсяизточных
checkpoint пооднимпинованнымarrays и сверяютсясоsavedvalues (maxdelta<=1e-4).
Этаfreshinference+identitycheckобязательна, однихсовпадающихyнедостаточно.

## Следующийрецепт

Задача — перенестиводнуConstructReg **1 884 227 параметров** полезноесглаживание
ошибокансамбля. Дистилляцияансамблявмалуюсеть — известныйпринцип,
не гарантиявыигрышанашегостудента: https://arxiv.org/abs/1503.02531 .
Teacher состоитТОЛЬКОизнашихдвухобученныхмоделей. MalinoisиспользуетсяТОЛЬКОкак
сохранённыйvalidationcomparator, егопредсказаниянепопадаютвtargetилиloss.
ПредокExpandedиспользовалвнешнийBassetprior; «нашteacher»неозначаетполностью
независимоеотвнешнихисточниковпредобучение/права. СуществующиеLOCAL_USEсохраняются.

Лаунчерscripts/run_construct_own_distill.py, trainerconstruct_distill_finish.py,
helperconstruct_distillation.py, rootartifacts/reg_construct_own_distill_v1.
СначалаteacherпредсказываетТОЛЬКО627661trainrows дляsoftsupervision, FP32,
дваслагаемых0.5/0.5,впорядкеtrainsequence_hash.npy. Rawexperimental y неизменны.
Trainteacher_train.npy7.5MBплюсidentitymanifest/SHA256. Validationpredictions
непередаютсяниtrainloader,ниloss; онииспользуютсятолькодлядиагностики/selection.
Псевдометки явно помечены, experimentaltruthнеподменяется. Testнечитается.

Парноесравнение: supervisedcontrolweight0 иdistilledweight0.5. Оба сОДНОГО
RCcheckpoint0.38690836,seed11,uniformfulltrain,ровно3эпохи/BF16batch512,
AdamWwd.01,clip1,lr1e-4cosine. БолееактивныйLRзафиксировандляадаптациикновому
target, а не подобранпоtest; controlполучаетТОТЖЕLR. Objective rawMAE плюс
0.5smoothL1beta.25кdetachedteachermean. EMA .999**(actualbatch/128),
validationFP32/128twoRCmean, bestвключаетparent. No newparameters/teacherweights
вdeploycheckpoint. Teacherиспользуетсятолькодообучения, inferenceтолькоstudent.

Исходныйпланпредусматривалcompressionпослепобедысвоегоteacher. Сейчасего
macro/cellпреимуществонаdevelopmentустановлено, ноmoderateguardНЕпройден.
Поэтомуэтоисследовательскийкороткийpilot, а не отметка«Ffullyachieved» или
снятиеисходныхreleaseguards. Все прежниеgatesсохраняются.

## Ресурсы, сравнение, ограничения

Stagehardcap1800sGPU0only, включаяteacherprecompute+validation+обаtraining.
Новыйбюджетневыделяется: остатокoriginal24h64973.072510189s; отдельный4334sreserve
нетронут. Admissionпослетеacherprecompute: оба3epocharms поизмеренной4718ex/s,
30%запас+160sevaluation. Еслинепомещаются — NOT_ADMITTED, не сокращатьгоризонт.
Приwallcut — INCOMPLETE_NOT_COMPARABLE. Новыедатасеты/weightsнекачаются.

PROMISING_PILOT толькоеслиMAE<=matchedcontrol*.9975, pairedlocusCIupper<0,
всеклетки/страты<=control*1.005. ОтдельнопрежнийMalinoisgate:
MAE<=0.37800597 иcell/stratumguards. Толькоstudentметрикиотвечаютнацельмалой
модели. 3эпохиодногоунаследованногоencoderнеявляютсянезависимымиseeds.
Testиавтоподтверждениянезапускаются, releaseNOT_READY. Еслиpilotотрицательный,
не подбиратьteacherweights/lambda/seedsавтоматически.

Проверкидозапуска: rowalignmentteacherприshuffledlengthgroups, masks/gradient,
teacherstopgrad, noextraexportparameters, mid-epochresumeallstatesCPU, Ruff.
Послеуспеханужныновыезаранеезафиксированныерепликациииинференс/rightsоценка.
