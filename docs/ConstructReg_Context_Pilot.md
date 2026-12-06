# ConstructContextReg: глобальныйконтекст при<=половиныMalinois

27Nov2026. Запрос «продумай и сделаем круче модельку». Предыдущиеfrozeninputs
не меняются. Это один короткий architecture-extensionpilot, а не гарантияпобеды.

## Почему именноэтотшаг

Текущийлучший1.88Mcheckpoint — RCcandidate0.38690836, Malinois0.38182421.
Главныйgap moderate; bias/affine/BNrefresh/обычныйfinetune не устранилиего.
Исходныесвёрточныеблоки передаютлокальныесигналы впозиционныйreadout,
но не имеютinput-dependentglobalchannelinteraction. Проверяем, помогаетли
вставкаглобальноймодуляциистроитьболееполезныекомбинациимотивов.
RF278 уже покрываетвесьinsert200: нельзяутверждать, что исходник«не видит»
вставку. Новаяфункция — именноinput-dependentchannelgatingвнутриencoder.

ПринципSE/InvertedbottleneckиспользуетсявLegNet, но опубликованныерезультаты
не доказываютвыигрышнашегокода/данных/дообучения:
https://academic.oup.com/bioinformatics/article/39/8/btad457/7230784
https://github.com/autosome-ru/human_legnet
Реализация самостоятельная; software/weights изэтихрепозиториевнеимпортируются.

## Архитектура и перенос

ConstructContextReg: **1 968 467 параметров**, base1 884 227+84 240новых.
Malinois4 107 183: мы остаёмсяменьшеего в2.08645раза, hardcap2 053 591.
Сохраняютсяstem,6блоков,downsample,pool8,project,3privateheads иихимена/state.
ПослекаждогоStagedBlock добавленInsertContextGate: wholeconstructmean и
insertmask-weightedmean→concat2C→24SiLU→C→1+tanh→channelwise multiply.
Insertmask downsampledavgpool синхронносгеометрией, fractionaloccupancyсохранена.
Поэтомуглобальныйgateимеетдоступ квсейвставке иreportercontext уже внутриencoder.

Выходнойlinearкаждогогейтаweight/biasZERO: exactidentityприinitialization.
load_base проверяет, что отсутствуютТОЛЬКОновыегейты, запрещаетнесовпадение
старыхпараметров. CPUtestbitwiseparityвключаетactualvariablelengthconstruct.
НачальныйGPUtrain-inputparity проверяетсяна1024inputs дообучения; новыймодуль
обязандействительнообновиться вdisposableGPUprofile. Profileweightsудаляются
изпамяти и не участвуютниводнойветке.

## Парныйпилот

Лаунчерscripts/run_construct_context_pair.py,
configconfigs/evaluation/reg_construct_context_pair_v1.json,
rootartifacts/reg_construct_context_pair_v1.
ОбеветкисОДНОГОлучшегоRCcheckpoint, seed11. Base иcontext получаютровно
3эпохиfull627661uniformtrain, batch512BF16, stochasticwholeconstructRC,
rawMAE,AdamWwd.01,clip1. SharedweightsLR3e-5cosine; новыегейтыLR3e-4cosine,
посколькуонистартуютснуля иещёнеобучены. Это сравнениеархитектурногорасширения
сегооптимизационнымрецептом, не изолированнаяоценкаструктурыпривсехLR.
Послеconstructor/setload повторноseedglobalRNG передEMA/loader: stochastic
RC/dropoutнеразличаютсятолькоиз-заразногочисласлучайныхинициализаций.
EMA .999**(actual_batch/128), FP32validation128,2RCaverage, bestвключаетparent.

Stagehardcap1800sGPU0only. Никакихновыхчасов: остатокoriginalallocation
родителя67241.038927993 минусRCcost1251.779907604. Отдельный4334sreserveнеиспользован.
Admissionпослереальных15GPUшаговcontext: CPUcollate/transfer/forward/backward/
clip/AdamW/EMA,3warmup+12measured. Требуемое время2*3*627661/rate*1.3+160s
иmemory<=20GiB. Не укорачивать3эпохи еслинепомещается; NOT_ADMITTED.
Checkpoints100steps: student/EMA/best/optimizer/RNG/exactloaderreplay.
WallcutприводиткINCOMPLETE_NOT_COMPARABLE, а не выводуоэффектеархитектуры.

Порогпродолжения: MAEcontext<=base*.9975, pairedlocusCIupper<0, клетки/страты
нехужеbaseна0.5%; отдельно прежнийMalinoisgateMAE<=0.37800597+cell/stratumguards.
NO_GO не исключаетдругиерецепты/freshtraining, ноавтопереборнеразрешён.
2arms одногоencodercheckpoint — неfreshfullmodelseeds. Testнеоткрывать,
releaseNOT_READY, автоматическихподтверждений/длинныхtrainingнет.

## Интерпретация результата

PROMISING_PILOT: доказанлокальныйэффектспарнымбюджетом, тогдасначалапланполного
обучения/independentseeds иинференса; не объявлятьпобедуMalinoisпоэтойметке.
NO_GO: сохранятьлучшийparent иотрицательныйрезультат, не подбиратьhiddenwidth/
LR/количествогейтовавтоматически. ДистилляцияMalinois, дополнительныеMPRA и
новыеmodalityнеявляютсячастьюэтогопилота.
