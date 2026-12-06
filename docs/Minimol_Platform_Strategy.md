# Minimol: компактные модели для молекул и биологии

27ноября2026. Стратегическое расширение по запросу пользователя: развивать
проект шире drug discovery, охватывая молекулярные ибиологические задачи.
Этотдокумент задаётпортфель/приоритеты, не отменяетfrozenпротоколыэкспериментов,
не выделяетвычислительныйбюджет и не являетсязаявлениемоготовомрелизе.

## Общая цель

Minimol — семейство компактных специализированных моделей иинструментов,
которые помогают исследователю прогнозировать свойства, выбирать кандидатов,
планировать эксперименты ипроверять ограничения. Полезностьдоказывается
задачей, независимойоценкой иизмереннымcomputecost; достижениеSOTA неодинаково
обязательно длякаждогопродукта. Двукратноеменьшемодельприсопоставимомкачестве
можетбытьполезнымрезультатом, но не обозначаетсяпревосходствомпокачеству.

Исследовательскиеoutputs: sequence→activity/effect, molecule→endpoint,
state+options→choice, searchstate→rank/nextaction. Отдельноеобщесемействопозволяет
использоватьсильныеиндуктивныепредположениядляразныхмодальностей. Совместные
encoder/pretrainingзаимствуемтолькоеслипереносподтверждаетсяэкспериментом.

## Направления портфеля

**Minimol-Seq:** регуляторнаяDNA, variant/edit effects; позжеCDS/RNA/protein
sequenceзадачи. Каждаяполучаетсвоиконтекст, единицы, assay/split иreleasegate.
ТекущийконкретныйпродуктReg — предсказаниеactivityтрёхклеточныхлиний.
RNA/proteinнаправления — roadmap, не выполненнаяфункциональность.

**Minimol-Mol:** молекулярныесвойства, ADMET/Tox, при наличииподходящихданных
target-specificactivity/binding. Различатьsolubility/permeability/toxicity и
assay-specificpotency; единицы, censoring ипротокол являютсячастьюметки.
Первыйновыйendpointвыбирать подданные/пользовательскийworkflow, не начинать
многозадачныйtrainingнаслучайнойсмеситаблиц.

**Minimol-Retro:** выборразрывов, ранжированиесинтетическихмаршрутов и
управлениепоиском, сдетерминированнымverifier. RetroRank1.4M — текущийпрототип.
Поиск, toolcalling игенерацияструктуры — отдельныечастиpipeline; модельranker
необъявляетсясамостоятельнымполнымсинтезатороммолекул.

**Minimol-Decision:** общийtypeddecisionинтерфейсповерхизвестныхизмерений,
прогнозов ивариантов: choice/rank/threshold/regression/abstain. Онобъединяет
специалистоввworkflow «создатькандидатов→оценить→проверитьограничения→выбрать
следующийэксперимент». Confidence/outputprobability имеютявнуюсемантику.
Генерацияязыковыхобъяснений — опциональнаяоболочка, не источникбиометок.

## Что объединять на уровне инфраструктуры

Datasetregistry иimmutableversions; права иатрибуция; task/label/units/assay
schemas; splitfirewall иidentityaudit; training/checkpoint/resume; boundedcompute
ledger; evaluationсuncertainty/pergroupfailures; model/data cards; SDK/CLI/API;
CPU/GPUlatency, RAM/VRAM икомпактныйexport. Уже существующиечастиадаптировать
постепенно, не переписыватьрадиединойархитектуры.

Контрактпредсказания: model/version, task/endpoint, inputmodality, domain,
value/units, uncertaintytype, calibrationversion, applicability/abstain,
sourceprovenance. Наличиеполяuncertainty не подразумеваетегоизмереннуюкалибровку.
Choiceprobability ранжировщика не равнавероятностилабораторногоуспеха.

## Очередь и критерии завершения

Вближайшемцикле активны **Reg + RetroRank**. Остальныеветки описываются,
источникиаудируютсянаCPU, ноGPUобучениязапускаютсяпоодномунаGPU0 и
поконкретномубюджету. GPU1небронируется. Новыенаправлениянерасходуют
оставшийсяRegбюджетбезотдельногопротокола.

Reg: закрытRCпилот, не перебиратьlambdaавтоматически. Новыйшагтребует
обоснованияпоранжированию/обобщениюнаmoderate, а не очередногоbiasfix.
Сохранятькомпактность<=2 053 591параметр дляцели «вдвое меньшеMalinois».
Releasequality подтверждаетсяотдельноотвнутреннихdevelopmentприбавок.

RetroRank: выполнитьR0visibility/verifieraudit→R1CPUsearchbaseline→R2trainlabels→
R3одинкороткийpilot→R4равныйsearchbudgetbenchmark по
[RetroRank_Implementation_Plan.md](RetroRank_Implementation_Plan.md).
Затем выбратьодинMolendpoint илиоднуSeqзадачу, еслионидаютновыйцелостный
пользовательскийсценарий и не блокируютдвеактивныеветки.

Каждыйрелиз — pretrainedweights+воспроизводимыйtrainingrecipe+правомернодоступные
данные/ссылки+честныйbenchmark+inferenceпример+ограничения+измереннаястоимость.
Не считатьготовымрелизом необученныйencoder илиAPIбезпроверенноймодели.

## Проверенный текущий статус

RegConstruct1 884 227параметров; лучшийновыйdevelopmentcandidateпослеRCштрафа
MAE0.3869083576 противMalinois0.3818242143: ошибкавыше1.33154%, размерменьше2.18x.
Парныйконтроль0.3876277014, относительныйgain0.185576%; pairedlocusbootstrapCI
candidate−control[-0.00136870,-0.00007238]. ЭтоdevCIпослевыбораbestcheckpoint,
не независимаяподтверждающаяоценка и не доказательствовыигрышаметодаприfreshseeds.
Moderate0.37795402 противконтроля0.37154873: ухудшение1.72394%.
Заранеезаданныепорогgain>=0.25% иstratumguardнепройдены => NO_GO_PILOT.
Обеветкиполучилировно2эпохи/4906updates; cap1800s, фактически1251.779907604s.
Testнеоткрывался, триindependentencoderseedsнезапускались, releaseNOT_READY.
Сохранятьотдельноtestподтверждённогопрежнегоencoder0.3611443531: уновойсемьи
новогоtestрезультатанет. Отчёт artifacts/reg_construct_rc_pair_v1/report.json.

RetroRank1 403 521параметр UNTRAINED. Publictargetauditпройденсограничениями,
полныйpatent/reaction/intermediateauditещёвпереди; training_readyFALSE.
Пятьтестовпрототипа/датаконтрактапройдены. Этоинженернаяоснова, не достижение
качества. Данные/весаавтоматическинепубликуются.
