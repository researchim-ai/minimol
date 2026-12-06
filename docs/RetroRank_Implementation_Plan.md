# Minimol-RetroRank: отдельный трек ретросинтеза

Статус27ноября2026: начата реализация по запросу «будем прорабатывать эту тему
тоже отдельно». Это отдельная молекулярная задача; текущая линейка Reg и её
эксперименты сохраняются. НовоеGPUобучение в этом этапе не запускается.

## Продукт и уже реализованная основа

Первая задача: молекула + текущий фронт поиска + ограничения + список возможных
разрывов → оценки вариантов/выбор/abstain. Поиск строит дерево, модель выбирает
перспективное продолжение. Полныймаршрут негенерируется моделью заодинforward.
Продуктовый результат — большеполностьюрешённых задач зафиксированныйбюджет.

`src/minimol/models/retro_rank.py`: **1 403 521 параметр**, необученныйпрототип.
SharedMorgan2048→512→256 encoder дляtarget иpooledprecursorfingerprints,
совместныйoption-conditionedMLP256→64→1 поtarget/option/difference/context.
Taskcontext16 иoptionfeatures16 — интерфейс, точныйfeaturemanifest фиксируется
приbuilder. Нельзя подсовывать вcontext скрытыеknownroutes/difficulty/score.
Permutation-equivariant поопциям, hardvaliditymask, all-invalid→abstain/-1.
Choice probability относится только квыбору изпредоставленныхвариантов,
не квероятностилабораторногоуспеха. Веса не обучены, калибровка не проведена.

Готовыscripts/fetch_retroenv_curated.py иscripts/audit_retroenv_curated.py,
strictpublicschema src/minimol/data/retroenv.py, пятьCPUтестов иRuffпройдены.
Raw/артефакты остаютсяignored. ExistingLICENSES/data_registry.csv не меняется,
чтобы не нарушить frozen inputs DNAкампаний; отдельнаяатрибуция ниже.

## Данные и установленный статус

Источник https://huggingface.co/datasets/LiteFold/RetroEnv-Curated , revision
`59e54ce336297dca637e0d69b6b71eddd1c6c820`. Lock configs/data/retroenv_curated_v1.json
сSHA256 иразмерамикаждогофайла. Загружены7public/metadataфайлов,5 225 375байт.
Privateanswers train/validation/test/heldout не загружались. Только публичные
целевые структуры всехsplit прочитаны дляidentityaudit, ниоднаметкаfinalнеоткрыта.

Train13200tasks/12864parentIDs, validation150/test150/heldout300. Фактические
variants trainstandard12000+diversity183+forbidden_class190+max_depth414+
restricted_stock413. Поэтому нельзя предполагать, что каждомуvariant вtrain
обязательно соответствует standardtask с темжеparent втомжесплите.
Всеevaluationtasks вэтойверсии standard: они не позволяют самостоятельно
доказать качество наconstraintvariants.

artifacts/retroenv_public_audit_v1/report.json: PUBLIC_TARGET_AUDIT_PASS.
Task/parent/canonicaltarget crosssplitoverlap иMorganradius2/2048Tanimoto>=.90
пересечения не найдены. Это нашаоперациональнаяfingerprintпроверка, настройки
исходнойnear-duplicateметрикиавторов не подтверждены. Найдены4общихMurckoscaffold
послеисключенияgeneric_scaffolds изmanifest: train/test1, train/heldout2,
train/validation1. Не объявлять полныйscaffold-disjointbenchmark. Upstream
scaffold-group algorithm не воспроизведён; патенты,intermediates,reactions
ещёнепроверены. Поэтому **training_ready=false**.

ИсходныйRetroEnv имеет собственныйauditpassedfalse; Curatedпроверяется отдельно,
не переносим статусисходника автоматически. Сток — frozenнаборлистьевPaRoutes,
не гарантиякоммерческойдоступности. ИсточникPaRoutes2.0/USPTO; verifierproxy,
а не новоеизмерениеyield/ADMET/binding. Лицензия/атрибуция:
[RetroEnv_Attribution.md](../LICENSES/RetroEnv_Attribution.md).

## Исполнение следующих этапов

R0 — определить контрактданных/проверяющейсреды. Проверитьлицензиюкода среды,
репозиторий иrevision, не исполнятьскачанныйкод доаудита. Видимостьlibrary/reactions
иtemplates-visible должнасовпадать сэталоном. Вtrain задача должнасохранять
splitname`train`: исходнаясреда используетэтоимя дляскрытиясобственныхреакций.
Не открыватьpolicyдоступ кtasks-private, alltemplates иinvisible reactions.
Private trainroutes можноиспользовать offline дляsupervision толькоtrain,
privatevalidationтолькоevaluator, privatetest/heldoutостаютсязакрытыми.
Acceptance: pinnedsource+dependencylicense+toolsvisibilitytests+failedactions.

R1 — собрать CPUbaseline с тем жеtool/verifiercontract. Зафиксировать100
validationtasks ибюджетнапример100templatecalls/target дляпрофилирования,
затемвсе150validation. Сравнитьfrequencyprior/stockheuristic/beamsearch.
Измерятьwalltime, CPUthreads, explorednodes,toolcalls,depth,strictsolved.
План снесколькимивалиднымишагами, нонезакрытымфронтом, НЕsolved независимоreward.
Stock/excludedstock, forbiddenclasses, maxdepth, minroutes/diversity проверяет
детерминированныйverifier, а не нейросеть. Acceptance: повторыCPUbaseline
воспроизводимы иполностьюрешённыепроверяютсянезависимоreward.

R2 — train-onlylabels иoptiondataset. Развернутьwitnessroutes толькоизtrain,
дедуплицироватьcanonicalreaction+state, держатьparentfamiliesвместе.
Длякаждогоstate получитьalternatives штатнымvisibletool. Положительные
примеры — witnessшага/строгоverifiedsolvedtrajectory сprovenance.
Не считатьальтернативуотрицательной только из-заотсутствиявknownroute:
другоймаршрут можетбытьправильным. Неразрешённыебюджетомветки — censored/unknown,
не доказательствоневозможности. Witnessdepth — верхняяграница, а не истинный
минимальныйcost-to-go. Сначалаmaskedimitation сmulti-positiveприэквивалентных
правильныхдействиях; searchvalue/negative lossтолько длянадёжныхметок.
Acceptance: leakage/labelprovenance/optionmask/parentgroup tests, noheldoutdata.

R3 — дешёвыйMLbaseline иRetroRank1.4M. Linear/ECFPfeaturebaseline иMLP используют
одинаковыеoptions/context,split,budget; modelcount/size/latencyфиксируются.
Featurestatistics толькоtrain; validitymask логический, не learnedsafetyscore.
FirstCPUtrain-smoke, затемGPU0профиль <=2мин иодинpilot <=20мин при свободнойGPU0.
ЕслиRegещётренируется — не заниматьGPU0; GPU1неиспользовать. До запуска
записатьseed/LR/epochs/fixedbudget/artifactpath. Никакихsweep/GRPOавтоматически.
Acceptance: конечныйloss/gradients, retainedbest, воспроизводимыйcheckpoint.

R4 — полезностьвпоиске иcalibration. Search+ranker противтого жеsearch+heuristic:
совпадаютcandidategenerator, templatecalls/nodebudget, CPUthreads, stock иcache.
Главнаяметрикаstrictsolvedrate; далееsolved-vs-budgetcurve, time,depth,
constraintviolationrate, ROCдляabstainнаизвестныхслучаях. СчитатьpairedtargetCI,
показыватьgroups/bydepth; small150val даётограниченнуюстатистическуюмощность.
Дублированиевариантов не даётновыхнезависимыхtargets. Constraintpanel строить
толькоизdevelopmentparents сдоказуемойsolvability, неизменяяfinalheldout.

R5 — отдельныйфинальныйevaluation. Curated`test` — iterationboard поавторам,
`heldout`300 — однократныйsealedfinal; внутренниеименаотражаютэтоявно.
Дообучениязафиксироватьидеальныйsnapshotметрик/наборгиперпараметров; finalне
используетсядлявыбора. Никакойзаявки«лучшийретросинтез»поодномудатасету;
добавитьдругуюindependentchemicalpanel ипроверкуknowledgecontamination.
Послеquality/rights gates: modelcard, SDKtypedchoice, latencyCPU/GPU/export.

## Compute и критерий продолжения

Текущийэтап толькоCPUdataaudit+prototype, безGPUобучения ибеззаимствования
остаткаReg24hбюджета. Следующийpilot имеетотдельныйкороткийcap<=20мин;
конкретныйledger/admission создаютсяпередзапуском. Еслиinferenceвыигрывает
лишьtop-kknownrouteaccuracy, нонеstrictsolvedприравномпоиске — проектный
qualitygateнепройден. ПолноценныйagenticRL/LoRA рассматриваетсятолькопосле
доказаннойполезностикороткойpolicy, не являетсяобязательнымпервымшагом.
