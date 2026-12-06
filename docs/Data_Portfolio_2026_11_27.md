# Данные и следующие продукты Minimol: проверенный портфель

27ноября2026. Инвентаризация по просьбе пользователя: вернуть ранние направления
и научные источники. Состояния старых configs/regulatory_sources* не обновляются:
они входят в frozen inputs; текущий статус записан здесь и в новом отчёте.
Новые корпуса не скачаны, GPUобучения в этойинвентаризации не запускались.

## Подготовлено локально

**ADMET/Tox.** data/processed/tdc_admet/index.json:22endpointтаблицы, реальные
локальные данные TDC, LOCAL_USE, per-source rights. Есть XGBoost и5.3M GNNruns.
Аудит30Oct:3GNNwins/14XGBoostwins/5missingprimarymetrics; одинseed,validation,
не officialleaderboard. НапримерCYPVeith сохранёнAUROC вместоосновнойAUPRC,
поэтому цифры не переименовывать. Identityaudit нашёлduplicate/scaffoldissues;
для6endpointтаблиц officialtest изменялсякарантином. Передновымсравнением
восстановитьпинованныйofficialtest иудалятьконфликтующиеtrainrows, отдельно
показыватьauditedsplit. Первыйновыйendpoint: AMES либоlipophilicity сявной
метрикой/конечнымbudget, затемtox/solubility; непараллельно22training.
Источникистатуса artifacts/reports/project_audit_2026-10-30.json,
artifacts/reports/admet_identity_audit.json. Текущийconfigs/data/admet.yaml
поумолчаниюsynthetic, поэтомуявновыбратьреальныйTDCcache.
Официальныйbenchmark: https://tdcommons.ai/benchmark/admet_group/overview/

**Minimol-Edit.** Kircher2019SatMutMPRA:28932измеренныхSNVпослеQC,21parentfamily,
train22270/validation2360/test4302. Label — fittedexperimentalvariantcoefficient,
не rawactivityизолированногомутанта. Естьpaired904544иmap909792модели, реальные
обученияиcomparison; статусNOT_READY, лишь3testfamilies/1seed. Потенциальный
продуктref+alt+context→deltaeffect иrankзамен. Картадешевледлямассовойоценки,
но встаромпилоте хужеpairedпоошибке/полезности; не выдаватьскоростьзавыигрышкачества.
Следующеедействие: восстановитьцелостныйvalidationbenchmark иbaselinezeroeffect,
проверитьselectionutility/transferнамеждуэлементами, затемодинкороткийtrial.
ДанныеLOCAL_USE, GPLShinyнеимпортирован. docs/Reg_Measured_Edit_Model.md.

**lentiMPRA, Agarwal2025.** Полныйлокальныйmodelsubset365775constructrows,
310169train, K562/HepG2/WTC11; моделиориентаций/контекста ужеобучались.
Сохранённая0.894MмодельимеетvalidationSpearman~0.82/0.83/0.78, безпроверки
превосходстванадопубликованнойLegNet. Можно развиватьсамостоятельныйпродукт
поактивностиинтегрированныхCRE иориентации. ЭтонеоценканаGosai/Malinois.
Более широкийjointlibraryimportпокаожидаетnoveltyaudit; модельныйsubsetнеравен
всейстатье. Источник https://doi.org/10.1038/s41586-024-08430-9 ;
Zenodo8219231declaredCCBY4 подтверждёнпоAPI.

**SHARPR, Ernst2016.**351983constructrows/301503train,4cell/promotercontexts.
Train298319canonicalconstructs,13196locuscomponents,1.078Mobservedcontexttargets:
не считатьпоследнеечислонезависимымиDNA. Самостоятельныеtile/contextactivity
задачи илиpretrainingсраздельнойголовой. Источник LOCAL_USE/termsнеполностью
решеныдляredistribution. ПредыдущийtransferвGosai NO_GO, поэтомунеобещать,
что повторноедобавлениеSHARPRавтоматическипобедитMalinois.
Источник https://pmc.ncbi.nlm.nih.gov/articles/PMC5125825/ .

## Старые находки, ещё не импортированные в training

**Sahu2022**, Sequence determinants of human gene regulatory elements:
https://pmc.ncbi.nlm.nih.gov/articles/PMC8920891/ ,
https://zenodo.org/records/5101420 . Есть processedtrain/val/test/modelarchive
3.486GB, лицензияdepositCCBY4 перепроверенапоAPI. ЕстьэкспериментынаслучайныхDNA:
этоизмеренныеметки, а не выдуманныйteacher. Архиввtrainingнеимпортирован;
нуженmembermanifest, отделениетаблицотweights/code иопределениеlabels. Не
приравниватьbackground/selectedclassificationкGosaiquantitativelog2FC.
Лучшийкандидатнаследующийновыйregulatorycorpusпослетехническогоразбора.

**SuRE/PARM.** SuREGSE128325 иPARMGSE301246 ранееидентифицированы.
PARM2026: https://pubmed.ncbi.nlm.nih.gov/41639451/ . Задачапромотеровссобственным
клеточнымконтекстом. Нужныdata-specificterms, реконструкцияalleles/fragments,
поддержкаполнойдлины88–600bp иsourceoverlap: частиSuRE/PARMнельзяпосчитать
двумянезависимымикорпусами. Покаmetadata/processedendpointreview, нетimport.

**Siraj2026**, functionalvariantMPRA:
https://doi.org/10.1038/s41586-026-10121-6 ;
https://zenodo.org/records/15297965 . Поавторам221412вариантов/5celltypes,
ночастьUKBB/GTEXможетпересекатьсясGosai: независимыйприростнеизвестен.
DepositлицензияCCBYNC4 перепроверенапоAPI; не включатьавтоматическив
коммерческийrelease. Таблицы26MB — возможныйпервыйобъектmetadata/noveltyaudit,
а небезусловныйзапусквсехархивов. MeasuredsyntheticGosaiZenodo10698014также
CCBYNC4; разделятьизмерения, проектныепредсказания иdesignfamilies.

## Новые модальности и источники из дальнейшего roadmap

**RNA/5UTRtranslation.** Sample2019:
https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/ ,
GSE114002 https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114002 .
Реальнаяmeanribosomeload/translationзадача, короткиеUTR; отдельныеreporters,
RNAchemistries иreplicatesнельзясмешиватькакнезависимыебиометки. Это новый
кандидатдлярасширенияпортфеля, а не ранееобученнаяветка. Rights/splits/import
непроверены; никакогоновогодатасетаещёнескачано.

**Proteinvariantfitness.** ОфициальныйProteinGym:
https://github.com/OATML-Markslab/ProteinGym . Нуженвыбранныйпинованныйassay,
единицыfitness, protein/family-awareheldout, per-studyterms. Широкийbenchmark
не означаетналичиеготовойуниверсальноймаленькоймодели. Этоновыйкандидат,
не реализованнаяветка. BindingDB/ChEMBLизраннегоmasterplanтакжеостаются
вочередиrights+assayharmonization, необработаннымиготовымивесаминеявляются.

**CDS/RefSeq.** Кодencoderесть, ноlocalCDSmetricsF1~0.989 относятсякsynthetic
smokeна8validationwindows/40updates, teacher_kindsynthetic_noisy_label.
Нельзявыдаватьихзареальноегеномноепревосходство. Следующийшаг — пинованные
RefSeqassembly/GFF/FASTA, CDSstrandalignment, chromosome/speciesholdout;
teacherCarbonAпозжеприусловиипроверенныхправ/полезности.
Источник https://www.ncbi.nlm.nih.gov/refseq/ .

## Предлагаемаяочередь

СохранитьтекущиеReg+RetroRankактивныепротоколы. ПодготовканаданномэтапеCPU:
восстановитькорректныйADMETbenchmarkдля1endpoint иинвентаризироватьSahuarchive;
параллельныхGPUзапусковнедобавлять. Когдаосвободитсяслот — одинкороткийADMET
pilotкакпервыйпрямомолекулярныйпродукт; Edit — наиболее подготовленная
биологическаяветкасдругимтипомпредсказания. ПослеэтогоRNA5UTR, затемprotein/CDS
послеподходящихdataaudits. Каждаязадачаимеетсвойbenchmark, metric, computeledger
иreleasegate, а нелишьобщуюгонкузаMalinois. Общийнаборбезметокнедобавляет
экспериментальнуюистину; совместноепредобучениетребуетпроверкиnegative transfer.
